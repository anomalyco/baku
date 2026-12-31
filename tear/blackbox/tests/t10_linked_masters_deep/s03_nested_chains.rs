//! T10 linked libraries deep suite, track t10-s03: chained/nested links,
//! diamond graphs, cycle rejection and relative-path relocation.
//!
//! Properties: P-BB-10D-S03-1 .. P-BB-10D-S03-6.

use crate::common::{
    arg_b, arg_f, arg_s, assert_closed_inspect, assert_daemon_alive, dmat4_near, export_glb_info,
    inspect_mesh, inspect_object, json_mat4_row_major, json_num, json_vec3, reset_scene, rpc_ok,
    run_blood, run_blood_raw, scene_names, vec3_near,
};
use ba_tear_bb::oracles::{BlendInfo, GlbInfo, read_blend};
use ba_tear_bb::{CmdOut, Sandbox, bb_property};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use tear_pbt::prelude::*;

const MASTER_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let size = baku.arg_f32("size", 1.0)
    let r = baku.arg_f32("r", 0.8)
    let g = baku.arg_f32("g", 0.1)
    let b = baku.arg_f32("b", 0.1)
    let mat_name = baku.arg_str("mat", "LibMat")
    let two = baku.arg_bool("two", false)
    let ox = baku.arg_f32("ox", 0.0)
    let oy = baku.arg_f32("oy", 0.0)
    let m = s.material(mat_name, baku.pbr(r, g, b, 0.0, 0.4))?
    let _ = s.box("Root", size, size, size)?.at(ox, oy, 0.0)?.mat(m)?
    if two {
        let _ = s.box("Root2", size, size, size)?.at(ox, oy, 0.0)?.mat(m)?
    }
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const BOX_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Obj")
    let size = baku.arg_f32("size", 0.5)
    let _ = s.box(name, size, size, size)?.at(0.0, 0.0, 0.0)?
}
"#;

const NEST_ANCHOR_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let master = baku.arg_str("master", "")
    let target = baku.arg_str("target", "Root")
    let anchor = baku.arg_str("anchor", "Anchor")
    let ox = baku.arg_f32("ox", 0.0)
    let oy = baku.arg_f32("oy", 0.0)
    let oz = baku.arg_f32("oz", 0.0)
    let parts = s.link_asset(master, target, true)?
    let a = s.box(anchor, 0.1, 0.1, 0.1)?.at(ox, oy, oz)?
    let _ = parts[0].parent(a)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const PARENT_ANCHOR_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let child = baku.arg_str("child", "Root")
    let parent = baku.arg_str("parent", "Anchor")
    let ox = baku.arg_f32("ox", 0.0)
    let oy = baku.arg_f32("oy", 0.0)
    let oz = baku.arg_f32("oz", 0.0)
    let c = s.object(child)?
    let p = s.box(parent, 0.1, 0.1, 0.1)?.at(ox, oy, oz)?
    let _ = c.parent(p)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const LINK_AT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let master = baku.arg_str("master", "")
    let target = baku.arg_str("target", "Root")
    let ox = baku.arg_f32("ox", 0.0)
    let oy = baku.arg_f32("oy", 0.0)
    let oz = baku.arg_f32("oz", 0.0)
    let parts = s.link_asset(master, target, true)?
    let _ = parts[0].at(ox, oy, oz)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const LINK_PAIR_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m1 = baku.arg_str("m1", "")
    let t1 = baku.arg_str("t1", "Root")
    let m2 = baku.arg_str("m2", "")
    let t2 = baku.arg_str("t2", "Root2")
    let _ = s.link_asset(m1, t1, true)?
    let _ = s.link_asset(m2, t2, true)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const PLACE_ROOT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Root")
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let _ = s.object(name)?.at(x, y, z)?
}
"#;

const CYCLE_PARENT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let child = baku.arg_str("child", "")
    let parent = baku.arg_str("parent", "")
    let c = s.object(child)?
    let p = s.object(parent)?
    let _ = c.parent(p)?
}
"#;

const SELF_LINK_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let master = baku.arg_str("master", "")
    let parts = s.link_asset(master, "Root", true)?
    let _ = parts[0].at(0.0, 0.0, 0.0)?
}
"#;

fn master_args(
    size: f64,
    rgb: [f64; 3],
    mat: &str,
    two: bool,
    ox: f64,
    oy: f64,
) -> Vec<(String, String)> {
    vec![
        arg_f("size", size),
        arg_f("r", rgb[0]),
        arg_f("g", rgb[1]),
        arg_f("b", rgb[2]),
        arg_s("mat", mat),
        arg_b("two", two),
        arg_f("ox", ox),
        arg_f("oy", oy),
    ]
}

fn box_args(name: &str, size: f64) -> Vec<(String, String)> {
    vec![arg_s("name", name), arg_f("size", size)]
}

fn nest_args(
    master: &str,
    target: &str,
    anchor: &str,
    ox: f64,
    oy: f64,
    oz: f64,
) -> Vec<(String, String)> {
    vec![
        arg_s("master", master),
        arg_s("target", target),
        arg_s("anchor", anchor),
        arg_f("ox", ox),
        arg_f("oy", oy),
        arg_f("oz", oz),
    ]
}

fn parent_anchor_args(
    child: &str,
    parent: &str,
    ox: f64,
    oy: f64,
    oz: f64,
) -> Vec<(String, String)> {
    vec![
        arg_s("child", child),
        arg_s("parent", parent),
        arg_f("ox", ox),
        arg_f("oy", oy),
        arg_f("oz", oz),
    ]
}

fn link_at_args(
    master: &str,
    target: &str,
    ox: f64,
    oy: f64,
    oz: f64,
) -> Vec<(String, String)> {
    vec![
        arg_s("master", master),
        arg_s("target", target),
        arg_f("ox", ox),
        arg_f("oy", oy),
        arg_f("oz", oz),
    ]
}

fn link_pair_args(m1: &str, t1: &str, m2: &str, t2: &str) -> Vec<(String, String)> {
    vec![
        arg_s("m1", m1),
        arg_s("t1", t1),
        arg_s("m2", m2),
        arg_s("t2", t2),
    ]
}

fn place_args(name: &str, x: f64, y: f64, z: f64) -> Vec<(String, String)> {
    vec![
        arg_s("name", name),
        arg_f("x", x),
        arg_f("y", y),
        arg_f("z", z),
    ]
}

fn save_path(sb: &Sandbox, session: &str, path: &Path, prop: &str) -> Value {
    rpc_ok(sb, session, "session.save", json!({"path": path}), prop)
}

fn open_path(sb: &Sandbox, session: &str, path: &Path, prop: &str) -> Value {
    rpc_ok(sb, session, "session.open", json!({"path": path}), prop)
}

fn overview(sb: &Sandbox, session: &str, prop: &str) -> Value {
    rpc_ok(sb, session, "scene.inspect", json!({}), prop)
}

fn author_scene(
    sb: &Sandbox,
    session: &str,
    script: &str,
    path: &Path,
    args: &[(String, String)],
    prop: &str,
) -> String {
    reset_scene(sb, session, prop);
    let _ = run_blood(sb, session, script, true, args, prop);
    let _ = save_path(sb, session, path, prop);
    file_hash(path)
}

fn load_override(
    sb: &Sandbox,
    session: &str,
    path: &Path,
    objects: &[&str],
    relative: bool,
    prop: &str,
) -> Value {
    rpc_ok(
        sb,
        session,
        "asset.load",
        json!({
            "path": path,
            "datablocks": {"objects": objects},
            "link": true,
            "override": true,
            "relative": relative,
        }),
        prop,
    )
}

fn load_link_only(
    sb: &Sandbox,
    session: &str,
    path: &Path,
    objects: &[&str],
    prop: &str,
) -> Value {
    rpc_ok(
        sb,
        session,
        "asset.load",
        json!({
            "path": path,
            "datablocks": {"objects": objects},
            "link": true,
        }),
        prop,
    )
}

fn link_and_parent(
    sb: &Sandbox,
    session: &str,
    host: (&Path, &str),
    dep: (&Path, &str),
    prop: &str,
) {
    reset_scene(sb, session, prop);
    let _ = open_path(sb, session, host.0, prop);
    let _ = load_link_only(sb, session, dep.0, &[dep.1], prop);
    let _ = run_blood(
        sb,
        session,
        CYCLE_PARENT_BLOOD,
        false,
        &[arg_s("child", host.1), arg_s("parent", dep.1)],
        prop,
    );
    let _ = save_path(sb, session, host.0, prop);
}

fn file_hash(path: &Path) -> String {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    blake3::hash(&bytes).to_hex().to_string()
}

fn blend_info(path: &Path, prop: &str) -> BlendInfo {
    read_blend(path).unwrap_or_else(|e| panic!("{prop}: read_blend({}): {e:#}", path.display()))
}

fn li_blocks(path: &Path, prop: &str) -> usize {
    blend_info(path, prop).block_codes.get("LI").copied().unwrap_or(0)
}

fn block_count(path: &Path, prop: &str) -> usize {
    blend_info(path, prop).block_count
}

fn material_names(scene: &Value) -> BTreeSet<String> {
    scene["materials"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entry| entry["name"].as_str().map(str::to_owned))
        .collect()
}

fn names_sorted(sb: &Sandbox, session: &str, prop: &str) -> Vec<String> {
    let mut names = scene_names(sb, session, prop);
    names.sort();
    names
}

fn world_translation(obj: &Value, prop: &str) -> [f64; 3] {
    let m = json_mat4_row_major(prop, "world_matrix", &obj["world_matrix"]);
    [m.w_axis.x, m.w_axis.y, m.w_axis.z]
}

fn world_bbox_center(obj: &Value) -> [f64; 3] {
    let lo = json_vec3(&obj["world_bbox"]["min"]);
    let hi = json_vec3(&obj["world_bbox"]["max"]);
    [
        (lo[0] + hi[0]) * 0.5,
        (lo[1] + hi[1]) * 0.5,
        (lo[2] + hi[2]) * 0.5,
    ]
}

fn world_bbox_extents(obj: &Value) -> [f64; 3] {
    let lo = json_vec3(&obj["world_bbox"]["min"]);
    let hi = json_vec3(&obj["world_bbox"]["max"]);
    [
        (hi[0] - lo[0]).abs(),
        (hi[1] - lo[1]).abs(),
        (hi[2] - lo[2]).abs(),
    ]
}

fn glb_factor(glb: &GlbInfo, name: &str, prop: &str) -> [f64; 3] {
    let materials = glb.json["materials"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: GLB materials missing: {}", glb.json));
    let entry = materials
        .iter()
        .find(|m| m["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("{prop}: GLB missing material {name}: {}", glb.json));
    let factor = entry["pbrMetallicRoughness"]["baseColorFactor"]
        .as_array()
        .unwrap_or_else(|| {
            panic!("{prop}: GLB material {name} missing baseColorFactor: {entry}")
        });
    assert!(
        factor.len() >= 3,
        "{prop}: GLB baseColorFactor short: {factor:?}"
    );
    [
        json_num(&factor[0]),
        json_num(&factor[1]),
        json_num(&factor[2]),
    ]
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

/// P-BB-10D-S03-1: Three-file chain master_a -> mid_b -> shot_c. Mid_b links
/// master_a's Root under a local anchor; shot_c links mid_b's anchor under its
/// own anchor. Reopening shot_c composes the offsets, resolves the linked mesh
/// and material through unchanged mid_b, and propagates a master_a re-author
/// (geometry extents and material colour) without touching mid_b.
#[test]
#[ignore = "known-bug: crates/ba-blend/src/linker.rs:1749-1801 — reload_libraries keys existing_linked by (code, name) without library, mapping both a nested local override and its same-named linked reference to the same old address; session.open rejects at codec.rs:977 with invalid blend: duplicate ID address"]
fn t10d_s03_tri_level_chain_master_edit_propagates_across_reopen() {
    let prop = "P-BB-10D-S03-1";
    let sb = Sandbox::new("t10d-s03-1").expect("sandbox");
    let master = sb.path("assets/a/master.blend");
    let mid = sb.path("sets/b/mid.blend");
    let shot = sb.path("shots/c/shot.blend");
    let master_s = master.to_string_lossy().into_owned();
    let mid_s = mid.to_string_lossy().into_owned();
    let _ = author_scene(
        &sb,
        "a",
        MASTER_BLOOD,
        &master,
        &master_args(1.0, [0.1, 0.2, 0.9], "ChainMat", false, 0.0, 0.0),
        prop,
    );
    let _ = author_scene(
        &sb,
        "b",
        NEST_ANCHOR_BLOOD,
        &mid,
        &nest_args(&master_s, "Root", "MidAnchor", 1.0, 0.5, 0.0),
        prop,
    );
    let mid_hash = file_hash(&mid);
    let _ = author_scene(
        &sb,
        "c",
        NEST_ANCHOR_BLOOD,
        &shot,
        &nest_args(&mid_s, "MidAnchor", "ShotAnchor", -0.5, 2.0, 0.25),
        prop,
    );
    let want_translation = [0.5, 2.5, 0.25];
    let check_shot = |phase: &str, size: f64, color: [f64; 3], glb_rel: &str| {
        reset_scene(&sb, "s", prop);
        let _ = open_path(&sb, "s", &shot, prop);
        let root = inspect_object(&sb, "s", "Root", prop);
        vec3_near(
            prop,
            &format!("{phase} Root.world_translation"),
            world_translation(&root, prop),
            want_translation,
            5e-4,
        );
        assert_eq!(
            root["parent"].as_str(),
            Some("MidAnchor"),
            "{prop}: {phase} Root parent edge"
        );
        let mid_obj = inspect_object(&sb, "s", "MidAnchor", prop);
        assert_eq!(
            mid_obj["parent"].as_str(),
            Some("ShotAnchor"),
            "{prop}: {phase} MidAnchor parent edge"
        );
        vec3_near(
            prop,
            &format!("{phase} Root.world_bbox.extents"),
            world_bbox_extents(&root),
            [size, size, size],
            2e-3,
        );
        assert_eq!(
            root["materials"][0].as_str(),
            Some("ChainMat"),
            "{prop}: {phase} Root material"
        );
        let mesh = inspect_mesh(&sb, "s", "Root", prop);
        assert_closed_inspect(prop, &format!("{phase} Root mesh"), &mesh);
        let ov = overview(&sb, "s", prop);
        let libs: Vec<String> = ov["libraries"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        assert_eq!(libs.len(), 2, "{prop}: {phase} libraries: {libs:?}");
        let canon: BTreeSet<PathBuf> = libs
            .iter()
            .map(|l| {
                fs::canonicalize(l).unwrap_or_else(|e| panic!("{prop}: canonicalize {l}: {e}"))
            })
            .collect();
        let want_libs: BTreeSet<PathBuf> = [
            fs::canonicalize(&master).expect("canonicalize master"),
            fs::canonicalize(&mid).expect("canonicalize mid"),
        ]
        .into_iter()
        .collect();
        assert_eq!(canon, want_libs, "{prop}: {phase} canonical libraries");
        let mats = material_names(&ov);
        assert_eq!(
            mats,
            BTreeSet::from(["ChainMat".to_owned()]),
            "{prop}: {phase} deduplicated materials"
        );
        let names = names_sorted(&sb, "s", prop);
        assert_eq!(
            names,
            vec![
                "MidAnchor".to_owned(),
                "Root".to_owned(),
                "ShotAnchor".to_owned()
            ],
            "{prop}: {phase} nested object names"
        );
        assert_eq!(
            li_blocks(&shot, prop),
            2,
            "{prop}: {phase} LI blocks match distinct libraries"
        );
        let glb = export_glb_info(&sb, "s", &["Root"], glb_rel, true, prop);
        let glb_mats = glb.material_names();
        assert_eq!(
            glb_mats.len(),
            1,
            "{prop}: {phase} GLB single material: {glb_mats:?}"
        );
        assert_eq!(
            glb_mats[0].as_str(),
            "ChainMat",
            "{prop}: {phase} GLB material name"
        );
        vec3_near(
            prop,
            &format!("{phase} GLB baseColor"),
            glb_factor(&glb, "ChainMat", prop),
            color,
            0.08,
        );
    };
    check_shot("initial", 1.0, [0.1, 0.2, 0.9], "shots/c/initial.glb");
    let _ = author_scene(
        &sb,
        "a",
        MASTER_BLOOD,
        &master,
        &master_args(2.4, [0.9, 0.85, 0.05], "ChainMat", false, 0.0, 0.0),
        prop,
    );
    let master_hash = file_hash(&master);
    check_shot("mutated", 2.4, [0.9, 0.85, 0.05], "shots/c/mutated.glb");
    assert_eq!(
        file_hash(&mid),
        mid_hash,
        "{prop}: reopen must not modify unchanged mid_b"
    );
    assert_eq!(
        file_hash(&master),
        master_hash,
        "{prop}: reopen must not modify master_a"
    );
}

/// P-BB-10D-S03-2: Depth-4 relative link chain across nested subdirectories
/// (assets/a -> sets/b -> seq/c -> shots/d) with random per-level offsets.
/// Each level stores a // relative library path, and the reopened shot composes
/// all four offsets deterministically.
#[test]
#[ignore = "known-bug: crates/ba-blend/src/linker.rs:427 — nested dependency import stores transitive Library paths absolute instead of relative when relative=true; mid2/shot libraries leak absolute master.blend/mid1.blend paths"]
fn t10d_s03_depth4_relative_chain_across_nested_subdirs_pbt() {
    let prop = "P-BB-10D-S03-2";
    let sb = Sandbox::new("t10d-s03-2").expect("sandbox");
    let master = sb.path("assets/a/master.blend");
    let mid1 = sb.path("sets/b/mid1.blend");
    let mid2 = sb.path("seq/c/mid2.blend");
    let shot = sb.path("shots/d/shot.blend");
    bb_property(
        prop,
        6,
        gens::vec(gens::i32_range(-3..=3), 8..=8),
        |_cx, offs| {
            let o0 = [f64::from(offs[0]), f64::from(offs[1])];
            let o1 = [f64::from(offs[2]), f64::from(offs[3])];
            let o2 = [f64::from(offs[4]), f64::from(offs[5])];
            let o3 = [f64::from(offs[6]), f64::from(offs[7])];
            let _ = author_scene(
                &sb,
                "a",
                MASTER_BLOOD,
                &master,
                &master_args(1.2, [0.2, 0.7, 0.35], "DeepMat", false, o0[0], o0[1]),
                prop,
            );
            reset_scene(&sb, "b", prop);
            let _ = save_path(&sb, "b", &mid1, prop);
            let _ = load_override(&sb, "b", &master, &["Root"], true, prop);
            assert_eq!(
                overview(&sb, "b", prop)["libraries"],
                json!(["//../../assets/a/master.blend"]),
                "{prop}: mid1 relative library path"
            );
            let _ = run_blood(
                &sb,
                "b",
                PARENT_ANCHOR_BLOOD,
                false,
                &parent_anchor_args("Root", "P1", o1[0], o1[1], 0.0),
                prop,
            );
            let _ = save_path(&sb, "b", &mid1, prop);
            assert_eq!(li_blocks(&mid1, prop), 1, "{prop}: mid1 LI blocks");
            reset_scene(&sb, "b", prop);
            let _ = save_path(&sb, "b", &mid2, prop);
            let _ = load_override(&sb, "b", &mid1, &["P1", "Root"], true, prop);
            assert_eq!(
                overview(&sb, "b", prop)["libraries"],
                json!([
                    "//../../assets/a/master.blend",
                    "//../../sets/b/mid1.blend"
                ]),
                "{prop}: mid2 relative library paths"
            );
            let _ = run_blood(
                &sb,
                "b",
                PARENT_ANCHOR_BLOOD,
                false,
                &parent_anchor_args("P1", "P2", o2[0], o2[1], 0.0),
                prop,
            );
            let _ = save_path(&sb, "b", &mid2, prop);
            assert_eq!(li_blocks(&mid2, prop), 2, "{prop}: mid2 LI blocks");
            reset_scene(&sb, "b", prop);
            let _ = save_path(&sb, "b", &shot, prop);
            let _ = load_override(&sb, "b", &mid2, &["P2", "P1", "Root"], true, prop);
            assert_eq!(
                overview(&sb, "b", prop)["libraries"],
                json!([
                    "//../../assets/a/master.blend",
                    "//../../sets/b/mid1.blend",
                    "//../../seq/c/mid2.blend"
                ]),
                "{prop}: shot relative library paths"
            );
            let _ = run_blood(
                &sb,
                "b",
                PARENT_ANCHOR_BLOOD,
                false,
                &parent_anchor_args("P2", "P3", o3[0], o3[1], 0.0),
                prop,
            );
            let _ = save_path(&sb, "b", &shot, prop);
            assert_eq!(li_blocks(&shot, prop), 3, "{prop}: shot LI blocks");
            reset_scene(&sb, "s", prop);
            let _ = open_path(&sb, "s", &shot, prop);
            let ov = overview(&sb, "s", prop);
            let libs: Vec<String> = ov["libraries"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect();
            assert_eq!(
                libs.iter()
                    .filter(|l| l.as_str() == "//../../seq/c/mid2.blend")
                    .count(),
                1,
                "{prop}: direct relative library entry: {libs:?}"
            );
            for lib in &libs {
                assert!(
                    lib.starts_with("//"),
                    "{prop}: library must be relative: {lib}"
                );
                assert!(
                    lib.contains("../"),
                    "{prop}: library must traverse parent: {lib}"
                );
            }
            let stored = "//../../seq/c/mid2.blend";
            let shot_dir = shot.parent().expect("shot parent");
            let resolved = fs::canonicalize(
                shot_dir.join(stored.strip_prefix("//").expect("// prefix")),
            )
            .expect("canonicalize resolved direct library");
            assert_eq!(
                resolved,
                fs::canonicalize(&mid2).expect("canonicalize mid2"),
                "{prop}: relative direct library resolves to mid2"
            );
            let root = inspect_object(&sb, "s", "Root", prop);
            let want = [
                o0[0] + o1[0] + o2[0] + o3[0],
                o0[1] + o1[1] + o2[1] + o3[1],
                0.0,
            ];
            vec3_near(
                prop,
                "Root.world_translation",
                world_translation(&root, prop),
                want,
                5e-4,
            );
            vec3_near(
                prop,
                "Root.world_bbox.center",
                world_bbox_center(&root),
                want,
                1e-3,
            );
            vec3_near(
                prop,
                "Root.world_bbox.extents",
                world_bbox_extents(&root),
                [1.2, 1.2, 1.2],
                2e-3,
            );
            assert_eq!(
                root["materials"][0].as_str(),
                Some("DeepMat"),
                "{prop}: Root material resolves"
            );
            let mats = material_names(&ov);
            assert_eq!(mats.len(), 1, "{prop}: dedup materials: {mats:?}");
            assert!(mats.contains("DeepMat"), "{prop}: DeepMat present: {mats:?}");
            let names = names_sorted(&sb, "s", prop);
            assert_eq!(
                names,
                vec![
                    "P1".to_owned(),
                    "P2".to_owned(),
                    "P3".to_owned(),
                    "Root".to_owned()
                ],
                "{prop}: nested object names"
            );
            let first_world = root["world_matrix"].clone();
            let first_bbox = root["world_bbox"].clone();
            reset_scene(&sb, "s", prop);
            let _ = open_path(&sb, "s", &shot, prop);
            let root2 = inspect_object(&sb, "s", "Root", prop);
            assert_eq!(
                root2["world_matrix"], first_world,
                "{prop}: deterministic reopen world_matrix"
            );
            assert_eq!(
                root2["world_bbox"], first_bbox,
                "{prop}: deterministic reopen world_bbox"
            );
        },
    )
    .seed(0x10d_0302)
    .check();
}

/// P-BB-10D-S03-3: Diamond graph master_a -> mid_b1 and mid_b2 -> shot_c.
/// Both branches share master_a's material and geometry without duplicate
/// datablocks or duplicate library entries; master edits propagate to both
/// branches on reopen while branch files stay byte-identical.
#[test]
#[ignore = "known-bug: crates/ba-blend/src/linker.rs:1749-1801 — reload_libraries keys existing_linked by (code, name) without library, mapping both a nested local override and its same-named linked reference to the same old address; session.open rejects at codec.rs:977 with invalid blend: duplicate ID address"]
fn t10d_s03_diamond_deduplicates_libraries_and_propagates_master() {
    let prop = "P-BB-10D-S03-3";
    let sb = Sandbox::new("t10d-s03-3").expect("sandbox");
    let master = sb.path("assets/diamond/master.blend");
    let b1 = sb.path("sets/b1/mid1.blend");
    let b2 = sb.path("sets/b2/mid2.blend");
    let shot = sb.path("shots/diamond/shot.blend");
    let master_s = master.to_string_lossy().into_owned();
    let b1_s = b1.to_string_lossy().into_owned();
    let b2_s = b2.to_string_lossy().into_owned();
    let _ = author_scene(
        &sb,
        "a",
        MASTER_BLOOD,
        &master,
        &master_args(1.3, [0.15, 0.35, 0.85], "DiamondMat", true, 0.0, 0.0),
        prop,
    );
    let _ = author_scene(
        &sb,
        "b",
        LINK_AT_BLOOD,
        &b1,
        &link_at_args(&master_s, "Root", 1.5, -0.75, 0.0),
        prop,
    );
    let _ = author_scene(
        &sb,
        "b",
        LINK_AT_BLOOD,
        &b2,
        &link_at_args(&master_s, "Root2", -2.0, 1.25, 0.0),
        prop,
    );
    let b1_hash = file_hash(&b1);
    let b2_hash = file_hash(&b2);
    reset_scene(&sb, "s", prop);
    let _ = run_blood(
        &sb,
        "s",
        LINK_PAIR_BLOOD,
        true,
        &link_pair_args(&b1_s, "Root", &b2_s, "Root2"),
        prop,
    );
    let _ = save_path(&sb, "s", &shot, prop);
    let verify = |phase: &str, size: f64, color: [f64; 3], glb_rel: &str| {
        reset_scene(&sb, "s", prop);
        let _ = open_path(&sb, "s", &shot, prop);
        let root = inspect_object(&sb, "s", "Root", prop);
        let root2 = inspect_object(&sb, "s", "Root2", prop);
        let t1 = world_translation(&root, prop);
        let t2 = world_translation(&root2, prop);
        vec3_near(
            prop,
            &format!("{phase} Root.translation"),
            t1,
            [1.5, -0.75, 0.0],
            5e-4,
        );
        vec3_near(
            prop,
            &format!("{phase} Root2.translation"),
            t2,
            [-2.0, 1.25, 0.0],
            5e-4,
        );
        assert!(
            (t1[0] - t2[0]).abs() > 1.0,
            "{prop}: {phase} branch translations must differ"
        );
        vec3_near(
            prop,
            &format!("{phase} Root.extents"),
            world_bbox_extents(&root),
            [size, size, size],
            2e-3,
        );
        vec3_near(
            prop,
            &format!("{phase} Root2.extents"),
            world_bbox_extents(&root2),
            [size, size, size],
            2e-3,
        );
        assert_eq!(
            root["materials"][0].as_str(),
            Some("DiamondMat"),
            "{prop}: {phase} Root material"
        );
        assert_eq!(
            root2["materials"][0].as_str(),
            Some("DiamondMat"),
            "{prop}: {phase} Root2 material"
        );
        let ov = overview(&sb, "s", prop);
        let mats = material_names(&ov);
        assert_eq!(
            mats.len(),
            1,
            "{prop}: {phase} diamond material must be deduplicated: {mats:?}"
        );
        assert!(
            mats.contains("DiamondMat"),
            "{prop}: {phase} DiamondMat present: {mats:?}"
        );
        let libs: Vec<String> = ov["libraries"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        let canon: BTreeSet<PathBuf> = libs
            .iter()
            .map(|l| {
                fs::canonicalize(l).unwrap_or_else(|e| panic!("{prop}: canonicalize {l}: {e}"))
            })
            .collect();
        assert_eq!(
            canon.len(),
            libs.len(),
            "{prop}: {phase} no duplicate library paths: {libs:?}"
        );
        assert_eq!(
            canon.len(),
            3,
            "{prop}: {phase} three distinct library files: {libs:?}"
        );
        assert_eq!(
            li_blocks(&shot, prop),
            3,
            "{prop}: {phase} LI block count matches distinct libraries"
        );
        let names = names_sorted(&sb, "s", prop);
        assert_eq!(
            names,
            vec!["Root".to_owned(), "Root2".to_owned()],
            "{prop}: {phase} no suffixed duplicates"
        );
        let glb = export_glb_info(&sb, "s", &["Root", "Root2"], glb_rel, true, prop);
        let glb_mats = glb.material_names();
        assert_eq!(
            glb_mats.len(),
            1,
            "{prop}: {phase} GLB single material: {glb_mats:?}"
        );
        assert_eq!(
            glb_mats[0].as_str(),
            "DiamondMat",
            "{prop}: {phase} GLB material name"
        );
        vec3_near(
            prop,
            &format!("{phase} GLB baseColor"),
            glb_factor(&glb, "DiamondMat", prop),
            color,
            0.08,
        );
    };
    verify("initial", 1.3, [0.15, 0.35, 0.85], "shots/diamond/initial.glb");
    let _ = author_scene(
        &sb,
        "a",
        MASTER_BLOOD,
        &master,
        &master_args(1.9, [0.85, 0.1, 0.75], "DiamondMat", true, 0.0, 0.0),
        prop,
    );
    let master_hash = file_hash(&master);
    verify("mutated", 1.9, [0.85, 0.1, 0.75], "shots/diamond/mutated.glb");
    assert_eq!(
        file_hash(&b1),
        b1_hash,
        "{prop}: reopen must not modify mid_b1"
    );
    assert_eq!(
        file_hash(&b2),
        b2_hash,
        "{prop}: reopen must not modify mid_b2"
    );
    assert_eq!(
        file_hash(&master),
        master_hash,
        "{prop}: reopen must not modify master_a"
    );
}

/// P-BB-10D-S03-4: Three-file cycle (a->b->c->a), two-file cycle and
/// self-link all fail closed with exact envelopes, leave session and disk
/// untouched, and keep the daemon able to load an acyclic chain afterwards.
#[test]
fn t10d_s03_cycles_and_self_link_fail_closed_daemon_alive() {
    let prop = "P-BB-10D-S03-4";
    let sb = Sandbox::new("t10d-s03-4").expect("sandbox");
    let a3 = sb.path("cycle3/a.blend");
    let b3 = sb.path("cycle3/b.blend");
    let c3 = sb.path("cycle3/c.blend");
    let _ = author_scene(&sb, "x", BOX_BLOOD, &a3, &box_args("AObj", 0.5), prop);
    let _ = author_scene(&sb, "x", BOX_BLOOD, &b3, &box_args("BObj", 0.5), prop);
    let _ = author_scene(&sb, "x", BOX_BLOOD, &c3, &box_args("CObj", 0.5), prop);
    link_and_parent(&sb, "x", (a3.as_path(), "AObj"), (b3.as_path(), "BObj"), prop);
    link_and_parent(&sb, "x", (b3.as_path(), "BObj"), (c3.as_path(), "CObj"), prop);
    link_and_parent(&sb, "x", (c3.as_path(), "CObj"), (a3.as_path(), "AObj"), prop);
    let h_a3 = file_hash(&a3);
    let h_b3 = file_hash(&b3);
    let h_c3 = file_hash(&c3);
    reset_scene(&sb, "s", prop);
    let before = overview(&sb, "s", prop);
    let before_detail = rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop);
    let cyc3 = sb
        .ba_json(
            "s",
            "asset.load",
            &json!({
                "path": a3,
                "datablocks": {"objects": ["AObj"]},
                "link": true,
                "override": true,
            }),
        )
        .expect("spawn 3-cycle asset.load");
    let _ = expect_cli_error(&cyc3, prop, "BLENDER_ERROR", 1);
    assert_eq!(
        overview(&sb, "s", prop),
        before,
        "{prop}: failed 3-cycle load must leave scene unchanged"
    );
    assert_eq!(
        rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop),
        before_detail,
        "{prop}: failed 3-cycle load detail unchanged"
    );
    assert_eq!(file_hash(&a3), h_a3, "{prop}: 3-cycle load modified a");
    assert_eq!(file_hash(&b3), h_b3, "{prop}: 3-cycle load modified b");
    assert_eq!(file_hash(&c3), h_c3, "{prop}: 3-cycle load modified c");
    assert_daemon_alive(&sb, "s", prop);

    let d2 = sb.path("cycle2/d.blend");
    let e2 = sb.path("cycle2/e.blend");
    let _ = author_scene(&sb, "x", BOX_BLOOD, &d2, &box_args("DObj", 0.5), prop);
    let _ = author_scene(&sb, "x", BOX_BLOOD, &e2, &box_args("EObj", 0.5), prop);
    link_and_parent(&sb, "x", (d2.as_path(), "DObj"), (e2.as_path(), "EObj"), prop);
    link_and_parent(&sb, "x", (e2.as_path(), "EObj"), (d2.as_path(), "DObj"), prop);
    let h_d2 = file_hash(&d2);
    let h_e2 = file_hash(&e2);
    reset_scene(&sb, "s", prop);
    let before2 = overview(&sb, "s", prop);
    let cyc2 = sb
        .ba_json(
            "s",
            "asset.load",
            &json!({
                "path": d2,
                "datablocks": {"objects": ["DObj"]},
                "link": true,
                "override": true,
            }),
        )
        .expect("spawn 2-cycle asset.load");
    let _ = expect_cli_error(&cyc2, prop, "BLENDER_ERROR", 1);
    assert_eq!(
        overview(&sb, "s", prop),
        before2,
        "{prop}: failed 2-cycle load must leave scene unchanged"
    );
    assert_eq!(file_hash(&d2), h_d2, "{prop}: 2-cycle load modified d");
    assert_eq!(file_hash(&e2), h_e2, "{prop}: 2-cycle load modified e");
    assert_daemon_alive(&sb, "s", prop);

    let self_file = sb.path("self/self.blend");
    let self_s = self_file.to_string_lossy().into_owned();
    let _ = author_scene(
        &sb,
        "x",
        MASTER_BLOOD,
        &self_file,
        &master_args(0.9, [0.3, 0.6, 0.9], "SelfMat", false, 0.0, 0.0),
        prop,
    );
    let self_hash = file_hash(&self_file);
    reset_scene(&sb, "s", prop);
    let _ = open_path(&sb, "s", &self_file, prop);
    let before_self = overview(&sb, "s", prop);
    let before_self_detail = rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop);
    let cli_self = sb
        .ba_json(
            "s",
            "asset.load",
            &json!({
                "path": self_file,
                "datablocks": {"objects": ["Root"]},
                "link": true,
            }),
        )
        .expect("spawn CLI self-link asset.load");
    let _ = expect_cli_error(&cli_self, prop, "VALIDATION_ERROR", 2);
    assert_eq!(
        overview(&sb, "s", prop),
        before_self,
        "{prop}: failed CLI self-link leaves scene unchanged"
    );
    assert_eq!(
        rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop),
        before_self_detail,
        "{prop}: failed CLI self-link detail unchanged"
    );
    assert_eq!(
        file_hash(&self_file),
        self_hash,
        "{prop}: CLI self-link must not modify file"
    );
    assert_daemon_alive(&sb, "s", prop);
    let blood_self = run_blood_raw(
        &sb,
        "s",
        SELF_LINK_BLOOD,
        false,
        &[],
        &[arg_s("master", &self_s)],
    );
    let _ = expect_cli_error(&blood_self, prop, "SCRIPT_ERROR", 1);
    assert_eq!(
        overview(&sb, "s", prop),
        before_self,
        "{prop}: failed Blood self-link leaves scene unchanged"
    );
    assert_eq!(
        rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop),
        before_self_detail,
        "{prop}: failed Blood self-link detail unchanged"
    );
    assert_eq!(
        file_hash(&self_file),
        self_hash,
        "{prop}: Blood self-link must not modify file"
    );
    assert_daemon_alive(&sb, "s", prop);

    let acyclic = sb.path("acyclic/master.blend");
    let _ = author_scene(
        &sb,
        "x",
        MASTER_BLOOD,
        &acyclic,
        &master_args(0.8, [0.4, 0.5, 0.6], "AcyclicMat", false, 0.0, 0.0),
        prop,
    );
    reset_scene(&sb, "s", prop);
    let acyc = load_override(&sb, "s", &acyclic, &["Root"], false, prop);
    assert!(
        acyc["loaded_count"].as_u64().unwrap_or(0) >= 1,
        "{prop}: acyclic load must succeed after cycle failures: {acyc}"
    );
    let names = names_sorted(&sb, "s", prop);
    assert!(
        names.iter().any(|n| n.as_str() == "Root"),
        "{prop}: acyclic loaded Root present: {names:?}"
    );
    assert_daemon_alive(&sb, "s", prop);
}

/// P-BB-10D-S03-5: Relative and absolute links to the same master yield
/// identical reopened transforms, bounds and material; relocating the whole
/// tree keeps the relative shot resolving from the moved tree while the
/// absolute shot keeps its original target.
#[test]
fn t10d_s03_relative_vs_absolute_equivalence_across_move() {
    let prop = "P-BB-10D-S03-5";
    let sb = Sandbox::new("t10d-s03-5").expect("sandbox");
    let master = sb.path("assets/a/master.blend");
    let rel = sb.path("shots/c/rel.blend");
    let abs = sb.path("shots/c/abs.blend");
    let _ = author_scene(
        &sb,
        "a",
        MASTER_BLOOD,
        &master,
        &master_args(1.4, [0.2, 0.55, 0.85], "RelMat", false, 0.0, 0.0),
        prop,
    );
    reset_scene(&sb, "r", prop);
    let _ = save_path(&sb, "r", &rel, prop);
    let loaded_rel = load_override(&sb, "r", &master, &["Root"], true, prop);
    assert_eq!(
        loaded_rel["loaded_count"].as_u64(),
        Some(1),
        "{prop}: rel loaded_count: {loaded_rel}"
    );
    assert_eq!(
        overview(&sb, "r", prop)["libraries"],
        json!(["//../../assets/a/master.blend"]),
        "{prop}: rel stores // library path"
    );
    let _ = run_blood(
        &sb,
        "r",
        PLACE_ROOT_BLOOD,
        false,
        &place_args("Root", 1.25, -0.5, 0.75),
        prop,
    );
    let _ = save_path(&sb, "r", &rel, prop);
    assert_eq!(li_blocks(&rel, prop), 1, "{prop}: rel save LI blocks");

    reset_scene(&sb, "r", prop);
    let _ = save_path(&sb, "r", &abs, prop);
    let loaded_abs = load_override(&sb, "r", &master, &["Root"], false, prop);
    assert_eq!(
        loaded_abs["loaded_count"].as_u64(),
        Some(1),
        "{prop}: abs loaded_count: {loaded_abs}"
    );
    let abs_libs = overview(&sb, "r", prop)["libraries"].clone();
    let abs_list = abs_libs.as_array().cloned().unwrap_or_default();
    assert_eq!(
        abs_list.len(),
        1,
        "{prop}: abs single library: {abs_libs}"
    );
    let abs_first = abs_list[0].as_str().unwrap_or("");
    assert_eq!(
        fs::canonicalize(abs_first).expect("canonicalize abs library"),
        fs::canonicalize(&master).expect("canonicalize master"),
        "{prop}: abs library resolves to master"
    );
    let _ = run_blood(
        &sb,
        "r",
        PLACE_ROOT_BLOOD,
        false,
        &place_args("Root", 1.25, -0.5, 0.75),
        prop,
    );
    let _ = save_path(&sb, "r", &abs, prop);
    assert_eq!(li_blocks(&abs, prop), 1, "{prop}: abs save LI blocks");

    reset_scene(&sb, "r", prop);
    let _ = open_path(&sb, "r", &rel, prop);
    let root_rel = inspect_object(&sb, "r", "Root", prop);
    let glb_rel = export_glb_info(&sb, "r", &["Root"], "shots/c/rel.glb", true, prop);
    reset_scene(&sb, "r", prop);
    let _ = open_path(&sb, "r", &abs, prop);
    let root_abs = inspect_object(&sb, "r", "Root", prop);
    let glb_abs = export_glb_info(&sb, "r", &["Root"], "shots/c/abs.glb", true, prop);
    let m_rel = json_mat4_row_major(prop, "rel world_matrix", &root_rel["world_matrix"]);
    let m_abs = json_mat4_row_major(prop, "abs world_matrix", &root_abs["world_matrix"]);
    dmat4_near(prop, "rel vs abs world_matrix", &m_rel, &m_abs, 1e-3);
    vec3_near(
        prop,
        "rel Root.translation",
        world_translation(&root_rel, prop),
        [1.25, -0.5, 0.75],
        5e-4,
    );
    vec3_near(
        prop,
        "rel vs abs bbox min",
        json_vec3(&root_rel["world_bbox"]["min"]),
        json_vec3(&root_abs["world_bbox"]["min"]),
        1e-3,
    );
    vec3_near(
        prop,
        "rel vs abs bbox max",
        json_vec3(&root_rel["world_bbox"]["max"]),
        json_vec3(&root_abs["world_bbox"]["max"]),
        1e-3,
    );
    vec3_near(
        prop,
        "rel Root.extents",
        world_bbox_extents(&root_rel),
        [1.4, 1.4, 1.4],
        2e-3,
    );
    let factor_rel = glb_factor(&glb_rel, "RelMat", prop);
    let factor_abs = glb_factor(&glb_abs, "RelMat", prop);
    vec3_near(prop, "rel vs abs GLB baseColor", factor_rel, factor_abs, 0.02);
    vec3_near(prop, "rel GLB baseColor", factor_rel, [0.2, 0.55, 0.85], 0.08);

    let moved_root = sb.path("moved");
    for relpath in [
        "assets/a/master.blend",
        "shots/c/rel.blend",
        "shots/c/abs.blend",
    ] {
        let src = sb.path(relpath);
        let dst = moved_root.join(relpath);
        fs::create_dir_all(dst.parent().expect("dst parent")).expect("create moved dir");
        fs::copy(&src, &dst)
            .unwrap_or_else(|e| panic!("{prop}: copy {}: {e}", src.display()));
    }
    let moved_master = moved_root.join("assets/a/master.blend");
    let moved_rel = moved_root.join("shots/c/rel.blend");
    let _ = author_scene(
        &sb,
        "m",
        MASTER_BLOOD,
        &moved_master,
        &master_args(2.2, [0.95, 0.15, 0.1], "RelMat", false, 0.0, 0.0),
        prop,
    );
    reset_scene(&sb, "r", prop);
    let _ = open_path(&sb, "r", &moved_rel, prop);
    let ov_moved = overview(&sb, "r", prop);
    assert_eq!(
        ov_moved["libraries"],
        json!(["//../../assets/a/master.blend"]),
        "{prop}: moved rel keeps // library path"
    );
    let root_moved = inspect_object(&sb, "r", "Root", prop);
    vec3_near(
        prop,
        "moved rel Root.translation",
        world_translation(&root_moved, prop),
        [1.25, -0.5, 0.75],
        5e-4,
    );
    vec3_near(
        prop,
        "moved rel Root.extents",
        world_bbox_extents(&root_moved),
        [2.2, 2.2, 2.2],
        2e-3,
    );
    let glb_moved = export_glb_info(&sb, "r", &["Root"], "shots/c/moved.glb", true, prop);
    vec3_near(
        prop,
        "moved rel GLB baseColor",
        glb_factor(&glb_moved, "RelMat", prop),
        [0.95, 0.15, 0.1],
        0.08,
    );

    reset_scene(&sb, "r", prop);
    let _ = open_path(&sb, "r", &abs, prop);
    let root_orig = inspect_object(&sb, "r", "Root", prop);
    vec3_near(
        prop,
        "abs Root.extents after move",
        world_bbox_extents(&root_orig),
        [1.4, 1.4, 1.4],
        2e-3,
    );
    let glb_orig = export_glb_info(&sb, "r", &["Root"], "shots/c/abs_after_move.glb", true, prop);
    vec3_near(
        prop,
        "abs GLB baseColor after move",
        glb_factor(&glb_orig, "RelMat", prop),
        [0.2, 0.55, 0.85],
        0.08,
    );
    let orig_libs = overview(&sb, "r", prop)["libraries"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert_eq!(orig_libs.len(), 1, "{prop}: abs keeps one library");
    assert_eq!(
        fs::canonicalize(orig_libs[0].as_str().unwrap_or(""))
            .expect("canonicalize abs library after move"),
        fs::canonicalize(&master).expect("canonicalize original master"),
        "{prop}: abs library still resolves original master"
    );
}

/// P-BB-10D-S03-6: Repeated open -> save copy -> reopen cycles of a diamond
/// graph keep object names, deduplicated material set, library block count,
/// total datablock count and world transforms stable with zero growth.
#[test]
#[ignore = "known-bug: crates/ba-blend/src/linker.rs:1749-1801 — reload_libraries keys existing_linked by (code, name) without library, mapping both a nested local override and its same-named linked reference to the same old address; session.open rejects at codec.rs:977 with invalid blend: duplicate ID address"]
fn t10d_s03_diamond_open_save_reopen_no_datablock_growth() {
    let prop = "P-BB-10D-S03-6";
    let sb = Sandbox::new("t10d-s03-6").expect("sandbox");
    let master = sb.path("assets/diamond/master.blend");
    let b1 = sb.path("sets/b1/mid1.blend");
    let b2 = sb.path("sets/b2/mid2.blend");
    let shot = sb.path("shots/diamond/shot.blend");
    let master_s = master.to_string_lossy().into_owned();
    let b1_s = b1.to_string_lossy().into_owned();
    let b2_s = b2.to_string_lossy().into_owned();
    let _ = author_scene(
        &sb,
        "a",
        MASTER_BLOOD,
        &master,
        &master_args(1.0, [0.2, 0.4, 0.8], "DiaMat", true, 0.0, 0.0),
        prop,
    );
    let cases: [(f64, f64, f64, f64); 2] = [
        (0.75, -0.5, -1.25, 1.5),
        (-0.4, 1.2, 2.0, -0.75),
    ];
    for (case_idx, &(x1, y1, x2, y2)) in cases.iter().enumerate() {
        let _ = author_scene(
            &sb,
            "b",
            LINK_AT_BLOOD,
            &b1,
            &link_at_args(&master_s, "Root", x1, y1, 0.0),
            prop,
        );
        let _ = author_scene(
            &sb,
            "b",
            LINK_AT_BLOOD,
            &b2,
            &link_at_args(&master_s, "Root2", x2, y2, 0.0),
            prop,
        );
        reset_scene(&sb, "b", prop);
        let _ = run_blood(
            &sb,
            "b",
            LINK_PAIR_BLOOD,
            true,
            &link_pair_args(&b1_s, "Root", &b2_s, "Root2"),
            prop,
        );
        let _ = save_path(&sb, "b", &shot, prop);
        reset_scene(&sb, "s", prop);
        let _ = open_path(&sb, "s", &shot, prop);
        let baseline_names = names_sorted(&sb, "s", prop);
        assert_eq!(
            baseline_names,
            vec!["Root".to_owned(), "Root2".to_owned()],
            "{prop}: case {case_idx} baseline names"
        );
        let baseline_mats = material_names(&overview(&sb, "s", prop));
        assert_eq!(
            baseline_mats.len(),
            1,
            "{prop}: case {case_idx} baseline materials: {baseline_mats:?}"
        );
        assert!(
            baseline_mats.contains("DiaMat"),
            "{prop}: case {case_idx} DiaMat present: {baseline_mats:?}"
        );
        assert_eq!(
            li_blocks(&shot, prop),
            3,
            "{prop}: case {case_idx} baseline LI blocks"
        );
        let mut baseline_world = Vec::new();
        for name in ["Root", "Root2"] {
            let obj = inspect_object(&sb, "s", name, prop);
            baseline_world.push(json_mat4_row_major(prop, name, &obj["world_matrix"]));
        }
        let wants = [[x1, y1, 0.0], [x2, y2, 0.0]];
        let mut prev_path = shot.clone();
        let mut first_block_count: Option<usize> = None;
        for cycle in 0..3 {
            reset_scene(&sb, "s", prop);
            let _ = open_path(&sb, "s", &prev_path, prop);
            let names = names_sorted(&sb, "s", prop);
            assert_eq!(
                names, baseline_names,
                "{prop}: case {case_idx} cycle {cycle} object names drifted"
            );
            let mats = material_names(&overview(&sb, "s", prop));
            assert_eq!(
                mats, baseline_mats,
                "{prop}: case {case_idx} cycle {cycle} materials drifted"
            );
            for (idx, name) in ["Root", "Root2"].iter().enumerate() {
                let obj = inspect_object(&sb, "s", name, prop);
                let got = json_mat4_row_major(prop, "world_matrix", &obj["world_matrix"]);
                dmat4_near(
                    prop,
                    &format!("case {case_idx} cycle {cycle} {name} world_matrix"),
                    &got,
                    &baseline_world[idx],
                    1e-4,
                );
                vec3_near(
                    prop,
                    &format!("case {case_idx} cycle {cycle} {name} translation"),
                    world_translation(&obj, prop),
                    wants[idx],
                    1e-3,
                );
            }
            let cycle_name = format!("shots/diamond/case_{case_idx}_cycle_{cycle}.blend");
            let copy_path = sb.path(cycle_name.as_str());
            let _ = save_path(&sb, "s", &copy_path, prop);
            assert_eq!(
                li_blocks(&copy_path, prop),
                3,
                "{prop}: case {case_idx} cycle {cycle} LI blocks grew"
            );
            let bc = block_count(&copy_path, prop);
            if let Some(first) = first_block_count {
                assert_eq!(
                    bc, first,
                    "{prop}: case {case_idx} cycle {cycle} datablock count grew: {bc} vs {first}"
                );
            } else {
                first_block_count = Some(bc);
            }
            prev_path = copy_path;
        }
        reset_scene(&sb, "s", prop);
        let _ = open_path(&sb, "s", &prev_path, prop);
        assert_eq!(
            names_sorted(&sb, "s", prop),
            baseline_names,
            "{prop}: case {case_idx} final reopen names drifted"
        );
        assert_eq!(
            material_names(&overview(&sb, "s", prop)),
            baseline_mats,
            "{prop}: case {case_idx} final reopen materials drifted"
        );
        for (idx, name) in ["Root", "Root2"].iter().enumerate() {
            let obj = inspect_object(&sb, "s", name, prop);
            let got = json_mat4_row_major(prop, "final world_matrix", &obj["world_matrix"]);
            dmat4_near(
                prop,
                &format!("case {case_idx} final {name} world_matrix"),
                &got,
                &baseline_world[idx],
                1e-4,
            );
        }
    }
}
