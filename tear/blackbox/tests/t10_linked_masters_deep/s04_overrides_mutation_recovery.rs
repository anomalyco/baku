use crate::common::{
    arg_b, arg_f, arg_s, assert_daemon_alive, exr_rgb_pixel, export_glb_info, find_bone,
    find_object, frame_row, inspect_mesh, inspect_object, json_num, json_vec3, local_trs_dmat4,
    render_cycles_exr, render_workbench_png, rpc_err_code, rpc_ok, run_blood, scene_names,
    vec3_near, world_aabb_dmat4, write_rig_seed_glb,
};
use ba_tear_bb::oracles::{ExrInfo, GlbInfo, ImageStats, image_diff, read_blend};
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use tear_pbt::prelude::*;

const MASTER_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let size = baku.arg_f32("size", 1.0)
    let r = baku.arg_f32("r", 0.8)
    let g = baku.arg_f32("g", 0.1)
    let b = baku.arg_f32("b", 0.1)
    let m = s.material("MasterMat", baku.pbr(r, g, b, 0.0, 0.4))?
    let root = s.box("Root", size, size, size)?.at(0.0, 0.0, size * 0.5)?.mat(m)?
    let body = s.box("Body", size * 0.5, size * 0.5, size * 0.5)?.at(size * 0.6, 0.0, size * 0.5)?.mat(m)?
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

const SHOT_CYCLES_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let master = baku.arg_str("master", "")
    let parts = s.link_asset(master, "Root", true)?
    let _ = parts[0].at(0.0, 0.0, 0.5)?
    s.sky(0.01, 0.01, 0.01)?
    s.light(baku.point(900.0, 0.5).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.0, 1.5).look_at(0.0, 0.0, 0.5) })?
}
"#;

const EDIT_OVERRIDE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.5)
    let rx = baku.arg_f32("rx", 0.0)
    let ry = baku.arg_f32("ry", 0.0)
    let rz = baku.arg_f32("rz", 0.0)
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let hidden = baku.arg_bool("hidden", false)
    let o = s.object("Root")?
    let _ = o.at(x, y, z)?.rot(rx, ry, rz)?.scale(sx, sy, sz)?.set_hidden(hidden)?
}
"#;

const BUILD_PARENT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let lx = baku.arg_f32("lx", 0.0)
    let ly = baku.arg_f32("ly", 0.0)
    let lz = baku.arg_f32("lz", 0.5)
    let ox = baku.arg_f32("ox", 0.0)
    let oy = baku.arg_f32("oy", 0.0)
    let oz = baku.arg_f32("oz", 0.0)
    let root = s.object("Root")?
    let ov2 = s.object("Root.001")?
    let lp = s.box("LocalParent", 0.2, 0.2, 0.2)?.at(0.0, 0.0, 0.0)?
    let _ = root.at(lx, ly, lz)?
    let _ = ov2.parent(lp)?.at(ox, oy, oz)?
    let _ = s.box("LocalChild", 0.2, 0.2, 0.2)?.at(0.1, 0.0, 0.0)?.parent(root)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const MOVE_ROOT_TO_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let nx = baku.arg_f32("nx", 0.0)
    let ny = baku.arg_f32("ny", 0.0)
    let nz = baku.arg_f32("nz", 0.5)
    let root = s.object("Root")?
    let _ = root.at(nx, ny, nz)?
}
"#;

const MASTER_ANIM_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "")
    let tri = s.mesh("Tri", [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32], [0u32, 1u32, 2u32])?
    let smile = tri.shape_key("Smile", [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32])?
    let _ = smile.set(0.0f32)?
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 }
    ])?
}
"#;

const SHAPE_KEY_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let w0 = baku.arg_f32("w0", 0.0)
    let w1 = baku.arg_f32("w1", 1.0)
    let o = s.object("Tri")?
    let _ = o.set_shape_key("Smile", w0)?.key_shape_key_named("Smile", 1u32, w0)?.key_shape_key_named("Smile", 11u32, w1)?.interp(4u32, baku.Interp.Linear)?
    let _ = o.key_loc(1u32, 0.0, 0.0, 0.0)?.key_loc(11u32, 2.0, 0.0, 0.0)?.interp(1u32, baku.Interp.Linear)?
}
"#;

const POSE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let qz = baku.arg_f32("qz", 0.0)
    let qw = baku.arg_f32("qw", 1.0)
    let rig = s.object("Rig")?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 11.0], ["Root"], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, qz, qw], [])?
}
"#;

const MASTER_MUT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let size = baku.arg_f32("size", 1.0)
    let body_dx = baku.arg_f32("body_dx", 0.6)
    let add_child = baku.arg_bool("add_child", false)
    let r = baku.arg_f32("r", 0.8)
    let g = baku.arg_f32("g", 0.1)
    let b = baku.arg_f32("b", 0.1)
    let m = s.material("MasterMat", baku.pbr(r, g, b, 0.0, 0.4))?
    let root = s.box("Root", size, size, size)?.at(0.0, 0.0, size * 0.5)?.mat(m)?
    let body = s.box("Body", size * 0.5, size * 0.5, size * 0.5)?.at(body_dx, 0.0, size * 0.5)?.mat(m)?.parent(root)?
    if add_child {
        let _ = s.box("ChildB", size * 0.4, size * 0.4, size * 0.4)?.at(-body_dx, 0.0, size * 0.5)?.mat(m)?.parent(root)?
    }
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const MASTER_PROP_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let size = baku.arg_f32("size", 1.0)
    let body_dx = baku.arg_f32("body_dx", 0.6)
    let r = baku.arg_f32("r", 0.8)
    let g = baku.arg_f32("g", 0.1)
    let b = baku.arg_f32("b", 0.1)
    let m = s.material("MasterMat", baku.pbr(r, g, b, 0.0, 0.4))?
    let root = s.box("Root", size, size, size)?.at(0.0, 0.0, size * 0.5)?.mat(m)?
    let body = s.box("Body", size * 0.5, size * 0.5, size * 0.5)?.at(body_dx, 0.0, size * 0.5)?.mat(m)?.parent(root)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

fn master_hash(path: &Path) -> String {
    blake3::hash(&fs::read(path).unwrap()).to_hex().to_string()
}

fn li_blocks(path: &Path) -> usize {
    let info = read_blend(path)
        .unwrap_or_else(|error| panic!("read_blend({}) failed: {error:#}", path.display()));
    info.block_codes.get("LI").copied().unwrap_or(0)
}

fn reset_all(sb: &Sandbox, session: &str, prop: &str) {
    let _ = rpc_ok(
        sb,
        session,
        "session.reset",
        json!({ "clear_snapshots": true }),
        prop,
    );
}

fn open_shot(sb: &Sandbox, session: &str, path: &Path, prop: &str) {
    reset_all(sb, session, prop);
    let _ = rpc_ok(
        sb,
        session,
        "session.open",
        json!({ "path": path }),
        prop,
    );
}

fn save_scene(sb: &Sandbox, session: &str, path: &Path, prop: &str) -> Value {
    rpc_ok(
        sb,
        session,
        "session.save",
        json!({ "path": path }),
        prop,
    )
}

fn link_override(sb: &Sandbox, session: &str, master: &Path, object: &str, prop: &str) -> Value {
    rpc_ok(
        sb,
        session,
        "asset.load",
        json!({
            "path": master,
            "datablocks": { "objects": [object] },
            "link": true,
            "override": true,
        }),
        prop,
    )
}

fn author_from_script(
    sb: &Sandbox,
    session: &str,
    script: &str,
    path: &Path,
    args: &[(String, String)],
    prop: &str,
) {
    reset_all(sb, session, prop);
    let _ = run_blood(sb, session, script, false, args, prop);
    let saved = save_scene(sb, session, path, prop);
    assert!(
        saved["bytes"].as_u64().is_some_and(|bytes| bytes > 0),
        "{prop}: master save reported no bytes: {saved}"
    );
}

fn run_blood_ok(
    sb: &Sandbox,
    session: &str,
    script: &str,
    args: &[(String, String)],
    prop: &str,
) -> Value {
    run_blood(sb, session, script, false, args, prop)
}

fn inspect_trs(v: &Value) -> ([f64; 3], [f64; 3], [f64; 3]) {
    (
        json_vec3(&v["transform"]["location"]),
        json_vec3(&v["transform"]["rotation_euler"]),
        json_vec3(&v["transform"]["scale"]),
    )
}

fn hide_flags(v: &Value) -> (bool, bool) {
    (
        v["hide_render"].as_bool().unwrap_or(false),
        v["hide_viewport"].as_bool().unwrap_or(false),
    )
}

fn bbox_center(v: &Value) -> [f64; 3] {
    let min = json_vec3(&v["world_bbox"]["min"]);
    let max = json_vec3(&v["world_bbox"]["max"]);
    [
        (min[0] + max[0]) * 0.5,
        (min[1] + max[1]) * 0.5,
        (min[2] + max[2]) * 0.5,
    ]
}

fn bbox_extent(v: &Value) -> [f64; 3] {
    let min = json_vec3(&v["world_bbox"]["min"]);
    let max = json_vec3(&v["world_bbox"]["max"]);
    [max[0] - min[0], max[1] - min[1], max[2] - min[2]]
}

fn assert_parent(prop: &str, object: &Value, want: Option<&str>) {
    let name = object["name"].as_str().unwrap_or("?");
    match want {
        Some(parent) => assert_eq!(
            object["parent"].as_str(),
            Some(parent),
            "{prop}: parent of {name} = {}, expected {parent}",
            object["parent"]
        ),
        None => assert!(
            object["parent"].is_null(),
            "{prop}: parent of {name} = {}, expected null",
            object["parent"]
        ),
    }
}

fn assert_override_root(
    prop: &str,
    inspect: &Value,
    loc: [f64; 3],
    rot: [f64; 3],
    scale: [f64; 3],
    hidden: bool,
) {
    let (got_loc, got_rot, got_scale) = inspect_trs(inspect);
    vec3_near(prop, "override location", got_loc, loc, 1e-4);
    vec3_near(prop, "override rotation", got_rot, rot, 1e-3);
    vec3_near(prop, "override scale", got_scale, scale, 1e-4);
    let (hide_render, hide_viewport) = hide_flags(inspect);
    assert_eq!(hide_render, hidden, "{prop}: hide_render mismatch");
    assert_eq!(hide_viewport, hidden, "{prop}: hide_viewport mismatch");
    let dmat = local_trs_dmat4(loc, rot, scale);
    let (want_min, want_max) =
        world_aabb_dmat4([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], &dmat);
    vec3_near(
        prop,
        "world_bbox.min",
        json_vec3(&inspect["world_bbox"]["min"]),
        want_min,
        0.03,
    );
    vec3_near(
        prop,
        "world_bbox.max",
        json_vec3(&inspect["world_bbox"]["max"]),
        want_max,
        0.03,
    );
}

fn key_block_value(inspect: &Value, name: &str) -> Option<f64> {
    inspect["key_blocks"]
        .as_array()?
        .iter()
        .find(|block| block["name"].as_str() == Some(name))?["value"]
        .as_f64()
}

fn digest_scene(sb: &Sandbox, session: &str, prop: &str) -> String {
    let info = rpc_ok(sb, session, "session.info", json!({ "digest": true }), prop);
    let digest = info["digest"]["scene"].as_str().unwrap_or("").to_owned();
    assert!(
        digest.len() == 16 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "{prop}: invalid scene digest '{digest}' in {info}"
    );
    digest
}

fn glb_base_color(info: &GlbInfo, material: &str) -> Option<[f64; 3]> {
    let materials = info.json.get("materials")?.as_array()?;
    let entry = materials
        .iter()
        .find(|m| m["name"].as_str() == Some(material))?;
    let factor = entry["pbrMetallicRoughness"]["baseColorFactor"].as_array()?;
    Some([
        factor.first()?.as_f64()?,
        factor.get(1)?.as_f64()?,
        factor.get(2)?.as_f64()?,
    ])
}

fn same_path(candidate: &str, expected: &Path) -> bool {
    let path = Path::new(candidate);
    if path == expected {
        return true;
    }
    match (fs::canonicalize(path), fs::canonicalize(expected)) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
}

fn assert_same_pixels(prop: &str, what: &str, left: &ImageStats, right: &ImageStats) {
    let diff = image_diff(left, right).unwrap_or_else(|e| panic!("{prop}: {what}: {e:#}"));
    assert_eq!(
        diff.changed_frac, 0.0,
        "{prop}: {what}: changed_frac {} ({}x{} vs {}x{})",
        diff.changed_frac, left.width, left.height, right.width, right.height
    );
    assert_eq!(diff.max_err, 0, "{prop}: {what}: max_err {}", diff.max_err);
}

fn evaluated_tri_z(ev: &Value, frame: i64, vertex: usize) -> f64 {
    let row = ev["results"]
        .as_array()
        .and_then(|rows| rows.iter().find(|r| r["frame"].as_i64() == Some(frame)))
        .unwrap_or_else(|| panic!("frame {frame} missing in mesh.evaluate: {ev}"));
    row["positions"][vertex][2]
        .as_f64()
        .unwrap_or_else(|| panic!("vertex {vertex} z missing at frame {frame}: {row}"))
}

fn verify_animated_override(
    sb: &Sandbox,
    session: &str,
    prop: &str,
    w0: f64,
    w1: f64,
) {
    let mid = (w0 + w1) * 0.5;
    let ev = rpc_ok(
        sb,
        session,
        "mesh.evaluate",
        json!({ "objects": ["Tri"], "frames": [1, 6, 11], "solver": "BLENDER" }),
        prop,
    );
    near_equiv(prop, "shape z frame1", evaluated_tri_z(&ev, 1, 2), w0, 3e-3);
    near_equiv(prop, "shape z frame6", evaluated_tri_z(&ev, 6, 2), mid, 3e-3);
    near_equiv(prop, "shape z frame11", evaluated_tri_z(&ev, 11, 2), w1, 3e-3);
    let f1 = rpc_ok(
        sb,
        session,
        "scene.object_inspect",
        json!({ "name": "Tri", "frame": 1 }),
        prop,
    );
    let f6 = rpc_ok(
        sb,
        session,
        "scene.object_inspect",
        json!({ "name": "Tri", "frame": 6 }),
        prop,
    );
    let f11 = rpc_ok(
        sb,
        session,
        "scene.object_inspect",
        json!({ "name": "Tri", "frame": 11 }),
        prop,
    );
    let loc_x = |v: &Value| v["transform"]["location"][0].as_f64().unwrap_or(f64::NAN);
    near_equiv(prop, "Tri loc.x frame1", loc_x(&f1), 0.0, 2e-3);
    near_equiv(prop, "Tri loc.x frame6", loc_x(&f6), 1.0, 2e-3);
    near_equiv(prop, "Tri loc.x frame11", loc_x(&f11), 2.0, 2e-3);
    for inspect in [&f1, &f6, &f11] {
        assert!(
            key_block_value(inspect, "Smile").is_some(),
            "{prop}: Smile key block missing: {inspect}"
        );
    }

    let rig = rpc_ok(
        sb,
        session,
        "scene.object_inspect",
        json!({ "objects": ["Rig"], "frames": [1, 6, 11], "bones": true }),
        prop,
    );
    let tip_tail = |frame: i64| -> [f64; 3] {
        let row = frame_row(&rig, frame);
        let rig_object = find_object(&row["objects"], "Rig");
        let tip = find_bone(rig_object, "Tip");
        json_vec3(&tip["tail"])
    };
    vec3_near(prop, "Tip tail frame1", tip_tail(1), [0.0, 2.0, 0.0], 1e-3);
    vec3_near(
        prop,
        "Tip tail frame11",
        tip_tail(11),
        [-2.0, 0.0, 0.0],
        2e-3,
    );
    let diag = 2.0 * std::f64::consts::FRAC_1_SQRT_2;
    vec3_near(
        prop,
        "Tip tail frame6",
        tip_tail(6),
        [-diag, diag, 0.0],
        1e-2,
    );
}

fn verify_rest_override(sb: &Sandbox, session: &str, prop: &str) {
    let ev = rpc_ok(
        sb,
        session,
        "mesh.evaluate",
        json!({ "objects": ["Tri"], "frames": [1, 6, 11], "solver": "BLENDER" }),
        prop,
    );
    for frame in [1, 6, 11] {
        near_equiv(
            prop,
            "rest shape z",
            evaluated_tri_z(&ev, frame, 2),
            0.0,
            3e-3,
        );
    }
    let f6 = rpc_ok(
        sb,
        session,
        "scene.object_inspect",
        json!({ "name": "Tri", "frame": 6 }),
        prop,
    );
    near_equiv(
        prop,
        "rest Tri loc.x",
        f6["transform"]["location"][0].as_f64().unwrap_or(f64::NAN),
        0.0,
        2e-3,
    );
    let rig = rpc_ok(
        sb,
        session,
        "scene.object_inspect",
        json!({ "objects": ["Rig"], "frames": [1, 11], "bones": true }),
        prop,
    );
    for frame in [1, 11] {
        let row = frame_row(&rig, frame);
        let rig_object = find_object(&row["objects"], "Rig");
        let tip = find_bone(rig_object, "Tip");
        vec3_near(
            prop,
            "rest Tip tail",
            json_vec3(&tip["tail"]),
            [0.0, 2.0, 0.0],
            1e-3,
        );
    }
}

fn near_equiv(prop: &str, what: &str, got: f64, want: f64, tol: f64) {
    assert!(
        got.is_finite() && (got - want).abs() <= tol,
        "{prop}: {what} = {got}, expected {want} (tol {tol})"
    );
}

fn exr_bucket_means(
    info: &ExrInfo,
) -> (([f64; 3], usize), ([f64; 3], usize)) {
    let mut obj_sum = [0.0_f64; 3];
    let mut bg_sum = [0.0_f64; 3];
    let mut obj_n = 0usize;
    let mut bg_n = 0usize;
    for y in 0..info.height {
        for x in 0..info.width {
            let pixel = exr_rgb_pixel(info, x, y);
            let max = pixel[0].max(pixel[1]).max(pixel[2]);
            if max > 0.03 {
                obj_sum[0] += pixel[0];
                obj_sum[1] += pixel[1];
                obj_sum[2] += pixel[2];
                obj_n += 1;
            } else if max <= 0.02 {
                bg_sum[0] += pixel[0];
                bg_sum[1] += pixel[1];
                bg_sum[2] += pixel[2];
                bg_n += 1;
            }
        }
    }
    let obj = if obj_n > 0 {
        [obj_sum[0] / obj_n as f64, obj_sum[1] / obj_n as f64, obj_sum[2] / obj_n as f64]
    } else {
        [0.0; 3]
    };
    let bg = if bg_n > 0 {
        [bg_sum[0] / bg_n as f64, bg_sum[1] / bg_n as f64, bg_sum[2] / bg_n as f64]
    } else {
        [0.0; 3]
    };
    ((obj, obj_n), (bg, bg_n))
}

fn fault_attempt(sb: &Sandbox, shot: &Path, master: &Path, prop: &str) {
    reset_all(sb, "f_open", prop);
    let open_out = sb
        .ba_json("f_open", "session.open", &json!({ "path": shot }))
        .unwrap_or_else(|e| panic!("{prop}: spawn session.open: {e:#}"));
    open_out.assert_no_panic(prop);
    open_out.assert_no_legacy_error_codes(prop);
    if open_out.success() {
        let inspect = rpc_ok(sb, "f_open", "scene.inspect", json!({}), prop);
        let libraries = inspect["libraries"]
            .as_array()
            .unwrap_or_else(|| panic!("{prop}: scene.inspect missing libraries: {inspect}"));
        assert!(
            libraries
                .iter()
                .filter_map(Value::as_str)
                .any(|stored| same_path(stored, master)),
            "{prop}: libraries {libraries:?} must reference {}",
            master.display()
        );
        let bad_png = sb.path("fault_render.png");
        let _ = fs::remove_file(&bad_png);
        let render_out = rpc_err_code(
            sb,
            "f_open",
            "render.frame",
            json!({
                "path": &bad_png,
                "preset": "workbench",
                "width": 96,
                "height": 64,
                "frame": 0,
                "film_transparent": true,
                "attach": "none",
            }),
            "INVALID_STATE",
            prop,
        );
        render_out.assert_exit(prop, 5);
        let envelope = render_out
            .err_json()
            .unwrap_or_else(|e| panic!("{prop}: render error is not JSON: {e:#}"));
        let inputs = envelope["error"]["details"]["inputs"]
            .as_array()
            .unwrap_or_else(|| panic!("{prop}: missing details.inputs in {envelope}"));
        let matched = inputs.iter().any(|entry| {
            entry["path"]
                .as_str()
                .is_some_and(|candidate| same_path(candidate, master))
                && entry["reason"].as_str().is_some_and(|reason| {
                    reason.contains("missing or unverified linked library")
                })
                && entry["id"].as_str().is_some_and(|id| !id.is_empty())
        });
        assert!(
            matched,
            "{prop}: expected master input reason in {inputs:?} for {}",
            master.display()
        );
        assert!(
            !bad_png.exists(),
            "{prop}: failed render must not create {}",
            bad_png.display()
        );
    } else {
        let envelope = open_out
            .err_json()
            .unwrap_or_else(|e| panic!("{prop}: open error is not JSON: {e:#}"));
        assert!(
            envelope["error"]["code"]
                .as_str()
                .is_some_and(|code| !code.is_empty()),
            "{prop}: structured open error missing code: {envelope}"
        );
        assert!(
            envelope["error"]["message"]
                .as_str()
                .is_some_and(|message| !message.is_empty()),
            "{prop}: structured open error missing message: {envelope}"
        );
    }
    assert_daemon_alive(sb, "f_open", prop);
}

#[test]
fn t10d_s04_1_override_trs_visibility_snapshot_pbt() {
    const PROP: &str = "P-BB-10D-S04-1";
    let sb = Sandbox::new("t10-s04-1").expect("sandbox");
    let master = sb.path("master.blend");
    author_from_script(
        &sb,
        "author",
        MASTER_BLOOD,
        &master,
        &[
            arg_s("size", "1.0"),
            arg_s("r", "0.2"),
            arg_s("g", "0.3"),
            arg_s("b", "0.8"),
        ],
        PROP,
    );
    let base_hash = master_hash(&master);
    let shot1 = sb.path("pbt1.blend");
    let shot2 = sb.path("pbt2.blend");
    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::tuple((
                gens::f32_range(0.3..=1.3),
                gens::f32_range(-0.5..=0.5),
                gens::f32_range(0.2..=1.2),
                gens::f32_range(-1.2..=1.2),
                gens::f32_range(-1.2..=1.2),
                gens::f32_range(-1.2..=1.2),
            )),
            gens::tuple((
                gens::f32_range(0.6..=1.8),
                gens::f32_range(0.6..=1.8),
                gens::f32_range(0.6..=1.8),
                gens::bool(),
            )),
        )),
        |_cx, ((x, y, z, rx, ry, rz), (sx, sy, sz, hidden))| {
            reset_all(&sb, "s", PROP);
            let _ = link_override(&sb, "s", &master, "Root", PROP);
            let digest_before = digest_scene(&sb, "s", PROP);
            let snapshot = rpc_ok(
                &sb,
                "s",
                "snapshot.save",
                json!({ "name": "base" }),
                PROP,
            );
            prop_assert_eq!(snapshot["name"].as_str(), Some("base"));
            prop_assert_eq!(
                digest_scene(&sb, "s", PROP).as_str(),
                digest_before.as_str(),
                "{PROP}: snapshot.save must not change scene digest"
            );
            let loc = [f64::from(x), f64::from(y), f64::from(z)];
            let rot = [f64::from(rx), f64::from(ry), f64::from(rz)];
            let scale = [f64::from(sx), f64::from(sy), f64::from(sz)];
            let args = vec![
                arg_f("x", loc[0]),
                arg_f("y", loc[1]),
                arg_f("z", loc[2]),
                arg_f("rx", rot[0]),
                arg_f("ry", rot[1]),
                arg_f("rz", rot[2]),
                arg_f("sx", scale[0]),
                arg_f("sy", scale[1]),
                arg_f("sz", scale[2]),
                arg_b("hidden", hidden),
            ];
            let _ = run_blood_ok(&sb, "s", EDIT_OVERRIDE_BLOOD, &args, PROP);
            let edited = inspect_object(&sb, "s", "Root", PROP);
            assert_override_root(PROP, &edited, loc, rot, scale, hidden);
            let _ = rpc_ok(
                &sb,
                "s",
                "snapshot.restore",
                json!({ "name": "base" }),
                PROP,
            );
            let restored = inspect_object(&sb, "s", "Root", PROP);
            assert_override_root(
                PROP,
                &restored,
                [0.0, 0.0, 0.5],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                false,
            );
            let empty = rpc_ok(
                &sb,
                "s",
                "snapshot.diff",
                json!({ "name": "base" }),
                PROP,
            );
            prop_assert_eq!(empty["summary"]["added"].as_u64(), Some(0));
            prop_assert_eq!(empty["summary"]["removed"].as_u64(), Some(0));
            prop_assert_eq!(empty["summary"]["changed"].as_u64(), Some(0));
            prop_assert!(
                empty["summary"]["unchanged"].as_u64().unwrap_or(0) > 0,
                "{PROP}: restored snapshot must have unchanged datablocks: {empty}"
            );
            prop_assert_eq!(
                master_hash(&master).as_str(),
                base_hash.as_str(),
                "{PROP}: snapshot restore touched master bytes"
            );

            let _ = run_blood_ok(&sb, "s", EDIT_OVERRIDE_BLOOD, &args, PROP);
            let _ = save_scene(&sb, "s", &shot1, PROP);
            prop_assert_eq!(li_blocks(&shot1), 1, "{PROP}: shot1 LI blocks");
            open_shot(&sb, "r1", &shot1, PROP);
            let persisted1 = inspect_object(&sb, "r1", "Root", PROP);
            assert_override_root(PROP, &persisted1, loc, rot, scale, hidden);
            let _ = save_scene(&sb, "r1", &shot2, PROP);
            prop_assert_eq!(li_blocks(&shot2), 1, "{PROP}: shot2 LI blocks");
            open_shot(&sb, "r2", &shot2, PROP);
            let persisted2 = inspect_object(&sb, "r2", "Root", PROP);
            assert_override_root(PROP, &persisted2, loc, rot, scale, hidden);
            prop_assert_eq!(
                master_hash(&master).as_str(),
                base_hash.as_str(),
                "{PROP}: master bytes changed across save/reopen cycles"
            );
        },
    )
    .seed(0x10_0d_04)
    .check();
}

#[test]
#[ignore = "known-bug: crates/ba-commands/src/blend_digest.rs:1961 — id_digests keys by (code, name) without library, so a linked ID and its local override collide and an override transform edit is invisible to snapshot.diff"]
fn t10d_s04_1b_snapshot_diff_reports_override_edit() {
    const PROP: &str = "P-BB-10D-S04-1B";
    let sb = Sandbox::new("t10-s04-1b").expect("sandbox");
    let master = sb.path("master.blend");
    author_from_script(
        &sb,
        "author",
        MASTER_BLOOD,
        &master,
        &[
            arg_s("size", "1.0"),
            arg_s("r", "0.2"),
            arg_s("g", "0.3"),
            arg_s("b", "0.8"),
        ],
        PROP,
    );
    reset_all(&sb, "s", PROP);
    let _ = link_override(&sb, "s", &master, "Root", PROP);
    let _ = rpc_ok(
        &sb,
        "s",
        "snapshot.save",
        json!({ "name": "base" }),
        PROP,
    );
    let args = vec![
        arg_f("x", 1.0),
        arg_f("y", 0.0),
        arg_f("z", 1.0),
        arg_f("rx", 0.0),
        arg_f("ry", 0.0),
        arg_f("rz", 0.0),
        arg_f("sx", 1.0),
        arg_f("sy", 1.0),
        arg_f("sz", 1.0),
        arg_b("hidden", false),
    ];
    let _ = run_blood_ok(&sb, "s", EDIT_OVERRIDE_BLOOD, &args, PROP);
    let edited = inspect_object(&sb, "s", "Root", PROP);
    assert_override_root(
        PROP,
        &edited,
        [1.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        false,
    );
    let diff = rpc_ok(
        &sb,
        "s",
        "snapshot.diff",
        json!({ "name": "base" }),
        PROP,
    );
    assert!(
        diff["objects"]["changed"]
            .as_array()
            .is_some_and(|rows| rows.iter().any(|row| row.as_str() == Some("Root"))),
        "{PROP}: snapshot.diff should list Root as changed: {diff}"
    );
}

#[test]
fn t10d_s04_2_override_parenting_both_directions() {
    const PROP: &str = "P-BB-10D-S04-2";
    let sb = Sandbox::new("t10-s04-2").expect("sandbox");
    let master = sb.path("master.blend");
    author_from_script(
        &sb,
        "author",
        MASTER_BLOOD,
        &master,
        &[
            arg_s("size", "1.0"),
            arg_s("r", "0.2"),
            arg_s("g", "0.3"),
            arg_s("b", "0.8"),
        ],
        PROP,
    );
    let base_hash = master_hash(&master);
    let shot1 = sb.path("parent1.blend");
    let shot2 = sb.path("parent2.blend");
    reset_all(&sb, "s", PROP);
    let _ = link_override(&sb, "s", &master, "Root", PROP);
    let _ = link_override(&sb, "s", &master, "Root", PROP);
    let lx = 0.4_f64;
    let ly = -0.2_f64;
    let lz = 0.7_f64;
    let ox = -0.6_f64;
    let oy = 0.3_f64;
    let oz = 0.4_f64;
    let _ = run_blood_ok(
        &sb,
        "s",
        BUILD_PARENT_BLOOD,
        &[
            arg_f("lx", lx),
            arg_f("ly", ly),
            arg_f("lz", lz),
            arg_f("ox", ox),
            arg_f("oy", oy),
            arg_f("oz", oz),
        ],
        PROP,
    );
    let check_scene = |session: &str| {
        let root = inspect_object(&sb, session, "Root", PROP);
        let ov2 = inspect_object(&sb, session, "Root.001", PROP);
        let local_parent = inspect_object(&sb, session, "LocalParent", PROP);
        let local_child = inspect_object(&sb, session, "LocalChild", PROP);
        assert_parent(PROP, &root, None);
        assert_parent(PROP, &ov2, Some("LocalParent"));
        assert_parent(PROP, &local_parent, None);
        assert_parent(PROP, &local_child, Some("Root"));
        vec3_near(PROP, "Root center", bbox_center(&root), [lx, ly, lz], 0.02);
        vec3_near(
            PROP,
            "LocalChild center",
            bbox_center(&local_child),
            [lx + 0.1, ly, lz],
            0.02,
        );
        vec3_near(
            PROP,
            "Root.001 center",
            bbox_center(&ov2),
            [ox, oy, oz],
            0.02,
        );
        vec3_near(
            PROP,
            "LocalParent center",
            bbox_center(&local_parent),
            [0.0, 0.0, 0.0],
            0.02,
        );
    };
    check_scene("s");
    let snapshot = rpc_ok(
        &sb,
        "s",
        "snapshot.save",
        json!({ "name": "p" }),
        PROP,
    );
    assert_eq!(snapshot["name"].as_str(), Some("p"));
    let _ = run_blood_ok(
        &sb,
        "s",
        MOVE_ROOT_TO_BLOOD,
        &[
            arg_f("nx", lx + 2.0),
            arg_f("ny", ly),
            arg_f("nz", lz),
        ],
        PROP,
    );
    let moved_root = inspect_object(&sb, "s", "Root", PROP);
    let moved_child = inspect_object(&sb, "s", "LocalChild", PROP);
    let moved_ov2 = inspect_object(&sb, "s", "Root.001", PROP);
    vec3_near(
        PROP,
        "moved Root center",
        bbox_center(&moved_root),
        [lx + 2.0, ly, lz],
        0.02,
    );
    vec3_near(
        PROP,
        "moved LocalChild center",
        bbox_center(&moved_child),
        [lx + 2.1, ly, lz],
        0.02,
    );
    vec3_near(
        PROP,
        "moved Root.001 center",
        bbox_center(&moved_ov2),
        [ox, oy, oz],
        0.02,
    );
    let _ = rpc_ok(
        &sb,
        "s",
        "snapshot.restore",
        json!({ "name": "p" }),
        PROP,
    );
    check_scene("s");
    let _ = save_scene(&sb, "s", &shot1, PROP);
    assert_eq!(li_blocks(&shot1), 1, "{PROP}: shot1 LI blocks");
    assert_eq!(master_hash(&master), base_hash, "{PROP}: master changed");
    open_shot(&sb, "r1", &shot1, PROP);
    check_scene("r1");
    let _ = save_scene(&sb, "r1", &shot2, PROP);
    assert_eq!(li_blocks(&shot2), 1, "{PROP}: shot2 LI blocks");
    open_shot(&sb, "r2", &shot2, PROP);
    check_scene("r2");
    assert_eq!(master_hash(&master), base_hash, "{PROP}: master changed");
}

#[test]
fn t10d_s04_3_override_shape_key_and_armature_pose_reopen() {
    const PROP: &str = "P-BB-10D-S04-3";
    let sb = Sandbox::new("t10-s04-3").expect("sandbox");
    let seed = write_rig_seed_glb(&sb, "seed.glb");
    let seed_abs = seed.to_string_lossy().into_owned();
    let master = sb.path("master.blend");
    author_from_script(
        &sb,
        "author",
        MASTER_ANIM_BLOOD,
        &master,
        &[arg_s("seed", &seed_abs)],
        PROP,
    );
    let base_hash = master_hash(&master);
    let shot1 = sb.path("anim1.blend");
    let shot2 = sb.path("anim2.blend");
    reset_all(&sb, "s", PROP);
    let _ = link_override(&sb, "s", &master, "Tri", PROP);
    let _ = link_override(&sb, "s", &master, "Rig", PROP);
    let _ = rpc_ok(
        &sb,
        "s",
        "snapshot.save",
        json!({ "name": "base" }),
        PROP,
    );
    let w0 = 0.2_f64;
    let w1 = 0.8_f64;
    let shape_args = vec![arg_f("w0", w0), arg_f("w1", w1)];
    let pose_args = vec![
        arg_f("qz", std::f64::consts::FRAC_1_SQRT_2),
        arg_f("qw", std::f64::consts::FRAC_1_SQRT_2),
    ];
    let _ = run_blood_ok(&sb, "s", SHAPE_KEY_BLOOD, &shape_args, PROP);
    let _ = run_blood_ok(&sb, "s", POSE_BLOOD, &pose_args, PROP);
    verify_animated_override(&sb, "s", PROP, w0, w1);
    let _ = rpc_ok(
        &sb,
        "s",
        "snapshot.save",
        json!({ "name": "edited" }),
        PROP,
    );
    let _ = rpc_ok(
        &sb,
        "s",
        "snapshot.restore",
        json!({ "name": "base" }),
        PROP,
    );
    verify_rest_override(&sb, "s", PROP);
    let _ = rpc_ok(
        &sb,
        "s",
        "snapshot.restore",
        json!({ "name": "edited" }),
        PROP,
    );
    verify_animated_override(&sb, "s", PROP, w0, w1);
    assert_eq!(master_hash(&master), base_hash, "{PROP}: master changed");
    let _ = save_scene(&sb, "s", &shot1, PROP);
    assert_eq!(li_blocks(&shot1), 1, "{PROP}: shot1 LI blocks");
    open_shot(&sb, "r1", &shot1, PROP);
    verify_animated_override(&sb, "r1", PROP, w0, w1);
    let _ = save_scene(&sb, "r1", &shot2, PROP);
    assert_eq!(li_blocks(&shot2), 1, "{PROP}: shot2 LI blocks");
    open_shot(&sb, "r2", &shot2, PROP);
    verify_animated_override(&sb, "r2", PROP, w0, w1);
    assert_eq!(master_hash(&master), base_hash, "{PROP}: master changed");
}

#[test]
#[ignore = "known-bug: crates/ba-core/src/dom/inspect.rs:1534 — scene.object_inspect key_blocks reads the raw file key block value instead of the evaluated frame value"]
fn t10d_s04_3b_object_inspect_key_block_frame_value() {
    const PROP: &str = "P-BB-10D-S04-3B";
    let sb = Sandbox::new("t10-s04-3b").expect("sandbox");
    let seed = write_rig_seed_glb(&sb, "seed.glb");
    let seed_abs = seed.to_string_lossy().into_owned();
    let master = sb.path("master.blend");
    author_from_script(
        &sb,
        "author",
        MASTER_ANIM_BLOOD,
        &master,
        &[arg_s("seed", &seed_abs)],
        PROP,
    );
    reset_all(&sb, "s", PROP);
    let _ = link_override(&sb, "s", &master, "Tri", PROP);
    let w0 = 0.2_f64;
    let w1 = 0.8_f64;
    let args = vec![arg_f("w0", w0), arg_f("w1", w1)];
    let _ = run_blood_ok(&sb, "s", SHAPE_KEY_BLOOD, &args, PROP);
    let f6 = rpc_ok(
        &sb,
        "s",
        "scene.object_inspect",
        json!({ "name": "Tri", "frame": 6 }),
        PROP,
    );
    let kb6 = key_block_value(&f6, "Smile").expect("Smile key block frame6");
    near_equiv(PROP, "key block frame6", kb6, (w0 + w1) * 0.5, 1e-3);
}

#[test]
fn t10d_s04_4_independent_sessions_reload_determinism() {
    const PROP: &str = "P-BB-10D-S04-4";
    let sb = Sandbox::new("t10-s04-4").expect("sandbox");
    let master = sb.path("master.blend");
    author_from_script(
        &sb,
        "author",
        MASTER_BLOOD,
        &master,
        &[
            arg_s("size", "1.0"),
            arg_s("r", "0.1"),
            arg_s("g", "0.2"),
            arg_s("b", "0.9"),
        ],
        PROP,
    );
    let base_hash = master_hash(&master);
    let master_abs = master.to_string_lossy().into_owned();
    let shot = sb.path("shot.blend");
    reset_all(&sb, "shot", PROP);
    let _ = run_blood_ok(
        &sb,
        "shot",
        SHOT_LINK_BLOOD,
        &[
            arg_s("master", &master_abs),
            arg_f("px", 0.0),
            arg_f("py", 0.0),
            arg_f("pz", 0.5),
        ],
        PROP,
    );
    let _ = save_scene(&sb, "shot", &shot, PROP);
    assert_eq!(li_blocks(&shot), 1, "{PROP}: shot LI blocks");

    open_shot(&sb, "det_a", &shot, PROP);
    open_shot(&sb, "det_b", &shot, PROP);

    let inspect_a = rpc_ok(&sb, "det_a", "scene.inspect", json!({}), PROP);
    let inspect_b = rpc_ok(&sb, "det_b", "scene.inspect", json!({}), PROP);
    assert_eq!(inspect_a, inspect_b, "{PROP}: scene.inspect differs");

    let root_a = inspect_object(&sb, "det_a", "Root", PROP);
    let root_b = inspect_object(&sb, "det_b", "Root", PROP);
    let body_a = inspect_object(&sb, "det_a", "Body", PROP);
    let body_b = inspect_object(&sb, "det_b", "Body", PROP);
    assert_eq!(root_a, root_b, "{PROP}: Root inspect differs");
    assert_eq!(body_a, body_b, "{PROP}: Body inspect differs");
    assert_parent(PROP, &body_a, Some("Root"));
    vec3_near(PROP, "Root extent", bbox_extent(&root_a), [1.0, 1.0, 1.0], 0.05);
    vec3_near(PROP, "Body extent", bbox_extent(&body_a), [0.5, 0.5, 0.5], 0.05);

    let mesh_root_a = inspect_mesh(&sb, "det_a", "Root", PROP);
    let mesh_root_b = inspect_mesh(&sb, "det_b", "Root", PROP);
    let mesh_body_a = inspect_mesh(&sb, "det_a", "Body", PROP);
    let mesh_body_b = inspect_mesh(&sb, "det_b", "Body", PROP);
    assert_eq!(mesh_root_a, mesh_root_b, "{PROP}: mesh Root inspect differs");
    assert_eq!(mesh_body_a, mesh_body_b, "{PROP}: mesh Body inspect differs");
    assert_eq!(mesh_root_a["watertight"].as_bool(), Some(true));
    assert_eq!(mesh_body_a["watertight"].as_bool(), Some(true));
    let root_vol = json_num(&mesh_root_a["signed_volume"]);
    let body_vol = json_num(&mesh_body_a["signed_volume"]);
    assert!(
        (root_vol - 1.0).abs() < 0.02,
        "{PROP}: Root signed volume {root_vol}"
    );
    assert!(
        (body_vol - 0.125).abs() < 0.01,
        "{PROP}: Body signed volume {body_vol}"
    );

    let eval_a = rpc_ok(
        &sb,
        "det_a",
        "mesh.evaluate",
        json!({ "objects": ["Root", "Body"], "frames": [0], "solver": "BLENDER" }),
        PROP,
    );
    let eval_b = rpc_ok(
        &sb,
        "det_b",
        "mesh.evaluate",
        json!({ "objects": ["Root", "Body"], "frames": [0], "solver": "BLENDER" }),
        PROP,
    );
    assert_eq!(eval_a, eval_b, "{PROP}: mesh.evaluate differs");
    let rows_a = eval_a["results"].as_array().expect("eval results");
    assert_eq!(rows_a.len(), 2, "{PROP}: evaluated object rows");
    for row in rows_a {
        assert!(
            row["positions"]
                .as_array()
                .is_some_and(|positions| !positions.is_empty()),
            "{PROP}: empty evaluated positions: {row}"
        );
    }

    let digest_a = digest_scene(&sb, "det_a", PROP);
    let digest_b = digest_scene(&sb, "det_b", PROP);
    assert_eq!(digest_a, digest_b, "{PROP}: scene digest differs");
    let info_a = rpc_ok(&sb, "det_a", "session.info", json!({ "digest": true }), PROP);
    let info_b = rpc_ok(&sb, "det_b", "session.info", json!({ "digest": true }), PROP);
    assert_eq!(
        info_a["digest"]["cameras"], info_b["digest"]["cameras"],
        "{PROP}: camera digest differs"
    );

    let copy = sb.path("shot_copy.blend");
    let _ = rpc_ok(
        &sb,
        "det_a",
        "session.save",
        json!({ "path": &copy, "copy": true }),
        PROP,
    );
    open_shot(&sb, "det_c", &copy, PROP);
    assert_eq!(
        digest_scene(&sb, "det_c", PROP),
        digest_a,
        "{PROP}: copy reopen digest differs"
    );
    let inspect_c = rpc_ok(&sb, "det_c", "scene.inspect", json!({}), PROP);
    assert_eq!(inspect_c, inspect_a, "{PROP}: copy reopen scene differs");

    let (_, img_a) = render_workbench_png(&sb, "det_a", "det_a.png", 0, 96, 64, PROP);
    let (_, img_b) = render_workbench_png(&sb, "det_b", "det_b.png", 0, 96, 64, PROP);
    assert_same_pixels(PROP, "det_a vs det_b", &img_a, &img_b);
    let (_, img_c) = render_workbench_png(&sb, "det_c", "det_c.png", 0, 96, 64, PROP);
    assert_same_pixels(PROP, "det_c vs det_a", &img_c, &img_a);
    assert_eq!(master_hash(&master), base_hash, "{PROP}: master changed");
}

#[test]
#[ignore = "known-bug: crates/ba-blend/src/linker.rs:1711 — reload_libraries only matches IDs already present in the target, so a newly added master child object (ChildB) never enters the reloaded shot"]
fn t10d_s04_5_master_mutation_geometry_added_child_digest() {
    const PROP: &str = "P-BB-10D-S04-5";
    let sb = Sandbox::new("t10-s04-5").expect("sandbox");
    let master = sb.path("master.blend");
    author_from_script(
        &sb,
        "author",
        MASTER_MUT_BLOOD,
        &master,
        &[
            arg_f("size", 1.0),
            arg_f("body_dx", 0.6),
            arg_b("add_child", false),
            arg_f("r", 0.8),
            arg_f("g", 0.1),
            arg_f("b", 0.1),
        ],
        PROP,
    );
    let master_abs = master.to_string_lossy().into_owned();
    let shot = sb.path("shot.blend");
    reset_all(&sb, "shot", PROP);
    let _ = run_blood_ok(
        &sb,
        "shot",
        SHOT_LINK_BLOOD,
        &[
            arg_s("master", &master_abs),
            arg_f("px", 0.25),
            arg_f("py", 0.0),
            arg_f("pz", 0.5),
        ],
        PROP,
    );
    let _ = save_scene(&sb, "shot", &shot, PROP);
    assert_eq!(li_blocks(&shot), 1, "{PROP}: shot LI blocks");

    open_shot(&sb, "b", &shot, PROP);
    let base_names = scene_names(&sb, "b", PROP);
    let digest_before = digest_scene(&sb, "b", PROP);
    let (_, base_stats) = render_workbench_png(&sb, "b", "base.png", 0, 96, 64, PROP);
    assert!(
        base_stats.distinct_colors > 1 && base_stats.mean_luma > 1.0,
        "{PROP}: baseline render blank"
    );

    author_from_script(
        &sb,
        "author",
        MASTER_MUT_BLOOD,
        &master,
        &[
            arg_f("size", 1.4),
            arg_f("body_dx", 1.1),
            arg_b("add_child", true),
            arg_f("r", 0.05),
            arg_f("g", 0.9),
            arg_f("b", 0.05),
        ],
        PROP,
    );
    let mutated_hash = master_hash(&master);
    open_shot(&sb, "m1", &shot, PROP);
    let root = inspect_object(&sb, "m1", "Root", PROP);
    let body = inspect_object(&sb, "m1", "Body", PROP);
    let child = inspect_object(&sb, "m1", "ChildB", PROP);
    assert_parent(PROP, &body, Some("Root"));
    assert_parent(PROP, &child, Some("Root"));
    let root_center = bbox_center(&root);
    let root_extent = bbox_extent(&root);
    let body_center = bbox_center(&body);
    let body_extent = bbox_extent(&body);
    let child_extent = bbox_extent(&child);
    near_equiv(PROP, "Root center x", root_center[0], 0.25, 0.03);
    near_equiv(PROP, "Root extent x", root_extent[0], 1.4, 0.05);
    near_equiv(PROP, "Body offset x", body_center[0] - root_center[0], 1.1, 0.05);
    near_equiv(PROP, "Body extent x", body_extent[0], 0.7, 0.05);
    near_equiv(PROP, "ChildB extent x", child_extent[0], 0.56, 0.05);
    let mutated_names = scene_names(&sb, "m1", PROP);
    assert!(
        !base_names.iter().any(|name| name == "ChildB"),
        "{PROP}: baseline unexpectedly contains ChildB: {base_names:?}"
    );
    assert!(
        mutated_names.iter().any(|name| name == "ChildB"),
        "{PROP}: ChildB missing after master addition: {mutated_names:?}"
    );
    assert!(
        mutated_names.len() > base_names.len(),
        "{PROP}: object count did not grow: base={base_names:?} mut={mutated_names:?}"
    );
    let digest_after = digest_scene(&sb, "m1", PROP);
    assert_ne!(digest_after, digest_before, "{PROP}: digest did not change");
    let (_, mut_stats) = render_workbench_png(&sb, "m1", "mut.png", 0, 96, 64, PROP);
    let diff = image_diff(&base_stats, &mut_stats).expect("image_diff");
    assert!(
        diff.changed_frac > 0.01,
        "{PROP}: master mutation pixel diff too small: {}",
        diff.changed_frac
    );
    let glb = export_glb_info(
        &sb,
        "m1",
        &["Root", "Body", "ChildB"],
        "mut.glb",
        false,
        PROP,
    );
    let color = glb_base_color(&glb, "MasterMat")
        .unwrap_or_else(|| panic!("{PROP}: MasterMat missing in GLB: {}", glb.json));
    near_equiv(PROP, "GLB color r", color[0], 0.05, 0.08);
    near_equiv(PROP, "GLB color g", color[1], 0.9, 0.08);
    near_equiv(PROP, "GLB color b", color[2], 0.05, 0.08);

    open_shot(&sb, "m2", &shot, PROP);
    let inspect_m1 = rpc_ok(&sb, "m1", "scene.inspect", json!({}), PROP);
    let inspect_m2 = rpc_ok(&sb, "m2", "scene.inspect", json!({}), PROP);
    assert_eq!(inspect_m1, inspect_m2, "{PROP}: reload not idempotent");
    assert_eq!(
        digest_scene(&sb, "m2", PROP),
        digest_after,
        "{PROP}: second reopen digest changed"
    );
    let (_, m2_stats) = render_workbench_png(&sb, "m2", "m2.png", 0, 96, 64, PROP);
    assert_same_pixels(PROP, "idempotent reopen", &mut_stats, &m2_stats);
    assert_eq!(master_hash(&master), mutated_hash, "{PROP}: master changed");
}

#[test]
#[ignore = "known-bug: crates/ba-blend/src/linker.rs:2347 — reload_libraries copies linked/override blocks absent from the fresh master verbatim, leaving a removed master child (ChildB) as a stale override"]
fn t10d_s04_6_removed_master_child_no_stale_override() {
    const PROP: &str = "P-BB-10D-S04-6";
    let sb = Sandbox::new("t10-s04-6").expect("sandbox");
    let master = sb.path("master.blend");
    author_from_script(
        &sb,
        "author",
        MASTER_MUT_BLOOD,
        &master,
        &[
            arg_f("size", 1.0),
            arg_f("body_dx", 0.6),
            arg_b("add_child", true),
            arg_f("r", 0.8),
            arg_f("g", 0.1),
            arg_f("b", 0.1),
        ],
        PROP,
    );
    let master_abs = master.to_string_lossy().into_owned();
    let shot = sb.path("shot.blend");
    reset_all(&sb, "shot", PROP);
    let _ = run_blood_ok(
        &sb,
        "shot",
        SHOT_LINK_BLOOD,
        &[
            arg_s("master", &master_abs),
            arg_f("px", 0.25),
            arg_f("py", 0.0),
            arg_f("pz", 0.5),
        ],
        PROP,
    );
    let _ = save_scene(&sb, "shot", &shot, PROP);
    open_shot(&sb, "w1", &shot, PROP);
    let names_before = scene_names(&sb, "w1", PROP);
    assert!(
        names_before.iter().any(|name| name == "ChildB"),
        "{PROP}: ChildB missing from linked shot: {names_before:?}"
    );
    let (_, with_child) = render_workbench_png(&sb, "w1", "child.png", 0, 96, 64, PROP);
    author_from_script(
        &sb,
        "author",
        MASTER_MUT_BLOOD,
        &master,
        &[
            arg_f("size", 1.0),
            arg_f("body_dx", 0.6),
            arg_b("add_child", false),
            arg_f("r", 0.8),
            arg_f("g", 0.1),
            arg_f("b", 0.1),
        ],
        PROP,
    );
    let removed_hash = master_hash(&master);
    open_shot(&sb, "w2", &shot, PROP);
    let names_after = scene_names(&sb, "w2", PROP);
    assert!(
        !names_after.iter().any(|name| name == "ChildB"),
        "{PROP}: removed master child still present as stale override: {names_after:?}"
    );
    let inspect_out = sb
        .ba_json("w2", "scene.object_inspect", &json!({ "name": "ChildB" }))
        .expect("spawn object_inspect");
    inspect_out.assert_err(PROP);
    inspect_out.assert_no_panic(PROP);
    inspect_out.assert_no_legacy_error_codes(PROP);
    let (_, removed_stats) = render_workbench_png(&sb, "w2", "removed.png", 0, 96, 64, PROP);
    let diff = image_diff(&with_child, &removed_stats).expect("image_diff");
    assert!(
        diff.changed_frac > 0.005,
        "{PROP}: removal render did not change: {}",
        diff.changed_frac
    );
    assert_daemon_alive(&sb, "w2", PROP);
    assert_eq!(master_hash(&master), removed_hash, "{PROP}: master changed");
}

#[test]
fn t10d_s04_7_missing_moved_permission_fault_matrix_and_recovery() {
    const PROP: &str = "P-BB-10D-S04-7";
    let sb = Sandbox::new("t10-s04-7").expect("sandbox");
    let master = sb.path("master.blend");
    author_from_script(
        &sb,
        "author",
        MASTER_BLOOD,
        &master,
        &[
            arg_s("size", "1.0"),
            arg_s("r", "0.1"),
            arg_s("g", "0.2"),
            arg_s("b", "0.9"),
        ],
        PROP,
    );
    let master_abs = master.to_string_lossy().into_owned();
    let shot = sb.path("shot.blend");
    reset_all(&sb, "shot", PROP);
    let _ = run_blood_ok(
        &sb,
        "shot",
        SHOT_LINK_BLOOD,
        &[
            arg_s("master", &master_abs),
            arg_f("px", 0.0),
            arg_f("py", 0.0),
            arg_f("pz", 0.5),
        ],
        PROP,
    );
    let _ = save_scene(&sb, "shot", &shot, PROP);
    let base_hash = master_hash(&master);
    let original = fs::read(&master).expect("read original master");
    open_shot(&sb, "base", &shot, PROP);
    let (_, base_stats) = render_workbench_png(&sb, "base", "base.png", 0, 96, 64, PROP);
    assert!(
        base_stats.distinct_colors > 1 && base_stats.mean_luma > 1.0,
        "{PROP}: baseline render blank"
    );

    fs::remove_file(&master).expect("remove master");
    fault_attempt(&sb, &shot, &master, PROP);
    fs::write(&master, &original).expect("restore deleted master");
    assert_eq!(master_hash(&master), base_hash);

    let moved = sb.path("master.moved");
    fs::rename(&master, &moved).expect("move master");
    fault_attempt(&sb, &shot, &master, PROP);
    fs::rename(&moved, &master).expect("restore moved master");
    assert_eq!(master_hash(&master), base_hash);

    fs::set_permissions(&master, fs::Permissions::from_mode(0o000)).expect("chmod 000");
    let readable = fs::read(&master).is_ok();
    if !readable {
        reset_all(&sb, "f_perm", PROP);
        let out = sb
            .ba_json("f_perm", "session.open", &json!({ "path": &shot }))
            .expect("spawn session.open");
        out.assert_no_panic(PROP);
        out.assert_no_legacy_error_codes(PROP);
        assert!(
            !out.success(),
            "{PROP}: session.open succeeded with unreadable master"
        );
        let envelope = out.err_json().expect("structured error envelope");
        assert!(
            envelope["error"]["message"]
                .as_str()
                .is_some_and(|message| !message.is_empty()),
            "{PROP}: missing message in permission error: {envelope}"
        );
        assert!(
            envelope["error"]["fix_hint"]
                .as_str()
                .is_some_and(|hint| !hint.is_empty()),
            "{PROP}: missing fix_hint in permission error: {envelope}"
        );
        assert_daemon_alive(&sb, "f_perm", PROP);
    }
    fs::set_permissions(&master, fs::Permissions::from_mode(0o644)).expect("chmod 644");
    assert_eq!(master_hash(&master), base_hash);

    open_shot(&sb, "rec", &shot, PROP);
    let (_, rec_stats) = render_workbench_png(&sb, "rec", "rec.png", 0, 96, 64, PROP);
    assert_same_pixels(PROP, "recovered master render", &base_stats, &rec_stats);
    assert_daemon_alive(&sb, "rec", PROP);

    // Same-session receipt recovery: corrupt then restore exact bytes without reopen.
    reset_all(&sb, "live", PROP);
    let _ = rpc_ok(&sb, "live", "session.open", json!({ "path": &shot }), PROP);
    fs::write(&master, b"BLENDER-v503").expect("corrupt master");
    let bad_png = sb.path("live_bad.png");
    let _ = fs::remove_file(&bad_png);
    let bad_out = rpc_err_code(
        &sb,
        "live",
        "render.frame",
        json!({
            "path": &bad_png,
            "preset": "workbench",
            "width": 96,
            "height": 64,
            "frame": 0,
            "film_transparent": true,
            "attach": "none",
        }),
        "INVALID_STATE",
        PROP,
    );
    bad_out.assert_exit(PROP, 5);
    let envelope = bad_out.err_json().expect("structured error envelope");
    let inputs = envelope["error"]["details"]["inputs"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: missing details.inputs: {envelope}"));
    let matched = inputs.iter().any(|entry| {
        entry["path"]
            .as_str()
            .is_some_and(|candidate| same_path(candidate, &master))
            && entry["reason"].as_str().is_some_and(|reason| {
                reason.contains("linked library changed or missing")
            })
    });
    assert!(
        matched,
        "{PROP}: expected changed-or-missing reason in {inputs:?}"
    );
    assert!(!bad_png.exists(), "{PROP}: failed render wrote output");
    fs::write(&master, &original).expect("restore exact master bytes");
    assert_eq!(master_hash(&master), base_hash);
    let (_, live_stats) = render_workbench_png(&sb, "live", "live_rec.png", 0, 96, 64, PROP);
    assert_same_pixels(PROP, "same-session exact-byte recovery", &base_stats, &live_stats);
    assert_daemon_alive(&sb, "live", PROP);
}

#[test]
fn t10d_s04_8_corrupt_master_open_fails_closed() {
    const PROP: &str = "P-BB-10D-S04-8";
    let sb = Sandbox::new("t10-s04-8").expect("sandbox");
    let master = sb.path("master.blend");
    author_from_script(
        &sb,
        "author",
        MASTER_BLOOD,
        &master,
        &[
            arg_s("size", "1.0"),
            arg_s("r", "0.1"),
            arg_s("g", "0.2"),
            arg_s("b", "0.9"),
        ],
        PROP,
    );
    let master_abs = master.to_string_lossy().into_owned();
    let shot = sb.path("shot.blend");
    reset_all(&sb, "shot", PROP);
    let _ = run_blood_ok(
        &sb,
        "shot",
        SHOT_LINK_BLOOD,
        &[
            arg_s("master", &master_abs),
            arg_f("px", 0.0),
            arg_f("py", 0.0),
            arg_f("pz", 0.5),
        ],
        PROP,
    );
    let _ = save_scene(&sb, "shot", &shot, PROP);
    let base_hash = master_hash(&master);
    let original = fs::read(&master).expect("read original master");
    open_shot(&sb, "base", &shot, PROP);
    let (_, base_stats) = render_workbench_png(&sb, "base", "base.png", 0, 96, 64, PROP);

    fs::write(&master, b"BLENDER-v503").expect("truncate master");
    reset_all(&sb, "c1", PROP);
    let open_out = sb
        .ba_json("c1", "session.open", &json!({ "path": &shot }))
        .expect("spawn session.open");
    open_out.assert_no_panic(PROP);
    open_out.assert_no_legacy_error_codes(PROP);
    if open_out.success() {
        let inspect = rpc_ok(&sb, "c1", "scene.inspect", json!({}), PROP);
        let bad_png = sb.path("corrupt.png");
        let _ = fs::remove_file(&bad_png);
        let render_out = sb
            .ba_json(
                "c1",
                "render.frame",
                &json!({
                    "path": &bad_png,
                    "preset": "workbench",
                    "width": 96,
                    "height": 64,
                    "frame": 0,
                    "film_transparent": true,
                    "attach": "none",
                }),
            )
            .expect("spawn render.frame");
        render_out.assert_no_panic(PROP);
        render_out.assert_no_legacy_error_codes(PROP);
        assert!(
            !render_out.success(),
            "{PROP}: corrupt master was silently skipped at open and rendered successfully; inspect={inspect}"
        );
        let envelope = render_out
            .err_json()
            .unwrap_or_else(|error| panic!("{PROP}: render error not JSON: {error:#}"));
        assert!(
            envelope["error"]["code"]
                .as_str()
                .is_some_and(|code| !code.is_empty()),
            "{PROP}: render error missing code: {envelope}"
        );
        assert!(
            envelope["error"]["message"]
                .as_str()
                .is_some_and(|message| !message.is_empty()),
            "{PROP}: render error missing message: {envelope}"
        );
    } else {
        let envelope = open_out
            .err_json()
            .unwrap_or_else(|error| panic!("{PROP}: open error not JSON: {error:#}"));
        assert!(
            envelope["error"]["code"]
                .as_str()
                .is_some_and(|code| !code.is_empty()),
            "{PROP}: open error missing code: {envelope}"
        );
        assert!(
            envelope["error"]["message"]
                .as_str()
                .is_some_and(|message| !message.is_empty()),
            "{PROP}: open error missing message: {envelope}"
        );
        assert!(
            envelope["error"]["fix_hint"]
                .as_str()
                .is_some_and(|hint| !hint.is_empty()),
            "{PROP}: open error missing fix_hint: {envelope}"
        );
    }
    assert_daemon_alive(&sb, "c1", PROP);

    fs::write(&master, &original).expect("restore master");
    assert_eq!(master_hash(&master), base_hash);
    open_shot(&sb, "rec", &shot, PROP);
    let (_, rec_stats) = render_workbench_png(&sb, "rec", "rec.png", 0, 96, 64, PROP);
    assert_same_pixels(PROP, "recovered after corrupt open", &base_stats, &rec_stats);
    assert_daemon_alive(&sb, "rec", PROP);
}

#[test]
fn t10d_s04_9_cycles_master_albedo_mutation_linear_exr() {
    const PROP: &str = "P-BB-10D-S04-9";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t10-s04-9").expect("sandbox");
    let master = sb.path("master.blend");
    author_from_script(
        &sb,
        "author",
        MASTER_BLOOD,
        &master,
        &[
            arg_s("size", "1.0"),
            arg_s("r", "0.90"),
            arg_s("g", "0.15"),
            arg_s("b", "0.10"),
        ],
        PROP,
    );
    let master_abs = master.to_string_lossy().into_owned();
    let shot = sb.path("shot.blend");
    reset_all(&sb, "shot", PROP);
    let _ = run_blood_ok(
        &sb,
        "shot",
        SHOT_CYCLES_BLOOD,
        &[arg_s("master", &master_abs)],
        PROP,
    );
    let _ = save_scene(&sb, "shot", &shot, PROP);

    open_shot(&sb, "red", &shot, PROP);
    let (_, red_info) = render_cycles_exr(&sb, "red", "red.exr", 0, 24, 24, 2, PROP);
    assert_daemon_alive(&sb, "red", PROP);

    author_from_script(
        &sb,
        "author",
        MASTER_BLOOD,
        &master,
        &[
            arg_s("size", "1.0"),
            arg_s("r", "0.10"),
            arg_s("g", "0.15"),
            arg_s("b", "0.90"),
        ],
        PROP,
    );
    let mutated_hash = master_hash(&master);
    open_shot(&sb, "blue", &shot, PROP);
    let (_, blue_info) = render_cycles_exr(&sb, "blue", "blue.exr", 0, 24, 24, 2, PROP);
    assert_daemon_alive(&sb, "blue", PROP);
    assert_eq!(
        master_hash(&master),
        mutated_hash,
        "{PROP}: master bytes changed during reopen/render"
    );

    assert_eq!((red_info.width, red_info.height), (24, 24));
    assert_eq!((blue_info.width, blue_info.height), (24, 24));
    let ((red_obj, red_n), (red_bg, red_bg_n)) = exr_bucket_means(&red_info);
    let ((blue_obj, blue_n), (blue_bg, blue_bg_n)) = exr_bucket_means(&blue_info);
    assert!(red_n > 20 && blue_n > 20, "{PROP}: too few object pixels: {red_n}/{blue_n}");
    assert!(red_bg_n > 20 && blue_bg_n > 20, "{PROP}: no background pixels");
    let count_diff = (red_n as f64 - blue_n as f64).abs();
    let max_count = red_n.max(blue_n) as f64;
    assert!(
        count_diff <= 0.05 * max_count,
        "{PROP}: object pixel count changed: {red_n} vs {blue_n}"
    );
    assert!(
        red_obj[0] > 2.0 * red_obj[2],
        "{PROP}: red render not red-dominant: {red_obj:?}"
    );
    assert!(
        blue_obj[2] > 2.0 * blue_obj[0],
        "{PROP}: blue render not blue-dominant: {blue_obj:?}"
    );
    assert!(
        red_obj[0] > 2.0 * blue_obj[0],
        "{PROP}: red channel did not decrease: red={:?} blue={:?}",
        red_obj,
        blue_obj
    );
    assert!(
        blue_obj[2] > 2.0 * red_obj[2],
        "{PROP}: blue channel did not increase: red={:?} blue={:?}",
        red_obj,
        blue_obj
    );
    let red_ratio = red_obj[0] / red_obj[2];
    let blue_ratio = blue_obj[0] / blue_obj[2];
    assert!(
        red_ratio / blue_ratio > 8.0,
        "{PROP}: R/B ratio flip too weak: red={red_ratio} blue={blue_ratio}"
    );
    for channel in 0..3 {
        assert!(
            (red_bg[channel] - blue_bg[channel]).abs() <= 0.005,
            "{PROP}: background changed on channel {channel}: red={:?} blue={:?}",
            red_bg,
            blue_bg
        );
    }
}

#[test]
fn t10d_s04_10_master_mutation_digest_pbt() {
    const PROP: &str = "P-BB-10D-S04-10";
    let sb = Sandbox::new("t10-s04-10").expect("sandbox");
    let master = sb.path("master.blend");
    let master_abs = master.to_string_lossy().into_owned();
    let shot = sb.path("shot.blend");
    bb_property(
        PROP,
        5,
        gens::tuple((
            gens::tuple((
                gens::f32_range(0.4..=1.6),
                gens::f32_range(-1.2..=1.2),
                gens::f32_range(0.05..=0.95),
            )),
            gens::tuple((
                gens::f32_range(0.05..=0.95),
                gens::f32_range(0.05..=0.95),
            )),
        )),
        |_cx, ((old_size, old_dx, old_r), (old_g, old_b))| {
            let new_size = if old_size < 1.0 {
                old_size + 0.3
            } else {
                old_size - 0.3
            };
            let new_dx = if old_dx >= 0.0 {
                old_dx - 0.6
            } else {
                old_dx + 0.6
            };
            let new_r = if old_r < 0.5 { old_r + 0.3 } else { old_r - 0.3 };
            let new_g = if old_g < 0.5 { old_g + 0.3 } else { old_g - 0.3 };
            let new_b = if old_b < 0.5 { old_b + 0.3 } else { old_b - 0.3 };
            let old_args = [
                arg_f("size", f64::from(old_size)),
                arg_f("body_dx", f64::from(old_dx)),
                arg_f("r", f64::from(old_r)),
                arg_f("g", f64::from(old_g)),
                arg_f("b", f64::from(old_b)),
            ];
            author_from_script(&sb, "author", MASTER_PROP_BLOOD, &master, &old_args, PROP);
            reset_all(&sb, "shot", PROP);
            let _ = run_blood_ok(
                &sb,
                "shot",
                SHOT_LINK_BLOOD,
                &[
                    arg_s("master", &master_abs),
                    arg_f("px", 0.73),
                    arg_f("py", 0.0),
                    arg_f("pz", 0.5),
                ],
                PROP,
            );
            let _ = save_scene(&sb, "shot", &shot, PROP);
            prop_assert_eq!(li_blocks(&shot), 1, "{PROP}: shot LI blocks");
            open_shot(&sb, "r1", &shot, PROP);
            let digest_before = digest_scene(&sb, "r1", PROP);
            let (_, base_stats) = render_workbench_png(&sb, "r1", "pbt_base.png", 0, 48, 36, PROP);
            prop_assert!(
                base_stats.distinct_colors > 1 && base_stats.mean_luma > 1.0,
                "{PROP}: baseline render blank"
            );
            let new_args = [
                arg_f("size", f64::from(new_size)),
                arg_f("body_dx", f64::from(new_dx)),
                arg_f("r", f64::from(new_r)),
                arg_f("g", f64::from(new_g)),
                arg_f("b", f64::from(new_b)),
            ];
            author_from_script(&sb, "author", MASTER_PROP_BLOOD, &master, &new_args, PROP);
            let mutated_hash = master_hash(&master);
            open_shot(&sb, "r1", &shot, PROP);
            let root = inspect_object(&sb, "r1", "Root", PROP);
            let body = inspect_object(&sb, "r1", "Body", PROP);
            assert_parent(PROP, &body, Some("Root"));
            let root_center = bbox_center(&root);
            let body_center = bbox_center(&body);
            prop_assert!(
                (root_center[0] - 0.73).abs() <= 0.03,
                "{PROP}: root override center x = {}",
                root_center[0]
            );
            prop_assert!(
                (bbox_extent(&root)[0] - f64::from(new_size)).abs() <= 0.05,
                "{PROP}: root extent = {}, want {}",
                bbox_extent(&root)[0],
                new_size
            );
            prop_assert!(
                ((body_center[0] - root_center[0]) - f64::from(new_dx)).abs() <= 0.05,
                "{PROP}: body offset = {}, want {}",
                body_center[0] - root_center[0],
                new_dx
            );
            prop_assert!(
                (bbox_extent(&body)[0] - f64::from(new_size) * 0.5).abs() <= 0.05,
                "{PROP}: body extent = {}, want {}",
                bbox_extent(&body)[0],
                new_size * 0.5
            );
            let digest_after = digest_scene(&sb, "r1", PROP);
            prop_assert_ne!(
                digest_after.as_str(),
                digest_before.as_str(),
                "{PROP}: digest unchanged after master mutation"
            );
            let inspect_after = rpc_ok(&sb, "r1", "scene.inspect", json!({}), PROP);
            let (_, after_stats) = render_workbench_png(&sb, "r1", "pbt_after.png", 0, 48, 36, PROP);
            let diff = image_diff(&base_stats, &after_stats).expect("image_diff");
            prop_assert!(
                diff.changed_frac > 0.005,
                "{PROP}: workbench changed_frac = {}",
                diff.changed_frac
            );
            let glb = export_glb_info(
                &sb,
                "r1",
                &["Root", "Body"],
                "pbt.glb",
                false,
                PROP,
            );
            let color = glb_base_color(&glb, "MasterMat")
                .unwrap_or_else(|| panic!("{PROP}: MasterMat missing in GLB: {}", glb.json));
            prop_assert!(
                (color[0] - f64::from(new_r)).abs() <= 0.08
                    && (color[1] - f64::from(new_g)).abs() <= 0.08
                    && (color[2] - f64::from(new_b)).abs() <= 0.08,
                "{PROP}: GLB color {color:?} vs ({new_r},{new_g},{new_b})"
            );
            prop_assert!(
                (color[0] - f64::from(old_r)).abs() > 0.1
                    || (color[1] - f64::from(old_g)).abs() > 0.1
                    || (color[2] - f64::from(old_b)).abs() > 0.1,
                "{PROP}: GLB color did not change meaningfully"
            );
            open_shot(&sb, "r2", &shot, PROP);
            prop_assert_eq!(
                digest_scene(&sb, "r2", PROP).as_str(),
                digest_after.as_str(),
                "{PROP}: idempotent reopen digest changed"
            );
            let inspect_again = rpc_ok(&sb, "r2", "scene.inspect", json!({}), PROP);
            prop_assert_eq!(inspect_again, inspect_after, "{PROP}: reload not idempotent");
            let (_, again_stats) = render_workbench_png(&sb, "r2", "pbt_again.png", 0, 48, 36, PROP);
            let idem = image_diff(&after_stats, &again_stats).expect("image_diff");
            prop_assert_eq!(idem.changed_frac, 0.0, "{PROP}: idempotent render drifted");
            prop_assert_eq!(idem.max_err, 0, "{PROP}: idempotent render max_err");
            prop_assert_eq!(
                master_hash(&master).as_str(),
                mutated_hash.as_str(),
                "{PROP}: master bytes changed during reopen"
            );
        },
    )
    .seed(0x10_0d_04_10)
    .check();
}
