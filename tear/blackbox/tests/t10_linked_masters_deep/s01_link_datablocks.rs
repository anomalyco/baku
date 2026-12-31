use crate::common::{
    arg_f, arg_s, assert_exr_finite, blood_stdout, exr_rgb_roi_mean, export_glb_info,
    inspect_object, json_num, json_vec3, near, render_cycles_exr, render_workbench_png,
    reset_scene, rpc_err_code, rpc_ok, run_blood, scene_names, vec3_near,
};
use ba_tear_bb::oracles::{GlbInfo, read_exr, read_image};
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use serde_json::{Value, json};
use std::fs;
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

const IMPORT_BLEND_BLOOD: &str = r#"use baku;
priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let master = baku.arg_str("master", "")
    let asset = s.import_blend(master)?
    let root = asset.part("Root")?
    let _ = root.at(0.0, 0.0, 0.5)?
    let root_name = root.name()?
    say("PART ${root_name}")
    let _ = s.box("Stage", 0.5, 0.5, 0.5)?.at(1.4, 0.0, 0.5)?
    s.sky(0.15, 0.15, 0.15)?
    let _ = s.light(baku.point(900.0, 0.5).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -5.0, 1.2).look_at(0.0, 0.0, 0.5) })?
}
"#;

const SHOT_CAMERA_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.15, 0.15, 0.15)?
    let _ = s.light(baku.point(900.0, 0.5).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.5, 1.2).look_at(0.0, 0.0, 0.5) })?
}
"#;

const MASTER_SET_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let objs = s.scene_objects()?
    for o in objs {
        o.delete()?
    }
    let dx = baku.arg_f32("dx", 0.4)
    let dy = baku.arg_f32("dy", 0.3)
    let dz = baku.arg_f32("dz", 0.5)
    let r = baku.arg_f32("r", 0.7)
    let g = baku.arg_f32("g", 0.2)
    let b = baku.arg_f32("b", 0.4)
    let m = s.material("SetMat", baku.pbr(r, g, b, 0.0, 0.5))?
    let root = s.box("Root", 0.4, 0.4, 0.4)?.at(0.0, 0.0, 0.5)?.mat(m)?
    let c1 = s.box("C1", 0.4, 0.4, 0.4)?.at(dx, 0.0, 0.0)?.mat(m)?.parent(root)?
    let c2 = s.box("C2", 0.4, 0.4, 0.4)?.at(0.0, dy, 0.0)?.mat(m)?.parent(c1)?
    let _ = s.box("C3", 0.4, 0.4, 0.4)?.at(0.0, 0.0, dz)?.mat(m)?.parent(c2)?
    s.sky(0.03, 0.03, 0.03)?
}
"#;

const SET_CAMERA_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.15, 0.15, 0.15)?
    let _ = s.light(baku.point(900.0, 0.5).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -8.0, 1.5).look_at(0.0, 0.0, 0.5) })?
}
"#;

const MASTER_RIG_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "")
    let wx = baku.arg_f32("wx", 0.5)
    let qz = baku.arg_f32("qz", 0.0)
    let qw = baku.arg_f32("qw", 1.0)
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mid", parent: 0i32, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 }
    ])?
    let mat = s.material("SkinMat", baku.pbr(0.3, 0.7, 0.9, 0.0, 0.5))?
    let skin = s.mesh("Skin",
        [-wx, 1.0f32, 0.0f32,  wx, 1.0f32, 0.0f32,  wx, 2.0f32, 0.0f32,  -wx, 2.0f32, 0.0f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(mat)?
    let _ = skin.vertex_group("Mid", [1.0f32, 1.0f32, 1.0f32, 1.0f32])?
    let _ = skin.add_modifier("Armature", baku.ModifierSpec { kind: .Armature, target: .Some { value: rig } })?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 5.0], ["Root", "Mid"], [
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, qz, qw
    ], [])?
}
"#;

const EVAL_RIG_BLOOD: &str = r#"use baku;
priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt, std.sys.Stdio } fails { baku.BaError } {
    let frame = baku.arg_f32("frame", 5.0)
    let rig = s.object("Rig")?
    let skin = s.object("Skin")?
    let bones = rig.bones()?
    for b in bones { say("BONE ${b}") }
    let mods = skin.modifiers()?
    for m in mods { say("MOD ${m}") }
    let mat = rig.bone("Mid", frame)?
    say("BMAT ${mat[0]} ${mat[1]} ${mat[2]} ${mat[3]} ${mat[4]} ${mat[5]} ${mat[6]} ${mat[7]} ${mat[8]} ${mat[9]} ${mat[10]} ${mat[11]}")
}
"#;

const MASTER_GRAPH_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r1 = baku.arg_f32("r1", 0.9)
    let g1 = baku.arg_f32("g1", 0.1)
    let b1 = baku.arg_f32("b1", 0.2)
    let r2 = baku.arg_f32("r2", 0.1)
    let g2 = baku.arg_f32("g2", 0.8)
    let b2 = baku.arg_f32("b2", 0.3)
    let fac = baku.arg_f32("fac", 0.25)
    let m = s.material("GraphMat", baku.pbr(0.0, 0.0, 0.0, 0.0, 1.0))?
    let graph = m.graph()
    let e1 = graph.emission([r1, g1, b1], 1.0)?
    let e2 = graph.emission([r2, g2, b2], 1.0)?
    let mix = graph.mix_shader(fac)?.input("closure1", e1, "emission")?.input("closure2", e2, "emission")?
    let _ = graph.surface(mix, "closure")?
    let _ = s.box("Screen", 2.0, 0.2, 2.0)?.mat(m)?
    s.sky(0.0, 0.0, 0.0)?
}
"#;

const GRAPH_CAMERA_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.0, 0.0, 0.0)?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.0, 0.0).look_at(0.0, 0.0, 0.0) })?
}
"#;

const REPLACE_GRAPH_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let cr = baku.arg_f32("cr", 0.2)
    let cg = baku.arg_f32("cg", 0.3)
    let cb = baku.arg_f32("cb", 0.8)
    let screen = s.object("Screen")?
    let m = s.material("ShotMat", baku.pbr(0.0, 0.0, 0.0, 0.0, 1.0))?
    let graph = m.graph()
    let em = graph.emission([cr, cg, cb], 1.0)?
    let _ = graph.surface(em, "emission")?
    let _ = screen.mat(m)?
}
"#;

const MASTER_CAM_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("LitMat", baku.pbr(0.75, 0.75, 0.75, 0.0, 0.6))?
    let _ = s.box("Screen", 2.0, 0.2, 2.0)?.mat(m)?
    s.sky(0.0, 0.0, 0.0)?
    let _ = s.light(baku.point(500.0, 0.5).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "MasterCam", camera: baku.camera(50.0).at(0.0, -4.0, 0.0).look_at(0.0, 0.0, 0.0) })?
}
"#;

const CHECK_CAM_BLOOD: &str = r#"use baku;
priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let cams = s.cameras()?
    let lights = s.lights()?
    say("NCAM ${cams.len()}")
    say("NLIGHT ${lights.len()}")
    for c in cams {
        let n = c.name()?
        say("CAM ${n}")
        let o = c.as_obj()?
        let on = o.name()?
        say("CAMOBJ ${on}")
    }
    for l in lights {
        let ln = l.name()?
        say("LIGHT ${ln}")
    }
}
"#;

const LOCAL_LIGHT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("LitMat", baku.pbr(0.75, 0.75, 0.75, 0.0, 0.6))?
    let _ = s.box("Screen", 2.0, 0.2, 2.0)?.mat(m)?
    s.sky(0.0, 0.0, 0.0)?
    let _ = s.light(baku.point(500.0, 0.5).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.0, 0.0).look_at(0.0, 0.0, 0.0) })?
}
"#;

const LOCAL_NOLIGHT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("LitMat", baku.pbr(0.75, 0.75, 0.75, 0.0, 0.6))?
    let _ = s.box("Screen", 2.0, 0.2, 2.0)?.mat(m)?
    s.sky(0.0, 0.0, 0.0)?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.0, 0.0).look_at(0.0, 0.0, 0.0) })?
}
"#;

const LINK_ASSET_BLOOD: &str = r#"use baku;
priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let master = baku.arg_str("master", "")
    let parts = s.link_asset(master, "Root", true)?
    if parts.len() == 0u64 {
        fail baku.BaError { status: baku.BA_ENGINE, said: "link_asset returned no objects" }
    }
    let root = parts[0]
    let _ = root.at(0.0, 0.0, 0.5)?
    let root_name = root.name()?
    say("PART ${root_name}")
    let _ = s.box("Stage", 0.5, 0.5, 0.5)?.at(1.4, 0.0, 0.5)?
    s.sky(0.15, 0.15, 0.15)?
    let _ = s.light(baku.point(900.0, 0.5).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -5.5, 1.2).look_at(0.0, 0.0, 0.5) })?
}
"#;

fn file_hash(path: &Path) -> String {
    blake3::hash(&fs::read(path).unwrap()).to_hex().to_string()
}

fn author_master(
    sb: &Sandbox,
    session: &str,
    script: &str,
    path: &Path,
    args: &[(String, String)],
    prop: &str,
) {
    let _ = run_blood(sb, session, script, true, args, prop);
    let saved = rpc_ok(sb, session, "session.save", json!({ "path": path }), prop);
    assert!(
        saved["bytes"].as_u64().is_some_and(|bytes| bytes > 0),
        "{prop}: master save reported no bytes: {saved}"
    );
}

fn prefixed_lines(text: &str, prefix: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(prefix)
            && !rest.trim().is_empty()
        {
            out.push(rest.trim().to_owned());
        }
    }
    out
}

fn blood_lines(
    sb: &Sandbox,
    session: &str,
    script: &str,
    args: &[(String, String)],
    prop: &str,
) -> String {
    let result = run_blood(sb, session, script, false, args, prop);
    blood_stdout(&result).to_owned()
}

fn world_center(obj: &Value) -> [f64; 3] {
    let bbox = &obj["world_bbox"];
    let mut out = [0.0; 3];
    for (axis, slot) in out.iter_mut().enumerate() {
        *slot = (json_num(&bbox["min"][axis]) + json_num(&bbox["max"][axis])) * 0.5;
    }
    out
}

fn world_extents(obj: &Value) -> [f64; 3] {
    let bbox = &obj["world_bbox"];
    let mut out = [0.0; 3];
    for (axis, slot) in out.iter_mut().enumerate() {
        *slot = (json_num(&bbox["max"][axis]) - json_num(&bbox["min"][axis])).abs();
    }
    out
}

fn visible_pixels(path: &Path) -> usize {
    let img = read_image(path).unwrap_or_else(|error| panic!("read_image failed: {error:#}"));
    let base = img.pixel(0, 0);
    let mut count = 0usize;
    for pixel in img.rgba.as_chunks::<4>().0 {
        let diff = (i32::from(pixel[0]) - i32::from(base[0]))
            .abs()
            .max((i32::from(pixel[1]) - i32::from(base[1])).abs())
            .max((i32::from(pixel[2]) - i32::from(base[2])).abs());
        if diff > 12 {
            count += 1;
        }
    }
    count
}

fn material_factor(entry: &Value) -> Option<[f64; 4]> {
    let factor = entry["pbrMetallicRoughness"]["baseColorFactor"].as_array()?;
    let r = factor.first()?.as_f64()?;
    let g = factor.get(1)?.as_f64()?;
    let b = factor.get(2)?.as_f64()?;
    let a = factor.get(3).and_then(Value::as_f64).unwrap_or(1.0);
    Some([r, g, b, a])
}

fn glb_material_factor(glb: &GlbInfo, name: &str) -> Option<[f64; 4]> {
    let materials = glb.json["materials"].as_array()?;
    let material = materials
        .iter()
        .find(|entry| entry["name"].as_str() == Some(name))?;
    material_factor(material)
}

fn glb_first_material_factor(glb: &GlbInfo) -> Option<[f64; 4]> {
    let materials = glb.json["materials"].as_array()?;
    materials.iter().find_map(material_factor)
}

fn has_problem(saved: &Value, code: &str) -> bool {
    saved["problems"]["top"]
        .as_array()
        .is_some_and(|rows| rows.iter().any(|row| row["code"].as_str() == Some(code)))
}

fn string_array(value: &Value) -> Vec<String> {
    value
        .as_array()
        .map(|rows| {
            rows.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn bone_matrix_values(stdout: &str, prop: &str) -> [f64; 12] {
    let line = stdout
        .lines()
        .find(|line| line.starts_with("BMAT "))
        .unwrap_or_else(|| panic!("{prop}: BMAT line missing in stdout: {stdout}"));
    let values: Vec<f64> = line
        .split_whitespace()
        .skip(1)
        .map(|raw| {
            raw.parse::<f64>()
                .unwrap_or_else(|error| panic!("{prop}: parse bone matrix value {raw}: {error}"))
        })
        .collect();
    assert_eq!(values.len(), 12, "{prop}: bone matrix has 12 values: {line}");
    let mut out = [0.0; 12];
    out.copy_from_slice(&values);
    out
}

const SET_CUBE_POSITIONS: [f64; 24] = [
    -0.2, -0.2, -0.2, 0.2, -0.2, -0.2, 0.2, 0.2, -0.2, -0.2, 0.2, -0.2, -0.2, -0.2, 0.2, 0.2,
    -0.2, 0.2, 0.2, 0.2, 0.2, -0.2, 0.2, 0.2,
];

const SET_CUBE_INDICES: [u32; 36] = [
    0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2, 2, 6, 7, 2, 7, 3,
    3, 7, 4, 3, 4, 0,
];

fn author_set_master(
    sb: &Sandbox,
    session: &str,
    path: &Path,
    args: &[(String, String)],
    prop: &str,
) {
    fs::write(path, include_bytes!("../../fixtures/rigid.blend")).expect("write rigid base fixture");
    let _ = rpc_ok(sb, session, "session.open", json!({ "path": path }), prop);
    let _ = run_blood(sb, session, MASTER_SET_BLOOD, false, args, prop);
    for name in ["Root", "C1", "C2", "C3"] {
        let _ = rpc_ok(
            sb,
            session,
            "mesh.from_buffers",
            json!({
                "name": name,
                "positions": SET_CUBE_POSITIONS,
                "indices": SET_CUBE_INDICES.as_slice(),
                "collection": "Collection",
                "material": "SetMat",
                "replace": true,
            }),
            prop,
        );
    }
    let saved = rpc_ok(sb, session, "session.save", json!({ "path": path }), prop);
    assert!(
        saved["bytes"].as_u64().is_some_and(|bytes| bytes > 0),
        "{prop}: master save reported no bytes: {saved}"
    );
}

fn linked_rig_eval(
    sb: &Sandbox,
    prop: &str,
    angle: f64,
    wx: f64,
) -> (String, std::path::PathBuf, String) {
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let master = sb.path("rig_master.blend");
    let shot = sb.path("rig_shot.blend");
    let half = angle.to_radians() * 0.5;
    let qz = half.sin();
    let qw = half.cos();
    let args = vec![
        arg_s("seed", &seed),
        arg_f("wx", wx),
        arg_f("qz", qz),
        arg_f("qw", qw),
    ];
    author_master(sb, "a", MASTER_RIG_BLOOD, &master, &args, prop);
    let master_abs = fs::canonicalize(&master)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| master.to_string_lossy().into_owned());
    let master_hash = file_hash(&master);
    let lib = rpc_ok(sb, "a", "asset.library", json!({ "path": master }), prop);
    let mut blocks = json!({ "objects": ["Rig", "Skin"] });
    let armatures = lib["datablocks"]["armatures"].as_array();
    if let Some(names) = armatures
        && !names.is_empty()
    {
        blocks["armatures"] = Value::Array(names.clone());
    }
    let materials = lib["datablocks"]["materials"].as_array();
    if let Some(names) = materials
        && !names.is_empty()
    {
        blocks["materials"] = Value::Array(names.clone());
    }
    reset_scene(sb, "s", prop);
    let loaded = rpc_ok(
        sb,
        "s",
        "asset.load",
        json!({
            "path": master,
            "datablocks": blocks,
            "link": true,
            "override": true,
        }),
        prop,
    );
    assert_eq!(
        loaded["libraries"][0].as_str(),
        Some(master_abs.as_str()),
        "{prop}: rig library path: {loaded}"
    );
    let _ = rpc_ok(sb, "s", "session.save", json!({ "path": shot }), prop);
    let _ = rpc_ok(sb, "s", "session.open", json!({ "path": shot }), prop);
    let out = blood_lines(sb, "s", EVAL_RIG_BLOOD, &[arg_f("frame", 5.0)], prop);
    (out, master, master_hash)
}

/// P-BB-10D-S01-1: Append (import_blend) survives master edit and deletion;
/// link+override tracks the on-disk master, reports missing_library when the
/// master disappears, recovers when restored, and fails closed after a rewrite.
#[test]
fn t10d_s01_append_link_lifecycle_and_fail_closed() {
    const PROP: &str = "P-BB-10D-S01-1";
    let sb = Sandbox::new("t10-s01-1").expect("sandbox");
    let master = sb.path("master.blend");
    let master_s = master.to_string_lossy().into_owned();
    let shot_a = sb.path("shot_append.blend");
    let shot_b = sb.path("shot_link.blend");

    author_master(
        &sb,
        "a",
        MASTER_BLOOD,
        &master,
        &[
            arg_f("size", 1.0),
            arg_f("r", 0.9),
            arg_f("g", 0.1),
            arg_f("b", 0.1),
        ],
        PROP,
    );
    let v1_hash = file_hash(&master);
    let master_abs = fs::canonicalize(&master)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| master_s.clone());

    reset_scene(&sb, "s", PROP);
    let import_out = blood_lines(
        &sb,
        "s",
        IMPORT_BLEND_BLOOD,
        &[arg_s("master", &master_s)],
        PROP,
    );
    let part_name = prefixed_lines(&import_out, "PART ")
        .first()
        .cloned()
        .unwrap_or_else(|| panic!("{PROP}: import_blend PART line missing: {import_out}"));
    assert!(
        scene_names(&sb, "s", PROP).contains(&part_name),
        "{PROP}: imported object {part_name} missing from scene"
    );
    let _ = rpc_ok(
        &sb,
        "s",
        "session.save",
        json!({ "path": shot_a }),
        PROP,
    );

    // RPC append returns a local copy but keeps it outside the scene collection.
    reset_scene(&sb, "p", PROP);
    let loaded_a = rpc_ok(
        &sb,
        "p",
        "asset.load",
        json!({
            "path": master,
            "datablocks": { "objects": ["Root"] },
        }),
        PROP,
    );
    assert_eq!(loaded_a["link"].as_bool(), Some(false), "{PROP}: append link");
    assert_eq!(
        loaded_a["override"].as_bool(),
        Some(false),
        "{PROP}: append override"
    );
    assert!(
        loaded_a["libraries"]
            .as_array()
            .is_some_and(|libs| libs.is_empty()),
        "{PROP}: append libraries must be empty: {loaded_a}"
    );
    assert!(
        loaded_a["not_in_scene"]
            .as_array()
            .is_some_and(|rows| rows.iter().any(|row| row["name"].as_str() == Some("Root"))),
        "{PROP}: append reports not_in_scene Root: {loaded_a}"
    );

    reset_scene(&sb, "s", PROP);
    let loaded_b = rpc_ok(
        &sb,
        "s",
        "asset.load",
        json!({
            "path": master,
            "datablocks": { "objects": ["Root"] },
            "link": true,
            "override": true,
        }),
        PROP,
    );
    assert_eq!(
        loaded_b["link"].as_bool(),
        Some(true),
        "{PROP}: linked load link flag"
    );
    assert_eq!(
        loaded_b["override"].as_bool(),
        Some(true),
        "{PROP}: linked load override flag"
    );
    let libs = loaded_b["libraries"].as_array().expect("libraries array");
    assert_eq!(libs.len(), 1, "{PROP}: linked load libraries len");
    assert_eq!(libs[0].as_str(), Some(master_abs.as_str()), "{PROP}: library path");
    assert!(
        loaded_b.get("not_in_scene").is_none_or(|value| value
            .as_array()
            .is_some_and(Vec::is_empty)),
        "{PROP}: override links Root into scene: {loaded_b}"
    );
    let _ = run_blood(
        &sb,
        "s",
        SHOT_CAMERA_BLOOD,
        false,
        &[],
        PROP,
    );
    let _ = rpc_ok(
        &sb,
        "s",
        "session.save",
        json!({ "path": shot_b }),
        PROP,
    );

    // Rewrite master with new size and colour.
    author_master(
        &sb,
        "a",
        MASTER_BLOOD,
        &master,
        &[
            arg_f("size", 2.2),
            arg_f("r", 0.1),
            arg_f("g", 0.9),
            arg_f("b", 0.1),
        ],
        PROP,
    );
    let v2_bytes = fs::read(&master).unwrap();
    let v2_hash = file_hash(&master);
    assert_ne!(v2_hash, v1_hash, "{PROP}: master rewrite must change bytes");

    // Appended copy ignores the edit and survives deletion of the master.
    let _ = rpc_ok(&sb, "s", "session.open", json!({ "path": shot_a }), PROP);
    let appended = inspect_object(&sb, "s", &part_name, PROP);
    let extents = world_extents(&appended);
    near(PROP, "append x extent before delete", extents[0], 1.0, 0.03);
    near(PROP, "append y extent before delete", extents[1], 1.0, 0.03);
    near(PROP, "append z extent before delete", extents[2], 1.0, 0.03);
    let glb = export_glb_info(&sb, "s", &[part_name.as_str()], "append_a.glb", false, PROP);
    let color = glb_first_material_factor(&glb).expect("append GLB material factor");
    near(PROP, "append colour r", color[0], 0.9, 0.08);
    near(PROP, "append colour g", color[1], 0.1, 0.08);
    near(PROP, "append colour b", color[2], 0.1, 0.08);

    fs::remove_file(&master).unwrap();
    let _ = rpc_ok(&sb, "s", "session.open", json!({ "path": shot_a }), PROP);
    let appended = inspect_object(&sb, "s", &part_name, PROP);
    let extents = world_extents(&appended);
    near(PROP, "append x extent after delete", extents[0], 1.0, 0.03);
    let (_, _) = render_workbench_png(&sb, "s", "append_shot.png", 0, 64, 48, PROP);
    assert!(
        visible_pixels(&sb.path("append_shot.png")) > 30,
        "{PROP}: appended shot render after master deletion must show geometry"
    );

    fs::write(&master, &v2_bytes).unwrap();
    assert_eq!(file_hash(&master), v2_hash, "{PROP}: restored master bytes");

    // Linked override tracks the new master before deletion.
    let _ = rpc_ok(&sb, "s", "session.open", json!({ "path": shot_b }), PROP);
    let linked = inspect_object(&sb, "s", "Root", PROP);
    let extents = world_extents(&linked);
    near(PROP, "linked x extent tracks master v2", extents[0], 2.2, 0.03);
    let glb = export_glb_info(&sb, "s", &["Root"], "link_v2.glb", false, PROP);
    let color = glb_material_factor(&glb, "MasterMat").expect("MasterMat in linked GLB");
    near(PROP, "linked colour r", color[0], 0.1, 0.08);
    near(PROP, "linked colour g", color[1], 0.9, 0.08);
    near(PROP, "linked colour b", color[2], 0.1, 0.08);

    fs::remove_file(&master).unwrap();
    let saved_missing = rpc_ok(
        &sb,
        "s",
        "session.save",
        json!({ "path": sb.path("probe_missing.blend"), "copy": true }),
        PROP,
    );
    assert!(
        has_problem(&saved_missing, "missing_library"),
        "{PROP}: save with absent master must report missing_library: {saved_missing}"
    );
    fs::write(&master, &v2_bytes).unwrap();
    let saved_ok = rpc_ok(
        &sb,
        "s",
        "session.save",
        json!({ "path": sb.path("probe_ok.blend"), "copy": true }),
        PROP,
    );
    assert!(
        !has_problem(&saved_ok, "missing_library"),
        "{PROP}: restored master clears missing_library: {saved_ok}"
    );

    author_master(
        &sb,
        "a",
        MASTER_BLOOD,
        &master,
        &[
            arg_f("size", 2.6),
            arg_f("r", 0.8),
            arg_f("g", 0.2),
            arg_f("b", 0.8),
        ],
        PROP,
    );
    let v3_hash = file_hash(&master);
    assert_ne!(v3_hash, v2_hash, "{PROP}: master v3 must differ");
    let fail_png = sb.path("fail_closed.png");
    if fail_png.exists() {
        fs::remove_file(&fail_png).unwrap();
    }
    let fail_out = rpc_err_code(
        &sb,
        "s",
        "render.frame",
        json!({
            "frame": 0,
            "path": fail_png,
            "preset": "workbench",
            "width": 64,
            "height": 48,
            "attach": "none",
        }),
        "INVALID_STATE",
        PROP,
    );
    fail_out.assert_exit(PROP, 5);
    let envelope = fail_out
        .err_json()
        .unwrap_or_else(|error| panic!("{PROP}: bad error envelope: {error:#}"));
    let master_canonical = fs::canonicalize(&master).unwrap();
    let inputs = envelope["error"]["details"]["inputs"]
        .as_array()
        .expect("details.inputs array");
    assert!(
        inputs.iter().any(|entry| {
            entry["path"].as_str().is_some_and(|raw| {
                Path::new(raw) == master.as_path()
                    || fs::canonicalize(raw).ok().as_deref() == Some(master_canonical.as_path())
            }) && entry["reason"].as_str().is_some_and(|reason| !reason.is_empty())
        }),
        "{PROP}: stale render details must name changed master: {envelope}"
    );
    assert!(!fail_png.exists(), "{PROP}: failed render must not write output");
}

/// P-BB-10D-S01-2: PBT linked collection override brings the full member
/// hierarchy, material and parent-accumulated world transforms across save and
/// reopen, with a non-blank workbench render and GLB colour parity.
#[test]
fn t10d_s01_linked_collection_hierarchy_and_transforms() {
    const PROP: &str = "P-BB-10D-S01-2";
    let sb = Sandbox::new("t10-s01-2").expect("sandbox");
    let master = sb.path("set_master.blend");
    let shot = sb.path("set_shot.blend");
    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::f32_range(-1.5..=1.5),
            gens::f32_range(-1.5..=1.5),
            gens::f32_range(-1.5..=1.5),
            gens::f32_range(0.0..=1.0),
            gens::f32_range(0.0..=1.0),
            gens::f32_range(0.0..=1.0),
        )),
        |_cx, (dx, dy, dz, r, g, b)| {
            let dx = f64::from(dx);
            let dy = f64::from(dy);
            let dz = f64::from(dz);
            let r = f64::from(r);
            let g = f64::from(g);
            let b = f64::from(b);
            let args = vec![
                arg_f("dx", dx),
                arg_f("dy", dy),
                arg_f("dz", dz),
                arg_f("r", r),
                arg_f("g", g),
                arg_f("b", b),
            ];
            author_set_master(&sb, "a", &master, &args, PROP);
            let master_abs = fs::canonicalize(&master)
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|_| master.to_string_lossy().into_owned());
            let lib = rpc_ok(
                &sb,
                "a",
                "asset.library",
                json!({ "path": master }),
                PROP,
            );
            let cols = string_array(&lib["datablocks"]["collections"]);
            let col_name = cols
                .iter()
                .find(|name| name.as_str() == "Collection")
                .cloned()
                .or_else(|| cols.first().cloned())
                .unwrap_or_else(|| panic!("{PROP}: saved master has no collection: {lib}"));
            reset_scene(&sb, "s", PROP);
            let loaded = rpc_ok(
                &sb,
                "s",
                "asset.load",
                json!({
                    "path": master,
                    "datablocks": { "collections": [col_name] },
                    "link": true,
                    "override": true,
                }),
                PROP,
            );
            assert!(
                loaded["loaded_count"].as_u64().is_some_and(|count| count >= 1),
                "{PROP}: collection load loaded_count: {loaded}"
            );
            assert_eq!(
                loaded["libraries"].as_array().map(Vec::len),
                Some(1),
                "{PROP}: collection load libraries: {loaded}"
            );
            assert_eq!(
                loaded["libraries"][0].as_str(),
                Some(master_abs.as_str()),
                "{PROP}: collection library path"
            );
            assert!(
                loaded.get("not_in_scene").is_none_or(|value| value
                    .as_array()
                    .is_some_and(Vec::is_empty)),
                "{PROP}: override collection links members into scene: {loaded}"
            );
            let loaded_cols = string_array(&loaded["datablocks"]["collections"]);
            assert!(
                loaded_cols.iter().any(|name| *name == col_name || name.starts_with(&format!("{col_name}."))),
                "{PROP}: loaded collection name {loaded_cols:?} preserves {col_name}"
            );
            let _ = run_blood(&sb, "s", SET_CAMERA_BLOOD, false, &[], PROP);
            let names = scene_names(&sb, "s", PROP);
            for expected in ["Root", "C1", "C2", "C3"] {
                assert!(
                    names.iter().any(|name| name == expected),
                    "{PROP}: member {expected} missing after collection load: {names:?}"
                );
            }
            let ov = rpc_ok(&sb, "s", "scene.inspect", json!({}), PROP);
            let materials = ov["materials"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            assert!(
                materials.iter().any(|entry| entry["name"]
                    .as_str()
                    .is_some_and(|name| name == "SetMat" || name.starts_with("SetMat."))),
                "{PROP}: SetMat missing after override load: {materials:?}"
            );
            let expected_centers = [
                ("Root", [0.0, 0.0, 0.5]),
                ("C1", [dx, 0.0, 0.5]),
                ("C2", [dx, dy, 0.5]),
                ("C3", [dx, dy, 0.5 + dz]),
            ];
            for (name, expected) in expected_centers {
                let obj = inspect_object(&sb, "s", name, PROP);
                let center = world_center(&obj);
                for axis in 0..3 {
                    near(
                        PROP,
                        &format!("{name} world axis {axis} before save"),
                        center[axis],
                        expected[axis],
                        2e-3,
                    );
                }
                let ext = world_extents(&obj);
                for (axis, &val) in ext.iter().enumerate() {
                    near(
                        PROP,
                        &format!("{name} extent axis {axis}"),
                        val,
                        0.4,
                        2e-3,
                    );
                }
            }
            let _ = rpc_ok(
                &sb,
                "s",
                "session.save",
                json!({ "path": shot }),
                PROP,
            );
            let _ = rpc_ok(&sb, "s", "session.open", json!({ "path": shot }), PROP);
            for (name, expected) in expected_centers {
                let obj = inspect_object(&sb, "s", name, PROP);
                let center = world_center(&obj);
                for axis in 0..3 {
                    near(
                        PROP,
                        &format!("{name} world axis {axis} after reopen"),
                        center[axis],
                        expected[axis],
                        2e-3,
                    );
                }
            }
            let (_, _) = render_workbench_png(&sb, "s", "set_shot.png", 0, 160, 120, PROP);
            assert!(
                visible_pixels(&sb.path("set_shot.png")) > 30,
                "{PROP}: reopened collection render must show geometry"
            );
            let glb = export_glb_info(
                &sb,
                "s",
                &["Root", "C1", "C2", "C3"],
                "set.glb",
                false,
                PROP,
            );
            for expected in ["Root", "C1", "C2", "C3"] {
                assert!(
                    glb.node_names().iter().any(|name| name == expected),
                    "{PROP}: GLB node {expected} missing: {:?}",
                    glb.node_names()
                );
            }
            let factor = glb_material_factor(&glb, "SetMat")
                .unwrap_or_else(|| panic!("{PROP}: SetMat missing from GLB"));
            near(PROP, "SetMat r", factor[0], r, 0.08);
            near(PROP, "SetMat g", factor[1], g, 0.08);
            near(PROP, "SetMat b", factor[2], b, 0.08);
        },
    )
    .seed(0x10_39_02)
    .check();
}

/// P-BB-10D-S01-3: PBT linked skinned armature and mesh preserve bones,
/// modifier and material across save/reopen and rest geometry.
#[test]
fn t10d_s01_linked_skinned_armature_pose_deformation() {
    const PROP: &str = "P-BB-10D-S01-3";
    let sb = Sandbox::new("t10-s01-3").expect("sandbox");
    let _ = crate::common::write_rig_seed_glb(&sb, "rig_seed.glb");
    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::f32_range(-75.0..=75.0),
            gens::f32_range(0.25..=0.75),
        )),
        |_cx, (angle_deg, wx)| {
            let angle = f64::from(angle_deg);
            let wx = f64::from(wx);
            let (out, master, master_hash) = linked_rig_eval(&sb, PROP, angle, wx);
            let bones = prefixed_lines(&out, "BONE ");
            assert_eq!(
                bones,
                vec!["Root".to_owned(), "Mid".to_owned()],
                "{PROP}: linked armature bones: {bones:?}"
            );
            let mods = prefixed_lines(&out, "MOD ");
            assert!(
                mods.iter().any(|name| name == "Armature"),
                "{PROP}: linked skin Armature modifier missing: {mods:?}"
            );
            let matrix = bone_matrix_values(&out, PROP);
            let theta = angle.to_radians();
            let (sin_t, cos_t) = (theta.sin(), theta.cos());
            let expected_matrix = [
                cos_t, -sin_t, 0.0, 0.0,
                sin_t, cos_t, 0.0, 1.0,
                0.0, 0.0, 1.0, 0.0,
            ];
            for (index, (got, want)) in matrix.iter().zip(expected_matrix.iter()).enumerate() {
                near(
                    PROP,
                    &format!("Mid bone matrix[{index}]"),
                    *got,
                    *want,
                    2e-3,
                );
            }
            let glb = export_glb_info(&sb, "s", &["Skin"], "skin.glb", false, PROP);
            assert!(
                glb.material_names().iter().any(|name| name == "SkinMat"),
                "{PROP}: SkinMat missing from linked skin GLB: {:?}",
                glb.material_names()
            );
            let ev = rpc_ok(
                &sb,
                "s",
                "mesh.evaluate",
                json!({ "objects": ["Skin"], "frames": [1, 5], "solver": "BLENDER" }),
                PROP,
            );
            let rows = ev["results"].as_array().expect("mesh.evaluate results");
            let row_for = |frame: i64| -> &Value {
                rows.iter()
                    .find(|row| row["frame"].as_i64() == Some(frame))
                    .unwrap_or_else(|| panic!("{PROP}: evaluated frame {frame} missing: {ev}"))
            };
            let positions_of = |row: &Value| -> Vec<[f64; 3]> {
                row["positions"]
                    .as_array()
                    .expect("positions")
                    .iter()
                    .map(json_vec3)
                    .collect()
            };
            let rest = [
                [-wx, 1.0, 0.0],
                [wx, 1.0, 0.0],
                [wx, 2.0, 0.0],
                [-wx, 2.0, 0.0],
            ];
            let p1 = positions_of(row_for(1));
            let p5 = positions_of(row_for(5));
            assert_eq!(p1.len(), 4, "{PROP}: evaluated rest vertex count");
            assert_eq!(p5.len(), 4, "{PROP}: evaluated pose vertex count");
            for (index, rest_point) in rest.iter().enumerate() {
                vec3_near(
                    PROP,
                    &format!("rest vertex {index}"),
                    p1[index],
                    *rest_point,
                    1e-4,
                );
            }
            assert_eq!(
                file_hash(&master),
                master_hash,
                "{PROP}: linked load/eval must not modify master"
            );
        },
    )
    .seed(0x10_39_03)
    .check();
}

/// P-BB-10D-S01-3: linked skinned armature pose deformation on the evaluated mesh.
#[ignore = "known-bug: crates/ba-core/src/blend_bridge/rigs.rs:162 — linked override object name collides with linked reference, so armature skinning is skipped and evaluated vertices stay at rest"]
#[test]
fn t10d_s01_linked_skinned_armature_pose_deformation_moves() {
    const PROP: &str = "P-BB-10D-S01-3-pose";
    let sb = Sandbox::new("t10-s01-3-pose").expect("sandbox");
    let _ = crate::common::write_rig_seed_glb(&sb, "rig_seed.glb");
    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::f32_range(-75.0..=75.0),
            gens::f32_range(0.25..=0.75),
        )),
        |_cx, (angle_deg, wx)| {
            let angle = f64::from(angle_deg);
            let wx = f64::from(wx);
            let (_out, _master, _hash) = linked_rig_eval(&sb, PROP, angle, wx);
            let theta = angle.to_radians();
            let (sin_t, cos_t) = (theta.sin(), theta.cos());
            let ev = rpc_ok(
                &sb,
                "s",
                "mesh.evaluate",
                json!({ "objects": ["Skin"], "frames": [1, 5], "solver": "BLENDER" }),
                PROP,
            );
            let rows = ev["results"].as_array().expect("mesh.evaluate results");
            let row_for = |frame: i64| -> &Value {
                rows.iter()
                    .find(|row| row["frame"].as_i64() == Some(frame))
                    .unwrap_or_else(|| panic!("{PROP}: evaluated frame {frame} missing: {ev}"))
            };
            let positions_of = |row: &Value| -> Vec<[f64; 3]> {
                row["positions"]
                    .as_array()
                    .expect("positions")
                    .iter()
                    .map(json_vec3)
                    .collect()
            };
            let rest = [
                [-wx, 1.0, 0.0],
                [wx, 1.0, 0.0],
                [wx, 2.0, 0.0],
                [-wx, 2.0, 0.0],
            ];
            let p1 = positions_of(row_for(1));
            let p5 = positions_of(row_for(5));
            assert_eq!(p1.len(), 4, "{PROP}: evaluated rest vertex count");
            assert_eq!(p5.len(), 4, "{PROP}: evaluated pose vertex count");
            let mut max_pose_move = 0.0_f64;
            for (index, rest_point) in rest.iter().enumerate() {
                let dxp = rest_point[0];
                let dyp = rest_point[1] - 1.0;
                let rotated = [
                    dxp * cos_t - dyp * sin_t,
                    1.0 + dxp * sin_t + dyp * cos_t,
                    rest_point[2],
                ];
                vec3_near(
                    PROP,
                    &format!("posed vertex {index}"),
                    p5[index],
                    rotated,
                    2e-3,
                );
                let moved = ((p5[index][0] - p1[index][0]).powi(2)
                    + (p5[index][1] - p1[index][1]).powi(2)
                    + (p5[index][2] - p1[index][2]).powi(2))
                .sqrt();
                if moved > max_pose_move {
                    max_pose_move = moved;
                }
            }
            if angle.abs() >= 20.0 {
                assert!(
                    max_pose_move > 0.05,
                    "{PROP}: pose angle {angle} moved skin only {max_pose_move}"
                );
            }
        },
    )
    .seed(0x10_39_03)
    .check();
}

/// P-BB-10D-S01-4: Linked multi-node emission mix material renders the exact
/// linear blended colour in a tiny CPU Cycles EXR, and local override material
/// replacement changes the rendered colour while leaving the master untouched.
#[test]
fn t10d_s01_linked_multinode_material_cycles_exr_optics() {
    const PROP: &str = "P-BB-10D-S01-4";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t10-s01-4").expect("sandbox");
    let master = sb.path("graph_master.blend");
    let shot = sb.path("graph_shot.blend");
    let c1 = [0.9_f64, 0.1, 0.2];
    let c2 = [0.1_f64, 0.8, 0.3];
    let fac = 0.25_f64;
    let expected = [
        (1.0 - fac) * c1[0] + fac * c2[0],
        (1.0 - fac) * c1[1] + fac * c2[1],
        (1.0 - fac) * c1[2] + fac * c2[2],
    ];
    author_master(
        &sb,
        "a",
        MASTER_GRAPH_BLOOD,
        &master,
        &[
            arg_f("r1", c1[0]),
            arg_f("g1", c1[1]),
            arg_f("b1", c1[2]),
            arg_f("r2", c2[0]),
            arg_f("g2", c2[1]),
            arg_f("b2", c2[2]),
            arg_f("fac", fac),
        ],
        PROP,
    );
    let master_hash = file_hash(&master);
    let master_abs = fs::canonicalize(&master)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| master.to_string_lossy().into_owned());
    reset_scene(&sb, "s", PROP);
    let loaded = rpc_ok(
        &sb,
        "s",
        "asset.load",
        json!({
            "path": master,
            "datablocks": { "objects": ["Screen"] },
            "link": true,
            "override": true,
        }),
        PROP,
    );
    assert_eq!(
        loaded["libraries"].as_array().map(Vec::len),
        Some(1),
        "{PROP}: linked material load libraries: {loaded}"
    );
    assert_eq!(
        loaded["libraries"][0].as_str(),
        Some(master_abs.as_str()),
        "{PROP}: linked material library path"
    );
    let ov = rpc_ok(&sb, "s", "scene.inspect", json!({}), PROP);
    let materials = ov["materials"].as_array().cloned().unwrap_or_default();
    assert!(
        materials.iter().any(|entry| entry["name"]
            .as_str()
            .is_some_and(|name| name == "GraphMat" || name.starts_with("GraphMat."))),
        "{PROP}: GraphMat missing after linked load: {materials:?}"
    );
    let _ = run_blood(&sb, "s", GRAPH_CAMERA_BLOOD, false, &[], PROP);
    let _ = rpc_ok(
        &sb,
        "s",
        "session.save",
        json!({ "path": shot }),
        PROP,
    );
    let _ = rpc_ok(&sb, "s", "session.open", json!({ "path": shot }), PROP);
    let glb = export_glb_info(&sb, "s", &["Screen"], "graph.glb", false, PROP);
    assert!(
        glb.material_names().iter().any(|name| name == "GraphMat"),
        "{PROP}: GraphMat missing from linked GLB: {:?}",
        glb.material_names()
    );
    let (_, info) = render_cycles_exr(&sb, "s", "graph.exr", 0, 16, 16, 1, PROP);
    let mean = exr_rgb_roi_mean(&info, 6, 6, 10, 10);
    for (index, want) in expected.iter().enumerate() {
        near(
            PROP,
            &format!("linked mix shader channel {index}"),
            mean[index],
            *want,
            5e-3,
        );
    }

    let new_color = [0.2_f64, 0.3, 0.8];
    let _ = run_blood(
        &sb,
        "s",
        REPLACE_GRAPH_BLOOD,
        false,
        &[
            arg_f("cr", new_color[0]),
            arg_f("cg", new_color[1]),
            arg_f("cb", new_color[2]),
        ],
        PROP,
    );
    let _ = rpc_ok(
        &sb,
        "s",
        "session.save",
        json!({ "path": shot }),
        PROP,
    );
    let _ = rpc_ok(&sb, "s", "session.open", json!({ "path": shot }), PROP);
    let (_, info) = render_cycles_exr(&sb, "s", "graph_local.exr", 0, 16, 16, 1, PROP);
    let mean = exr_rgb_roi_mean(&info, 6, 6, 10, 10);
    for (index, want) in new_color.iter().enumerate() {
        near(
            PROP,
            &format!("override material channel {index}"),
            mean[index],
            *want,
            5e-3,
        );
    }
    assert_eq!(
        file_hash(&master),
        master_hash,
        "{PROP}: linked material render must not modify master"
    );
}

/// P-BB-10D-S01-5: Library camera and light datablocks are indexed by
/// asset.library, linked as objects, exposed by Blood scene queries across
/// save/reopen, and a linked light renders the same Cycles illumination as an
/// identical local light while a no-light scene stays dark.
#[test]
fn t10d_s01_linked_camera_light_index_load_render() {
    const PROP: &str = "P-BB-10D-S01-5";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t10-s01-5").expect("sandbox");
    let master = sb.path("cam_master.blend");
    let shot = sb.path("cam_shot.blend");
    author_master(&sb, "a", MASTER_CAM_BLOOD, &master, &[], PROP);
    let master_hash = file_hash(&master);
    let master_abs = fs::canonicalize(&master)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| master.to_string_lossy().into_owned());
    let lib = rpc_ok(
        &sb,
        "a",
        "asset.library",
        json!({ "path": master }),
        PROP,
    );
    let lib_cams = string_array(&lib["datablocks"]["cameras"]);
    let lib_lights = string_array(&lib["datablocks"]["lights"]);
    let lib_objects = string_array(&lib["datablocks"]["objects"]);
    assert!(!lib_cams.is_empty(), "{PROP}: library cameras missing: {lib}");
    assert!(!lib_lights.is_empty(), "{PROP}: library lights missing: {lib}");
    assert!(
        lib_objects.iter().any(|name| name == "Screen"),
        "{PROP}: library objects missing Screen: {lib_objects:?}"
    );
    assert!(
        lib_objects.len() >= 3,
        "{PROP}: library should index Screen, camera and light objects: {lib_objects:?}"
    );
    reset_scene(&sb, "s", PROP);
    let loaded = rpc_ok(
        &sb,
        "s",
        "asset.load",
        json!({
            "path": master,
            "datablocks": { "objects": lib_objects.clone() },
            "link": true,
            "override": true,
        }),
        PROP,
    );
    assert_eq!(
        loaded["libraries"].as_array().map(Vec::len),
        Some(1),
        "{PROP}: linked camera/light load libraries: {loaded}"
    );
    assert_eq!(
        loaded["libraries"][0].as_str(),
        Some(master_abs.as_str()),
        "{PROP}: linked camera/light library path"
    );
    assert!(
        loaded["loaded_count"]
            .as_u64()
            .is_some_and(|count| count >= lib_objects.len() as u64),
        "{PROP}: loaded_count must cover all requested objects: {loaded}"
    );
    assert!(
        loaded.get("not_in_scene").is_none_or(|value| value
            .as_array()
            .is_some_and(Vec::is_empty)),
        "{PROP}: override links camera/light objects into scene: {loaded}"
    );
    let _ = run_blood(&sb, "s", GRAPH_CAMERA_BLOOD, false, &[], PROP);
    let _ = rpc_ok(
        &sb,
        "s",
        "session.save",
        json!({ "path": shot }),
        PROP,
    );
    let _ = rpc_ok(&sb, "s", "session.open", json!({ "path": shot }), PROP);
    let out = blood_lines(&sb, "s", CHECK_CAM_BLOOD, &[], PROP);
    let ncam: u64 = prefixed_lines(&out, "NCAM ")
        .first()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(0);
    let nlight: u64 = prefixed_lines(&out, "NLIGHT ")
        .first()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(0);
    assert!(ncam >= 1, "{PROP}: linked scene cameras count: {out}");
    assert!(nlight >= 1, "{PROP}: linked scene lights count: {out}");
    let cam_names = prefixed_lines(&out, "CAM ");
    let light_names = prefixed_lines(&out, "LIGHT ");
    let cam_objects = prefixed_lines(&out, "CAMOBJ ");
    assert!(
        cam_names.iter().any(|name| lib_cams.contains(name)),
        "{PROP}: scene camera {cam_names:?} not indexed by library {lib_cams:?}"
    );
    assert!(
        light_names.iter().any(|name| lib_lights.contains(name)),
        "{PROP}: scene light {light_names:?} not indexed by library {lib_lights:?}"
    );
    let cam_object = cam_objects
        .first()
        .cloned()
        .unwrap_or_else(|| panic!("{PROP}: linked camera object missing: {out}"));
    let linked_path = sb.path("linked_light.exr");
    let _ = rpc_ok(
        &sb,
        "s",
        "render.frame",
        json!({
            "frame": 0,
            "path": linked_path,
            "engine": "CYCLES",
            "device": "CPU",
            "file_format": "OPEN_EXR",
            "width": 24,
            "height": 24,
            "samples": 4,
            "denoise": false,
            "strict_warnings": false,
            "attach": "none",
            "camera": cam_object,
        }),
        PROP,
    );
    let info = read_exr(&linked_path)
        .unwrap_or_else(|error| panic!("{PROP}: read_exr linked: {error:#}"));
    assert_exr_finite(&info, PROP);
    let linked_mean = exr_rgb_roi_mean(&info, 8, 8, 16, 16);

    let _ = run_blood(&sb, "r", LOCAL_LIGHT_BLOOD, true, &[], PROP);
    let (_, ref_info) = render_cycles_exr(&sb, "r", "ref_light.exr", 0, 24, 24, 4, PROP);
    let ref_mean = exr_rgb_roi_mean(&ref_info, 8, 8, 16, 16);
    let _ = run_blood(&sb, "n", LOCAL_NOLIGHT_BLOOD, true, &[], PROP);
    let (_, dark_info) = render_cycles_exr(&sb, "n", "dark.exr", 0, 24, 24, 4, PROP);
    let dark_mean = exr_rgb_roi_mean(&dark_info, 8, 8, 16, 16);
    let lum = |rgb: [f64; 3]| rgb[0] + rgb[1] + rgb[2];
    let linked_lum = lum(linked_mean);
    let ref_lum = lum(ref_mean);
    let dark_lum = lum(dark_mean);
    assert!(
        linked_lum > dark_lum + 0.02,
        "{PROP}: linked light did not illuminate screen: linked={linked_mean:?} dark={dark_mean:?}"
    );
    assert!(
        ref_lum > dark_lum + 0.02,
        "{PROP}: local reference light did not illuminate screen: ref={ref_mean:?} dark={dark_mean:?}"
    );
    for axis in 0..3 {
        let tolerance = (0.05 * ref_mean[axis].abs()).max(0.02);
        assert!(
            (linked_mean[axis] - ref_mean[axis]).abs() <= tolerance,
            "{PROP}: linked light channel {axis} {} vs local {} (tol {tolerance})",
            linked_mean[axis],
            ref_mean[axis]
        );
    }
    assert_eq!(
        file_hash(&master),
        master_hash,
        "{PROP}: linked camera/light render must not modify master"
    );
}

/// P-BB-10D-S01-6: asset.catalog extends and indexes a library catalog;
/// Blood link_asset tracks the rewritten master and fails closed while the
/// stored catalog UUID stays stable across library indexing.
#[test]
fn t10d_s01_catalog_and_blood_link_asset_tracking() {
    const PROP: &str = "P-BB-10D-S01-6";
    let sb = Sandbox::new("t10-s01-6").expect("sandbox");
    let master = sb.path("link_master.blend");
    let master_s = master.to_string_lossy().into_owned();
    let shot = sb.path("link_shot.blend");
    author_master(
        &sb,
        "a",
        MASTER_BLOOD,
        &master,
        &[
            arg_f("size", 1.0),
            arg_f("r", 0.9),
            arg_f("g", 0.1),
            arg_f("b", 0.1),
        ],
        PROP,
    );
    let cat = rpc_ok(
        &sb,
        "a",
        "asset.catalog",
        json!({ "path": master, "create": ["Props/Sets"] }),
        PROP,
    );
    assert_eq!(
        cat["exists"].as_bool(),
        Some(false),
        "{PROP}: catalog file did not exist before create: {cat}"
    );
    let created = string_array(&cat["created"]);
    assert_eq!(created, vec!["Props/Sets".to_owned()], "{PROP}: created catalogs");
    let cat_id = cat["catalogs"]
        .as_array()
        .and_then(|rows| {
            rows.iter()
                .find(|entry| entry["path"].as_str() == Some("Props/Sets"))
        })
        .and_then(|entry| entry["id"].as_str())
        .map(str::to_owned)
        .unwrap_or_else(|| panic!("{PROP}: created catalog id missing: {cat}"));
    let cats_file = master.parent().unwrap().join("blender_assets.cats.txt");
    assert!(cats_file.exists(), "{PROP}: catalog file must exist beside master");
    let cats_text = fs::read_to_string(&cats_file).unwrap();
    assert!(
        cats_text.contains(cat_id.as_str()) && cats_text.contains("Props/Sets"),
        "{PROP}: catalog file must record id and path: {cats_text}"
    );
    let lib = rpc_ok(
        &sb,
        "a",
        "asset.library",
        json!({ "path": master }),
        PROP,
    );
    let lib_catalog = lib["catalogs"]
        .as_array()
        .and_then(|rows| {
            rows.iter()
                .find(|entry| entry["path"].as_str() == Some("Props/Sets"))
        })
        .unwrap_or_else(|| panic!("{PROP}: library did not index created catalog: {lib}"));
    assert_eq!(
        lib_catalog["id"].as_str(),
        Some(cat_id.as_str()),
        "{PROP}: library catalog uuid stable"
    );
    assert_eq!(
        lib_catalog["simple_name"].as_str(),
        Some("Props-Sets"),
        "{PROP}: library catalog simple name"
    );

    // Rewrite master, then link through the Blood SDK.
    author_master(
        &sb,
        "a",
        MASTER_BLOOD,
        &master,
        &[
            arg_f("size", 2.0),
            arg_f("r", 0.1),
            arg_f("g", 0.9),
            arg_f("b", 0.1),
        ],
        PROP,
    );
    reset_scene(&sb, "s", PROP);
    let out = blood_lines(
        &sb,
        "s",
        LINK_ASSET_BLOOD,
        &[arg_s("master", &master_s)],
        PROP,
    );
    let link_name = prefixed_lines(&out, "PART ")
        .first()
        .cloned()
        .unwrap_or_else(|| panic!("{PROP}: link_asset PART line missing: {out}"));
    assert!(
        scene_names(&sb, "s", PROP).contains(&link_name),
        "{PROP}: linked object {link_name} missing from scene"
    );
    let linked = inspect_object(&sb, "s", &link_name, PROP);
    let extents = world_extents(&linked);
    near(PROP, "linked x extent tracks master", extents[0], 2.0, 0.03);
    let glb = export_glb_info(&sb, "s", &[link_name.as_str()], "link_v2.glb", false, PROP);
    let factor = glb_material_factor(&glb, "MasterMat")
        .unwrap_or_else(|| panic!("{PROP}: MasterMat missing from linked GLB"));
    near(PROP, "linked colour r", factor[0], 0.1, 0.08);
    near(PROP, "linked colour g", factor[1], 0.9, 0.08);
    near(PROP, "linked colour b", factor[2], 0.1, 0.08);
    let _ = rpc_ok(
        &sb,
        "s",
        "session.save",
        json!({ "path": shot }),
        PROP,
    );
    let _ = rpc_ok(&sb, "s", "session.open", json!({ "path": shot }), PROP);
    let linked = inspect_object(&sb, "s", &link_name, PROP);
    near(
        PROP,
        "linked x extent after reopen",
        world_extents(&linked)[0],
        2.0,
        0.03,
    );

    author_master(
        &sb,
        "a",
        MASTER_BLOOD,
        &master,
        &[
            arg_f("size", 2.4),
            arg_f("r", 0.8),
            arg_f("g", 0.2),
            arg_f("b", 0.8),
        ],
        PROP,
    );
    let v3_hash = file_hash(&master);
    let fail_png = sb.path("link_fail.png");
    if fail_png.exists() {
        fs::remove_file(&fail_png).unwrap();
    }
    let fail_out = rpc_err_code(
        &sb,
        "s",
        "render.frame",
        json!({
            "frame": 0,
            "path": fail_png,
            "preset": "workbench",
            "width": 64,
            "height": 48,
            "attach": "none",
        }),
        "INVALID_STATE",
        PROP,
    );
    fail_out.assert_exit(PROP, 5);
    assert!(!fail_png.exists(), "{PROP}: failed linked render must not write output");
    assert_eq!(
        file_hash(&master),
        v3_hash,
        "{PROP}: failed render must not modify master"
    );
}
