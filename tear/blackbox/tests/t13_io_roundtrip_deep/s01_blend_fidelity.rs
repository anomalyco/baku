//! T13 deep track: `.blend` save/reopen full fidelity, double-roundtrip
//! idempotence, gzip input, parametric PBT, Cycles EXR parity, linked library
//! references and the isolated save-copy live-engine path-remap check.
//!
//! Properties: P-BB-13D-S01-1 .. P-BB-13D-S01-6.

use crate::common::{
    arg_b, arg_f, arg_s, arg_u, assert_closed_inspect, assert_exr_finite, blood_stdout, dmat4_near,
    dist3, exr_channel, exr_rgb_mean, find_bone, find_object, frame_row, inspect_mesh,
    inspect_object, json_mat4_row_major, json_num, json_vec3, local_trs_dmat4, near,
    render_cycles_exr, rpc_ok, run_blood, scene_names, vec3_near, world_aabb_dmat4, write_rgba_png, write_rig_seed_glb,
};
use ba_tear_bb::oracles::{BlendInfo, ExrInfo, read_blend};
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use flate2::Compression;
use flate2::write::GzEncoder;
use serde_json::{Value, json};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use tear_pbt::prelude::*;

const RICH_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    s.render_engine("CYCLES")?
    s.frame_range(0i32, 10i32)?
    s.fps(24u32)?

    let red = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35))?
    let graph = s.material("Graph", baku.pbr(0.2, 0.5, 0.8, 0.4, 0.25))?
    let g = graph.graph()
    let bsdf = g.bsdf()
    let ramp = g.color_ramp([
        baku.RampStop { pos: 0.2, color: [1.0, 0.1, 0.0, 1.0] },
        baku.RampStop { pos: 0.8, color: [0.0, 0.4, 1.0, 1.0] }
    ])?
    let _ = bsdf.input("Base Color", ramp, "Color")?
    let noise = g.noise(4.0, 2.0, 0.5)?
    let bump = g.bump(0.3, 0.1)?
    let _ = bump.input("Height", noise, "Fac")?
    let _ = bsdf.input("Normal", bump, "Normal")?
    let im = s.image_from_rgba8("Packed", 2u32, 2u32, [
        255u8, 0u8, 0u8, 255u8,
        0u8, 255u8, 0u8, 255u8,
        0u8, 0u8, 255u8, 255u8,
        255u8, 255u8, 0u8, 255u8
    ], baku.ColorSpace {})?
    im.pack()?
    let _ = graph.map_image(2u32, im, 1.0)?

    let box = s.box("Box", 2.0, 2.0, 2.0)?
    box = box.at(0.5, 0.0, 1.0)?
    box = box.rot(0.2, 0.1, 0.3)?
    box = box.scale(1.0, 1.5, 1.0)?
    box = box.smooth(35.0)?
    box = box.mat(red)?
    box = box.set_material_slot(1u32, graph)?
    box = box.uv_add("UV1")?
    box = box.uv_add("UV2")?
    box = box.uv_set_active("UV1")?
    box = box.uv_set_active_render("UV2")?
    box = box.attr_add("Col", baku.Domain.Point, baku.AttrKind.FloatColor)?
    box = box.attr_set_colors("Col", baku.Domain.Point, [
        1.0, 0.0, 0.0, 1.0,
        0.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 1.0,
        1.0, 1.0, 0.0, 1.0,
        0.5, 0.25, 0.75, 1.0,
        0.2, 0.3, 0.4, 1.0,
        0.9, 0.8, 0.7, 1.0,
        0.1, 0.2, 0.3, 1.0
    ])?
    box = box.attribute("Weight", baku.Domain.Point, 1u32, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])?
    box = box.vertex_group("RigWeights", [1.0, 0.75, 0.5, 0.25, 1.0, 0.75, 0.5, 0.25])?
    let sk = box.shape_key("Smile", [
        0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0,
        0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0
    ])?
    let _ = sk.set(0.35)?
    let _ = sk.key(0u32, 0.35)?
    let _ = sk.key(10u32, 0.70)?
    box = box.add_modifier("Bevel", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: 0.05, count: 2u32 })?
    box = box.add_modifier("Subsurf", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    box = box.add_modifier("Solidify", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: 0.02 })?
    box = box.key_loc(0u32, 0.5, 0.0, 1.0)?
    box = box.key_loc(10u32, 1.5, 0.0, 1.0)?
    box = box.key_rot(0u32, 0.2, 0.1, 0.3)?
    box = box.interp(1u32, baku.Interp.Bezier)?
    box = box.interp(2u32, baku.Interp.Step)?
    let _ = box

    let child = s.box("Child", 0.5, 0.5, 0.5)?
    child = child.at(1.0, 0.0, 0.0)?
    child = child.on(box)?
    child = child.constraint(baku.ConstraintKind.TrackTo, box, 0.5)?
    let _ = child

    let ball = s.sphere("Ball", 1.0, 16u32)?
    let _ = ball.flat()?

    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.25 },
        baku.BoneDef { name: "Mid", parent: 0i32, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: -0.15 },
        baku.BoneDef { name: "Tip", parent: 1i32, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.1 }
    ])?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 5.0], ["Root"],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.70710678, 0.70710678], [])?
    s.armature_set_bone_pose(rig, "Mid", 0u32, [0.258819, 0.0, 0.0, 0.9659258])?
    let ik_target = s.box("IKTarget", 0.1, 0.1, 0.1)?
    ik_target = ik_target.at(0.6, 2.0, 0.0)?
    let _ = ik_target
    let ik_pole = s.box("IKPole", 0.1, 0.1, 0.1)?
    ik_pole = ik_pole.at(1.0, 1.0, 0.0)?
    let _ = ik_pole
    rig.add_ik_pole("Tip", ik_target, ik_pole, 0.0, 3u32, 150u32)?

    let _ = s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0).color(1.0, 0.5, 0.25))?
    let _ = s.light(baku.sun(3.0, 0.087).color(1.0, 1.0, 1.0))?
    let _ = s.light(baku.spot(800.0, 0.6, 0.25).at(-2.0, -1.0, 3.0).look_at(0.0, 0.0, 0.0))?
    let _ = s.light(baku.area(200.0, 2.0).at(0.0, 2.0, 2.0).look_at(0.0, 0.0, 0.0))?

    let cam = s.add_camera("Cam", baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5).dof(4.0, 2.8))?
    cam = cam.shift(0.1, -0.05)?
    let _ = cam.activate()?
    s.camera_ex(baku.CameraEx {
        projection: 0u32,
        sensor_fit: 1u32,
        sensor_x_mm: 36.0,
        sensor_y_mm: 24.0,
        shift_x: 0.1,
        shift_y: -0.05,
        ortho_scale: 6.0,
        near: 0.1,
        far: 200.0,
        blades: 7u32,
        blade_rotation: 0.0,
        aperture_ratio: 1.0
    })?
    s.world_fog(baku.WorldFog { density: 0.02, anisotropy: 0.3 })?
    s.world_sky(baku.WorldSky { elevation: 0.4, rotation: 0.2, strength: 1.2 })?
    s.color_config(baku.ColorConfig { view_transform: "AgX", exposure: 0.2, gamma: 1.1 })?
}
"#;

const RICH_VERIFY_SCRIPT: &str = r#"use baku;
priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt, std.sys.Stdio } fails { baku.BaError } {
    let box = s.object("Box")?
    let uvs = box.uv_layers()?
    for name in uvs {
        say("uv=${name}")
    }
    let attrs = box.attributes()?
    for name in attrs {
        say("attr=${name}")
    }
    let all_attrs = box.attr_names()?
    for name in all_attrs {
        say("attr=${name}")
    }
    let col = box.attr_read_colors("Col")?
    for v in col {
        say("col=${v}")
    }
    let sks = box.shape_keys()?
    for name in sks {
        say("sk=${name}")
    }
    let mods = box.modifiers()?
    for name in mods {
        say("mod=${name}")
    }
    let slots = box.material_slots()?
    let slot_count = slots.len()
    say("slots=${slot_count}")
    let md = box.read_mesh()?
    let p_len = md.positions.len()
    let uv_len = md.uvs.len()
    let fo_len = md.face_offsets.len()
    let cp_len = md.corner_points.len()
    let ff_len = md.face_flat.len()
    let se_len = md.sharp_edges.len()
    say("verts=${p_len}")
    say("uvs=${uv_len}")
    say("face_offsets=${fo_len}")
    say("corners=${cp_len}")
    say("face_flat=${ff_len}")
    say("sharp=${se_len}")
    let rig = s.object("Rig")?
    let bones = rig.bones()?
    for b in bones {
        say("bone=${b}")
    }
    let tip = rig.bone("Tip", 1.0)?
    say("tipmat=${tip[0]}")
    say("tipmat=${tip[1]}")
    say("tipmat=${tip[2]}")
    say("tipmat=${tip[3]}")
    say("tipmat=${tip[4]}")
    say("tipmat=${tip[5]}")
    say("tipmat=${tip[6]}")
    say("tipmat=${tip[7]}")
    say("tipmat=${tip[8]}")
    say("tipmat=${tip[9]}")
    say("tipmat=${tip[10]}")
    say("tipmat=${tip[11]}")
}
"#;

const PARAM_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let dx = baku.arg_f32("dx", 1.0)
    let dy = baku.arg_f32("dy", 1.0)
    let dz = baku.arg_f32("dz", 1.0)
    let px = baku.arg_f32("px", 0.0)
    let py = baku.arg_f32("py", 0.0)
    let pz = baku.arg_f32("pz", 0.0)
    let rx = baku.arg_f32("rx", 0.0)
    let ry = baku.arg_f32("ry", 0.0)
    let rz = baku.arg_f32("rz", 0.0)
    let metal = baku.arg_f32("metal", 0.2)
    let rough = baku.arg_f32("rough", 0.4)
    let le = baku.arg_f32("le", 200.0)
    let clens = baku.arg_f32("clens", 50.0)
    let f0 = baku.arg_u32("f0", 0u32)
    let f1 = baku.arg_u32("f1", 4u32)
    let use_tri = baku.arg_bool("use_tri", false)
    let m = s.material("M", baku.pbr(0.8, 0.2, 0.1, metal, rough))?
    let o = s.box("Case", dx, dy, dz)?
    o = o.at(px, py, pz)?
    o = o.rot(rx, ry, rz)?
    o = o.key_loc(f0, px, py, pz)?
    o = o.key_loc(f1, px + dx, py, pz)?
    o = o.key_rot(f0, rx, ry, rz)?
    o = o.key_scale(f0, 1.0, 1.0, 1.0)?
    o = o.mat(m)?
    let _ = o
    s.frame(f0)?
    if use_tri {
        let tri = s.mesh("Tri", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
        let _ = tri
    }
    let _ = s.light(baku.point(le, 0.1).at(2.0, -2.0, 3.0))?
    let cam = s.add_camera("C", baku.camera(clens).at(3.0, -3.0, 2.0).look_at(0.0, 0.0, 0.0))?
    let _ = cam.activate()?
}
"#;

const PARAM_VERIFY_SCRIPT: &str = r#"use baku;
priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let m = s.find_material("M")?
    let rough = m.get_roughness()?
    let metal = m.get_metallic()?
    say("rough=${rough}")
    say("metal=${metal}")
    let c = s.camera("C")?
    let lens = c.get_lens()?
    say("lens=${lens}")
    let ls = s.lights()?
    for l in ls {
        let e = l.get_energy()?
        say("energy=${e}")
    }
}
"#;

const OPTIC_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(0i32, 4i32)?
    let look = s.material("Look", baku.pbr(0.5, 0.2, 0.1, 0.0, 0.4))?
    let g = look.graph()
    let bsdf = g.bsdf()
    let ramp = g.color_ramp([
        baku.RampStop { pos: 0.2, color: [1.0, 0.1, 0.0, 1.0] },
        baku.RampStop { pos: 0.8, color: [0.0, 0.4, 1.0, 1.0] }
    ])?
    let _ = bsdf.input("Base Color", ramp, "Color")?
    let noise = g.noise(4.0, 2.0, 0.5)?
    let bump = g.bump(0.3, 0.1)?
    let _ = bump.input("Height", noise, "Fac")?
    let _ = bsdf.input("Normal", bump, "Normal")?
    let im = s.image_from_rgba8("Packed", 2u32, 2u32, [
        255u8, 0u8, 0u8, 255u8,
        0u8, 255u8, 0u8, 255u8,
        0u8, 0u8, 255u8, 255u8,
        255u8, 255u8, 0u8, 255u8
    ], baku.ColorSpace {})?
    im.pack()?
    let _ = look.map_image(2u32, im, 1.0)?
    let target = s.box("Target", 1.0, 1.0, 1.0)?
    let _ = target.mat(look)?
    let ground = s.plane("Ground", 4.0, 4.0)?
    let _ = ground.at(0.0, 0.0, -0.6)?
    let _ = s.light(baku.point(200.0, 0.1).at(2.0, -2.0, 3.0).color(1.0, 0.0, 0.0))?
    let _ = s.light(baku.sun(2.0, 0.087).color(1.0, 1.0, 1.0))?
    let _ = s.light(baku.spot(300.0, 0.5, 0.25).at(-2.0, -1.0, 3.0).look_at(0.0, 0.0, 0.0))?
    let _ = s.light(baku.area(150.0, 1.5).at(0.0, 2.0, 2.0).look_at(0.0, 0.0, 0.0))?
    let cam = s.add_camera("Cam", baku.camera(35.0).at(3.0, -3.0, 2.0).look_at(0.0, 0.0, 0.5).dof(5.0, 4.0))?
    cam = cam.shift(0.1, 0.0)?
    let _ = cam.activate()?
    s.world_sky(baku.WorldSky { elevation: 0.3, strength: 0.8 })?
}
"#;

const LINK_SOURCE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let path = baku.arg_str("path", "source.blend")
    let m = s.material("SrcMat", baku.pbr(0.6, 0.3, 0.1, 0.2, 0.4))?
    let o = s.box("SourceBox", 1.0, 2.0, 3.0)?
    o = o.at(0.5, 0.25, -0.5)?
    o = o.mat(m)?
    let _ = o
    s.save_blend_current(path)?
}
"#;

const LINK_DST_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let src = baku.arg_str("src", "source.blend")
    let _ = s.link_asset(src, "SourceBox", false)?
    let m = s.material("LocalMat", baku.pbr(0.5, 0.5, 0.5, 0.0, 0.5))?
    let _ = s.box("LocalBox", 0.5, 0.5, 0.5)?.at(2.0, 0.0, 0.0)?.mat(m)?
}
"#;

const COPY_AUTHOR_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let orig = baku.arg_str("orig", "orig.blend")
    let tex = baku.arg_str("tex", "tex.png")
    s.save_blend_current(orig)?
    let im = s.image_load(tex, baku.ColorSpace {})?
    let m = s.material("Textured", baku.pbr(0.6, 0.4, 0.2, 0.0, 0.5))?
    let _ = m.map_image(0u32, im, 1.0)?
    let o = s.box("Box", 1.0, 1.0, 1.0)?
    let _ = o.mat(m)?
    s.save_blend_current(orig)?
}
"#;

const COPY_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let path = baku.arg_str("path", "sub/copy.blend")
    s.save_blend_ex(path, baku.SaveBlendOptions {
        relative_remap: true,
        autopack: false,
        compress: false,
        copy: true
    })?
}
"#;

fn check_blend(prop: &str, path: &Path, compressed: &str) -> BlendInfo {
    let info = read_blend(path)
        .unwrap_or_else(|e| panic!("{prop}: read_blend {}: {e:#}", path.display()));
    assert_eq!(
        info.compressed,
        compressed,
        "{prop}: {} compression mismatch: {:?}",
        path.display(),
        info.block_codes
    );
    assert!(info.version >= 500, "{prop}: blend version {} < 500", info.version);
    assert_eq!(info.pointer_size, 8, "{prop}: pointer_size {}", info.pointer_size);
    assert!(info.has_dna1, "{prop}: missing DNA1 in {}", path.display());
    assert!(info.has_endb, "{prop}: missing ENDB in {}", path.display());
    assert!(info.block_count > 0, "{prop}: empty block stream in {}", path.display());
    info
}

fn save_blend(sb: &Sandbox, session: &str, rel: &str, compress: bool, prop: &str) -> PathBuf {
    let path = sb.path(rel);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let saved = rpc_ok(
        sb,
        session,
        "session.save",
        json!({
            "path": path.to_string_lossy().into_owned(),
            "compress": compress,
            "copy": true
        }),
        prop,
    );
    let len = fs::metadata(&path)
        .unwrap_or_else(|e| panic!("{prop}: metadata {}: {e}", path.display()))
        .len();
    assert_eq!(
        saved["bytes"].as_u64(),
        Some(len),
        "{prop}: session.save bytes != file size {}: {saved}",
        path.display()
    );
    assert!(
        saved.get("problems").is_none(),
        "{prop}: session.save reported problems: {saved}"
    );
    path
}

fn open_blend(sb: &Sandbox, session: &str, path: &Path, prop: &str) -> Value {
    let opened = rpc_ok(
        sb,
        session,
        "session.open",
        json!({ "path": path.to_string_lossy().into_owned() }),
        prop,
    );
    match opened.get("warnings") {
        None => {}
        Some(Value::Array(items)) if items.is_empty() => {}
        Some(other) => panic!("{prop}: session.open {} warnings: {other}", path.display()),
    }
    opened
}

fn digest_of(sb: &Sandbox, session: &str, prop: &str) -> Value {
    let info = rpc_ok(sb, session, "session.info", json!({ "digest": true }), prop);
    let digest = info
        .get("digest")
        .unwrap_or_else(|| panic!("{prop}: session.info missing digest: {info}"))
        .clone();
    assert!(
        digest["scene"].is_string(),
        "{prop}: digest.scene missing: {digest}"
    );
    assert!(
        digest["cameras"].is_object(),
        "{prop}: digest.cameras missing: {digest}"
    );
    digest
}

fn assert_json_close(prop: &str, what: &str, before: &Value, after: &Value, tol: f64) {
    match (before, after) {
        (Value::Null, Value::Null) => {}
        (Value::Bool(a), Value::Bool(b)) => {
            assert_eq!(a, b, "{prop}: {what}: bool {a} != {b}");
        }
        (Value::Number(a), Value::Number(b)) => {
            let av = a.as_f64().unwrap_or(f64::NAN);
            let bv = b.as_f64().unwrap_or(f64::NAN);
            assert!(
                av.is_finite() && bv.is_finite() && (av - bv).abs() <= tol,
                "{prop}: {what}: number {av} != {bv} (tol {tol})"
            );
        }
        (Value::String(a), Value::String(b)) => {
            assert_eq!(a, b, "{prop}: {what}: string mismatch");
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(
                a.len(),
                b.len(),
                "{prop}: {what}: array length {} != {}",
                a.len(),
                b.len()
            );
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert_json_close(prop, &format!("{what}[{i}]"), x, y, tol);
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(
                a.len(),
                b.len(),
                "{prop}: {what}: object key count {} != {}",
                a.len(),
                b.len()
            );
            for (key, x) in a {
                let y = b
                    .get(key)
                    .unwrap_or_else(|| panic!("{prop}: {what}.{key} missing after"));
                assert_json_close(prop, &format!("{what}.{key}"), x, y, tol);
            }
        }
        _ => panic!("{prop}: {what}: JSON kind mismatch: before={before} after={after}"),
    }
}

fn session_filepath(info: &Value) -> String {
    [
        info["filepath"].as_str(),
        info["file"].as_str(),
        info["file"]["filepath"].as_str(),
        info["file"]["path"].as_str(),
    ]
    .into_iter()
    .flatten()
    .find(|s| !s.is_empty())
    .unwrap_or("")
    .to_owned()
}

fn prefixed_strings(stdout: &str, prefix: &str) -> Vec<String> {
    stdout
        .lines()
        .filter_map(|line| line.strip_prefix(prefix).map(|rest| rest.trim().to_owned()))
        .filter(|s| !s.is_empty())
        .collect()
}

fn prefixed_f64(prop: &str, stdout: &str, prefix: &str) -> Vec<f64> {
    prefixed_strings(stdout, prefix)
        .into_iter()
        .map(|s| {
            s.parse::<f64>()
                .unwrap_or_else(|e| panic!("{prop}: parse {prefix}{s}: {e}"))
        })
        .collect()
}

fn camera_data<'a>(scene: &'a Value, name: &str, prop: &str) -> &'a Value {
    let rows = scene["cameras"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: cameras not array: {scene}"));
    let row = rows
        .iter()
        .find(|r| r["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("{prop}: camera {name} missing: {rows:?}"));
    assert!(
        row.is_object(),
        "{prop}: camera {name} row not object: {rows:?}"
    );
    row
}

fn light_of_type<'a>(scene: &'a Value, kind: &str, prop: &str) -> &'a Value {
    let rows = scene["lights"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: lights not array: {scene}"));
    rows.iter()
        .find(|row| {
            row["type"]
                .as_str()
                .is_some_and(|t| t.eq_ignore_ascii_case(kind))
        })
        .unwrap_or_else(|| panic!("{prop}: light {kind} missing: {rows:?}"))
}

fn check_scene_optics(prop: &str, scene: &Value) {
    let cam = camera_data(scene, "Cam", prop);
    near(prop, "camera.lens", json_num(&cam["lens"]), 50.0, 1e-4);
    near(prop, "camera.sensor_width", json_num(&cam["sensor_width"]), 36.0, 1e-4);
    near(prop, "camera.shift_x", json_num(&cam["shift_x"]), 0.1, 1e-5);
    near(prop, "camera.shift_y", json_num(&cam["shift_y"]), -0.05, 1e-5);
    near(prop, "camera.clip_start", json_num(&cam["clip_start"]), 0.1, 1e-4);
    near(prop, "camera.clip_end", json_num(&cam["clip_end"]), 200.0, 1e-4);
    near(
        prop,
        "camera.dof.focus_distance",
        json_num(&cam["dof"]["focus_distance"]),
        4.0,
        1e-4,
    );
    near(
        prop,
        "camera.dof.aperture_fstop",
        json_num(&cam["dof"]["aperture_fstop"]),
        2.8,
        1e-4,
    );
    assert_eq!(
        cam["sensor_fit"].as_str(),
        Some("HORIZONTAL"),
        "{prop}: camera sensor_fit: {cam}"
    );
    let lights = scene["lights"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: lights not array: {scene}"));
    assert_eq!(lights.len(), 4, "{prop}: expected 4 lights: {lights:?}");
    let point = light_of_type(scene, "POINT", prop);
    near(prop, "point.energy", json_num(&point["energy"]), 500.0, 1e-3);
    near(
        prop,
        "point.shadow_soft_size",
        json_num(&point["shadow_soft_size"]),
        0.1,
        1e-3,
    );
    vec3_near(
        prop,
        "point.color",
        json_vec3(&point["color"]),
        [1.0, 0.5, 0.25],
        1e-3,
    );
    let sun = light_of_type(scene, "SUN", prop);
    near(prop, "sun.energy", json_num(&sun["energy"]), 3.0, 1e-3);
    near(prop, "sun.angle", json_num(&sun["angle"]), 0.087, 1e-3);
    let spot = light_of_type(scene, "SPOT", prop);
    near(prop, "spot.energy", json_num(&spot["energy"]), 800.0, 1e-3);
    near(prop, "spot.spot_size", json_num(&spot["spot_size"]), 0.6, 1e-3);
    near(prop, "spot.spot_blend", json_num(&spot["spot_blend"]), 0.25, 1e-3);
    let area = light_of_type(scene, "AREA", prop);
    near(prop, "area.energy", json_num(&area["energy"]), 200.0, 1e-3);
    near(prop, "area.size", json_num(&area["size"]), 2.0, 1e-3);
    let world = &scene["world"];
    assert!(world.is_object(), "{prop}: world missing: {scene}");
    assert!(
        world["name"].as_str().is_some_and(|s| !s.is_empty()),
        "{prop}: world name missing: {world}"
    );
    near(prop, "world.strength", json_num(&world["strength"]), 1.2, 1e-3);
    let vs = &scene["view_settings"];
    assert_eq!(
        vs["view_transform"].as_str(),
        Some("AgX"),
        "{prop}: view_transform: {vs}"
    );
    near(prop, "view_settings.exposure", json_num(&vs["exposure"]), 0.2, 1e-4);
    near(prop, "view_settings.gamma", json_num(&vs["gamma"]), 1.1, 1e-4);
}

fn check_box_state(prop: &str, box0: &Value, box6: &Value, child: &Value) {
    assert!(
        box0["parent"].is_null(),
        "{prop}: Box parent should be null: {}",
        box0["parent"]
    );
    let mods = box0["modifiers"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: modifiers not array: {box0}"));
    let mod_names: Vec<&str> = mods
        .iter()
        .map(|m| m["name"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(
        mod_names,
        vec!["Bevel", "Subsurf", "Solidify"],
        "{prop}: modifier order: {mods:?}"
    );
    for m in mods {
        assert!(
            m["type"].as_str().is_some_and(|t| !t.is_empty()),
            "{prop}: modifier missing type: {m}"
        );
    }
    assert_eq!(
        box0["materials"],
        json!(["Red", "Graph"]),
        "{prop}: material slot order: {}",
        box0["materials"]
    );
    let key_blocks = box0["key_blocks"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: key_blocks not array: {box0}"));
    assert_eq!(key_blocks.len(), 2, "{prop}: key_blocks: {key_blocks:?}");
    assert_eq!(
        key_blocks[0]["name"].as_str(),
        Some("Basis"),
        "{prop}: shape key basis name: {key_blocks:?}"
    );
    near(
        prop,
        "shape_key.basis_value@0",
        json_num(&key_blocks[0]["value"]),
        1.0,
        1e-4,
    );
    assert_eq!(
        key_blocks[1]["name"].as_str(),
        Some("Smile"),
        "{prop}: shape key name: {key_blocks:?}"
    );
    near(
        prop,
        "shape_key.value@0",
        json_num(&key_blocks[1]["value"]),
        0.35,
        1e-4,
    );
    let fcurves = box0["fcurves"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: fcurves not array: {box0}"));
    let loc_keys = fcurves
        .iter()
        .filter(|f| {
            f["data_path"]
                .as_str()
                .is_some_and(|p| p.contains("location"))
        })
        .map(|f| f["keyframe_count"].as_u64().unwrap_or(0))
        .max()
        .unwrap_or(0);
    assert!(loc_keys >= 2, "{prop}: location fcurves: {fcurves:?}");
    let rot_keys = fcurves
        .iter()
        .filter(|f| {
            f["data_path"]
                .as_str()
                .is_some_and(|p| p.contains("rotation"))
        })
        .map(|f| f["keyframe_count"].as_u64().unwrap_or(0))
        .max()
        .unwrap_or(0);
    assert!(rot_keys >= 1, "{prop}: rotation fcurves: {fcurves:?}");
    vec3_near(
        prop,
        "box0.location",
        json_vec3(&box0["transform"]["location"]),
        [0.5, 0.0, 1.0],
        2e-4,
    );
    vec3_near(
        prop,
        "box0.rotation",
        json_vec3(&box0["transform"]["rotation_euler"]),
        [0.2, 0.1, 0.3],
        2e-4,
    );
    vec3_near(
        prop,
        "box0.scale",
        json_vec3(&box0["transform"]["scale"]),
        [1.0, 1.5, 1.0],
        2e-4,
    );
    let world = json_mat4_row_major(prop, "box0.world_matrix", &box0["world_matrix"]);
    let expected = local_trs_dmat4([0.5, 0.0, 1.0], [0.2, 0.1, 0.3], [1.0, 1.5, 1.0]);
    dmat4_near(prop, "box0.world_matrix", &world, &expected, 3e-3);
    vec3_near(
        prop,
        "box6.rotation",
        json_vec3(&box6["transform"]["rotation_euler"]),
        [0.2, 0.1, 0.3],
        2e-4,
    );
    let loc6 = json_vec3(&box6["transform"]["location"]);
    assert!(
        (0.5..1.5).contains(&loc6[0]),
        "{prop}: box6.x not interpolated in (0.5,1.5): {loc6:?}"
    );
    near(prop, "box6.y", loc6[1], 0.0, 2e-4);
    near(prop, "box6.z", loc6[2], 1.0, 2e-4);
    assert_eq!(
        child["parent"].as_str(),
        Some("Box"),
        "{prop}: Child parent: {}",
        child["parent"]
    );
    let constraints = child["constraints"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: constraints not array: {child}"));
    let track = constraints
        .iter()
        .find(|c| {
            c["type"]
                .as_str()
                .is_some_and(|t| t.to_ascii_lowercase().contains("track"))
        })
        .unwrap_or_else(|| panic!("{prop}: TrackTo constraint missing: {constraints:?}"));
    assert_eq!(
        track["target"].as_str(),
        Some("Box"),
        "{prop}: constraint target: {track}"
    );
    near(
        prop,
        "constraint.influence",
        json_num(&track["influence"]),
        0.5,
        1e-4,
    );
}

fn check_rig_kinematics(prop: &str, rig: &Value) {
    let f0 = frame_row(rig, 0);
    let f1 = frame_row(rig, 1);
    let row0 = find_object(&f0["objects"], "Rig");
    let row1 = find_object(&f1["objects"], "Rig");
    for (frame, row) in [(0, row0), (1, row1)] {
        for name in ["Root", "Mid", "Tip"] {
            let bone = find_bone(row, name);
            let len = dist3(json_vec3(&bone["head"]), json_vec3(&bone["tail"]));
            near(prop, &format!("rig@{frame}.{name}.length"), len, 1.0, 3e-3);
        }
    }
    let tip = find_bone(row1, "Tip");
    let tail = json_vec3(&tip["tail"]);
    assert!(
        dist3(tail, [0.6, 2.0, 0.0]) < 0.05,
        "{prop}: IK Tip tail {tail:?} did not reach target [0.6, 2.0, 0.0]"
    );
}

fn check_mesh_and_validate(prop: &str, mesh: &Value, validate: &Value) {
    assert_closed_inspect(prop, "Box", mesh);
    assert_eq!(
        validate["ok"].as_bool(),
        Some(true),
        "{prop}: scene.validate not ok: {validate}"
    );
    assert_eq!(
        validate["error_count"].as_u64(),
        Some(0),
        "{prop}: scene.validate errors: {validate}"
    );
}

fn check_verify_stdout(prop: &str, stdout: &str) {
    let uvs = prefixed_strings(stdout, "uv=");
    let uv1 = uvs
        .iter()
        .position(|u| u == "UV1")
        .unwrap_or_else(|| panic!("{prop}: UV1 missing: {uvs:?}"));
    let uv2 = uvs
        .iter()
        .position(|u| u == "UV2")
        .unwrap_or_else(|| panic!("{prop}: UV2 missing: {uvs:?}"));
    assert!(uv1 < uv2, "{prop}: UV1 must precede UV2: {uvs:?}");
    let attrs = prefixed_strings(stdout, "attr=");
    assert!(
        attrs.iter().any(|a| a == "Col"),
        "{prop}: Col attribute missing: {attrs:?}"
    );
    assert!(
        attrs.iter().any(|a| a == "Weight"),
        "{prop}: Weight attribute missing: {attrs:?}"
    );
    let expected_col: [f64; 32] = [
        1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.5,
        0.25, 0.75, 1.0, 0.2, 0.3, 0.4, 1.0, 0.9, 0.8, 0.7, 1.0, 0.1, 0.2, 0.3, 1.0,
    ];
    let col = prefixed_f64(prop, stdout, "col=");
    assert_eq!(col.len(), expected_col.len(), "{prop}: color attr len: {col:?}");
    for (i, (got, want)) in col.iter().zip(expected_col).enumerate() {
        near(prop, &format!("Col[{i}]"), *got, want, 1e-4);
    }
    let sks = prefixed_strings(stdout, "sk=");
    assert_eq!(
        sks,
        vec!["Basis".to_owned(), "Smile".to_owned()],
        "{prop}: shape keys: {sks:?}"
    );
    let mods = prefixed_strings(stdout, "mod=");
    assert_eq!(
        mods,
        vec!["Bevel".to_owned(), "Subsurf".to_owned(), "Solidify".to_owned()],
        "{prop}: modifiers: {mods:?}"
    );
    let slots = prefixed_f64(prop, stdout, "slots=");
    assert_eq!(slots.len(), 1, "{prop}: slot count line missing: {stdout}");
    assert!(slots[0] >= 2.0, "{prop}: material slot count {}", slots[0]);
    let verts = prefixed_f64(prop, stdout, "verts=");
    near(
        prop,
        "base mesh positions len",
        verts.first().copied().unwrap_or(f64::NAN),
        24.0,
        0.0,
    );
    let md_uvs = prefixed_f64(prop, stdout, "uvs=");
    near(
        prop,
        "base mesh uvs len",
        md_uvs.first().copied().unwrap_or(f64::NAN),
        72.0,
        0.0,
    );
    let faces = prefixed_f64(prop, stdout, "face_offsets=");
    near(
        prop,
        "base mesh face_offsets len",
        faces.first().copied().unwrap_or(f64::NAN),
        13.0,
        0.0,
    );
    let corners = prefixed_f64(prop, stdout, "corners=");
    near(
        prop,
        "base mesh corners len",
        corners.first().copied().unwrap_or(f64::NAN),
        36.0,
        0.0,
    );
    let flat = prefixed_f64(prop, stdout, "face_flat=");
    near(
        prop,
        "base mesh face_flat len",
        flat.first().copied().unwrap_or(f64::NAN),
        12.0,
        0.0,
    );
    let bones = prefixed_strings(stdout, "bone=");
    assert_eq!(
        bones,
        vec!["Root".to_owned(), "Mid".to_owned(), "Tip".to_owned()],
        "{prop}: bones: {bones:?}"
    );
    let tipmat = prefixed_f64(prop, stdout, "tipmat=");
    assert_eq!(tipmat.len(), 12, "{prop}: Tip bone matrix len: {tipmat:?}");
    assert!(
        tipmat.iter().all(|v| v.is_finite()),
        "{prop}: non-finite Tip bone matrix: {tipmat:?}"
    );
}

fn check_optic_scene(prop: &str, scene: &Value) {
    let cam = camera_data(scene, "Cam", prop);
    near(prop, "camera.lens", json_num(&cam["lens"]), 35.0, 1e-4);
    near(prop, "camera.shift_x", json_num(&cam["shift_x"]), 0.1, 1e-5);
    near(
        prop,
        "camera.dof.focus_distance",
        json_num(&cam["dof"]["focus_distance"]),
        5.0,
        1e-4,
    );
    near(
        prop,
        "camera.dof.aperture_fstop",
        json_num(&cam["dof"]["aperture_fstop"]),
        4.0,
        1e-4,
    );
    let lights = scene["lights"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: lights not array: {scene}"));
    assert_eq!(lights.len(), 4, "{prop}: optic lights: {lights:?}");
    let point = light_of_type(scene, "POINT", prop);
    near(prop, "point.energy", json_num(&point["energy"]), 200.0, 1e-3);
    vec3_near(
        prop,
        "point.color",
        json_vec3(&point["color"]),
        [1.0, 0.0, 0.0],
        1e-3,
    );
    let sun = light_of_type(scene, "SUN", prop);
    near(prop, "sun.energy", json_num(&sun["energy"]), 2.0, 1e-3);
    near(prop, "sun.angle", json_num(&sun["angle"]), 0.087, 1e-3);
    let spot = light_of_type(scene, "SPOT", prop);
    near(prop, "spot.energy", json_num(&spot["energy"]), 300.0, 1e-3);
    near(prop, "spot.spot_size", json_num(&spot["spot_size"]), 0.5, 1e-3);
    near(prop, "spot.spot_blend", json_num(&spot["spot_blend"]), 0.25, 1e-3);
    let area = light_of_type(scene, "AREA", prop);
    near(prop, "area.energy", json_num(&area["energy"]), 150.0, 1e-3);
    near(prop, "area.size", json_num(&area["size"]), 1.5, 1e-3);
    let world = &scene["world"];
    assert!(world.is_object(), "{prop}: world missing: {scene}");
    near(prop, "world.strength", json_num(&world["strength"]), 0.8, 1e-3);
}

fn check_exr_shape_and_nonblack(prop: &str, info: &ExrInfo) {
    assert_eq!(info.width, 16, "{prop}: EXR width {}", info.width);
    assert_eq!(info.height, 16, "{prop}: EXR height {}", info.height);
    assert!(info.layer_count >= 1, "{prop}: EXR has no layers");
    let mean = exr_rgb_mean(info);
    assert!(
        mean.iter().any(|v| *v > 0.01),
        "{prop}: EXR render is black: mean={mean:?}"
    );
}

fn check_exr_parity(prop: &str, before: &ExrInfo, after: &ExrInfo) {
    for leaf in ["R", "G", "B", "A"] {
        let a = exr_channel(before, leaf);
        let b = exr_channel(after, leaf);
        assert_eq!(a.samples.len(), 256, "{prop}: EXR {leaf} sample count");
        assert_eq!(b.samples.len(), 256, "{prop}: EXR {leaf} sample count after");
        let mut max_diff = 0.0_f32;
        for (x, y) in a.samples.iter().zip(b.samples.iter()) {
            let d = (*x - *y).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        assert!(
            max_diff <= 1e-4_f32,
            "{prop}: EXR channel {leaf} max diff {max_diff} > 1e-4"
        );
        assert!(
            (a.mean - b.mean).abs() <= 1e-4,
            "{prop}: EXR channel {leaf} mean {} != {}",
            a.mean,
            b.mean
        );
        assert_eq!(a.nan_count, 0, "{prop}: EXR {leaf} before NaN");
        assert_eq!(a.inf_count, 0, "{prop}: EXR {leaf} before Inf");
        assert_eq!(b.nan_count, 0, "{prop}: EXR {leaf} after NaN");
        assert_eq!(b.inf_count, 0, "{prop}: EXR {leaf} after Inf");
    }
}

/// P-BB-13D-S01-1: full datablock scene save (raw & zstd) and fresh-session
/// reopen fidelity: transforms/hierarchy, unapplied modifiers, keys/f-curves,
/// armature/roll/weights/pose/IK, shader graph/packed image/multi-slot
/// materials, UV layers, color/custom attributes, shape keys, constraints,
/// camera optics/dof, four light types, world and colour management.
#[test]
fn t13d_s01_rich_datablock_save_reopen_fidelity() {
    const PROP: &str = "P-BB-13D-S01-1";
    let sb = Sandbox::new("t13-s01-rich").expect("sandbox");
    write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let args = vec![arg_s("seed", &seed)];
    let _ = run_blood(&sb, "t13r", RICH_SCRIPT, true, &args, PROP);

    let digest_before = digest_of(&sb, "t13r", PROP);
    let scene_before = rpc_ok(&sb, "t13r", "scene.inspect", json!({}), PROP);
    let box_before = rpc_ok(
        &sb,
        "t13r",
        "scene.object_inspect",
        json!({"name": "Box", "frame": 0}),
        PROP,
    );
    let box_mid_before = rpc_ok(
        &sb,
        "t13r",
        "scene.object_inspect",
        json!({"name": "Box", "frame": 6}),
        PROP,
    );
    let child_before = inspect_object(&sb, "t13r", "Child", PROP);
    let rig_before = rpc_ok(
        &sb,
        "t13r",
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [0, 1], "bones": true}),
        PROP,
    );
    let mesh_before = inspect_mesh(&sb, "t13r", "Box", PROP);
    let ball_before = inspect_mesh(&sb, "t13r", "Ball", PROP);
    let validate_before = rpc_ok(
        &sb,
        "t13r",
        "scene.validate",
        json!({"profile": "geometry_only"}),
        PROP,
    );
    let verify_before = run_blood(&sb, "t13r", RICH_VERIFY_SCRIPT, false, &[], PROP);
    let verify_before_stdout = blood_stdout(&verify_before).to_owned();

    check_scene_optics(PROP, &scene_before);
    check_box_state(PROP, &box_before, &box_mid_before, &child_before);
    check_rig_kinematics(PROP, &rig_before);
    check_mesh_and_validate(PROP, &mesh_before, &validate_before);
    check_verify_stdout(PROP, &verify_before_stdout);

    let raw = save_blend(&sb, "t13r", "out/rich_raw.blend", false, PROP);
    let zstd = save_blend(&sb, "t13r", "out/rich_zstd.blend", true, PROP);
    let raw_info = check_blend(PROP, &raw, "none");
    let zstd_info = check_blend(PROP, &zstd, "zstd");
    for code in ["OB", "ME", "MA", "WO"] {
        assert!(
            raw_info.block_codes.contains_key(code),
            "{PROP}: raw missing block code {code}: {:?}",
            raw_info.block_codes
        );
        assert!(
            zstd_info.block_codes.contains_key(code),
            "{PROP}: zstd missing block code {code}: {:?}",
            zstd_info.block_codes
        );
    }
    assert_eq!(
        raw_info.version, zstd_info.version,
        "{PROP}: raw/zstd version mismatch"
    );
    assert_eq!(
        raw_info.raw_len, zstd_info.raw_len,
        "{PROP}: zstd decoded raw_len != raw file length"
    );

    let raw_open = open_blend(&sb, "t13raw", &raw, PROP);
    let zstd_open = open_blend(&sb, "t13zstd", &zstd, PROP);
    let raw_count = raw_open["object_count"].as_u64().unwrap_or(0);
    let zstd_count = zstd_open["object_count"].as_u64().unwrap_or(0);
    assert!(
        raw_count >= 6,
        "{PROP}: reopened raw object_count {raw_count} too small: {raw_open}"
    );
    assert_eq!(
        raw_count, zstd_count,
        "{PROP}: raw/zstd object_count mismatch"
    );

    for (label, session) in [("raw", "t13raw"), ("zstd", "t13zstd")] {
        let digest = digest_of(&sb, session, PROP);
        assert_eq!(
            digest, digest_before,
            "{PROP}: {label} digest changed after reopen"
        );
        let scene_after = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
        assert_json_close(
            PROP,
            &format!("{label}.scene.inspect"),
            &scene_before,
            &scene_after,
            3e-3,
        );
        let box_after = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"name": "Box", "frame": 0}),
            PROP,
        );
        let box_mid_after = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"name": "Box", "frame": 6}),
            PROP,
        );
        let child_after = inspect_object(&sb, session, "Child", PROP);
        let rig_after = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"objects": ["Rig"], "frames": [0, 1], "bones": true}),
            PROP,
        );
        let mesh_after = inspect_mesh(&sb, session, "Box", PROP);
        let ball_after = inspect_mesh(&sb, session, "Ball", PROP);
        let validate_after = rpc_ok(
            &sb,
            session,
            "scene.validate",
            json!({"profile": "geometry_only"}),
            PROP,
        );
        assert_json_close(PROP, &format!("{label}.box@0"), &box_before, &box_after, 2e-3);
        assert_json_close(
            PROP,
            &format!("{label}.box@6"),
            &box_mid_before,
            &box_mid_after,
            2e-3,
        );
        assert_json_close(PROP, &format!("{label}.child"), &child_before, &child_after, 2e-3);
        assert_json_close(PROP, &format!("{label}.rig"), &rig_before, &rig_after, 2e-3);
        assert_json_close(PROP, &format!("{label}.box.mesh"), &mesh_before, &mesh_after, 2e-3);
        assert_json_close(PROP, &format!("{label}.ball.mesh"), &ball_before, &ball_after, 2e-3);
        assert_json_close(
            PROP,
            &format!("{label}.validate"),
            &validate_before,
            &validate_after,
            1e-6,
        );
        let verify_after = run_blood(&sb, session, RICH_VERIFY_SCRIPT, false, &[], PROP);
        let stdout_after = blood_stdout(&verify_after);
        assert_eq!(
            stdout_after.trim(),
            verify_before_stdout.trim(),
            "{PROP}: {label} verify stdout mismatch"
        );
        check_scene_optics(PROP, &scene_after);
        check_box_state(PROP, &box_after, &box_mid_after, &child_after);
        check_rig_kinematics(PROP, &rig_after);
        check_mesh_and_validate(PROP, &mesh_after, &validate_after);
        check_verify_stdout(PROP, stdout_after);
    }
}

/// P-BB-13D-S01-2: raw -> raw -> zstd -> raw double roundtrip and gzip-compressed
/// input read idempotence: stable digest, raw lengths, DNA1/ENDB and block codes.
#[test]
fn t13d_s01_double_roundtrip_and_gzip_idempotence() {
    const PROP: &str = "P-BB-13D-S01-2";
    let sb = Sandbox::new("t13-s01-idem").expect("sandbox");
    write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let _ = run_blood(&sb, "t13i", RICH_SCRIPT, true, &[arg_s("seed", &seed)], PROP);
    let digest_author = digest_of(&sb, "t13i", PROP);
    let verify_author = run_blood(&sb, "t13i", RICH_VERIFY_SCRIPT, false, &[], PROP);
    let verify_author_stdout = blood_stdout(&verify_author).to_owned();

    let r1 = save_blend(&sb, "t13i", "idem/r1.blend", false, PROP);
    let open1 = open_blend(&sb, "t13iA", &r1, PROP);
    let count1 = open1["object_count"].as_u64().unwrap_or(0);
    let digest1 = digest_of(&sb, "t13iA", PROP);
    let r2 = save_blend(&sb, "t13iA", "idem/r2.blend", false, PROP);

    let _ = open_blend(&sb, "t13iB", &r2, PROP);
    let digest2 = digest_of(&sb, "t13iB", PROP);
    let r3 = save_blend(&sb, "t13iB", "idem/r3.blend", true, PROP);

    let _ = open_blend(&sb, "t13iC", &r3, PROP);
    let digest3 = digest_of(&sb, "t13iC", PROP);
    let r4 = save_blend(&sb, "t13iC", "idem/r4.blend", false, PROP);

    let open4 = open_blend(&sb, "t13iD", &r4, PROP);
    let count4 = open4["object_count"].as_u64().unwrap_or(0);
    assert_eq!(
        count1, count4,
        "{PROP}: object_count changed across roundtrips"
    );
    let digest4 = digest_of(&sb, "t13iD", PROP);
    let verify_r4 = run_blood(&sb, "t13iD", RICH_VERIFY_SCRIPT, false, &[], PROP);
    assert_eq!(
        blood_stdout(&verify_r4).trim(),
        verify_author_stdout.trim(),
        "{PROP}: verify stdout changed after 4 generations"
    );

    let raw_bytes = fs::read(&r1).unwrap();
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&raw_bytes).unwrap();
    let gz_bytes = encoder.finish().unwrap();
    let gz = sb.write_file("idem/r1_gzip.blend", &gz_bytes).unwrap();
    let open_gz = open_blend(&sb, "t13iG", &gz, PROP);
    let count_gz = open_gz["object_count"].as_u64().unwrap_or(0);
    assert_eq!(
        count_gz, count1,
        "{PROP}: gzip open object_count mismatch"
    );
    let digest_gz = digest_of(&sb, "t13iG", PROP);
    let rg = save_blend(&sb, "t13iG", "idem/rg.blend", false, PROP);
    let _ = open_blend(&sb, "t13iRG", &rg, PROP);
    let digest_rg = digest_of(&sb, "t13iRG", PROP);

    for (what, digest) in [
        ("open1", &digest1),
        ("open2", &digest2),
        ("open3", &digest3),
        ("open4", &digest4),
        ("gzip", &digest_gz),
        ("rg", &digest_rg),
    ] {
        assert_eq!(
            digest["scene"], digest_author["scene"],
            "{PROP}: {what} digest.scene mismatch"
        );
        assert_eq!(
            digest["cameras"], digest_author["cameras"],
            "{PROP}: {what} digest.cameras mismatch"
        );
    }

    let info1 = check_blend(PROP, &r1, "none");
    let info2 = check_blend(PROP, &r2, "none");
    let info3 = check_blend(PROP, &r3, "zstd");
    let info4 = check_blend(PROP, &r4, "none");
    let info_gz = check_blend(PROP, &gz, "gzip");
    let info_rg = check_blend(PROP, &rg, "none");
    assert_eq!(
        info_gz.raw_len, raw_bytes.len(),
        "{PROP}: gzip decoded raw length mismatch"
    );
    assert_eq!(
        info1.raw_len,
        raw_bytes.len(),
        "{PROP}: raw file length vs oracle length"
    );
    assert_eq!(
        info2.raw_len, info3.raw_len,
        "{PROP}: zstd decoded raw_len differs from raw save"
    );
    assert_eq!(
        info2.raw_len, info4.raw_len,
        "{PROP}: raw lengths differ after zstd generation"
    );
    assert_eq!(
        info2.raw_len, info_rg.raw_len,
        "{PROP}: raw lengths differ for gzip-derived save"
    );
    for (label, info) in [
        ("r1", &info1),
        ("r2", &info2),
        ("r3", &info3),
        ("r4", &info4),
        ("gz", &info_gz),
        ("rg", &info_rg),
    ] {
        for code in ["OB", "ME", "MA", "WO"] {
            assert!(
                info.block_codes.contains_key(code),
                "{PROP}: {label} missing block code {code}: {:?}",
                info.block_codes
            );
        }
    }
    assert_eq!(
        info2.block_count, info3.block_count,
        "{PROP}: block_count changed through zstd generation"
    );
    assert_eq!(
        info2.block_count, info4.block_count,
        "{PROP}: block_count changed through double roundtrip"
    );
    assert_eq!(
        info2.block_codes, info3.block_codes,
        "{PROP}: block codes changed through zstd generation"
    );
    assert_eq!(
        info2.block_codes, info4.block_codes,
        "{PROP}: block codes changed through double roundtrip"
    );
    assert_eq!(
        info2.block_codes, info_rg.block_codes,
        "{PROP}: block codes differ for gzip-derived save"
    );
}

/// P-BB-13D-S01-3: parametric roundtrip PBT over box dimensions/transform,
/// keyframes, material, light, camera and raw vs zstd compression.
#[test]
fn t13d_s01_parametric_roundtrip_pbt() {
    const PROP: &str = "P-BB-13D-S01-3";
    let sb = Sandbox::new("t13-s01-pbt").expect("sandbox");
    fs::create_dir_all(sb.path("out")).unwrap();
    bb_property(
        PROP,
        5,
        gens::tuple((
            gens::i32_range(0..=1),
            gens::tuple((
                gens::i32_range(2..=8),
                gens::i32_range(2..=8),
                gens::i32_range(2..=8),
            )),
            gens::tuple((
                gens::i32_range(-4..=4),
                gens::i32_range(-4..=4),
                gens::i32_range(-4..=4),
            )),
            gens::tuple((
                gens::i32_range(-2..=2),
                gens::i32_range(-2..=2),
                gens::i32_range(-2..=2),
            )),
            gens::tuple((gens::i32_range(0..=10), gens::i32_range(1..=10))),
            gens::tuple((gens::i32_range(2..=20), gens::i32_range(2..=12))),
            gens::tuple((
                gens::i32_range(0..=2),
                gens::i32_range(1..=4),
                gens::bool(),
            )),
        )),
        |_cx, (comp_i, (dxi, dyi, dzi), (pxi, pyi, pzi), (rxi, ryi, rzi), (metali, roughi), (lei, clensi), (f0i, df, use_tri))| {
            let compress = comp_i == 1;
            let dx = f64::from(dxi) * 0.25;
            let dy = f64::from(dyi) * 0.25;
            let dz = f64::from(dzi) * 0.25;
            let px = f64::from(pxi) * 0.25;
            let py = f64::from(pyi) * 0.25;
            let pz = f64::from(pzi) * 0.25;
            let rx = f64::from(rxi) * 0.25;
            let ry = f64::from(ryi) * 0.25;
            let rz = f64::from(rzi) * 0.25;
            let metal = f64::from(metali) * 0.1;
            let rough = f64::from(roughi) * 0.1;
            let le = f64::from(lei) * 25.0;
            let clens = f64::from(clensi) * 10.0;
            let f0 = f0i as u32;
            let f1 = (f0i + df) as u32;
            let args = vec![
                arg_f("dx", dx),
                arg_f("dy", dy),
                arg_f("dz", dz),
                arg_f("px", px),
                arg_f("py", py),
                arg_f("pz", pz),
                arg_f("rx", rx),
                arg_f("ry", ry),
                arg_f("rz", rz),
                arg_f("metal", metal),
                arg_f("rough", rough),
                arg_f("le", le),
                arg_f("clens", clens),
                arg_u("f0", f0),
                arg_u("f1", f1),
                arg_b("use_tri", use_tri),
            ];
            let _ = run_blood(&sb, "t13p", PARAM_SCRIPT, true, &args, PROP);
            let digest_before = digest_of(&sb, "t13p", PROP);
            let scene_before = rpc_ok(&sb, "t13p", "scene.inspect", json!({}), PROP);
            let box0_before = rpc_ok(
                &sb,
                "t13p",
                "scene.object_inspect",
                json!({"name": "Case", "frame": f0}),
                PROP,
            );
            let box1_before = rpc_ok(
                &sb,
                "t13p",
                "scene.object_inspect",
                json!({"name": "Case", "frame": f1}),
                PROP,
            );
            let mesh_before = inspect_mesh(&sb, "t13p", "Case", PROP);
            let path = save_blend(&sb, "t13p", "out/case.blend", compress, PROP);
            let expected_compressed = if compress { "zstd" } else { "none" };
            let info = check_blend(PROP, &path, expected_compressed);
            for code in ["OB", "ME", "MA", "CA", "LA"] {
                assert!(
                    info.block_codes.contains_key(code),
                    "{PROP}: missing block code {code}: {:?} args={args:?}",
                    info.block_codes
                );
            }
            let me_count = info.block_codes.get("ME").copied().unwrap_or(0);
            if use_tri {
                assert!(
                    me_count >= 2,
                    "{PROP}: use_tri case ME count {me_count} args={args:?}"
                );
            } else {
                assert!(
                    me_count >= 1,
                    "{PROP}: box case ME count {me_count} args={args:?}"
                );
            }
            let opened = open_blend(&sb, "t13po", &path, PROP);
            assert!(
                opened["object_count"].as_u64().unwrap_or(0) >= 1,
                "{PROP}: reopened object_count: {opened}"
            );
            let digest_after = digest_of(&sb, "t13po", PROP);
            assert_eq!(
                digest_after, digest_before,
                "{PROP}: digest mismatch compress={compress} args={args:?}"
            );
            let scene_after = rpc_ok(&sb, "t13po", "scene.inspect", json!({}), PROP);
            assert_json_close(PROP, "pbt.scene.inspect", &scene_before, &scene_after, 3e-3);
            let box0_after = rpc_ok(
                &sb,
                "t13po",
                "scene.object_inspect",
                json!({"name": "Case", "frame": f0}),
                PROP,
            );
            let box1_after = rpc_ok(
                &sb,
                "t13po",
                "scene.object_inspect",
                json!({"name": "Case", "frame": f1}),
                PROP,
            );
            let mesh_after = inspect_mesh(&sb, "t13po", "Case", PROP);
            assert_json_close(PROP, "pbt.box@f0", &box0_before, &box0_after, 2e-3);
            assert_json_close(PROP, "pbt.box@f1", &box1_before, &box1_after, 2e-3);
            assert_json_close(PROP, "pbt.mesh", &mesh_before, &mesh_after, 2e-3);
            assert_eq!(
                mesh_before["watertight"].as_bool(),
                Some(true),
                "{PROP}: box not watertight: {mesh_before}"
            );
            assert_eq!(
                mesh_before["triangles"].as_u64(),
                Some(12),
                "{PROP}: box triangles: {mesh_before}"
            );
            let volume = dx * dy * dz;
            near(
                PROP,
                "signed_volume",
                json_num(&mesh_before["signed_volume"]),
                volume,
                volume.abs().max(1.0) * 1e-3,
            );
            let xf = local_trs_dmat4([px, py, pz], [rx, ry, rz], [1.0, 1.0, 1.0]);
            let (want_min, want_max) = world_aabb_dmat4(
                [-dx / 2.0, -dy / 2.0, -dz / 2.0],
                [dx / 2.0, dy / 2.0, dz / 2.0],
                &xf,
            );
            vec3_near(
                PROP,
                "mesh.bbox.min",
                json_vec3(&mesh_before["bbox"]["min"]),
                want_min,
                2e-3,
            );
            vec3_near(
                PROP,
                "mesh.bbox.max",
                json_vec3(&mesh_before["bbox"]["max"]),
                want_max,
                2e-3,
            );
            vec3_near(
                PROP,
                "box@f0.location",
                json_vec3(&box0_before["transform"]["location"]),
                [px, py, pz],
                2e-4,
            );
            vec3_near(
                PROP,
                "box@f0.rotation",
                json_vec3(&box0_before["transform"]["rotation_euler"]),
                [rx, ry, rz],
                2e-4,
            );
            vec3_near(
                PROP,
                "box@f0.scale",
                json_vec3(&box0_before["transform"]["scale"]),
                [1.0, 1.0, 1.0],
                2e-4,
            );
            vec3_near(
                PROP,
                "box@f1.location",
                json_vec3(&box1_before["transform"]["location"]),
                [px + dx, py, pz],
                2e-4,
            );
            vec3_near(
                PROP,
                "box@f1.rotation",
                json_vec3(&box1_before["transform"]["rotation_euler"]),
                [rx, ry, rz],
                2e-4,
            );
            let wm = json_mat4_row_major(PROP, "pbt.box@f1.world_matrix", &box1_before["world_matrix"]);
            near(PROP, "world_matrix.tx", wm.w_axis.x, px + dx, 2e-3);
            near(PROP, "world_matrix.ty", wm.w_axis.y, py, 2e-3);
            near(PROP, "world_matrix.tz", wm.w_axis.z, pz, 2e-3);
            let fcurves = box0_before["fcurves"]
                .as_array()
                .unwrap_or_else(|| panic!("{PROP}: no fcurves: {box0_before}"));
            let loc_keys = fcurves
                .iter()
                .filter(|f| {
                    f["data_path"]
                        .as_str()
                        .is_some_and(|p| p.contains("location"))
                })
                .map(|f| f["keyframe_count"].as_u64().unwrap_or(0))
                .max()
                .unwrap_or(0);
            assert!(loc_keys >= 2, "{PROP}: location keyframes: {fcurves:?}");
            let rot_keys = fcurves
                .iter()
                .filter(|f| {
                    f["data_path"]
                        .as_str()
                        .is_some_and(|p| p.contains("rotation"))
                })
                .map(|f| f["keyframe_count"].as_u64().unwrap_or(0))
                .max()
                .unwrap_or(0);
            assert!(rot_keys >= 1, "{PROP}: rotation keyframes: {fcurves:?}");
            let verified = run_blood(&sb, "t13po", PARAM_VERIFY_SCRIPT, false, &[], PROP);
            let stdout = blood_stdout(&verified);
            let rough_vals = prefixed_f64(PROP, stdout, "rough=");
            near(
                PROP,
                "material.roughness",
                rough_vals.first().copied().unwrap_or(f64::NAN),
                rough,
                1e-3,
            );
            let metal_vals = prefixed_f64(PROP, stdout, "metal=");
            near(
                PROP,
                "material.metallic",
                metal_vals.first().copied().unwrap_or(f64::NAN),
                metal,
                1e-4,
            );
            let lens_vals = prefixed_f64(PROP, stdout, "lens=");
            near(
                PROP,
                "camera.lens",
                lens_vals.first().copied().unwrap_or(f64::NAN),
                clens,
                1e-2,
            );
            let energy_vals = prefixed_f64(PROP, stdout, "energy=");
            assert_eq!(energy_vals.len(), 1, "{PROP}: light energy lines: {stdout}");
            near(PROP, "light.energy", energy_vals[0], le, 1e-2);
        },
    )
    .check();
}

/// P-BB-13D-S01-4: CPU Cycles EXR render parity before save vs after raw reopen
/// and after reopening a blend copied without any external assets (packed image).
#[test]
fn t13d_s01_cycles_exr_render_parity_after_reopen() {
    const PROP: &str = "P-BB-13D-S01-4";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t13-s01-cycles").expect("sandbox");
    fs::create_dir_all(sb.path("out")).unwrap();
    let _ = run_blood(&sb, "t13opt", OPTIC_SCRIPT, true, &[], PROP);
    let scene_before = rpc_ok(&sb, "t13opt", "scene.inspect", json!({}), PROP);
    check_optic_scene(PROP, &scene_before);
    let (_, exr_before) = render_cycles_exr(&sb, "t13opt", "out/before.exr", 1, 16, 16, 1, PROP);
    assert_exr_finite(&exr_before, PROP);
    check_exr_shape_and_nonblack(PROP, &exr_before);
    let digest_before = digest_of(&sb, "t13opt", PROP);

    let raw = save_blend(&sb, "t13opt", "out/optic.blend", false, PROP);
    let info = check_blend(PROP, &raw, "none");
    for code in ["OB", "ME", "MA", "IM", "WO"] {
        assert!(
            info.block_codes.contains_key(code),
            "{PROP}: optic blend missing block {code}: {:?}",
            info.block_codes
        );
    }
    let _ = open_blend(&sb, "t13optR", &raw, PROP);
    let digest_after = digest_of(&sb, "t13optR", PROP);
    assert_eq!(
        digest_after, digest_before,
        "{PROP}: digest changed after reopen"
    );
    let scene_after = rpc_ok(&sb, "t13optR", "scene.inspect", json!({}), PROP);
    assert_json_close(
        PROP,
        "optic.scene.inspect",
        &scene_before,
        &scene_after,
        3e-3,
    );
    check_optic_scene(PROP, &scene_after);
    let (_, exr_after) = render_cycles_exr(&sb, "t13optR", "out/after.exr", 1, 16, 16, 1, PROP);
    assert_exr_finite(&exr_after, PROP);
    check_exr_shape_and_nonblack(PROP, &exr_after);
    check_exr_parity(PROP, &exr_before, &exr_after);

    let moved_dir = sb.path("moved");
    fs::create_dir_all(&moved_dir).unwrap();
    let moved = moved_dir.join("copy.blend");
    fs::copy(&raw, &moved).unwrap();
    let _ = open_blend(&sb, "t13optM", &moved, PROP);
    let digest_moved = digest_of(&sb, "t13optM", PROP);
    assert_eq!(
        digest_moved, digest_before,
        "{PROP}: moved packed blend digest changed"
    );
    let (_, exr_moved) = render_cycles_exr(&sb, "t13optM", "out/moved.exr", 1, 16, 16, 1, PROP);
    assert_exr_finite(&exr_moved, PROP);
    check_exr_shape_and_nonblack(PROP, &exr_moved);
    check_exr_parity(PROP, &exr_before, &exr_moved);
}

/// P-BB-13D-S01-5: linked library reference survives raw and zstd save/reopen
/// and still evaluates the linked object geometry.
#[test]
fn t13d_s01_linked_library_ref_roundtrip() {
    const PROP: &str = "P-BB-13D-S01-5";
    let sb = Sandbox::new("t13-s01-link").expect("sandbox");
    fs::create_dir_all(sb.path("links")).unwrap();
    let source = sb.path("links/source.blend");
    let source_s = source.to_string_lossy().into_owned();
    let _ = run_blood(
        &sb,
        "t13src",
        LINK_SOURCE_SCRIPT,
        true,
        &[arg_s("path", &source_s)],
        PROP,
    );
    let _ = check_blend(PROP, &source, "none");
    let _ = run_blood(
        &sb,
        "t13dst",
        LINK_DST_SCRIPT,
        true,
        &[arg_s("src", &source_s)],
        PROP,
    );
    let scene_before = rpc_ok(&sb, "t13dst", "scene.inspect", json!({}), PROP);
    let libs_before = scene_before["libraries"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: libraries not array: {scene_before}"));
    assert!(
        !libs_before.is_empty(),
        "{PROP}: linked library missing before save: {scene_before}"
    );
    assert!(
        libs_before
            .iter()
            .any(|v| v.as_str().is_some_and(|s| s.contains("source.blend"))),
        "{PROP}: libraries: {libs_before:?}"
    );
    let names_before = scene_names(&sb, "t13dst", PROP);
    assert!(
        names_before.iter().any(|n| n == "SourceBox"),
        "{PROP}: SourceBox missing before save: {names_before:?}"
    );
    assert!(
        names_before.iter().any(|n| n == "LocalBox"),
        "{PROP}: LocalBox missing: {names_before:?}"
    );
    let mesh_before = inspect_mesh(&sb, "t13dst", "SourceBox", PROP);
    assert_closed_inspect(PROP, "SourceBox", &mesh_before);
    near(
        PROP,
        "SourceBox.volume",
        json_num(&mesh_before["signed_volume"]),
        6.0,
        6e-3,
    );
    vec3_near(
        PROP,
        "SourceBox.bbox.min",
        json_vec3(&mesh_before["bbox"]["min"]),
        [0.0, -0.75, -2.0],
        2e-3,
    );
    vec3_near(
        PROP,
        "SourceBox.bbox.max",
        json_vec3(&mesh_before["bbox"]["max"]),
        [1.0, 1.25, 1.0],
        2e-3,
    );
    let obj_before = inspect_object(&sb, "t13dst", "SourceBox", PROP);

    let raw = save_blend(&sb, "t13dst", "links/withlink.blend", false, PROP);
    let info = check_blend(PROP, &raw, "none");
    for code in ["OB", "ME", "MA"] {
        assert!(
            info.block_codes.contains_key(code),
            "{PROP}: linked blend missing block {code}: {:?}",
            info.block_codes
        );
    }
    assert!(
        info.block_codes.get("LI").copied().unwrap_or(0) >= 1,
        "{PROP}: LI library block missing: {:?}",
        info.block_codes
    );

    let _ = open_blend(&sb, "t13linkR", &raw, PROP);
    let scene_after = rpc_ok(&sb, "t13linkR", "scene.inspect", json!({}), PROP);
    let libs_after = scene_after["libraries"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: libraries not array after reopen: {scene_after}"));
    assert!(
        !libs_after.is_empty(),
        "{PROP}: linked library lost after reopen"
    );
    assert!(
        libs_after
            .iter()
            .any(|v| v.as_str().is_some_and(|s| s.contains("source.blend"))),
        "{PROP}: reopened libraries: {libs_after:?}"
    );
    let names_after = scene_names(&sb, "t13linkR", PROP);
    assert!(
        names_after.iter().any(|n| n == "SourceBox"),
        "{PROP}: SourceBox missing after reopen: {names_after:?}"
    );
    assert!(
        names_after.iter().any(|n| n == "LocalBox"),
        "{PROP}: LocalBox missing after reopen: {names_after:?}"
    );
    let mesh_after = inspect_mesh(&sb, "t13linkR", "SourceBox", PROP);
    assert_json_close(PROP, "linked.mesh", &mesh_before, &mesh_after, 2e-3);
    assert_closed_inspect(PROP, "SourceBox", &mesh_after);
    let obj_after = inspect_object(&sb, "t13linkR", "SourceBox", PROP);
    assert_json_close(PROP, "linked.object_inspect", &obj_before, &obj_after, 2e-3);

    let zstd = save_blend(&sb, "t13linkR", "links/withlink_z.blend", true, PROP);
    let zinfo = check_blend(PROP, &zstd, "zstd");
    assert!(
        zinfo.block_codes.get("LI").copied().unwrap_or(0) >= 1,
        "{PROP}: zstd LI library block missing: {:?}",
        zinfo.block_codes
    );
    let _ = open_blend(&sb, "t13linkZ", &zstd, PROP);
    let names_z = scene_names(&sb, "t13linkZ", PROP);
    assert!(
        names_z.iter().any(|n| n == "SourceBox"),
        "{PROP}: zstd SourceBox missing: {names_z:?}"
    );
    let mesh_z = inspect_mesh(&sb, "t13linkZ", "SourceBox", PROP);
    assert_json_close(PROP, "linked.zstd.mesh", &mesh_before, &mesh_z, 2e-3);
}

/// P-BB-13D-S01-6: isolated suspected live-engine path-remap bug in Blood
/// `Scene.save_blend_ex(copy: true, relative_remap: true)`. A copy save into a
/// different folder must not mutate the live scene datablocks or its filepath.
#[ignore = "known-bug: crates/ba-ffi/src/game_ops.rs:2048 — save_blend_ex(copy: true, relative_remap: true) remaps live scene relative paths instead of only the copied file"]
#[test]
fn t13d_s01_save_blend_ex_copy_relative_remap_live_state() {
    const PROP: &str = "P-BB-13D-S01-6";
    let sb = Sandbox::new("t13-s01-copy").expect("sandbox");
    let tex = sb.path("tex.png");
    write_rgba_png(
        &tex,
        2,
        2,
        &[
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ],
    );
    fs::create_dir_all(sb.path("sub")).unwrap();
    let orig = sb.path("orig.blend");
    let orig_s = orig.to_string_lossy().into_owned();
    let copy = sb.path("sub/copy.blend");
    let copy_s = copy.to_string_lossy().into_owned();
    let master = sb.path("lib/master.blend");
    fs::create_dir_all(sb.path("lib")).unwrap();
    let _ = run_blood(
        &sb,
        "t13cm",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("LibBox", 0.5, 0.5, 0.5)?
}
"#,
        true,
        &[],
        PROP,
    );
    let _ = rpc_ok(&sb, "t13cm", "session.save", json!({"path": master}), PROP);
    sb.shutdown_session("t13cm");

    let args = vec![arg_s("orig", &orig_s), arg_s("tex", "tex.png")];
    let _ = run_blood(&sb, "t13copy", COPY_AUTHOR_SCRIPT, true, &args, PROP);
    let _ = rpc_ok(&sb, "t13copy", "session.save", json!({"path": orig}), PROP);
    let _ = rpc_ok(&sb, "t13copy", "asset.load", json!({"path": master, "datablocks": {"objects": ["LibBox"]}, "link": true, "override": true, "relative": true}), PROP);
    let _ = rpc_ok(&sb, "t13copy", "session.save", json!({"path": orig}), PROP);
    let _ = check_blend(PROP, &orig, "none");

    let info_before = rpc_ok(&sb, "t13copy", "session.info", json!({}), PROP);
    let filepath_before = session_filepath(&info_before);
    assert!(
        filepath_before.contains("orig.blend"),
        "{PROP}: session filepath after author save: {filepath_before:?}"
    );
    let digest_before = digest_of(&sb, "t13copy", PROP);
    let scene_before = rpc_ok(&sb, "t13copy", "scene.inspect", json!({}), PROP);

    let _ = run_blood(
        &sb,
        "t13copy",
        COPY_SCRIPT,
        false,
        &[arg_s("path", &copy_s)],
        PROP,
    );
    let info_after = rpc_ok(&sb, "t13copy", "session.info", json!({}), PROP);
    let filepath_after = session_filepath(&info_after);
    assert_eq!(
        filepath_after, filepath_before,
        "{PROP}: copy save changed live session filepath"
    );
    let digest_after = digest_of(&sb, "t13copy", PROP);
    assert_eq!(
        digest_after, digest_before,
        "{PROP}: save_blend_ex(copy:true, relative_remap:true) mutated live scene state/paths"
    );
    let scene_after = rpc_ok(&sb, "t13copy", "scene.inspect", json!({}), PROP);
    assert_json_close(PROP, "copy.live_scene", &scene_before, &scene_after, 2e-3);

    let _ = check_blend(PROP, &copy, "none");
    let _ = open_blend(&sb, "t13cpR", &copy, PROP);
    let names = scene_names(&sb, "t13cpR", PROP);
    assert!(
        names.iter().any(|n| n == "Box"),
        "{PROP}: copied blend missing Box: {names:?}"
    );
}