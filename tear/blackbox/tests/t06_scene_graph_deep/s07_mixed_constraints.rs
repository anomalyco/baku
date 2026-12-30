//! T06 deep wave 2 submodule s07: mixed hierarchies, parented camera/light
//! rendering, light linking receivers/blockers, object constraints, and
//! isolated suspected-bug probes.

use crate::common::{
    arg_f, blood_stdout, dmat4_near, exr_rgb_mean, exr_rgb_pixel, exr_rgb_roi_mean, find_object,
    frame_row, inspect_object, json_mat4_row_major, json_num, json_vec3, local_trs_dmat4, near,
    render_cycles_exr, rpc_ok, run_blood, run_blood_err, vec3_near, write_rig_seed_glb,
};
use ba_tear_bb::oracles::ExrInfo;
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use glam::{DMat4, DVec4};
use serde_json::{Value, json};
use tear_pbt::prelude::*;

fn exr_luma(rgb: [f64; 3]) -> f64 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn exr_roi_luma(info: &ExrInfo, x0: usize, y0: usize, x1: usize, y1: usize) -> f64 {
    exr_luma(exr_rgb_roi_mean(info, x0, y0, x1, y1))
}

fn exr_mean_luma(info: &ExrInfo) -> f64 {
    exr_luma(exr_rgb_mean(info))
}

fn exr_changed_frac(a: &ExrInfo, b: &ExrInfo, eps: f64) -> f64 {
    assert_eq!(
        (a.width, a.height),
        (b.width, b.height),
        "EXR dimensions mismatch"
    );
    let total = a.width * a.height;
    let mut changed = 0usize;
    for y in 0..a.height {
        for x in 0..a.width {
            let pa = exr_rgb_pixel(a, x, y);
            let pb = exr_rgb_pixel(b, x, y);
            if pa
                .iter()
                .zip(pb.iter())
                .any(|(u, v)| (u - v).abs() > eps)
            {
                changed += 1;
            }
        }
    }
    changed as f64 / total as f64
}

fn parse_link_line(prop: &str, stdout: &str) -> (usize, usize, String) {
    let line = stdout
        .lines()
        .find(|l| l.starts_with("LINK "))
        .unwrap_or_else(|| panic!("{prop}: missing LINK line in stdout: {stdout:?}"));
    let mut before = None;
    let mut after = None;
    let mut present = None;
    for tok in line.split_whitespace() {
        if let Some(v) = tok.strip_prefix("before=") {
            before = Some(
                v.parse::<usize>()
                    .unwrap_or_else(|_| panic!("{prop}: bad before token {tok}")),
            );
        } else if let Some(v) = tok.strip_prefix("after=") {
            after = Some(
                v.parse::<usize>()
                    .unwrap_or_else(|_| panic!("{prop}: bad after token {tok}")),
            );
        } else if let Some(v) = tok.strip_prefix("present=") {
            present = Some(v.to_owned());
        }
    }
    (
        before.unwrap_or_else(|| panic!("{prop}: no before token in {line:?}")),
        after.unwrap_or_else(|| panic!("{prop}: no after token in {line:?}")),
        present.unwrap_or_else(|| panic!("{prop}: no present token in {line:?}")),
    )
}

fn overview_kind(entry: &Value) -> &str {
    if let Some(kind) = entry
        .get("data")
        .and_then(|d| d.get("type"))
        .and_then(Value::as_str)
        && matches!(
            kind,
            "POINT" | "SUN" | "SPOT" | "AREA" | "PERSP" | "ORTHO" | "PANO"
        )
    {
        return kind;
    }
    entry.get("type").and_then(Value::as_str).unwrap_or("")
}

fn light_name_by_kind(sb: &Sandbox, session: &str, kind: &str, prop: &str) -> String {
    let insp = rpc_ok(sb, session, "scene.inspect", json!({}), prop);
    let lights = insp["lights"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: scene.inspect lights missing"));
    let found: Vec<&Value> = lights
        .iter()
        .filter(|entry| overview_kind(entry) == kind)
        .collect();
    assert_eq!(
        found.len(),
        1,
        "{prop}: expected exactly one {kind} light, got {}",
        found.len()
    );
    found[0]["name"]
        .as_str()
        .unwrap_or_else(|| panic!("{prop}: light entry has no name"))
        .to_owned()
}

fn track_to_default_dmat4(owner: [f64; 3], target: [f64; 3]) -> DMat4 {
    let mut dir = [
        target[0] - owner[0],
        target[1] - owner[1],
        target[2] - owner[2],
    ];
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if len > 0.0 {
        dir = [dir[0] / len, dir[1] / len, dir[2] / len];
    }
    let n = [-dir[0], -dir[1], -dir[2]];
    let dot = n[2];
    let proj = [-n[0] * dot, -n[1] * dot, 1.0 - n[2] * dot];
    let plen = (proj[0] * proj[0] + proj[1] * proj[1] + proj[2] * proj[2]).sqrt();
    let proj = if plen > 0.0 {
        [proj[0] / plen, proj[1] / plen, proj[2] / plen]
    } else {
        [0.0, 1.0, 0.0]
    };
    let right = [
        proj[1] * n[2] - proj[2] * n[1],
        proj[2] * n[0] - proj[0] * n[2],
        proj[0] * n[1] - proj[1] * n[0],
    ];
    let rlen = (right[0] * right[0] + right[1] * right[1] + right[2] * right[2]).sqrt();
    let right = if rlen > 0.0 {
        [right[0] / rlen, right[1] / rlen, right[2] / rlen]
    } else {
        [0.0, -1.0, 0.0]
    };
    DMat4::from_cols(
        DVec4::new(right[0], right[1], right[2], 0.0),
        DVec4::new(proj[0], proj[1], proj[2], 0.0),
        DVec4::new(n[0], n[1], n[2], 0.0),
        DVec4::new(owner[0], owner[1], owner[2], 1.0),
    )
}

fn push3(args: &mut Vec<(String, String)>, prefix: &str, base: usize, vals: (f32, f32, f32)) {
    for (i, v) in [vals.0, vals.1, vals.2].into_iter().enumerate() {
        let index = base + i;
        args.push(arg_f(&format!("{prefix}{index}"), f64::from(v)));
    }
}

const MIX_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let _ = s.import_glb("rig_seed.glb")?
    let riga = s.object("Rig")?
    s.armature_put(riga, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 }
    ])?
    let root = s.box("Root", 0.5, 0.5, 0.5)?.at(0.0, 0.0, 0.0)?.rot(0.0, 0.0, 0.5)?.set_hidden(true)?
    let _ = riga.parent(root)?
    let cam = s.add_camera("Cam", baku.camera(50.0).at(1.0, -4.0, 1.5).look_at(0.0, 0.0, 0.0))?.activate()?
    let co = cam.as_obj()?
    let _ = co.parent(root)?
    let pt = s.light(baku.point(100.0, 0.1).at(1.0, -1.0, 2.0).look_at(0.0, 0.0, 0.0))?
    let pto = pt.as_obj()?
    let _ = pto.parent(root)?
    let _ = s.light(baku.sun(2.0, 0.1).look_at(0.0, 0.0, 0.0))?
    let _ = s.light(baku.spot(300.0, 0.5, 0.2).at(2.0, -2.0, 3.0).look_at(0.0, 0.0, 0.0))?
    let _ = s.light(baku.area(50.0, 1.0).at(-1.0, 1.0, 2.0).look_at(0.0, 0.0, 0.0))?
    let proto = s.box("Proto", 1.0, 1.0, 1.0)?
    let cloud = proto.instances_trs("Cloud", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0], [0.0, 0.2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.2, 0.0], [1.0, 1.0, 1.0])?
    let cloud = cloud.instance_ids([4u32, 5u32, 6u32])?
    let cloud = cloud.instance_colors([1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0])?
    let cloud = cloud.instance_velocities([0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1])?
    let _ = cloud.parent(root)?
    let dust = s.point_cloud("Dust", [0.0, 0.0, 0.0, 1.0, 2.0, 3.0], [0.1, 0.2])?
    let dust = dust.point_colors([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.0])?
    let dust = dust.point_velocities([0.0, 0.0, 0.1, 0.0, 0.0, 0.2])?
    let dust = dust.point_random([0.25, 0.75])?
    let _ = dust.parent(root)?
}
"#;

#[test]
fn t06d_s07_mixed_hierarchy_light_and_armature_e2e() {
    let prop = "P-BB-06D-S07-1";
    let sb = Sandbox::new("t06-s07-1").expect("sandbox");
    let session = "s";
    let _ = write_rig_seed_glb(&sb, "rig_seed.glb");
    let res = run_blood(&sb, session, MIX_SCRIPT, true, &[], prop);
    assert!(res["ok"].as_bool().unwrap_or(true), "{prop}: script ok");

    let insp = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
    let counts = &insp["counts"];
    assert_eq!(json_num(&counts["MESH"]), 3.0, "{prop}: MESH count");
    assert_eq!(json_num(&counts["LIGHT"]), 4.0, "{prop}: LIGHT count");
    assert_eq!(json_num(&counts["CAMERA"]), 1.0, "{prop}: CAMERA count");
    assert_eq!(
        json_num(&counts["POINTCLOUD"]),
        2.0,
        "{prop}: POINTCLOUD count"
    );
    assert_eq!(
        json_num(&counts["ARMATURE"]),
        1.0,
        "{prop}: ARMATURE count"
    );

    let lights = insp["lights"].as_array().expect("lights array");
    let mut kinds: Vec<String> = lights
        .iter()
        .map(|entry| overview_kind(entry).to_owned())
        .collect();
    kinds.sort();
    assert_eq!(
        kinds,
        vec!["AREA", "POINT", "SPOT", "SUN"],
        "{prop}: overview light kinds"
    );
    let cameras = insp["cameras"].as_array().expect("cameras array");
    let cam_entry = cameras
        .iter()
        .find(|entry| entry["name"] == "Cam")
        .unwrap_or_else(|| panic!("{prop}: Cam missing from overview cameras"));
    assert_eq!(
        cam_entry["type"], "PERSP",
        "{prop}: camera overview type"
    );
    near(
        prop,
        "camera lens",
        json_num(&cam_entry["lens"]),
        50.0,
        1e-4,
    );

    let root_world = local_trs_dmat4([0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [1.0, 1.0, 1.0]);

    let cam = inspect_object(&sb, session, "Cam", prop);
    assert_eq!(cam["type"], "CAMERA", "{prop}: Cam type");
    assert_eq!(cam["parent"], "Root", "{prop}: Cam parent");
    assert_eq!(
        cam["constraints"].as_array().expect("constraints").len(),
        0,
        "{prop}: Cam constraints"
    );
    let cam_loc = json_vec3(&cam["transform"]["location"]);
    vec3_near(prop, "Cam local loc", cam_loc, [1.0, -4.0, 1.5], 1e-4);
    let cam_rot = json_vec3(&cam["transform"]["rotation_euler"]);
    let cam_scale = json_vec3(&cam["transform"]["scale"]);
    let cam_local = local_trs_dmat4(cam_loc, cam_rot, cam_scale);
    let cam_want = root_world * cam_local;
    let cam_got = json_mat4_row_major(prop, "Cam world", &cam["world_matrix"]);
    dmat4_near(prop, "Cam world oracle", &cam_got, &cam_want, 1e-3);

    let rig = inspect_object(&sb, session, "Rig", prop);
    assert_eq!(rig["type"], "ARMATURE", "{prop}: Rig type");
    assert_eq!(rig["parent"], "Root", "{prop}: Rig parent");
    let rig_got = json_mat4_row_major(prop, "Rig world", &rig["world_matrix"]);
    dmat4_near(prop, "Rig world oracle", &rig_got, &root_world, 1e-3);

    let pt_name = light_name_by_kind(&sb, session, "POINT", prop);
    let pt = inspect_object(&sb, session, &pt_name, prop);
    assert_eq!(pt["type"], "LIGHT", "{prop}: point light type");
    assert_eq!(pt["parent"], "Root", "{prop}: point light parent");
    let pt_loc = json_vec3(&pt["transform"]["location"]);
    vec3_near(prop, "point light local loc", pt_loc, [1.0, -1.0, 2.0], 1e-4);
    let pt_rot = json_vec3(&pt["transform"]["rotation_euler"]);
    let pt_scale = json_vec3(&pt["transform"]["scale"]);
    let pt_want_local = root_world * local_trs_dmat4(pt_loc, pt_rot, pt_scale);
    let pt_got = json_mat4_row_major(prop, "point world", &pt["world_matrix"]);
    dmat4_near(
        prop,
        "point light world oracle",
        &pt_got,
        &pt_want_local,
        1e-3,
    );
    let c = 0.5f64.cos();
    let s = 0.5f64.sin();
    let pt_want = [c + s, s - c, 2.0];
    let pt_got_t = pt_got.w_axis.truncate();
    vec3_near(
        prop,
        "point light world translation",
        [pt_got_t.x, pt_got_t.y, pt_got_t.z],
        pt_want,
        2e-3,
    );

    for (name, want_type) in [("Cloud", "POINTCLOUD"), ("Dust", "POINTCLOUD")] {
        let obj = inspect_object(&sb, session, name, prop);
        assert_eq!(obj["type"], want_type, "{prop}: {name} type");
        assert_eq!(obj["parent"], "Root", "{prop}: {name} parent");
        let got = json_mat4_row_major(prop, name, &obj["world_matrix"]);
        dmat4_near(
            prop,
            &format!("{name} world oracle"),
            &got,
            &root_world,
            1e-3,
        );
    }

    let rows = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Cam", pt_name, "Cloud", "Dust"], "frames": [1]}),
        prop,
    );
    let objects_val = &frame_row(&rows, 1)["objects"];
    let objects = objects_val.as_array().expect("evaluated objects");
    assert_eq!(objects.len(), 4, "{prop}: evaluated row count");
    let cam_row = find_object(objects_val, "Cam");
    assert_eq!(cam_row["type"], "CAMERA", "{prop}: row Cam type");
    let cam_row_mat = json_mat4_row_major(prop, "Cam row", &cam_row["matrix_world"]);
    vec3_near(
        prop,
        "Cam row location",
        json_vec3(&cam_row["location"]),
        [
            cam_row_mat.w_axis.x,
            cam_row_mat.w_axis.y,
            cam_row_mat.w_axis.z,
        ],
        1e-3,
    );
    vec3_near(
        prop,
        "Cam row local location",
        json_vec3(&cam_row["local_location"]),
        [1.0, -4.0, 1.5],
        1e-4,
    );
    let pt_row = find_object(objects_val, &pt_name);
    assert_eq!(pt_row["type"], "LIGHT", "{prop}: row light type");
    let pt_row_mat = json_mat4_row_major(prop, "point row", &pt_row["matrix_world"]);
    vec3_near(
        prop,
        "point row location",
        json_vec3(&pt_row["location"]),
        [
            pt_row_mat.w_axis.x,
            pt_row_mat.w_axis.y,
            pt_row_mat.w_axis.z,
        ],
        1e-3,
    );
    for name in ["Cloud", "Dust"] {
        let row = find_object(objects_val, name);
        assert_eq!(row["type"], "POINTCLOUD", "{prop}: row {name} type");
    }

    let detail_rows = rpc_ok(
        &sb,
        session,
        "scene.inspect",
        json!({"detail": true, "type_filter": ["CAMERA", "LIGHT", "POINTCLOUD"]}),
        prop,
    );
    let drows = detail_rows["objects"].as_array().expect("detail rows");
    let cam_drow = drows
        .iter()
        .find(|r| r["name"] == "Cam")
        .expect("Cam detail row");
    assert_eq!(cam_drow["parent"], "Root", "{prop}: Cam detail row parent");
    assert_eq!(
        cam_drow["data"]["type"], "PERSP",
        "{prop}: Cam detail row data type"
    );
}

const PARENT_RENDER_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mode = baku.arg_u32("mode", 0u32)
    let dx = baku.arg_f32("dx", 0.0)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let mat = s.material("M", baku.pbr(0.78, 0.78, 0.78, 0.0, 0.6))?
    let _ = s.box("Subject", 1.4, 1.4, 1.4)?.at(0.0, 0.0, 0.0)?.mat(mat)?
    let rig = s.box("Rig", 0.2, 0.2, 0.2)?.at(dx, 0.0, 0.0)?.set_hidden(true)?
    if mode == 0u32 {
        let cam = s.add_camera("Cam", baku.camera(50.0).at(0.0, -5.0, 1.0).look_at(0.0, 0.0, 0.0))?.activate()?
        let co = cam.as_obj()?
        let _ = co.parent(rig)?
        let lamp = s.light(baku.area(250.0, 1.2).at(2.0, -2.5, 2.8).look_at(0.0, 0.0, 0.0))?
        let _ = lamp.hide_from_camera()?
    } else {
        let _ = s.add_camera("Cam", baku.camera(50.0).at(0.0, -4.5, 1.0).look_at(0.0, 0.0, 0.0))?.activate()?
        let lamp = s.light(baku.area(250.0, 1.2).at(2.0, -2.5, 2.8).look_at(0.0, 0.0, 0.0))?
        let lo = lamp.as_obj()?
        let _ = lo.parent(rig)?
        let _ = lamp.hide_from_camera()?
    }
    s.frame(0u32)?
}
"#;

#[test]
fn t06d_s07_parented_camera_and_light_move_exr() {
    let prop = "P-BB-06D-S07-2";
    if require_cycles(prop).is_none() {
        return;
    }
    let sb = Sandbox::new("t06-s07-2").expect("sandbox");
    let session = "s";

    let args0 = vec![
        ("mode".to_owned(), "0".to_owned()),
        ("dx".to_owned(), "0".to_owned()),
    ];
    run_blood(&sb, session, PARENT_RENDER_SCRIPT, true, &args0, prop);
    let cam0 = inspect_object(&sb, session, "Cam", prop);
    assert_eq!(cam0["parent"], "Rig", "{prop}: mode0 Cam parent");
    let cam_loc = json_vec3(&cam0["transform"]["location"]);
    let cam_rot = json_vec3(&cam0["transform"]["rotation_euler"]);
    let cam_scale = json_vec3(&cam0["transform"]["scale"]);
    let cam_want = local_trs_dmat4(cam_loc, cam_rot, cam_scale);
    let cam_got = json_mat4_row_major(prop, "mode0 Cam", &cam0["world_matrix"]);
    dmat4_near(prop, "mode0 Cam world", &cam_got, &cam_want, 1e-3);
    let cam_t = cam_got.w_axis.truncate();
    vec3_near(
        prop,
        "mode0 Cam translation",
        [cam_t.x, cam_t.y, cam_t.z],
        [0.0, -5.0, 1.0],
        1e-3,
    );
    let (_r0, exr_cam0) = render_cycles_exr(&sb, session, "cam0.exr", 0, 32, 32, 8, prop);
    let luma_cam0 = exr_mean_luma(&exr_cam0);
    assert!(
        luma_cam0 > 0.01,
        "{prop}: parented camera baseline render must be lit, luma={luma_cam0}"
    );

    let args_cam4 = vec![
        ("mode".to_owned(), "0".to_owned()),
        ("dx".to_owned(), "4".to_owned()),
    ];
    run_blood(&sb, session, PARENT_RENDER_SCRIPT, true, &args_cam4, prop);
    let cam4 = inspect_object(&sb, session, "Cam", prop);
    let cam4_got = json_mat4_row_major(prop, "cam4", &cam4["world_matrix"]);
    let cam4_t = cam4_got.w_axis.truncate();
    vec3_near(
        prop,
        "mode0 shifted Cam translation",
        [cam4_t.x, cam4_t.y, cam4_t.z],
        [4.0, -5.0, 1.0],
        1e-3,
    );
    let (_r4, exr_cam4) = render_cycles_exr(&sb, session, "cam4.exr", 0, 32, 32, 8, prop);
    let luma_cam4 = exr_mean_luma(&exr_cam4);
    let cam_changed = exr_changed_frac(&exr_cam0, &exr_cam4, 1e-4);
    assert!(
        cam_changed > 0.10 || luma_cam4 < 0.5 * luma_cam0,
        "{prop}: parented camera move must change rendered pixels: luma0={luma_cam0} luma4={luma_cam4} changed={cam_changed}"
    );

    let args_lamp0 = vec![
        ("mode".to_owned(), "1".to_owned()),
        ("dx".to_owned(), "0".to_owned()),
    ];
    run_blood(&sb, session, PARENT_RENDER_SCRIPT, true, &args_lamp0, prop);
    let lamp_name = light_name_by_kind(&sb, session, "AREA", prop);
    let lamp0 = inspect_object(&sb, session, &lamp_name, prop);
    assert_eq!(lamp0["parent"], "Rig", "{prop}: mode1 light parent");
    let lamp0_got = json_mat4_row_major(prop, "lamp0", &lamp0["world_matrix"]);
    let l0t = lamp0_got.w_axis.truncate();
    vec3_near(
        prop,
        "mode1 light translation",
        [l0t.x, l0t.y, l0t.z],
        [2.0, -2.5, 2.8],
        2e-3,
    );
    let (_rl0, exr_lamp0) = render_cycles_exr(&sb, session, "lamp0.exr", 0, 32, 32, 8, prop);
    let luma_lamp0 = exr_mean_luma(&exr_lamp0);
    assert!(
        luma_lamp0 > 0.005,
        "{prop}: parented light baseline render must be lit, luma={luma_lamp0}"
    );

    let args_lamp6 = vec![
        ("mode".to_owned(), "1".to_owned()),
        ("dx".to_owned(), "6".to_owned()),
    ];
    run_blood(&sb, session, PARENT_RENDER_SCRIPT, true, &args_lamp6, prop);
    let lamp6_name = light_name_by_kind(&sb, session, "AREA", prop);
    let lamp6 = inspect_object(&sb, session, &lamp6_name, prop);
    assert_eq!(lamp6["parent"], "Rig", "{prop}: shifted light parent");
    let lamp6_got = json_mat4_row_major(prop, "lamp6", &lamp6["world_matrix"]);
    let l6t = lamp6_got.w_axis.truncate();
    vec3_near(
        prop,
        "mode1 shifted light translation",
        [l6t.x, l6t.y, l6t.z],
        [8.0, -2.5, 2.8],
        2e-3,
    );
    let (_rl6, exr_lamp6) = render_cycles_exr(&sb, session, "lamp6.exr", 0, 32, 32, 8, prop);
    let luma_lamp6 = exr_mean_luma(&exr_lamp6);
    assert!(
        luma_lamp6 < 0.55 * luma_lamp0,
        "{prop}: moving parented light away must dim subject: luma0={luma_lamp0} luma6={luma_lamp6}"
    );
}

const RECV_SCRIPT: &str = r#"use baku;
priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let mode = baku.arg_u32("mode", 0u32)
    let save = baku.arg_str("save", "")
    let _ = s.sky(0.0, 0.0, 0.0)?
    let _ = s.render_settings(baku.RenderSettings { max_bounces: 0i32, diffuse_bounces: 0i32 })?
    let mat = s.material("M", baku.pbr(0.78, 0.78, 0.78, 0.0, 0.6))?
    let a = s.box("A", 1.0, 1.0, 1.0)?.at(-1.5, 0.0, 0.0)?.mat(mat)?
    let b = s.box("B", 1.0, 1.0, 1.0)?.at(1.5, 0.0, 0.0)?.mat(mat)?
    let _ = s.add_camera("Cam", baku.camera(50.0).at(0.0, -6.0, 1.0).look_at(0.0, 0.0, 0.0))?.activate()?
    let key = s.light(baku.area(300.0, 2.0).at(0.0, -2.0, 3.0).look_at(0.0, 0.0, 0.0))?
    let _ = key.hide_from_camera()?
    let lname = key.name()?
    let recv = "Receivers for ${lname}"
    let before = s.collections()?.len()
    if mode == 1u32 {
        let _ = key.only([a])?
    }
    if mode == 2u32 {
        let _ = key.except([b])?
    }
    if mode == 3u32 {
        let _ = key.only([a])?.except([])?
    }
    if mode == 4u32 {
        let _ = key.only([a])?.only([a])?
    }
    if mode == 5u32 {
        let _ = key.only([])?
    }
    if save != "" {
        s.save_blend_current(save)?
    }
    let after = s.collections()?.len()
    let found = s.find_collection(recv)?
    let present = if found is .Some(c) {
        let members = c.objects()?
        let m0 = members[0].name()?
        "yes:${members.len()}:${m0}"
    } else {
        "no"
    }
    say("LINK before=${before} after=${after} present=${present}")
}
"#;

#[test]
fn t06d_s07_light_linking_receivers_exr_and_reopen() {
    let prop = "P-BB-06D-S07-3";
    if require_cycles(prop).is_none() {
        return;
    }
    let sb = Sandbox::new("t06-s07-3").expect("sandbox");
    let session = "s";

    let run_mode = |mode: u32, save: &str| -> (usize, usize, String) {
        let args = vec![
            ("mode".to_owned(), mode.to_string()),
            ("save".to_owned(), save.to_owned()),
        ];
        let res = run_blood(&sb, session, RECV_SCRIPT, true, &args, prop);
        parse_link_line(prop, blood_stdout(&res))
    };

    let (b0, a0, p0) = run_mode(0, "");
    assert_eq!(p0, "no", "{prop}: mode0 no receivers collection");
    assert_eq!(a0, b0, "{prop}: mode0 collection count stable");
    let (_r, exr0) = render_cycles_exr(&sb, session, "recv0.exr", 0, 64, 48, 8, prop);
    let l0 = exr_roi_luma(&exr0, 0, 0, 32, 48);
    let r0 = exr_roi_luma(&exr0, 32, 0, 64, 48);
    assert!(
        l0 > 0.005 && r0 > 0.005,
        "{prop}: mode0 both receivers lit: left={l0} right={r0}"
    );

    let (b1, a1, p1) = run_mode(1, "recv_mode1.blend");
    assert_eq!(a1, b1 + 1, "{prop}: only([A]) creates one collection");
    assert_eq!(p1, "yes:1:A", "{prop}: only([A]) receivers members");
    let (_r, exr1) = render_cycles_exr(&sb, session, "recv1.exr", 0, 64, 48, 8, prop);
    let l1 = exr_roi_luma(&exr1, 0, 0, 32, 48);
    let r1 = exr_roi_luma(&exr1, 32, 0, 64, 48);
    assert!(
        l1 > 0.005 && r1 < 0.25 * l1 && r1 < 0.01,
        "{prop}: only([A]) must darken B: left={l1} right={r1}"
    );
    let diff01 = exr_changed_frac(&exr0, &exr1, 1e-4);
    assert!(diff01 > 0.01, "{prop}: mode0 vs mode1 changed={diff01}");

    let (b2, a2, p2) = run_mode(2, "");
    assert_eq!(a2, b2 + 1, "{prop}: except([B]) creates one collection");
    assert!(
        p2.starts_with("yes:"),
        "{prop}: except([B]) collection present {p2}"
    );
    let (_r, exr2) = render_cycles_exr(&sb, session, "recv2.exr", 0, 64, 48, 8, prop);
    let l2 = exr_roi_luma(&exr2, 0, 0, 32, 48);
    let r2 = exr_roi_luma(&exr2, 32, 0, 64, 48);
    assert!(
        l2 > 0.005 && r2 < 0.25 * l2 && r2 < 0.01,
        "{prop}: except([B]) must leave A lit and B dark: left={l2} right={r2}"
    );

    let (b3, a3, p3) = run_mode(3, "");
    assert_eq!(a3, b3, "{prop}: except([]) removes collection");
    assert_eq!(p3, "no", "{prop}: except([]) receivers collection gone");
    let (_r, exr3) = render_cycles_exr(&sb, session, "recv3.exr", 0, 64, 48, 8, prop);
    let l3 = exr_roi_luma(&exr3, 0, 0, 32, 48);
    let r3 = exr_roi_luma(&exr3, 32, 0, 64, 48);
    assert!(
        l3 > 0.75 * l0 && l3 < 1.25 * l0 && r3 > 0.75 * r0 && r3 < 1.25 * r0,
        "{prop}: clearing link restores lighting: l3={l3} r3={r3} l0={l0} r0={r0}"
    );

    let (b4, a4, p4) = run_mode(4, "");
    assert_eq!(a4, b4 + 1, "{prop}: repeated only([A]) count stable");
    assert_eq!(p4, "yes:1:A", "{prop}: repeated only([A]) still single A");

    let base_args = vec![("mode".to_owned(), "0".to_owned())];
    run_blood(&sb, session, RECV_SCRIPT, true, &base_args, prop);
    let before_err = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
    let err_args = vec![("mode".to_owned(), "5".to_owned())];
    let err = run_blood_err(&sb, session, RECV_SCRIPT, false, &err_args, prop);
    assert_eq!(
        err.err_code().as_deref(),
        Some("SCRIPT_ERROR"),
        "{prop}: only([]) must fail SCRIPT_ERROR:\n{}",
        err.summary()
    );
    let after_err = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
    assert_eq!(
        before_err, after_err,
        "{prop}: failed only([]) must roll back scene"
    );

    let reopen_session = "r";
    let blend_path = sb.path("recv_mode1.blend");
    rpc_ok(
        &sb,
        reopen_session,
        "session.open",
        json!({"path": blend_path}),
        prop,
    );
    let (_rr, exr_re) = render_cycles_exr(
        &sb,
        reopen_session,
        "recv_reopen.exr",
        0,
        64,
        48,
        8,
        prop,
    );
    let lre = exr_roi_luma(&exr_re, 0, 0, 32, 48);
    let rre = exr_roi_luma(&exr_re, 32, 0, 64, 48);
    assert!(
        lre > 0.005 && rre < 0.25 * lre && rre < 0.01,
        "{prop}: reopened blend must keep A lit and B dark: left={lre} right={rre}"
    );
}

const SHADOW_SCRIPT: &str = r#"use baku;
priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let mode = baku.arg_u32("mode", 0u32)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let _ = s.render_settings(baku.RenderSettings { max_bounces: 0i32, diffuse_bounces: 0i32 })?
    let mat = s.material("M", baku.pbr(0.78, 0.78, 0.78, 0.0, 0.6))?
    let _ = s.box("Floor", 6.0, 6.0, 0.2)?.at(0.0, 0.0, -0.1)?.mat(mat)?
    let blocker = s.box("Blocker", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 1.0)?.mat(mat)?
    let _ = s.add_camera("Cam", baku.camera(50.0).at(0.0, -4.5, 2.5).look_at(0.0, 0.0, 0.8))?.activate()?
    let key = s.light(baku.area(400.0, 1.2).at(0.0, 0.0, 5.0).look_at(0.0, 0.0, 0.0))?
    let _ = key.hide_from_camera()?
    let lname = key.name()?
    let blockers = "Blockers for ${lname}"
    let before = s.collections()?.len()
    if mode == 1u32 {
        let _ = key.shadow_except([blocker])?
    }
    if mode == 2u32 {
        let _ = key.shadow_only([blocker])?
    }
    if mode == 3u32 {
        let _ = key.shadow_except([blocker])?.shadow_except([])?
    }
    if mode == 4u32 {
        let _ = key.shadow_only([])?
    }
    let after = s.collections()?.len()
    let found = s.find_collection(blockers)?
    let present = if found is .Some(c) {
        let members = c.objects()?
        let m0 = members[0].name()?
        "yes:${members.len()}:${m0}"
    } else {
        "no"
    }
    say("LINK before=${before} after=${after} present=${present}")
}
"#;

#[test]
fn t06d_s07_light_linking_shadow_blockers_exr() {
    let prop = "P-BB-06D-S07-4";
    if require_cycles(prop).is_none() {
        return;
    }
    let sb = Sandbox::new("t06-s07-4").expect("sandbox");
    let session = "s";

    let run_mode = |mode: u32| -> (usize, usize, String) {
        let args = vec![("mode".to_owned(), mode.to_string())];
        let res = run_blood(&sb, session, SHADOW_SCRIPT, true, &args, prop);
        parse_link_line(prop, blood_stdout(&res))
    };

    let (b0, a0, p0) = run_mode(0);
    assert_eq!(p0, "no", "{prop}: mode0 no blockers collection");
    assert_eq!(a0, b0, "{prop}: mode0 collection count stable");
    let (_r, exr0) = render_cycles_exr(&sb, session, "shadow0.exr", 0, 64, 48, 8, prop);
    let luma0 = exr_mean_luma(&exr0);
    assert!(luma0 > 0.005, "{prop}: baseline render lit: {luma0}");

    let (b1, a1, p1) = run_mode(1);
    assert_eq!(a1, b1 + 1, "{prop}: shadow_except creates blocker collection");
    assert_eq!(p1, "yes:1:Blocker", "{prop}: shadow_except members");
    let (_r, exr1) = render_cycles_exr(&sb, session, "shadow1.exr", 0, 64, 48, 8, prop);
    let luma1 = exr_mean_luma(&exr1);
    assert!(
        luma1 > luma0 * 1.02 && luma1 > luma0 + 0.001,
        "{prop}: shadow_except must remove shadow: luma0={luma0} luma1={luma1}"
    );
    let changed01 = exr_changed_frac(&exr0, &exr1, 1e-4);
    assert!(
        changed01 > 0.01,
        "{prop}: shadow removal changed={changed01}"
    );
    let roi1 = exr_roi_luma(&exr1, 25, 10, 39, 13);
    assert!(
        roi1 > 0.003,
        "{prop}: blocker itself remains lit under shadow_except: roi={roi1}"
    );

    let (b2, a2, p2) = run_mode(2);
    assert_eq!(a2, b2 + 1, "{prop}: shadow_only creates blocker collection");
    assert_eq!(p2, "yes:1:Blocker", "{prop}: shadow_only members");
    let (_r, exr2) = render_cycles_exr(&sb, session, "shadow2.exr", 0, 64, 48, 8, prop);
    let luma2 = exr_mean_luma(&exr2);
    assert!(
        (luma2 - luma0).abs() <= 0.02 * luma0 + 0.001,
        "{prop}: shadow_only([Blocker]) must keep shadow: luma0={luma0} luma2={luma2}"
    );
    let changed02 = exr_changed_frac(&exr0, &exr2, 1e-4);
    assert!(
        changed02 <= 0.05,
        "{prop}: shadow_only image matches baseline: changed={changed02}"
    );
    let roi2 = exr_roi_luma(&exr2, 25, 10, 39, 13);
    assert!(
        roi2 > 0.003,
        "{prop}: blocker itself remains lit under shadow_only: roi={roi2}"
    );

    let (b3, a3, p3) = run_mode(3);
    assert_eq!(a3, b3, "{prop}: shadow_except([]) removes collection");
    assert_eq!(p3, "no", "{prop}: cleared blockers collection gone");
    let (_r, exr3) = render_cycles_exr(&sb, session, "shadow3.exr", 0, 64, 48, 8, prop);
    let luma3 = exr_mean_luma(&exr3);
    assert!(
        (luma3 - luma0).abs() <= 0.02 * luma0 + 0.001,
        "{prop}: clearing blocker link restores shadow: luma0={luma0} luma3={luma3}"
    );
    let roi3 = exr_roi_luma(&exr3, 25, 10, 39, 13);
    assert!(
        roi3 > 0.003,
        "{prop}: blocker itself remains lit after clear: roi={roi3}"
    );

    let before_err = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
    let err_args = vec![("mode".to_owned(), "4".to_owned())];
    let err = run_blood_err(&sb, session, SHADOW_SCRIPT, false, &err_args, prop);
    assert_eq!(
        err.err_code().as_deref(),
        Some("SCRIPT_ERROR"),
        "{prop}: shadow_only([]) must fail SCRIPT_ERROR:\n{}",
        err.summary()
    );
    let after_err = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
    assert_eq!(
        before_err, after_err,
        "{prop}: failed shadow_only([]) must roll back scene"
    );
}

const CONSTRAINT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mode = baku.arg_u32("mode", 0u32)
    let tx = baku.arg_f32("tx", 0.0)
    if mode == 0u32 {
        let _ = s.sky(0.0, 0.0, 0.0)?
        let mat = s.material("M", baku.pbr(0.78, 0.78, 0.78, 0.0, 0.6))?
        let _ = s.box("Subject", 1.4, 1.4, 1.4)?.at(0.0, 0.0, 0.0)?.mat(mat)?
        let _ = s.add_camera("Cam", baku.camera(50.0).at(0.0, -4.5, 1.0).look_at(0.0, 0.0, 0.0))?.activate()?
        let target = s.box("Target", 0.2, 0.2, 0.2)?.at(tx, 0.0, 0.0)?.set_hidden(true)?
        let lamp = s.light(baku.spot(800.0, 0.5, 0.2).at(0.0, -1.5, 3.0))?
        let _ = lamp.as_obj()?.constraint(.TrackTo, target, 1.0)?
        let _ = lamp.hide_from_camera()?
    }
    if mode == 1u32 {
        let _ = s.sky(0.0, 0.0, 0.0)?
        let mat = s.material("M", baku.pbr(0.78, 0.78, 0.78, 0.0, 0.6))?
        let _ = s.box("Subject", 1.4, 1.4, 1.4)?.at(0.0, 0.0, 0.0)?.mat(mat)?
        let _ = s.add_camera("Cam", baku.camera(50.0).at(0.0, -4.5, 1.0).look_at(0.0, 0.0, 0.0))?.activate()?
        let lamp = s.light(baku.spot(800.0, 0.5, 0.2).at(0.0, -1.5, 3.0).look_at(0.0, 0.0, 0.0))?
        let _ = lamp.hide_from_camera()?
    }
    if mode == 2u32 || mode == 3u32 {
        let target = s.box("Target", 1.0, 1.0, 1.0)?
        let cl = s.light(baku.point(10.0, 0.1).at(4.0, 1.0, 2.0))?
        let clo = cl.as_obj()?
        let _ = clo.constraint(.CopyTransforms, target, 1.0)?
        let ch = s.light(baku.point(10.0, 0.1).at(1.0, 0.0, 0.0))?
        let cho = ch.as_obj()?
        let _ = cho.constraint(.ChildOf, target, 1.0)?
        let tr = s.light(baku.point(10.0, 0.1).at(0.0, -2.0, 2.0))?
        let tro = tr.as_obj()?
        let _ = tro.constraint(.TrackTo, target, 1.0)?
        if mode == 2u32 {
            let _ = target.at(tx, 0.0, 0.0)?
        }
        if mode == 3u32 {
            let _ = clo.clear_constraints()?
            let _ = cho.clear_constraints()?
            let _ = tro.clear_constraints()?
        }
    }
    if mode == 4u32 {
        let a = s.box("Self", 1.0, 1.0, 1.0)?
        let _ = a.constraint(.TrackTo, a, 1.0)?
    }
    if mode == 5u32 {
        let t = s.box("Target", 1.0, 1.0, 1.0)?
        let a = s.box("Owner", 1.0, 1.0, 1.0)?
        let _ = a.constraint(.CopyTransforms, t, 1.5)?
    }
    if mode == 6u32 {
        let t = s.box("Target", 1.0, 1.0, 1.0)?
        let a = s.box("Owner", 1.0, 1.0, 1.0)?
        let _ = a.track_to(t, 1.0, 6u32, 1u32)?
    }
    if mode == 7u32 {
        let t = s.box("Target", 1.0, 1.0, 1.0)?
        let a = s.box("Owner", 1.0, 1.0, 1.0)?
        let _ = a.track_to(t, 1.0, 5u32, 3u32)?
    }
}
"#;

#[test]
fn t06d_s07_light_constraints_trackto_copy_child_of_e2e() {
    let prop = "P-BB-06D-S07-5";
    if require_cycles(prop).is_none() {
        return;
    }
    let sb = Sandbox::new("t06-s07-5").expect("sandbox");
    let session = "s";

    let args_track0 = vec![
        ("mode".to_owned(), "0".to_owned()),
        ("tx".to_owned(), "0".to_owned()),
    ];
    run_blood(&sb, session, CONSTRAINT_SCRIPT, true, &args_track0, prop);
    let lamp_name = light_name_by_kind(&sb, session, "SPOT", prop);
    let lamp = inspect_object(&sb, session, &lamp_name, prop);
    let constraints = lamp["constraints"].as_array().expect("constraints");
    assert_eq!(constraints.len(), 1, "{prop}: TrackLamp constraint count");
    assert_eq!(constraints[0]["type"], "TRACK_TO", "{prop}: TrackLamp type");
    assert_eq!(
        constraints[0]["target"], "Target",
        "{prop}: TrackLamp target"
    );
    near(
        prop,
        "TrackLamp influence",
        json_num(&constraints[0]["influence"]),
        1.0,
        1e-6,
    );
    assert_eq!(constraints[0]["mute"], false, "{prop}: TrackLamp mute");
    let lamp_got = json_mat4_row_major(prop, "TrackLamp world", &lamp["world_matrix"]);
    let lamp_want = track_to_default_dmat4([0.0, -1.5, 3.0], [0.0, 0.0, 0.0]);
    dmat4_near(
        prop,
        "TrackLamp world oracle",
        &lamp_got,
        &lamp_want,
        2e-3,
    );
    let (_rt0, exr_track0) = render_cycles_exr(&sb, session, "track0.exr", 0, 32, 32, 8, prop);
    let luma_track0 = exr_mean_luma(&exr_track0);
    assert!(
        luma_track0 > 0.01,
        "{prop}: constrained spot render lit: {luma_track0}"
    );

    let args_baked = vec![
        ("mode".to_owned(), "1".to_owned()),
        ("tx".to_owned(), "0".to_owned()),
    ];
    run_blood(&sb, session, CONSTRAINT_SCRIPT, true, &args_baked, prop);
    let (_rb, exr_baked) = render_cycles_exr(&sb, session, "baked0.exr", 0, 32, 32, 8, prop);
    let luma_baked = exr_mean_luma(&exr_baked);
    assert!(
        luma_baked > 0.01,
        "{prop}: baked reference spot render lit: {luma_baked}"
    );
    assert!(
        (luma_track0 - luma_baked).abs() <= 0.05 * luma_track0.max(luma_baked) + 0.002,
        "{prop}: TrackTo spot must match baked look_at: track={luma_track0} baked={luma_baked}"
    );

    let args_track12 = vec![
        ("mode".to_owned(), "0".to_owned()),
        ("tx".to_owned(), "1.2".to_owned()),
    ];
    run_blood(&sb, session, CONSTRAINT_SCRIPT, true, &args_track12, prop);
    let lamp12_name = light_name_by_kind(&sb, session, "SPOT", prop);
    let lamp12 = inspect_object(&sb, session, &lamp12_name, prop);
    let lamp12_got = json_mat4_row_major(prop, "TrackLamp12 world", &lamp12["world_matrix"]);
    let lamp12_want = track_to_default_dmat4([0.0, -1.5, 3.0], [1.2, 0.0, 0.0]);
    dmat4_near(
        prop,
        "TrackLamp12 world oracle",
        &lamp12_got,
        &lamp12_want,
        2e-3,
    );
    let (_r12, exr_track12) = render_cycles_exr(&sb, session, "track12.exr", 0, 32, 32, 8, prop);
    let changed_t = exr_changed_frac(&exr_track0, &exr_track12, 1e-4);
    let luma_track12 = exr_mean_luma(&exr_track12);
    assert!(
        changed_t > 0.005 || (luma_track12 - luma_track0).abs() > 0.002,
        "{prop}: cone must follow target: changed={changed_t} l0={luma_track0} l12={luma_track12}"
    );

    let args_m0 = vec![
        ("mode".to_owned(), "2".to_owned()),
        ("tx".to_owned(), "0".to_owned()),
    ];
    run_blood(&sb, session, CONSTRAINT_SCRIPT, true, &args_m0, prop);
    let copy0 = inspect_object(&sb, session, "Light", prop);
    let child0 = inspect_object(&sb, session, "Light.001", prop);
    let track0 = inspect_object(&sb, session, "Light.002", prop);
    for (detail, want_type) in [
        (&copy0, "COPY_TRANSFORMS"),
        (&child0, "CHILD_OF"),
        (&track0, "TRACK_TO"),
    ] {
        let cs = detail["constraints"].as_array().expect("constraints");
        assert_eq!(cs.len(), 1, "{prop}: mode2 constraint count");
        assert_eq!(cs[0]["type"], want_type, "{prop}: mode2 constraint type");
        assert_eq!(cs[0]["target"], "Target", "{prop}: mode2 target");
        near(
            prop,
            "mode2 influence",
            json_num(&cs[0]["influence"]),
            1.0,
            1e-6,
        );
    }
    let copy0_w = json_mat4_row_major(prop, "CopyLamp0", &copy0["world_matrix"]);
    let c0t = copy0_w.w_axis.truncate();
    vec3_near(
        prop,
        "CopyLamp tx0 translation",
        [c0t.x, c0t.y, c0t.z],
        [0.0, 0.0, 0.0],
        2e-3,
    );
    let child0_w = json_mat4_row_major(prop, "ChildLamp0", &child0["world_matrix"]);
    let ch0t = child0_w.w_axis.truncate();
    vec3_near(
        prop,
        "ChildLamp tx0 translation",
        [ch0t.x, ch0t.y, ch0t.z],
        [1.0, 0.0, 0.0],
        2e-3,
    );
    let track0_w = json_mat4_row_major(prop, "TrackLamp0", &track0["world_matrix"]);
    dmat4_near(
        prop,
        "TrackLamp tx0 oracle",
        &track0_w,
        &track_to_default_dmat4([0.0, -2.0, 2.0], [0.0, 0.0, 0.0]),
        2e-3,
    );

    let args_m2 = vec![
        ("mode".to_owned(), "2".to_owned()),
        ("tx".to_owned(), "2".to_owned()),
    ];
    run_blood(&sb, session, CONSTRAINT_SCRIPT, true, &args_m2, prop);
    let copy2 = inspect_object(&sb, session, "Light", prop);
    let child2 = inspect_object(&sb, session, "Light.001", prop);
    let track2 = inspect_object(&sb, session, "Light.002", prop);
    let copy2_w = json_mat4_row_major(prop, "CopyLamp2", &copy2["world_matrix"]);
    let c2t = copy2_w.w_axis.truncate();
    vec3_near(
        prop,
        "CopyLamp tx2 translation",
        [c2t.x, c2t.y, c2t.z],
        [2.0, 0.0, 0.0],
        2e-3,
    );
    let child2_w = json_mat4_row_major(prop, "ChildLamp2", &child2["world_matrix"]);
    let ch2t = child2_w.w_axis.truncate();
    vec3_near(
        prop,
        "ChildLamp tx2 translation",
        [ch2t.x, ch2t.y, ch2t.z],
        [3.0, 0.0, 0.0],
        2e-3,
    );
    let track2_w = json_mat4_row_major(prop, "TrackLamp2", &track2["world_matrix"]);
    dmat4_near(
        prop,
        "TrackLamp tx2 oracle",
        &track2_w,
        &track_to_default_dmat4([0.0, -2.0, 2.0], [2.0, 0.0, 0.0]),
        2e-3,
    );

    let args_clear = vec![
        ("mode".to_owned(), "3".to_owned()),
        ("tx".to_owned(), "0".to_owned()),
    ];
    run_blood(&sb, session, CONSTRAINT_SCRIPT, true, &args_clear, prop);
    for (name, loc) in [
        ("Light", [4.0, 1.0, 2.0]),
        ("Light.001", [1.0, 0.0, 0.0]),
        ("Light.002", [0.0, -2.0, 2.0]),
    ] {
        let obj = inspect_object(&sb, session, name, prop);
        assert_eq!(
            obj["constraints"].as_array().expect("constraints").len(),
            0,
            "{prop}: {name} constraints cleared"
        );
        let got = json_mat4_row_major(prop, name, &obj["world_matrix"]);
        let want = local_trs_dmat4(loc, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
        dmat4_near(prop, &format!("{name} cleared world"), &got, &want, 2e-3);
    }

    run_blood(&sb, session, CONSTRAINT_SCRIPT, true, &args_track0, prop);
    let baseline = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
    for err_mode in [4u32, 5, 6, 7] {
        let err_args = vec![
            ("mode".to_owned(), err_mode.to_string()),
            ("tx".to_owned(), "0".to_owned()),
        ];
        let err = run_blood_err(&sb, session, CONSTRAINT_SCRIPT, false, &err_args, prop);
        assert_eq!(
            err.err_code().as_deref(),
            Some("SCRIPT_ERROR"),
            "{prop}: constraint validation mode {err_mode} must fail SCRIPT_ERROR:\n{}",
            err.summary()
        );
        let after = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
        assert_eq!(
            baseline, after,
            "{prop}: failed constraint mode {err_mode} must roll back scene"
        );
    }
}

const PBT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p0 = baku.arg_f32("p0", 0.0)
    let p1 = baku.arg_f32("p1", 0.0)
    let p2 = baku.arg_f32("p2", 0.0)
    let p3 = baku.arg_f32("p3", 0.0)
    let p4 = baku.arg_f32("p4", 0.0)
    let p5 = baku.arg_f32("p5", 0.0)
    let p6 = baku.arg_f32("p6", 1.0)
    let p7 = baku.arg_f32("p7", 1.0)
    let p8 = baku.arg_f32("p8", 1.0)
    let c0 = baku.arg_f32("c0", 0.0)
    let c1 = baku.arg_f32("c1", 0.0)
    let c2 = baku.arg_f32("c2", 0.0)
    let c3 = baku.arg_f32("c3", 0.0)
    let c4 = baku.arg_f32("c4", 0.0)
    let c5 = baku.arg_f32("c5", 0.0)
    let c6 = baku.arg_f32("c6", 1.0)
    let c7 = baku.arg_f32("c7", 1.0)
    let c8 = baku.arg_f32("c8", 1.0)
    let root = s.box("Rig", 0.5, 0.5, 0.5)?.at(p0, p1, p2)?.rot(p3, p4, p5)?.scale(p6, p7, p8)?
    let cam = s.add_camera("Cam", baku.camera(50.0).at(0.0, 0.0, 0.0).look_at(0.0, 0.0, 1.0))?
    let co = cam.as_obj()?
    let _ = co.at(c0, c1, c2)?.rot(c3, c4, c5)?.scale(c6, c7, c8)?.parent(root)?
    let lamp = s.light(baku.point(10.0, 0.1).at(0.0, 0.0, 0.0))?
    let lo = lamp.as_obj()?
    let _ = lo.at(c0, c1, c2)?.rot(c3, c4, c5)?.scale(c6, c7, c8)?.parent(root)?
    let dust = s.point_cloud("Dust", [0.0, 0.0, 0.0], [0.1])?
    let _ = dust.at(c0, c1, c2)?.rot(c3, c4, c5)?.scale(c6, c7, c8)?.parent(root)?
    let proto = s.box("Proto", 1.0, 1.0, 1.0)?
    let cloud = proto.instances_trs("Cloud", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0])?
    let _ = cloud.at(c0, c1, c2)?.rot(c3, c4, c5)?.scale(c6, c7, c8)?.parent(root)?
}
"#;

#[test]
fn t06d_s07_mixed_hierarchy_world_matrix_pbt() {
    let prop = "P-BB-06D-S07-6";
    let sb = Sandbox::new("t06-s07-6").expect("sandbox");
    let session = "s";
    let gen_pos = || {
        gens::tuple((
            gens::f32_range(-2.0..=2.0),
            gens::f32_range(-2.0..=2.0),
            gens::f32_range(-2.0..=2.0),
        ))
    };
    let gen_rot = || {
        gens::tuple((
            gens::f32_range(-3.0..=3.0),
            gens::f32_range(-3.0..=3.0),
            gens::f32_range(-3.0..=3.0),
        ))
    };
    let gen_scl = || {
        gens::tuple((
            gens::f32_range(0.5..=2.0),
            gens::f32_range(0.5..=2.0),
            gens::f32_range(0.5..=2.0),
        ))
    };
    let generator = gens::tuple((
        gen_pos(),
        gen_rot(),
        gen_scl(),
        gen_pos(),
        gen_rot(),
        gen_scl(),
    ));
    bb_property(prop, 6, generator, |_cx, val| {
        let (p_loc, p_rot, p_scl, c_loc, c_rot, c_scl) = val;
        let mut args: Vec<(String, String)> = Vec::new();
        push3(&mut args, "p", 0, p_loc);
        push3(&mut args, "p", 3, p_rot);
        push3(&mut args, "p", 6, p_scl);
        push3(&mut args, "c", 0, c_loc);
        push3(&mut args, "c", 3, c_rot);
        push3(&mut args, "c", 6, c_scl);
        run_blood(&sb, session, PBT_SCRIPT, true, &args, prop);

        let p_loc_f = [
            f64::from(p_loc.0),
            f64::from(p_loc.1),
            f64::from(p_loc.2),
        ];
        let p_rot_f = [
            f64::from(p_rot.0),
            f64::from(p_rot.1),
            f64::from(p_rot.2),
        ];
        let p_scl_f = [
            f64::from(p_scl.0),
            f64::from(p_scl.1),
            f64::from(p_scl.2),
        ];
        let c_loc_f = [
            f64::from(c_loc.0),
            f64::from(c_loc.1),
            f64::from(c_loc.2),
        ];
        let c_rot_f = [
            f64::from(c_rot.0),
            f64::from(c_rot.1),
            f64::from(c_rot.2),
        ];
        let c_scl_f = [
            f64::from(c_scl.0),
            f64::from(c_scl.1),
            f64::from(c_scl.2),
        ];
        let parent_world = local_trs_dmat4(p_loc_f, p_rot_f, p_scl_f);
        let child_local = local_trs_dmat4(c_loc_f, c_rot_f, c_scl_f);
        let want_world = parent_world * child_local;

        let rows = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"objects": ["Cam", "Light", "Dust", "Cloud"], "frames": [1]}),
            prop,
        );
        let objects_val = &frame_row(&rows, 1)["objects"];
        let objects = objects_val
            .as_array()
            .unwrap_or_else(|| panic!("{prop}: evaluated objects missing"));
        let names: Vec<&str> = objects
            .iter()
            .map(|r| r["name"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(
            names,
            vec!["Cam", "Cloud", "Dust", "Light"],
            "{prop}: rows sorted by name"
        );
        for (name, want_type) in [
            ("Cam", "CAMERA"),
            ("Cloud", "POINTCLOUD"),
            ("Dust", "POINTCLOUD"),
            ("Light", "LIGHT"),
        ] {
            let row = find_object(objects_val, name);
            assert_eq!(row["type"], want_type, "{prop}: {name} row type");
            let got =
                json_mat4_row_major(prop, &format!("{name} row world"), &row["matrix_world"]);
            dmat4_near(
                prop,
                &format!("{name} world oracle"),
                &got,
                &want_world,
                2e-3,
            );
            let t = got.w_axis.truncate();
            vec3_near(
                prop,
                &format!("{name} row location"),
                json_vec3(&row["location"]),
                [t.x, t.y, t.z],
                2e-3,
            );
            vec3_near(
                prop,
                &format!("{name} local_location"),
                json_vec3(&row["local_location"]),
                c_loc_f,
                2e-3,
            );
            vec3_near(
                prop,
                &format!("{name} local_rotation_euler"),
                json_vec3(&row["local_rotation_euler"]),
                c_rot_f,
                2e-3,
            );
            vec3_near(
                prop,
                &format!("{name} local_scale"),
                json_vec3(&row["local_scale"]),
                c_scl_f,
                2e-3,
            );
        }

        let cam = inspect_object(&sb, session, "Cam", prop);
        assert_eq!(cam["parent"], "Rig", "{prop}: Cam parent");
        assert_eq!(
            cam["constraints"].as_array().expect("constraints").len(),
            0,
            "{prop}: Cam constraints empty"
        );
        let cam_w = json_mat4_row_major(prop, "Cam detail world", &cam["world_matrix"]);
        dmat4_near(prop, "Cam detail world oracle", &cam_w, &want_world, 2e-3);

        let first = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
        assert_eq!(
            json_num(&first["counts"]["MESH"]),
            2.0,
            "{prop}: MESH count"
        );
        assert_eq!(
            json_num(&first["counts"]["LIGHT"]),
            1.0,
            "{prop}: LIGHT count"
        );
        assert_eq!(
            json_num(&first["counts"]["CAMERA"]),
            1.0,
            "{prop}: CAMERA count"
        );
        assert_eq!(
            json_num(&first["counts"]["POINTCLOUD"]),
            2.0,
            "{prop}: POINTCLOUD count"
        );

        let detail_rows = rpc_ok(
            &sb,
            session,
            "scene.inspect",
            json!({"detail": true, "type_filter": ["CAMERA", "LIGHT", "POINTCLOUD"]}),
            prop,
        );
        let drows = detail_rows["objects"]
            .as_array()
            .unwrap_or_else(|| panic!("{prop}: detail rows missing"));
        assert_eq!(drows.len(), 4, "{prop}: filtered detail row count");
        for row in drows {
            assert_eq!(row["parent"], "Rig", "{prop}: detail row parent");
        }

        let second = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
        assert_eq!(first, second, "{prop}: scene.inspect must be pure");
        let fcur = json_num(&second["frame_current"]);
        assert!(fcur.is_finite(), "{prop}: frame_current finite");
    })
    .check();
}

const TRACK_AXIS_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let target = s.box("Target", 0.5, 0.5, 0.5)?.at(0.0, 3.0, 0.0)?
    let tracker = s.box("Tracker", 0.5, 0.5, 0.5)?.at(0.0, 0.0, 0.0)?
    let _ = tracker.track_to(target, 1.0, 0u32, 2u32)?
}
"#;

#[test]
#[ignore = "known-bug: crates/ba-ffi/src/engine/object_ops.rs:607-621 — TrackTo track_axis/up_axis arguments are validated at lines 592-593 but never written onto the created constraint, so custom axes are ignored"]
fn t06d_s07_track_to_custom_axes_bug() {
    let prop = "P-BB-06D-S07-7";
    let sb = Sandbox::new("t06-s07-7").expect("sandbox");
    let session = "s";
    run_blood(&sb, session, TRACK_AXIS_SCRIPT, true, &[], prop);
    let tracker = inspect_object(&sb, session, "Tracker", prop);
    let got = json_mat4_row_major(prop, "Tracker world", &tracker["world_matrix"]);
    // track_axis=0 (+X) must aim local +X at +Y; up_axis=2 (+Z) keeps local +Z up.
    let want = DMat4::from_cols(
        DVec4::new(0.0, 1.0, 0.0, 0.0),
        DVec4::new(-1.0, 0.0, 0.0, 0.0),
        DVec4::new(0.0, 0.0, 1.0, 0.0),
        DVec4::new(0.0, 0.0, 0.0, 1.0),
    );
    dmat4_near(
        prop,
        "TrackTo +X/+Z custom-axis oracle (suspected ignored axis args)",
        &got,
        &want,
        2e-3,
    );
}

const CAM_CONSTRAINT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let target = s.box("Target", 0.5, 0.5, 0.5)?.at(2.0, 0.0, 1.0)?
    let cam = s.add_camera("Cam", baku.camera(50.0).at(0.0, -5.0, 1.0).look_at(0.0, 0.0, 0.0))?.activate()?
    let co = cam.as_obj()?
    let _ = co.constraint(.CopyTransforms, target, 1.0)?
}
"#;

#[test]
#[ignore = "known-bug: crates/ba-core/src/blend_bridge/constraints.rs:84 — camera objects (type 11) are excluded from constraint solving, so camera CopyTransforms leaves the world matrix unconstrained"]
fn t06d_s07_camera_constraint_bug() {
    let prop = "P-BB-06D-S07-8";
    let sb = Sandbox::new("t06-s07-8").expect("sandbox");
    let session = "s";
    run_blood(&sb, session, CAM_CONSTRAINT_SCRIPT, true, &[], prop);
    let cam = inspect_object(&sb, session, "Cam", prop);
    let constraints = cam["constraints"].as_array().expect("constraints");
    assert_eq!(constraints.len(), 1, "{prop}: Cam constraint count");
    assert_eq!(
        constraints[0]["type"], "COPY_TRANSFORMS",
        "{prop}: Cam constraint type"
    );
    assert_eq!(
        constraints[0]["target"], "Target",
        "{prop}: Cam constraint target"
    );
    near(
        prop,
        "Cam constraint influence",
        json_num(&constraints[0]["influence"]),
        1.0,
        1e-6,
    );
    let got = json_mat4_row_major(prop, "Cam constrained world", &cam["world_matrix"]);
    let want = local_trs_dmat4([2.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    dmat4_near(
        prop,
        "Cam CopyTransforms world oracle (suspected camera constraints skipped)",
        &got,
        &want,
        2e-3,
    );
}