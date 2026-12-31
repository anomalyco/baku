//! T10 deep — Wave 2: multi-instance shared mesh identity and shot-size scaling.
//!
//! Properties: P-BB-10D-S02-1 .. P-BB-10D-S02-6.

use crate::common::{
    arg_f, arg_s, arg_u, blood_stdout, inspect_object, json_num, json_vec3, reset_scene, rpc_err,
    rpc_ok, run_blood, run_blood_err, scene_names, vec3_near,
};
use ba_tear_bb::oracles::{file_blake3, read_blend};
use ba_tear_bb::{Sandbox, bb_property};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use tear_pbt::prelude::*;

const PROTO_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Proto")
    let r = baku.arg_f32("r", 1.0)
    let seg = baku.arg_u32("seg", 96u32)
    let _ = s.sphere(name, r, seg)?
}
"#;

const MASTER_ROOT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = baku.arg_f32("r", 1.0)
    let seg = baku.arg_u32("seg", 96u32)
    let _ = s.sphere("Root", r, seg)?
}
"#;

const INSTANCE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = baku.arg_f32("r", 1.0)
    let seg = baku.arg_u32("seg", 96u32)
    let sp = baku.arg_f32("sp", 1.5)
    let proto = s.sphere("Proto", r, seg)?
    let x1 = sp
    let x2 = sp * 2.0
    let x3 = sp * 3.0
    let x4 = sp * 4.0
    let x5 = sp * 5.0
    let x6 = sp * 6.0
    let x7 = sp * 7.0
    let x8 = sp * 8.0
    let _ = proto.instance("Inst01")?.at(x1, 0.0, 0.0)?
    let _ = proto.instance("Inst02")?.at(x2, 0.0, 0.0)?
    let _ = proto.instance("Inst03")?.at(x3, 0.0, 0.0)?
    let _ = proto.instance("Inst04")?.at(x4, 0.0, 0.0)?
    let _ = proto.instance("Inst05")?.at(x5, 0.0, 0.0)?
    let _ = proto.instance("Inst06")?.at(x6, 0.0, 0.0)?
    let _ = proto.instance("Inst07")?.at(x7, 0.0, 0.0)?
    let _ = proto.instance("Inst08")?.at(x8, 0.0, 0.0)?
}
"#;

const DELETE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "")
    let o = s.object(name)?
    o.delete()?
}
"#;

const MOVE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Root")
    let x = baku.arg_f32("x", 1.0)
    let o = s.object(name)?
    let _ = o.at(x, 0.0, 0.0)?
}
"#;

const LINK_TWICE_BLOOD: &str = r#"use baku;
priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let master = baku.arg_str("master", "")
    let a = s.link_asset(master, "Root", false)?
    let b = s.link_asset(master, "Root", false)?
    if a[0].id == b[0].id {
        say("same")
    } else {
        say("diff")
    }
}
"#;

const OVERRIDE_LINK_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let master = baku.arg_str("master", "")
    let x0 = baku.arg_f32("x0", 0.0)
    let x1 = baku.arg_f32("x1", 1.0)
    let x2 = baku.arg_f32("x2", 2.0)
    let x3 = baku.arg_f32("x3", 3.0)
    let a = s.link_asset(master, "Root", true)?
    let b = s.link_asset(master, "Root", true)?
    let c = s.link_asset(master, "Root", true)?
    let d = s.link_asset(master, "Root", true)?
    let _ = a[0].at(x0, 0.0, 0.0)?
    let _ = b[0].at(x1, 0.0, 0.0)?
    let _ = c[0].at(x2, 0.0, 0.0)?
    let _ = d[0].at(x3, 0.0, 0.0)?
}
"#;

const CLOUD_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let ox = baku.arg_f32("ox", 0.0)
    let sp = baku.arg_f32("sp", 2.0)
    let s0 = baku.arg_f32("s0", 1.0)
    let proto = s.sphere("Proto", 1.0, 64u32)?
    let x0 = ox
    let x1 = ox + sp
    let x2 = ox + sp * 2.0
    let x3 = ox + sp * 3.0
    let _ = proto.instances_trs("Cloud", [x0, 0.0, 0.0, x1, 0.0, 0.0, x2, 0.0, 0.0, x3, 0.0, 0.0], [], [s0, 1.0, 1.0, 1.0])?
}
"#;

const DUP_INSTANCE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = baku.arg_f32("r", 1.0)
    let sp = baku.arg_f32("sp", 2.0)
    let ox = baku.arg_f32("ox", 0.0)
    let proto = s.sphere("Proto", r, 64u32)?
    let x1 = ox + sp
    let x2 = ox + sp * 2.0
    let x3 = ox + sp * 3.0
    let x4 = ox + sp * 4.0
    let x5 = ox + sp * 5.0
    let _ = proto.instance("Inst01")?.at(x1, 0.0, 0.0)?
    let _ = proto.instance("Inst02")?.at(x2, 0.0, 0.0)?
    let _ = proto.instance("Inst03")?.at(x3, 0.0, 0.0)?
    let _ = proto.instance("Inst04")?.at(x4, 0.0, 0.0)?
    let _ = proto.duplicate("Dup")?.at(x5, 0.0, 0.0)?
}
"#;

fn save_blend(sb: &Sandbox, session: &str, path: &Path, prop: &str) -> u64 {
    let res = rpc_ok(sb, session, "session.save", json!({ "path": path }), prop);
    let bytes = res["bytes"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: session.save missing bytes: {res}"));
    let disk = fs::metadata(path)
        .unwrap_or_else(|e| panic!("{prop}: stat {}: {e}", path.display()))
        .len();
    assert_eq!(
        bytes, disk,
        "{prop}: session.save bytes ({bytes}) disagree with file size ({disk})"
    );
    bytes
}

fn block_count(prop: &str, path: &Path, code: &str) -> usize {
    let info = read_blend(path)
        .unwrap_or_else(|e| panic!("{prop}: read_blend({}): {e:#}", path.display()));
    info.block_codes.get(code).copied().unwrap_or(0)
}

fn open_blend(sb: &Sandbox, session: &str, path: &Path, prop: &str) {
    reset_scene(sb, session, prop);
    let _ = rpc_ok(sb, session, "session.open", json!({ "path": path }), prop);
}

fn bbox_center(detail: &Value) -> [f64; 3] {
    let bbox = &detail["world_bbox"];
    let mut out = [0.0f64; 3];
    for (axis, slot) in out.iter_mut().enumerate() {
        let min = json_num(&bbox["min"][axis]);
        let max = json_num(&bbox["max"][axis]);
        *slot = (min + max) * 0.5;
    }
    out
}

fn mesh_stats(detail: &Value) -> (u64, u64, u64, bool) {
    let mesh = &detail["mesh"];
    (
        mesh["vertices"].as_u64().unwrap_or(0),
        mesh["edges"].as_u64().unwrap_or(0),
        mesh["polygons"].as_u64().unwrap_or(0),
        mesh["has_uv"].as_bool().unwrap_or(false),
    )
}

fn bbox_near(prop: &str, what: &str, got: &Value, want: &Value, tol: f64) {
    vec3_near(
        prop,
        &format!("{what}.min"),
        json_vec3(&got["min"]),
        json_vec3(&want["min"]),
        tol,
    );
    vec3_near(
        prop,
        &format!("{what}.max"),
        json_vec3(&got["max"]),
        json_vec3(&want["max"]),
        tol,
    );
}

#[test]
fn t10d_s02_local_instances_share_one_mesh_flat_blend_size() {
    let prop = "P-BB-10D-S02-1";
    let sb = Sandbox::new("t10-s02-1").expect("sandbox");
    let master = sb.path("master.blend");

    reset_scene(&sb, "s", prop);
    let _ = run_blood(
        &sb,
        "s",
        PROTO_BLOOD,
        false,
        &[arg_s("name", "Proto"), arg_f("r", 1.0), arg_u("seg", 96)],
        prop,
    );
    let master_bytes = save_blend(&sb, "s", &master, prop);
    assert_eq!(
        block_count(prop, &master, "ME"),
        1,
        "{prop}: baseline proto must hold exactly one ME block"
    );
    assert_eq!(
        block_count(prop, &master, "LI"),
        0,
        "{prop}: baseline proto must hold no LI block"
    );
    let master_hash = file_blake3(&master).expect("hash master");
    let proto_stats = mesh_stats(&inspect_object(&sb, "s", "Proto", prop));
    assert!(
        proto_stats.0 > 1500 && proto_stats.2 > 4000,
        "{prop}: expected a moderately dense master mesh, got {proto_stats:?}"
    );

    reset_scene(&sb, "s", prop);
    let sp = 1.5f64;
    let _ = run_blood(
        &sb,
        "s",
        INSTANCE_BLOOD,
        false,
        &[arg_f("r", 1.0), arg_u("seg", 96), arg_f("sp", sp)],
        prop,
    );
    let shot = sb.path("shot.blend");
    let shot_bytes = save_blend(&sb, "s", &shot, prop);
    let me = block_count(prop, &shot, "ME");
    let li = block_count(prop, &shot, "LI");
    let ob = block_count(prop, &shot, "OB");
    assert_eq!(
        me, 1,
        "{prop}: Proto plus 8 linked-data instances must share one ME block (got {me})"
    );
    assert_eq!(li, 0, "{prop}: local instances must not create LI blocks");
    assert!(
        ob >= 9,
        "{prop}: expected at least 9 OB blocks (Proto + Inst01..Inst08), got {ob}"
    );
    assert!(
        shot_bytes < master_bytes + 96 * 1024,
        "{prop}: instance shot grew beyond flat overhead: shot={shot_bytes}, master={master_bytes}"
    );
    assert!(
        shot_bytes < 2 * master_bytes,
        "{prop}: instance shot is not flat in instance count: shot={shot_bytes}, master={master_bytes}"
    );

    for i in 1..=8 {
        let name = format!("Inst{i:02}");
        let detail = inspect_object(&sb, "s", &name, prop);
        assert_eq!(detail["type"].as_str(), Some("MESH"), "{prop}: {name} type");
        assert_eq!(
            mesh_stats(&detail),
            proto_stats,
            "{prop}: {name} mesh stats must match Proto"
        );
        vec3_near(
            prop,
            &format!("{name}.center"),
            bbox_center(&detail),
            [f64::from(i) * sp, 0.0, 0.0],
            0.02,
        );
    }
    let before_inst03 = inspect_object(&sb, "s", "Inst03", prop)["world_bbox"].clone();
    let before_inst05 = inspect_object(&sb, "s", "Inst05", prop)["world_bbox"].clone();

    let _ = run_blood(
        &sb,
        "s",
        DELETE_BLOOD,
        false,
        &[arg_s("name", "Inst04")],
        prop,
    );
    let _ = rpc_err(
        &sb,
        "s",
        "scene.object_inspect",
        json!({ "name": "Inst04" }),
        prop,
    );
    let _ = inspect_object(&sb, "s", "Proto", prop);
    let shot2 = sb.path("shot2.blend");
    let _ = save_blend(&sb, "s", &shot2, prop);
    let me2 = block_count(prop, &shot2, "ME");
    assert_eq!(
        me2, 1,
        "{prop}: deleting one instance must keep a single shared ME (got {me2})"
    );

    open_blend(&sb, "s", &shot2, prop);
    let _ = rpc_err(
        &sb,
        "s",
        "scene.object_inspect",
        json!({ "name": "Inst04" }),
        prop,
    );
    assert_eq!(
        mesh_stats(&inspect_object(&sb, "s", "Proto", prop)),
        proto_stats,
        "{prop}: Proto stats must survive sibling deletion and reopen"
    );
    bbox_near(
        prop,
        "Inst03",
        &inspect_object(&sb, "s", "Inst03", prop)["world_bbox"],
        &before_inst03,
        0.001,
    );
    bbox_near(
        prop,
        "Inst05",
        &inspect_object(&sb, "s", "Inst05", prop)["world_bbox"],
        &before_inst05,
        0.001,
    );
    assert_eq!(
        file_blake3(&master).expect("hash master after"),
        master_hash,
        "{prop}: master.blend must be untouched by shot operations"
    );
    sb.shutdown_session("s");
}

#[test]
fn t10d_s02_instances_trs_envelope_flat_size_pbt() {
    let prop = "P-BB-10D-S02-2";
    let sb = Sandbox::new("t10-s02-2").expect("sandbox");

    reset_scene(&sb, "s", prop);
    let _ = run_blood(
        &sb,
        "s",
        PROTO_BLOOD,
        false,
        &[arg_s("name", "Proto"), arg_f("r", 1.0), arg_u("seg", 64)],
        prop,
    );
    let baseline = sb.path("baseline.blend");
    let baseline_bytes = save_blend(&sb, "s", &baseline, prop);
    assert_eq!(
        block_count(prop, &baseline, "ME"),
        1,
        "{prop}: baseline proto must hold one ME block"
    );

    bb_property(
        prop,
        6,
        gens::tuple((
            gens::f32_range(-2.0f32..=2.0f32),
            gens::f32_range(1.0f32..=3.0f32),
            gens::f32_range(0.5f32..=1.5f32),
        )),
        |_cx, val| {
            let (ox, sp, s0) = val;
            let ox_d = f64::from(ox);
            let sp_d = f64::from(sp);
            let s_d = f64::from(s0);

            reset_scene(&sb, "s", prop);
            let _ = run_blood(
                &sb,
                "s",
                CLOUD_BLOOD,
                false,
                &[arg_f("ox", ox_d), arg_f("sp", sp_d), arg_f("s0", s_d)],
                prop,
            );
            let proto = inspect_object(&sb, "s", "Proto", prop);
            assert_eq!(proto["type"].as_str(), Some("MESH"));
            let cloud = inspect_object(&sb, "s", "Cloud", prop);
            assert_eq!(cloud["type"].as_str(), Some("POINTCLOUD"));

            let shot = sb.path("shot.blend");
            let shot_bytes = save_blend(&sb, "s", &shot, prop);
            let me = block_count(prop, &shot, "ME");
            let li = block_count(prop, &shot, "LI");
            assert_eq!(me, 1, "{prop}: cloud shot must keep one shared ME (got {me})");
            assert_eq!(li, 0, "{prop}: local instance cloud must not create LI");
            assert!(
                shot_bytes < baseline_bytes + 96 * 1024,
                "{prop}: cloud shot grew beyond flat overhead: shot={shot_bytes}, baseline={baseline_bytes}"
            );
            assert!(
                shot_bytes < 2 * baseline_bytes,
                "{prop}: cloud shot is not flat in instance count: shot={shot_bytes}, baseline={baseline_bytes}"
            );

            open_blend(&sb, "s", &shot, prop);
            let cloud2 = inspect_object(&sb, "s", "Cloud", prop);
            assert_eq!(cloud2["type"].as_str(), Some("POINTCLOUD"));

            let _ = run_blood(
                &sb,
                "s",
                DELETE_BLOOD,
                false,
                &[arg_s("name", "Cloud")],
                prop,
            );
            let _ = rpc_err(
                &sb,
                "s",
                "scene.object_inspect",
                json!({ "name": "Cloud" }),
                prop,
            );
            let proto2 = inspect_object(&sb, "s", "Proto", prop);
            assert_eq!(
                mesh_stats(&proto2),
                mesh_stats(&proto),
                "{prop}: deleting the cloud must keep Proto intact"
            );
        },
    )
    .check();
    sb.shutdown_session("s");
}

#[test]
#[ignore = "known-bug: crates/ba-commands/src/native_core_ops/geom/capture.rs:569 — scene.object_inspect world_bbox for an instances_trs PointCloud uses the prototype mesh bounds and ignores instance placements"]
fn t10d_s02_instances_trs_envelope_bbox_pbt() {
    let prop = "P-BB-10D-S02-2-BBOX";
    let sb = Sandbox::new("t10-s02-2-bbox").expect("sandbox");
    bb_property(
        prop,
        6,
        gens::tuple((
            gens::f32_range(-2.0f32..=2.0f32),
            gens::f32_range(1.0f32..=3.0f32),
            gens::f32_range(0.5f32..=1.5f32),
        )),
        |_cx, val| {
            let (ox, sp, s0) = val;
            let ox_d = f64::from(ox);
            let sp_d = f64::from(sp);
            let s_d = f64::from(s0);

            reset_scene(&sb, "s", prop);
            let _ = run_blood(
                &sb,
                "s",
                CLOUD_BLOOD,
                false,
                &[arg_f("ox", ox_d), arg_f("sp", sp_d), arg_f("s0", s_d)],
                prop,
            );
            let proto = inspect_object(&sb, "s", "Proto", prop);
            let cloud = inspect_object(&sb, "s", "Cloud", prop);
            let pmin = json_vec3(&proto["world_bbox"]["min"]);
            let pmax = json_vec3(&proto["world_bbox"]["max"]);
            let placements = [
                (ox_d, s_d),
                (ox_d + sp_d, 1.0),
                (ox_d + 2.0 * sp_d, 1.0),
                (ox_d + 3.0 * sp_d, 1.0),
            ];
            let mut want_min = [f64::INFINITY; 3];
            let mut want_max = [f64::NEG_INFINITY; 3];
            for (cx, sc) in placements {
                for axis in 0..3 {
                    let shift = if axis == 0 { cx } else { 0.0 };
                    want_min[axis] = want_min[axis].min(shift + pmin[axis] * sc);
                    want_max[axis] = want_max[axis].max(shift + pmax[axis] * sc);
                }
            }
            vec3_near(
                prop,
                "cloud.bbox.min",
                json_vec3(&cloud["world_bbox"]["min"]),
                want_min,
                0.02,
            );
            vec3_near(
                prop,
                "cloud.bbox.max",
                json_vec3(&cloud["world_bbox"]["max"]),
                want_max,
                0.02,
            );

            let shot = sb.path("shot.blend");
            let _ = save_blend(&sb, "s", &shot, prop);
            open_blend(&sb, "s", &shot, prop);
            let cloud2 = inspect_object(&sb, "s", "Cloud", prop);
            vec3_near(
                prop,
                "cloud2.bbox.min",
                json_vec3(&cloud2["world_bbox"]["min"]),
                want_min,
                0.02,
            );
            vec3_near(
                prop,
                "cloud2.bbox.max",
                json_vec3(&cloud2["world_bbox"]["max"]),
                want_max,
                0.02,
            );
        },
    )
    .check();
    sb.shutdown_session("s");
}

#[test]
fn t10d_s02_link_only_identity_reuse_single_li_me() {
    let prop = "P-BB-10D-S02-3";
    let sb = Sandbox::new("t10-s02-3").expect("sandbox");
    let master = sb.path("master.blend");
    let master_arg = master.to_str().expect("utf8 master path").to_owned();

    reset_scene(&sb, "s", prop);
    let _ = run_blood(
        &sb,
        "s",
        MASTER_ROOT_BLOOD,
        false,
        &[arg_f("r", 1.0), arg_u("seg", 96)],
        prop,
    );
    let master_bytes = save_blend(&sb, "s", &master, prop);
    let master_hash = file_blake3(&master).expect("hash master");
    let root_stats = mesh_stats(&inspect_object(&sb, "s", "Root", prop));
    assert!(
        root_stats.0 > 1500 && root_stats.2 > 4000,
        "{prop}: expected a moderately dense master mesh, got {root_stats:?}"
    );

    reset_scene(&sb, "s", prop);
    let res = run_blood(
        &sb,
        "s",
        LINK_TWICE_BLOOD,
        false,
        &[arg_s("master", &master_arg)],
        prop,
    );
    assert!(
        blood_stdout(&res).contains("same"),
        "{prop}: repeated link_asset(false) must reuse the linked handle, stdout was {:?}",
        blood_stdout(&res)
    );
    let names = scene_names(&sb, "s", prop);
    let roots = names.iter().filter(|n| n.as_str() == "Root").count();
    assert_eq!(roots, 1, "{prop}: expected a single Root, got {names:?}");
    assert!(
        !names.iter().any(|n| n.starts_with("Root.")),
        "{prop}: repeated link_asset(false) must not suffix names: {names:?}"
    );

    let shot = sb.path("link_shot.blend");
    let shot_bytes = save_blend(&sb, "s", &shot, prop);
    let li = block_count(prop, &shot, "LI");
    let me = block_count(prop, &shot, "ME");
    assert_eq!(li, 1, "{prop}: link-only shot must hold one LI block (got {li})");
    assert_eq!(me, 1, "{prop}: link-only shot must hold one ME block (got {me})");
    assert!(
        shot_bytes < 2 * master_bytes,
        "{prop}: link-only shot is not flat: shot={shot_bytes}, master={master_bytes}"
    );

    open_blend(&sb, "s", &shot, prop);
    let detail = inspect_object(&sb, "s", "Root", prop);
    assert_eq!(detail["type"].as_str(), Some("MESH"));
    assert_eq!(
        mesh_stats(&detail),
        root_stats,
        "{prop}: reopened linked Root mesh stats must match master"
    );
    let _ = rpc_err(
        &sb,
        "s",
        "scene.object_inspect",
        json!({ "name": "Root.001" }),
        prop,
    );
    let err = run_blood_err(
        &sb,
        "s",
        MOVE_BLOOD,
        false,
        &[arg_s("name", "Root"), arg_f("x", 1.0)],
        prop,
    );
    assert_eq!(
        err.err_code().as_deref(),
        Some("SCRIPT_ERROR"),
        "{prop}: moving linked Root must fail with SCRIPT_ERROR\n{}",
        err.summary()
    );
    assert_eq!(
        file_blake3(&master).expect("hash master after"),
        master_hash,
        "{prop}: master.blend must remain immutable"
    );
    sb.shutdown_session("s");
}

#[test]
fn t10d_s02_override_transform_independence_delete_sibling() {
    let prop = "P-BB-10D-S02-4";
    let sb = Sandbox::new("t10-s02-4").expect("sandbox");
    let master = sb.path("master.blend");
    let master_arg = master.to_str().expect("utf8 master path").to_owned();

    reset_scene(&sb, "s", prop);
    let _ = run_blood(
        &sb,
        "s",
        MASTER_ROOT_BLOOD,
        false,
        &[arg_f("r", 1.0), arg_u("seg", 96)],
        prop,
    );
    let _ = save_blend(&sb, "s", &master, prop);
    let master_hash = file_blake3(&master).expect("hash master");
    let root_stats = mesh_stats(&inspect_object(&sb, "s", "Root", prop));
    assert!(
        root_stats.0 > 1500 && root_stats.2 > 4000,
        "{prop}: expected a moderately dense master mesh, got {root_stats:?}"
    );

    reset_scene(&sb, "s", prop);
    let xs = [-3.0f64, -1.0, 1.0, 3.0];
    let _ = run_blood(
        &sb,
        "s",
        OVERRIDE_LINK_BLOOD,
        false,
        &[
            arg_s("master", &master_arg),
            arg_f("x0", xs[0]),
            arg_f("x1", xs[1]),
            arg_f("x2", xs[2]),
            arg_f("x3", xs[3]),
        ],
        prop,
    );
    let names = ["Root", "Root.001", "Root.002", "Root.003"];
    let seen = scene_names(&sb, "s", prop);
    for name in names {
        assert!(
            seen.iter().any(|n| n == name),
            "{prop}: missing override object {name} in {seen:?}"
        );
    }
    for (idx, name) in names.iter().enumerate() {
        let detail = inspect_object(&sb, "s", name, prop);
        assert_eq!(detail["type"].as_str(), Some("MESH"), "{prop}: {name} type");
        assert_eq!(
            mesh_stats(&detail),
            root_stats,
            "{prop}: {name} mesh stats must match master"
        );
        vec3_near(
            prop,
            &format!("{name}.center"),
            bbox_center(&detail),
            [xs[idx], 0.0, 0.0],
            0.01,
        );
    }

    let shot = sb.path("shot.blend");
    let _ = save_blend(&sb, "s", &shot, prop);
    let li = block_count(prop, &shot, "LI");
    assert_eq!(
        li, 1,
        "{prop}: four overrides of one master must share a single LI block (got {li})"
    );
    let before_02 = inspect_object(&sb, "s", "Root.002", prop)["world_bbox"].clone();
    let before_03 = inspect_object(&sb, "s", "Root.003", prop)["world_bbox"].clone();

    let _ = run_blood(
        &sb,
        "s",
        DELETE_BLOOD,
        false,
        &[arg_s("name", "Root.001")],
        prop,
    );
    let shot2 = sb.path("shot2.blend");
    let _ = save_blend(&sb, "s", &shot2, prop);
    let li2 = block_count(prop, &shot2, "LI");
    assert_eq!(
        li2, 1,
        "{prop}: remaining overrides must keep a single LI block (got {li2})"
    );

    open_blend(&sb, "s", &shot2, prop);
    let _ = rpc_err(
        &sb,
        "s",
        "scene.object_inspect",
        json!({ "name": "Root.001" }),
        prop,
    );
    for (idx, name) in [0usize, 2, 3]
        .into_iter()
        .zip(["Root", "Root.002", "Root.003"])
    {
        let detail = inspect_object(&sb, "s", name, prop);
        assert_eq!(detail["type"].as_str(), Some("MESH"));
        assert_eq!(
            mesh_stats(&detail),
            root_stats,
            "{prop}: surviving override {name} must keep master mesh stats"
        );
        vec3_near(
            prop,
            &format!("{name}.reopened.center"),
            bbox_center(&detail),
            [xs[idx], 0.0, 0.0],
            0.01,
        );
    }
    bbox_near(
        prop,
        "Root.002",
        &inspect_object(&sb, "s", "Root.002", prop)["world_bbox"],
        &before_02,
        0.001,
    );
    bbox_near(
        prop,
        "Root.003",
        &inspect_object(&sb, "s", "Root.003", prop)["world_bbox"],
        &before_03,
        0.001,
    );
    assert_eq!(
        file_blake3(&master).expect("hash master after"),
        master_hash,
        "{prop}: master.blend must remain immutable"
    );
    sb.shutdown_session("s");
}

#[test]
#[ignore = "known-bug: crates/ba-blend/src/linker.rs:511 — Mode::Override allocates a local duplicate of the shared ME data-block per override, so four overrides yield 5 ME blocks"]
fn t10d_s02_override_mesh_sharing_and_size_probe() {
    let prop = "P-BB-10D-S02-5";
    let sb = Sandbox::new("t10-s02-5").expect("sandbox");
    let master = sb.path("master.blend");
    let master_arg = master.to_str().expect("utf8 master path").to_owned();

    reset_scene(&sb, "s", prop);
    let _ = run_blood(
        &sb,
        "s",
        MASTER_ROOT_BLOOD,
        false,
        &[arg_f("r", 1.0), arg_u("seg", 96)],
        prop,
    );
    let master_bytes = save_blend(&sb, "s", &master, prop);
    assert_eq!(
        block_count(prop, &master, "ME"),
        1,
        "{prop}: baseline master must hold one ME block"
    );

    reset_scene(&sb, "s", prop);
    let _ = run_blood(
        &sb,
        "s",
        OVERRIDE_LINK_BLOOD,
        false,
        &[
            arg_s("master", &master_arg),
            arg_f("x0", -3.0),
            arg_f("x1", -1.0),
            arg_f("x2", 1.0),
            arg_f("x3", 3.0),
        ],
        prop,
    );
    let shot = sb.path("shot.blend");
    let shot_bytes = save_blend(&sb, "s", &shot, prop);
    let li = block_count(prop, &shot, "LI");
    let me = block_count(prop, &shot, "ME");
    assert_eq!(li, 1, "{prop}: override shot must hold one LI block");
    assert_eq!(
        me, 1,
        "{prop}: four overrides of one master must share a single ME block (got ME={me}, shot={shot_bytes}, master={master_bytes})"
    );
    assert!(
        shot_bytes < 2 * master_bytes,
        "{prop}: override shot must stay flat in override count (shot={shot_bytes}, master={master_bytes})"
    );
    sb.shutdown_session("s");
}

#[test]
fn t10d_s02_duplicate_vs_instance_mesh_multiplicity_pbt() {
    let prop = "P-BB-10D-S02-6";
    let sb = Sandbox::new("t10-s02-6").expect("sandbox");

    reset_scene(&sb, "s", prop);
    let _ = run_blood(
        &sb,
        "s",
        PROTO_BLOOD,
        false,
        &[arg_s("name", "Proto"), arg_f("r", 1.0), arg_u("seg", 64)],
        prop,
    );
    let baseline = sb.path("baseline.blend");
    let baseline_bytes = save_blend(&sb, "s", &baseline, prop);
    assert_eq!(
        block_count(prop, &baseline, "ME"),
        1,
        "{prop}: baseline proto must hold one ME block"
    );

    bb_property(
        prop,
        5,
        gens::tuple((
            gens::f32_range(0.5f32..=1.5f32),
            gens::f32_range(1.0f32..=3.0f32),
            gens::f32_range(-2.0f32..=2.0f32),
        )),
        |_cx, val| {
            let (r, sp, ox) = val;
            let r_d = f64::from(r);
            let sp_d = f64::from(sp);
            let ox_d = f64::from(ox);

            reset_scene(&sb, "s", prop);
            let _ = run_blood(
                &sb,
                "s",
                DUP_INSTANCE_BLOOD,
                false,
                &[arg_f("r", r_d), arg_f("sp", sp_d), arg_f("ox", ox_d)],
                prop,
            );
            let proto_stats = mesh_stats(&inspect_object(&sb, "s", "Proto", prop));
            for k in 1..=4 {
                let name = format!("Inst{k:02}");
                let detail = inspect_object(&sb, "s", &name, prop);
                assert_eq!(detail["type"].as_str(), Some("MESH"));
                assert_eq!(
                    mesh_stats(&detail),
                    proto_stats,
                    "{prop}: {name} must share Proto mesh stats"
                );
                vec3_near(
                    prop,
                    &format!("{name}.center"),
                    bbox_center(&detail),
                    [ox_d + f64::from(k) * sp_d, 0.0, 0.0],
                    0.02,
                );
            }
            let dup = inspect_object(&sb, "s", "Dup", prop);
            assert_eq!(dup["type"].as_str(), Some("MESH"));
            assert_eq!(mesh_stats(&dup), proto_stats, "{prop}: Dup mesh stats");
            vec3_near(
                prop,
                "Dup.center",
                bbox_center(&dup),
                [ox_d + 5.0 * sp_d, 0.0, 0.0],
                0.02,
            );

            let shot = sb.path("shot.blend");
            let shot_bytes = save_blend(&sb, "s", &shot, prop);
            let me = block_count(prop, &shot, "ME");
            let li = block_count(prop, &shot, "LI");
            let ob = block_count(prop, &shot, "OB");
            assert_eq!(
                me, 2,
                "{prop}: Proto+4 instances share one ME and Dup owns one ME, expected 2 (got {me})"
            );
            assert_eq!(li, 0, "{prop}: local duplicate/instances must not create LI");
            assert!(
                ob >= 6,
                "{prop}: expected Proto + 4 instances + Dup (>=6 OB), got {ob}"
            );
            assert!(
                shot_bytes < 3 * baseline_bytes,
                "{prop}: duplicate shot exceeds sharing budget: shot={shot_bytes}, baseline={baseline_bytes}"
            );

            let _ = run_blood(
                &sb,
                "s",
                DELETE_BLOOD,
                false,
                &[arg_s("name", "Dup")],
                prop,
            );
            let shot2 = sb.path("shot2.blend");
            let shot2_bytes = save_blend(&sb, "s", &shot2, prop);
            let me2 = block_count(prop, &shot2, "ME");
            assert_eq!(
                me2, 1,
                "{prop}: deleting Dup must restore a single ME block (got {me2})"
            );
            assert!(
                shot2_bytes < 2 * baseline_bytes,
                "{prop}: post-delete shot not flat: shot={shot2_bytes}, baseline={baseline_bytes}"
            );

            open_blend(&sb, "s", &shot2, prop);
            let _ = rpc_err(
                &sb,
                "s",
                "scene.object_inspect",
                json!({ "name": "Dup" }),
                prop,
            );
            assert_eq!(
                mesh_stats(&inspect_object(&sb, "s", "Proto", prop)),
                proto_stats,
                "{prop}: Proto must survive Dup deletion"
            );
            for k in 1..=4 {
                let name = format!("Inst{k:02}");
                let detail = inspect_object(&sb, "s", &name, prop);
                vec3_near(
                    prop,
                    &format!("{name}.reopened.center"),
                    bbox_center(&detail),
                    [ox_d + f64::from(k) * sp_d, 0.0, 0.0],
                    0.02,
                );
            }
        },
    )
    .check();
    sb.shutdown_session("s");
}
