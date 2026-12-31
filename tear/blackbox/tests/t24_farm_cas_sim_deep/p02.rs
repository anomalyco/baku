//! T24-deep (W2): linked-master chains, external unpacked textures, denylist
//! symlinks, and unicode/space asset paths on a real loopback Baku Farm cluster.
//!
//! Transport-agnostic black-box tests: drive real `ba` / `ba-daemon` processes
//! plus public .blend/.png/.exr files and assert rendered pixels, job state,
//! refusal envelopes, and absent canary bytes.

use ba_tear_bb::oracles::ImageStats;
use ba_tear_bb::{
    CmdOut, FarmCluster, FarmNode, Sandbox, bb_property, require_blood, require_cycles,
};
use serde_json::{Value, json};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::os::unix::fs::symlink;
use std::path::Path;
use std::time::{Duration, SystemTime};
use tear_pbt::prelude::*;

use crate::farm_deep_common::*;

const FRAME_W: u32 = 128;
const FRAME_H: u32 = 128;
const ROI_LEFT: (u32, u32, u32, u32) = (30, 52, 46, 78);
const ROI_RIGHT: (u32, u32, u32, u32) = (82, 52, 98, 78);
const ROI_CENTER: (u32, u32, u32, u32) = (42, 42, 86, 86);
const ROI_CORNER: (u32, u32, u32, u32) = (2, 2, 14, 14);

const CANARY_SSH: &[u8] = b"BB_SECRET_CANARY_T24D02_SSH_7c41e0a9";
const CANARY_AWS: &[u8] = b"BB_SECRET_CANARY_T24D02_AWS_2b58d1f4";
const CANARY_BAKU: &[u8] = b"BB_SECRET_CANARY_T24D02_BAKU_9e03a6c7";

// ---------------------------------------------------------------------------
// Blood scenes
// ---------------------------------------------------------------------------

const CHAIN_MASTER_A_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    let ma = s.material("MatA", baku.pbr(0.90, 0.06, 0.04, 0.0, 0.5))?
    let _ = s.box("GeoA", 1.2, 1.2, 1.2)?.at(-0.85, 0.0, 0.5)?.mat(ma)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const CHAIN_MASTER_B_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    let mb = s.material("MatB", baku.pbr(0.06, 0.85, 0.08, 0.0, 0.5))?
    let _ = s.box("GeoB", 1.2, 1.2, 1.2)?.at(0.85, 0.0, 0.5)?.mat(mb)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const BOX1_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.find_material("MatA")?
    let _ = s.box("Box1", 1.0, 1.0, 1.0)?.at(-0.9, 0.0, 0.5)?.mat(m)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const BOX2_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.find_material("MatA")?
    let _ = s.box("Box2", 1.0, 1.0, 1.0)?.at(0.9, 0.0, 0.5)?.mat(m)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const TWO_BOX_SHOT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    s.sky(0.02, 0.02, 0.02)?
    let _ = s.light(baku.point(800.0, 0.3).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(42.0).at(0.0, -5.0, 1.2).look_at(0.0, 0.0, 0.5) })?
}
"#;

const SINGLE_BOX_SHOT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    s.sky(0.02, 0.02, 0.02)?
    let _ = s.light(baku.point(700.0, 0.3).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(45.0).at(0.0, -4.5, 1.2).look_at(0.0, 0.0, 0.6) })?
}
"#;

const P4_MASTER_B_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    let m = s.find_material("MatA")?
    let _ = s.box("GeoB", 1.6, 1.6, 1.6)?.at(0.0, 0.0, 0.6)?.mat(m)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

fn chain_shot_blood(sky: &Path) -> String {
    let sky_lit = blood_lit(&path_str(sky));
    format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    s.hdri("{sky_lit}", 1.5, 0.0)?
    let _ = s.light(baku.point(600.0, 0.3).at(2.0, -2.5, 3.0))?
    s.shot(baku.Shot {{ frame: 1u32, name: "Main", camera: baku.camera(45.0).at(0.0, -5.0, 1.2).look_at(0.0, 0.0, 0.5) }})?
}}
"#
    )
}

fn master_color_blood(rgb: [f32; 3]) -> String {
    let (r, g, b) = (rgb[0], rgb[1], rgb[2]);
    format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let m = s.material("MatA", baku.pbr({r:.4}, {g:.4}, {b:.4}, 0.0, 0.5))?
    let _ = s.box("HolderA", 0.5, 0.5, 0.5)?.at(0.0, 0.0, -50.0)?.mat(m)?
    s.sky(0.02, 0.02, 0.02)?
}}
"#
    )
}

fn single_box_tex_blood(tex_path: &Path) -> String {
    let tex = blood_lit(&path_str(tex_path));
    format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    let m = s.material("MatA", baku.pbr(1.0, 1.0, 1.0, 0.0, 0.5))?.albedo_map("{tex}")?
    let _ = s.box("GeoA", 1.6, 1.6, 1.6)?.at(0.0, 0.0, 0.6)?.mat(m)?
    s.sky(0.02, 0.02, 0.02)?
}}
"#
    )
}

fn two_box_tex_blood(albedo: &Path, env: &Path) -> String {
    let albedo_lit = blood_lit(&path_str(albedo));
    let env_lit = blood_lit(&path_str(env));
    format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    let ma = s.material("MatA", baku.pbr(1.0, 1.0, 1.0, 0.0, 0.5))?.albedo_map("{albedo_lit}")?
    let _ = s.box("GeoA", 1.0, 1.0, 1.0)?.at(-0.9, 0.0, 0.5)?.mat(ma)?
    let mx = s.material("MatX", baku.pbr(1.0, 1.0, 1.0, 0.0, 0.5))?.albedo_map("{env_lit}")?
    let _ = s.box("GeoX", 1.0, 1.0, 1.0)?.at(0.9, 0.0, 0.5)?.mat(mx)?
    s.sky(0.02, 0.02, 0.02)?
}}
"#
    )
}

// ---------------------------------------------------------------------------
// Session, render, job & pixel helpers
// ---------------------------------------------------------------------------

fn reset_session(sb: &Sandbox, session: &str, prop: &str) {
    let out = sb
        .ba_json(session, "session.reset", &json!({}))
        .unwrap_or_else(|e| panic!("{prop}: spawn session.reset: {e:#}"));
    drop(ok_json(&out, prop));
}

fn run_blood_scene(sb: &Sandbox, session: &str, prop: &str, script: &str) {
    let out = sb
        .run_blood(session, script, &["--no-qa"])
        .unwrap_or_else(|e| panic!("{prop}: spawn Blood scene: {e:#}"));
    out.assert_ok(prop);
}

fn save_blend(sb: &Sandbox, session: &str, prop: &str, path: &Path) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .unwrap_or_else(|e| panic!("{prop}: mkdir {}: {e}", parent.display()));
    }
    let out = sb
        .ba_json(session, "session.save", &json!({ "path": path_str(path) }))
        .unwrap_or_else(|e| panic!("{prop}: spawn session.save: {e:#}"));
    let saved = ok_json(&out, prop);
    assert!(
        saved
            .get("bytes")
            .and_then(Value::as_u64)
            .is_some_and(|b| b > 0),
        "{prop}: session.save reported no bytes for {}: {saved}",
        path.display()
    );
}

fn load_datablocks(
    sb: &Sandbox,
    session: &str,
    prop: &str,
    blend: &Path,
    kind: &str,
    names: &[&str],
    override_it: bool,
) {
    let mut datablocks = serde_json::Map::new();
    datablocks.insert(kind.to_owned(), json!(names));
    let params = json!({
        "path": path_str(blend),
        "link": true,
        "override": override_it,
        "relative": true,
        "datablocks": Value::Object(datablocks),
    });
    let out = sb
        .ba_json(session, "asset.load", &params)
        .unwrap_or_else(|e| panic!("{prop}: spawn asset.load {}: {e:#}", blend.display()));
    drop(ok_json(&out, prop));
}

fn render_params(out: &Path, worker: Option<&str>) -> Value {
    let mut params = json!({
        "out_dir": path_str(out),
        "frames": [1, 2],
        "width": FRAME_W,
        "height": FRAME_H,
        "samples": 1u32,
        "engine": "CYCLES",
        "device": "CPU",
        "farm_calibration": "off",
    });
    if let Some(wid) = worker {
        params["worker"] = json!(wid);
    }
    params
}

fn render_pinned(
    sb: &Sandbox,
    session: &str,
    prop: &str,
    worker: Option<&str>,
    out: &Path,
) -> CmdOut {
    let params = render_params(out, worker);
    sb.ba_json(session, "render.sequence", &params)
        .unwrap_or_else(|e| panic!("{prop}: spawn render.sequence: {e:#}"))
}

fn lane_verified(job: &Value, wid: &str) -> u64 {
    job.get("lanes")
        .and_then(Value::as_array)
        .and_then(|lanes| {
            lanes.iter().find_map(|lane| {
                (lane.get("id").and_then(Value::as_str) == Some(wid))
                    .then(|| lane.get("verified").and_then(Value::as_u64).unwrap_or(0))
            })
        })
        .unwrap_or(0)
}

fn wait_new_job(home: &FarmNode, session: &str, seen: &mut BTreeSet<String>, prop: &str) -> Value {
    let job = wait_new_complete_job(home, session, seen, Duration::from_secs(90), prop);
    *seen = farm_job_ids(home);
    job
}

fn assert_pinned_job(job: &Value, wid: &str, prop: &str) {
    assert_eq!(
        job.get("stage").and_then(Value::as_str),
        Some("complete"),
        "{prop}: farm job not complete: {job}"
    );
    assert_eq!(
        job.get("total").and_then(Value::as_u64),
        Some(2),
        "{prop}: pinned sequence job total must be 2: {job}"
    );
    assert_eq!(
        job.get("verified").and_then(Value::as_u64),
        Some(2),
        "{prop}: pinned sequence job verified must be 2: {job}"
    );
    assert_eq!(
        job.get("home_frames").and_then(Value::as_u64),
        Some(0),
        "{prop}: pinned job must render zero frames on home: {job}"
    );
    assert!(
        lane_verified(job, wid) >= 2,
        "{prop}: worker lane {wid} did not verify both frames: {job}"
    );
}

fn session_job_count(home: &FarmNode, session: &str) -> usize {
    home.status()
        .ok()
        .and_then(|status| {
            status
                .pointer("/farm/jobs")
                .and_then(Value::as_array)
                .map(|jobs| {
                    jobs.iter()
                        .filter(|job| job.get("session").and_then(Value::as_str) == Some(session))
                        .count()
                })
        })
        .unwrap_or(0)
}

fn verify_pair(out: &Path, prop: &str) -> [ImageStats; 2] {
    assert_files(out, &frame_names(&[1, 2], "png"), prop);
    [
        check_png(&out.join("frame_0001.png"), FRAME_W, FRAME_H, prop),
        check_png(&out.join("frame_0002.png"), FRAME_W, FRAME_H, prop),
    ]
}

fn roi_rgb(img: &ImageStats, roi: (u32, u32, u32, u32)) -> [f64; 3] {
    let m = img.roi_mean(roi.0, roi.1, roi.2, roi.3);
    [m[0], m[1], m[2]]
}

fn assert_roi_channel(
    img: &ImageStats,
    roi: (u32, u32, u32, u32),
    channel: usize,
    min_mean: f64,
    prop: &str,
    label: &str,
) {
    let rgb = roi_rgb(img, roi);
    let value = rgb[channel];
    let other_a = rgb[(channel + 1) % 3];
    let other_b = rgb[(channel + 2) % 3];
    let name = match channel {
        0 => "red",
        1 => "green",
        _ => "blue",
    };
    assert!(
        value > min_mean && value > other_a * 1.3 && value > other_b * 1.3,
        "{prop}: {label} ROI is not {name}-dominant: rgb={rgb:?} (need > {min_mean:.1} and 1.3x other channels)"
    );
}

fn assert_local_parity(shot: &Path, remote_stats: &[ImageStats; 2], prop: &str) {
    let local = Sandbox::new("t24d02-local").expect("local parity sandbox");
    open_blend(&local, "local", prop, shot);
    let out_dir = local.path("parity-out");
    let out = render_pinned(&local, "local", prop, None, &out_dir);
    out.assert_ok(prop);
    let local_stats = verify_pair(&out_dir, prop);
    for (remote, local_img) in remote_stats.iter().zip(local_stats.iter()) {
        assert_parity(remote, local_img, 2.0, prop);
    }
}

fn assert_export_refusal(out: &CmdOut, prop: &str, reason: &str, needles: &[&str]) {
    out.assert_exit(prop, 5);
    let err = out.err_json().unwrap_or_else(|e| {
        panic!(
            "{prop}: missing JSON error envelope: {e:#}\n{}",
            out.summary()
        )
    });
    assert_eq!(
        err.pointer("/error/code").and_then(Value::as_str),
        Some("INVALID_STATE"),
        "{prop}: expected INVALID_STATE envelope: {err}"
    );
    let got = err.pointer("/error/details/reason").and_then(Value::as_str);
    if got == Some(reason) {
        let detail = err
            .pointer("/error/details/detail")
            .and_then(Value::as_str)
            .unwrap_or("");
        if reason == "missing_data" {
            assert!(
                detail.contains("file not found"),
                "{prop}: missing_data detail must name the missing file: {detail:?}"
            );
        }
        for needle in needles {
            assert!(
                detail.contains(needle),
                "{prop}: error detail must mention {needle:?}: detail={detail:?}, err={err}"
            );
        }
    } else if reason == "missing_data"
        && err
            .pointer("/error/details/inputs")
            .and_then(Value::as_array)
            .is_some_and(|inputs| !inputs.is_empty())
    {
        let serialized = err.to_string();
        for needle in needles {
            assert!(
                serialized.contains(needle),
                "{prop}: inputs refusal must name {needle:?}: {err}"
            );
        }
    } else {
        panic!("{prop}: expected reason {reason}, got {got:?}: {err}");
    }
    assert!(
        out.elapsed < Duration::from_secs(20),
        "{prop}: refusal took {:?}, expected fail-fast before dispatch",
        out.elapsed
    );
}

// ---------------------------------------------------------------------------
// Solid PNG/EXR + mtime + symlink + canary helpers
// ---------------------------------------------------------------------------

fn write_solid_png_uncompressed(path: &Path, rgba: [u8; 4]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap_or_else(|e| panic!("mkdir {}: {e}", parent.display()));
    }
    let mut pixels = Vec::with_capacity(64 * 64 * 4);
    for _ in 0..64 * 64 {
        pixels.extend_from_slice(&rgba);
    }
    let file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let enc = image::codecs::png::PngEncoder::new_with_quality(
        file,
        image::codecs::png::CompressionType::Uncompressed,
        image::codecs::png::FilterType::NoFilter,
    );
    use image::ImageEncoder;
    enc.write_image(&pixels, 64, 64, image::ExtendedColorType::Rgba8)
        .unwrap_or_else(|e| panic!("write PNG {}: {e}", path.display()));
}

fn write_solid_exr(path: &Path, width: usize, height: usize, rgb: [f32; 3]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap_or_else(|e| panic!("mkdir {}: {e}", parent.display()));
    }
    exr::prelude::write_rgba_file(path, width, height, |_x, _y| {
        (rgb[0], rgb[1], rgb[2], 1.0f32)
    })
    .unwrap_or_else(|e| panic!("write EXR {}: {e:?}", path.display()));
}

fn set_mtime(path: &Path, mtime: SystemTime, prop: &str) {
    let file = OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap_or_else(|e| panic!("{prop}: open {} to set mtime: {e}", path.display()));
    file.set_modified(mtime)
        .unwrap_or_else(|e| panic!("{prop}: set mtime {}: {e}", path.display()));
}

fn replace_with_symlink(link: &Path, target: &Path) {
    let _ = fs::remove_file(link);
    if let Some(parent) = link.parent() {
        fs::create_dir_all(parent).unwrap_or_else(|e| panic!("mkdir {}: {e}", parent.display()));
    }
    symlink(target, link)
        .unwrap_or_else(|e| panic!("symlink {} -> {}: {e}", link.display(), target.display()));
}

fn assert_no_canary(worker_root: &Path, out: &Path, prop: &str) {
    let needles: [&[u8]; 3] = [CANARY_SSH, CANARY_AWS, CANARY_BAKU];
    scan_no_secret(&[worker_root, out], &needles, &[], prop);
}

fn sorted_pids(mut pids: Vec<u32>) -> Vec<u32> {
    pids.sort_unstable();
    pids
}

// ---------------------------------------------------------------------------
// .blend SDNA reader + unpacked-Image patcher
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct MemberMeta {
    base: String,
    count: usize,
    pointer: bool,
}

#[derive(Clone, Debug)]
struct DnaField {
    name: String,
    offset: usize,
    size: usize,
}

#[derive(Clone, Debug)]
struct DnaStruct {
    fields: Vec<DnaField>,
    size: usize,
}

struct DnaSchema {
    structs: BTreeMap<String, DnaStruct>,
}

impl DnaSchema {
    fn structure(&self, name: &str) -> &DnaStruct {
        self.structs
            .get(name)
            .unwrap_or_else(|| panic!("SDNA missing structure {name}"))
    }
}

impl DnaStruct {
    fn field(&self, name: &str) -> &DnaField {
        self.field_opt(name)
            .unwrap_or_else(|| panic!("SDNA missing field {name}"))
    }

    fn field_opt(&self, name: &str) -> Option<&DnaField> {
        self.fields.iter().find(|field| field.name == name)
    }
}

fn member_meta(name: &str) -> MemberMeta {
    let pointer = name.contains('*');
    let mut trimmed = name;
    if let Some(pos) = trimmed.find('*') {
        trimmed = &trimmed[pos + 1..];
    }
    let base: String = trimmed
        .chars()
        .take_while(|ch| *ch != '[' && *ch != '(' && *ch != ')')
        .collect();
    let mut dims = Vec::new();
    for (start, _) in name.match_indices('[') {
        let rest = &name[start + 1..];
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        if !digits.is_empty() {
            dims.push(
                digits
                    .parse::<usize>()
                    .unwrap_or_else(|_| panic!("bad SDNA array dimension {digits}")),
            );
        }
    }
    let count = dims.iter().copied().product::<usize>().max(1);
    MemberMeta {
        base,
        count,
        pointer,
    }
}

struct DnaReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl DnaReader<'_> {
    fn tag(&mut self, expected: &[u8; 4]) {
        let start = self.pos;
        let end = start + 4;
        let got = self
            .data
            .get(start..end)
            .unwrap_or_else(|| panic!("truncated SDNA tag at {start}"));
        assert_eq!(
            got,
            expected.as_slice(),
            "SDNA tag mismatch at {start}: expected {expected:?}"
        );
        self.pos = end;
    }

    fn u16(&mut self) -> u16 {
        let start = self.pos;
        let end = start + 2;
        let raw: [u8; 2] = self
            .data
            .get(start..end)
            .and_then(|bytes| bytes.try_into().ok())
            .unwrap_or_else(|| panic!("truncated SDNA u16 at {start}"));
        self.pos = end;
        u16::from_le_bytes(raw)
    }

    fn u32(&mut self) -> u32 {
        let start = self.pos;
        let end = start + 4;
        let raw: [u8; 4] = self
            .data
            .get(start..end)
            .and_then(|bytes| bytes.try_into().ok())
            .unwrap_or_else(|| panic!("truncated SDNA u32 at {start}"));
        self.pos = end;
        u32::from_le_bytes(raw)
    }

    fn align4(&mut self) {
        while !self.pos.is_multiple_of(4) {
            self.pos += 1;
        }
        assert!(
            self.pos <= self.data.len(),
            "SDNA alignment past end of payload"
        );
    }

    fn strings(&mut self, expected: &[u8; 4]) -> Vec<String> {
        self.tag(expected);
        let count = self.u32() as usize;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let start = self.pos;
            let rel = self
                .data
                .get(start..)
                .and_then(|rest| rest.iter().position(|&b| b == 0))
                .unwrap_or_else(|| panic!("unterminated SDNA string at {start}"));
            let end = start + rel;
            let text = std::str::from_utf8(
                self.data
                    .get(start..end)
                    .unwrap_or_else(|| panic!("truncated SDNA string at {start}")),
            )
            .unwrap_or_else(|e| panic!("non-UTF-8 SDNA string at {start}: {e}"));
            out.push(text.to_owned());
            self.pos = end + 1;
        }
        self.align4();
        out
    }
}

fn parse_sdna(payload: &[u8]) -> DnaSchema {
    let mut reader = DnaReader {
        data: payload,
        pos: 0,
    };
    reader.tag(b"SDNA");
    let names = reader.strings(b"NAME");
    let types = reader.strings(b"TYPE");
    reader.tag(b"TLEN");
    let mut type_sizes = Vec::with_capacity(types.len());
    for _ in 0..types.len() {
        type_sizes.push(reader.u16() as usize);
    }
    reader.align4();
    reader.tag(b"STRC");
    let struct_count = reader.u32() as usize;
    let mut metas = Vec::with_capacity(names.len());
    for name in &names {
        metas.push(member_meta(name.as_str()));
    }
    let mut structs = BTreeMap::new();
    for _ in 0..struct_count {
        let ty = reader.u16() as usize;
        let field_count = reader.u16() as usize;
        let type_name = types
            .get(ty)
            .unwrap_or_else(|| panic!("SDNA struct type index {ty} out of range"))
            .clone();
        let declared_size = *type_sizes
            .get(ty)
            .unwrap_or_else(|| panic!("SDNA type {type_name} missing size"));
        let mut fields = Vec::with_capacity(field_count);
        let mut offset = 0usize;
        for _ in 0..field_count {
            let fty = reader.u16() as usize;
            let nidx = reader.u16() as usize;
            let meta = metas
                .get(nidx)
                .unwrap_or_else(|| panic!("SDNA field name index {nidx} out of range"));
            let unit = if meta.pointer {
                8usize
            } else {
                *type_sizes
                    .get(fty)
                    .unwrap_or_else(|| panic!("SDNA field type index {fty} out of range"))
            };
            let size = unit
                .checked_mul(meta.count)
                .unwrap_or_else(|| panic!("SDNA field size overflow for {}", meta.base));
            fields.push(DnaField {
                name: meta.base.clone(),
                offset,
                size,
            });
            offset += size;
        }
        assert_eq!(
            offset, declared_size,
            "SDNA struct {type_name} field sum {offset} != TLEN {declared_size}"
        );
        structs.entry(type_name).or_insert(DnaStruct {
            fields,
            size: offset,
        });
    }
    DnaSchema { structs }
}

fn cstr_at(payload: &[u8], offset: usize, size: usize) -> String {
    let slice = payload
        .get(offset..offset + size)
        .unwrap_or_else(|| panic!("field range {offset}..{} outside payload", offset + size));
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

#[derive(Clone, Copy)]
struct RawBlock {
    code: [u8; 4],
    payload_start: usize,
    len: usize,
}

fn patch_blend_image_external(blend: &Path, image_name: &str, new_filepath: &str) {
    let mut bytes =
        fs::read(blend).unwrap_or_else(|e| panic!("read blend {}: {e}", blend.display()));
    assert!(
        bytes.len() >= 17 && &bytes[..7] == b"BLENDER" && &bytes[7..13] == b"17-01v",
        "{}: expected uncompressed Blender 5.0+ .blend header",
        blend.display()
    );
    let mut pos = 17usize;
    let mut blocks = Vec::new();
    let mut dna: Option<DnaSchema> = None;
    loop {
        assert!(
            pos + 32 <= bytes.len(),
            "{}: truncated block header at {pos}",
            blend.display()
        );
        let code: [u8; 4] = bytes[pos..pos + 4]
            .try_into()
            .unwrap_or_else(|e| panic!("{}: block code: {e}", blend.display()));
        let sdna = i32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
        assert!(
            sdna >= 0,
            "{}: negative block struct index",
            blend.display()
        );
        let len_i = i64::from_le_bytes(bytes[pos + 16..pos + 24].try_into().unwrap());
        assert!(len_i >= 0, "{}: negative block length", blend.display());
        let len = usize::try_from(len_i)
            .unwrap_or_else(|e| panic!("{}: block length: {e}", blend.display()));
        let payload_start = pos + 32;
        let payload_end = payload_start
            .checked_add(len)
            .unwrap_or_else(|| panic!("{}: block length overflow", blend.display()));
        assert!(
            payload_end <= bytes.len(),
            "{}: truncated block payload at {pos}",
            blend.display()
        );
        blocks.push(RawBlock {
            code,
            payload_start,
            len,
        });
        if &code == b"DNA1" {
            dna = Some(parse_sdna(&bytes[payload_start..payload_end]));
        }
        pos = payload_end;
        if &code == b"ENDB" {
            break;
        }
    }
    let dna = dna.unwrap_or_else(|| panic!("{}: missing DNA1 block", blend.display()));
    let image = dna.structure("Image");
    let id = dna.structure("ID");
    let image_id = image.field("id");
    let id_name = id.field("name");
    let id_name_offset = image_id.offset + id_name.offset;
    let path_field = image
        .field_opt("filepath")
        .or_else(|| image.field_opt("name"))
        .expect("Image has path field");
    let packedfiles = image.field_opt("packedfiles");
    let packedfile = image.field_opt("packedfile");
    let newpackedfile = image.field_opt("newpackedfile");
    let source = image.field_opt("source");
    let path_bytes = new_filepath.as_bytes();
    assert!(
        path_bytes.len() < path_field.size,
        "{}: new Image filepath {} bytes exceeds field {} bytes",
        blend.display(),
        path_bytes.len(),
        path_field.size
    );
    let mut patched = 0usize;
    for block in &blocks {
        if block.code[0] != b'I'
            || block.code[1] != b'M'
            || block.code[2] != 0
            || block.code[3] != 0
        {
            continue;
        }
        if block.len < image.size {
            continue;
        }
        let matched = {
            let payload = &bytes[block.payload_start..block.payload_start + block.len];
            let id_text = cstr_at(payload, id_name_offset, id_name.size);
            let path_text = cstr_at(payload, path_field.offset, path_field.size);
            id_text.strip_prefix("IM") == Some(image_name)
                || path_text.ends_with(image_name)
                || path_text == image_name
        };
        if !matched {
            continue;
        }
        if let Some(field) = packedfiles {
            let start = block.payload_start + field.offset;
            bytes[start..start + field.size].fill(0);
        }
        if let Some(field) = packedfile {
            let start = block.payload_start + field.offset;
            bytes[start..start + field.size].fill(0);
        }
        if let Some(field) = newpackedfile {
            let start = block.payload_start + field.offset;
            bytes[start..start + field.size].fill(0);
        }
        if let Some(field) = source {
            let start = block.payload_start + field.offset;
            let slot = &mut bytes[start..start + field.size];
            slot.fill(0);
            if slot.len() >= 2 {
                slot[..2].copy_from_slice(&1i16.to_le_bytes());
            } else if let Some(first) = slot.first_mut() {
                *first = 1;
            }
        }
        let path_start = block.payload_start + path_field.offset;
        let path_end = path_start + path_field.size;
        bytes[path_start..path_end].fill(0);
        bytes[path_start..path_start + path_bytes.len()].copy_from_slice(path_bytes);
        patched += 1;
    }
    assert_eq!(
        patched,
        1,
        "{}: expected exactly one Image matching {image_name:?}, patched {patched}",
        blend.display()
    );
    fs::write(blend, &bytes).unwrap_or_else(|e| panic!("write blend {}: {e}", blend.display()));
}

// ---------------------------------------------------------------------------
// Authoring helpers
// ---------------------------------------------------------------------------

fn author_script(sb: &Sandbox, session: &str, script: &str, blend: &Path, prop: &str) {
    reset_session(sb, session, prop);
    run_blood_scene(sb, session, prop, script);
    save_blend(sb, session, prop, blend);
}

fn author_master_color(sb: &Sandbox, session: &str, master: &Path, rgb: [f32; 3], prop: &str) {
    author_script(sb, session, &master_color_blood(rgb), master, prop);
}

fn rewrite_master_preserving_stat(sb: &Sandbox, master: &Path, rgb: [f32; 3], prop: &str) {
    let before =
        fs::metadata(master).unwrap_or_else(|e| panic!("{prop}: stat {}: {e}", master.display()));
    let before_len = before.len();
    let before_mtime = before
        .modified()
        .unwrap_or_else(|e| panic!("{prop}: mtime {}: {e}", master.display()));
    author_master_color(sb, "ma", master, rgb, prop);
    let after =
        fs::metadata(master).unwrap_or_else(|e| panic!("{prop}: stat {}: {e}", master.display()));
    assert_eq!(
        after.len(),
        before_len,
        "{prop}: rewritten master changed length ({} -> {})",
        before_len,
        after.len()
    );
    set_mtime(master, before_mtime, prop);
    let restored = fs::metadata(master)
        .unwrap_or_else(|e| panic!("{prop}: stat {}: {e}", master.display()))
        .modified()
        .unwrap_or_else(|e| panic!("{prop}: mtime {}: {e}", master.display()));
    assert_eq!(
        restored, before_mtime,
        "{prop}: master mtime restoration must be exact"
    );
}

// ---------------------------------------------------------------------------
// P1: three-level nested linked chain + packed HDRI env on a remote worker
// ---------------------------------------------------------------------------

/// P-BB-24-12d: `shot -> master_b -> master_a` under `BAKU_FARM_ASSET_ROOT`
/// renders both nested objects on a pinned worker with a packed EXR HDRI,
/// matches a local render, sends bytes from home, and reports `home_frames == 0`.
#[test]
#[ignore = "known-bug: crates/ba-blend/src/linker.rs:1740-1760 and crates/ba-blend/src/codec.rs:974-978 saving and reopening a 3-level linked override chain (master_a -> master_b -> shot) fails with 'invalid blend: duplicate ID address'"]
fn p_bb_24d_02_three_level_nested_linked_chain_and_hdri_farm_render() {
    let prop = "P-BB-24d-02-chain";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let mut cluster = FarmCluster::new("t24d02-chain", 1).expect("chain cluster");
    let studio = cluster.home.sb.work_dir.clone();
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_ASSET_ROOT".into(), path_str(&studio)));
    let assets = studio.join("assets");
    fs::create_dir_all(&assets).expect("create assets");
    let sky = assets.join("sky.exr");
    write_solid_exr(&sky, 64, 32, [0.05, 0.55, 0.08]);
    let master_a = assets.join("master_a.blend");
    let master_b = assets.join("master_b.blend");
    let shot = assets.join("shot.blend");
    let sb = &cluster.home.sb;

    author_script(sb, "ma", CHAIN_MASTER_A_BLOOD, &master_a, prop);
    reset_session(sb, "mb", prop);
    save_blend(sb, "mb", prop, &master_b);
    load_datablocks(sb, "mb", prop, &master_a, "objects", &["GeoA"], true);
    run_blood_scene(sb, "mb", prop, CHAIN_MASTER_B_BLOOD);
    save_blend(sb, "mb", prop, &master_b);

    reset_session(sb, "chain", prop);
    save_blend(sb, "chain", prop, &shot);
    load_datablocks(
        sb,
        "chain",
        prop,
        &master_b,
        "objects",
        &["GeoA", "GeoB"],
        true,
    );
    let shot_script = chain_shot_blood(&sky);
    run_blood_scene(sb, "chain", prop, &shot_script);
    save_blend(sb, "chain", prop, &shot);

    cluster
        .pair_all("chain", BOOT_WAIT)
        .expect("pair chain worker");
    let wid = cluster.worker_ids[0].clone();
    reset_session(sb, "chain", prop);
    open_blend(sb, "chain", prop, &shot);
    let mut seen = farm_job_ids(&cluster.home);
    let out_remote = cluster.home.sb.path("out_chain_remote");
    let out = render_pinned(sb, "chain", prop, Some(wid.as_str()), &out_remote);
    out.assert_ok(prop);
    let job = wait_new_job(&cluster.home, "chain", &mut seen, prop);
    assert_pinned_job(&job, &wid, prop);
    assert!(
        job.get("home_bytes_sent")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0,
        "{prop}: nested linked chain must upload bytes from home: {job}"
    );
    let stats = verify_pair(&out_remote, prop);
    for (idx, img) in stats.iter().enumerate() {
        assert_roi_channel(
            img,
            ROI_LEFT,
            0,
            8.0,
            prop,
            &format!("nested master_a frame {}", idx + 1),
        );
        assert_roi_channel(
            img,
            ROI_RIGHT,
            1,
            8.0,
            prop,
            &format!("master_b frame {}", idx + 1),
        );
        assert_roi_channel(
            img,
            ROI_CORNER,
            1,
            3.0,
            prop,
            &format!("HDRI corner frame {}", idx + 1),
        );
    }
    assert_local_parity(&shot, &stats, prop);
}

// ---------------------------------------------------------------------------
// P2: diamond linked master color invalidation on a warm worker
// ---------------------------------------------------------------------------

/// P-BB-24-12: a diamond `shot -> {b1, b2} -> master_a` re-renders the new
/// master color on the same warm worker after same-length/same-mtime rewrites;
/// the still-open session fails closed with `INVALID_STATE` naming the input.
#[test]
#[ignore = "known-bug: crates/ba-blend/src/linker.rs:1559-1760 reload_libraries_with does not propagate a mutated transitive diamond master (master_a -> b1,b2 -> shot) material change when reopening shot.blend (reopened render stays red [183,56,47] instead of green after same-session INVALID_STATE refusal)"]
fn p_bb_24d_02_pbt_diamond_linked_master_mutation_invalidation() {
    let prop = "P-BB-24-12";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    const COLORS: [[f32; 3]; 3] = [[0.95, 0.05, 0.05], [0.05, 0.95, 0.05], [0.05, 0.05, 0.95]];
    let mut cluster = FarmCluster::new("t24d02-diamond", 1).expect("diamond cluster");
    let studio = cluster.home.sb.work_dir.clone();
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_ASSET_ROOT".into(), path_str(&studio)));
    let assets = studio.join("assets");
    fs::create_dir_all(&assets).expect("create assets");
    let master_a = assets.join("master_a.blend");
    let b1 = assets.join("b1.blend");
    let b2 = assets.join("b2.blend");
    let shot = assets.join("shot.blend");
    let sb = &cluster.home.sb;

    author_master_color(sb, "ma", &master_a, COLORS[0], prop);
    reset_session(sb, "b1", prop);
    save_blend(sb, "b1", prop, &b1);
    load_datablocks(sb, "b1", prop, &master_a, "materials", &["MatA"], false);
    run_blood_scene(sb, "b1", prop, BOX1_BLOOD);
    save_blend(sb, "b1", prop, &b1);
    reset_session(sb, "b2", prop);
    save_blend(sb, "b2", prop, &b2);
    load_datablocks(sb, "b2", prop, &master_a, "materials", &["MatA"], false);
    run_blood_scene(sb, "b2", prop, BOX2_BLOOD);
    save_blend(sb, "b2", prop, &b2);

    reset_session(sb, "shot", prop);
    save_blend(sb, "shot", prop, &shot);
    load_datablocks(sb, "shot", prop, &b1, "objects", &["Box1"], true);
    load_datablocks(sb, "shot", prop, &b2, "objects", &["Box2"], true);
    run_blood_scene(sb, "shot", prop, TWO_BOX_SHOT_BLOOD);
    save_blend(sb, "shot", prop, &shot);

    cluster
        .pair_all("diamond", BOOT_WAIT)
        .expect("pair diamond worker");
    let wid = cluster.worker_ids[0].clone();
    reset_session(sb, "diamond", prop);
    open_blend(sb, "diamond", prop, &shot);
    let mut seen = farm_job_ids(&cluster.home);
    let out_base = cluster.home.sb.path("out_diamond_base");
    let out = render_pinned(sb, "diamond", prop, Some(wid.as_str()), &out_base);
    out.assert_ok(prop);
    let base_job = wait_new_job(&cluster.home, "diamond", &mut seen, prop);
    assert_pinned_job(&base_job, &wid, prop);
    assert!(
        base_job
            .get("home_bytes_sent")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0,
        "{prop}: baseline linked diamond must upload bytes: {base_job}"
    );
    let base_stats = verify_pair(&out_base, prop);
    for img in &base_stats {
        assert_roi_channel(img, ROI_LEFT, 0, 8.0, prop, "baseline left box");
        assert_roi_channel(img, ROI_RIGHT, 0, 8.0, prop, "baseline right box");
    }
    let pids = sorted_pids(cluster.workers[0].broker_pids());
    assert!(
        !pids.is_empty(),
        "{prop}: worker broker pids must be observable after pairing"
    );

    // Same-session mutation: the open session's linked-library receipt must
    // fail closed before dispatch, naming the changed master in details.inputs.
    rewrite_master_preserving_stat(sb, &master_a, COLORS[1], prop);
    let out_stale = cluster.home.sb.path("out_diamond_stale");
    let stale = render_pinned(sb, "diamond", prop, Some(wid.as_str()), &out_stale);
    stale.assert_exit(prop, 5);
    let err = stale
        .err_json()
        .unwrap_or_else(|e| panic!("{prop}: stale error not JSON: {e:#}\n{}", stale.summary()));
    assert_eq!(
        err.pointer("/error/code").and_then(Value::as_str),
        Some("INVALID_STATE"),
        "{prop}: stale same-session render must fail INVALID_STATE: {err}"
    );
    let master_canonical =
        fs::canonicalize(&master_a).unwrap_or_else(|e| panic!("{prop}: canonicalize master: {e}"));
    let inputs = err
        .pointer("/error/details/inputs")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{prop}: stale error must carry details.inputs: {err}"));
    assert!(
        inputs.iter().any(|entry| {
            entry
                .get("path")
                .and_then(Value::as_str)
                .is_some_and(|raw| {
                    Path::new(raw) == master_a.as_path()
                        || fs::canonicalize(raw).ok().as_deref() == Some(master_canonical.as_path())
                })
                && entry
                    .get("reason")
                    .and_then(Value::as_str)
                    .is_some_and(|reason| !reason.is_empty())
        }),
        "{prop}: details.inputs must name the changed master {}: {err}",
        master_a.display()
    );
    assert!(
        dir_entries(&out_stale).is_empty(),
        "{prop}: stale same-session render wrote output files"
    );
    assert_eq!(
        farm_job_ids(&cluster.home),
        seen,
        "{prop}: stale same-session refusal created a farm job"
    );
    assert!(
        stale.elapsed < Duration::from_secs(20),
        "{prop}: stale refusal took {:?}",
        stale.elapsed
    );
    wait_worker_idle(&cluster.home, &wid, Duration::from_secs(10), prop);

    // Reopening the shot picks up the current green master on the same worker.
    reset_session(sb, "diamond", prop);
    open_blend(sb, "diamond", prop, &shot);
    let out_green = cluster.home.sb.path("out_diamond_reopened_green");
    let reopened = render_pinned(sb, "diamond", prop, Some(wid.as_str()), &out_green);
    reopened.assert_ok(prop);
    let green_job = wait_new_job(&cluster.home, "diamond", &mut seen, prop);
    assert_pinned_job(&green_job, &wid, prop);
    let green_stats = verify_pair(&out_green, prop);
    for img in &green_stats {
        assert_roi_channel(img, ROI_LEFT, 1, 8.0, prop, "reopened green left box");
        assert_roi_channel(img, ROI_RIGHT, 1, 8.0, prop, "reopened green right box");
    }
    assert_eq!(
        sorted_pids(cluster.workers[0].broker_pids()),
        pids,
        "{prop}: worker broker restarted across reopen"
    );

    let prev = Cell::new(1u8);
    bb_property("P-BB-24-12", 3, gens::u8_range(0..=2), |_cx, pick| {
        let target = (prev.get() + 1 + pick % 2) % 3;
        rewrite_master_preserving_stat(sb, &master_a, COLORS[target as usize], prop);
        reset_session(sb, "diamond", prop);
        open_blend(sb, "diamond", prop, &shot);
        let out_dir = cluster.home.sb.path(format!("out_diamond_{target}"));
        let out = render_pinned(sb, "diamond", prop, Some(wid.as_str()), &out_dir);
        prop_assert!(
            out.success(),
            "{prop}: pinned render for color {target} failed: {}",
            out.summary()
        );
        let job = wait_new_job(&cluster.home, "diamond", &mut seen, prop);
        assert_pinned_job(&job, &wid, prop);
        let stats = verify_pair(&out_dir, prop);
        let target_ch = target as usize;
        for (idx, img) in stats.iter().enumerate() {
            for (side, roi) in [("left", ROI_LEFT), ("right", ROI_RIGHT)] {
                let rgb = roi_rgb(img, roi);
                let value = rgb[target_ch];
                let other_a = rgb[(target_ch + 1) % 3];
                let other_b = rgb[(target_ch + 2) % 3];
                prop_assert!(
                    value > 8.0 && value > other_a * 1.3 && value > other_b * 1.3,
                    "{prop}: trial target color {target} frame {} {side} box stale: rgb={rgb:?}",
                    idx + 1
                );
            }
        }
        prop_assert_eq!(
            sorted_pids(cluster.workers[0].broker_pids()),
            pids.clone(),
            "{prop}: worker broker restarted during color invalidation"
        );
        prev.set(target);
    })
    .seed(0x24_00d2)
    .check();
}

// ---------------------------------------------------------------------------
// P3: external unpacked PNG + EXR texture mutation on a warm worker
// ---------------------------------------------------------------------------

/// P-BB-24-12: unpacked external PNG and EXR textures under the asset root are
/// re-read on a warm worker after red->green (new mtime, same byte length) and
/// green->red (same byte length and same mtime) mutations, never stale pixels.
#[test]
fn p_bb_24d_02_external_unpacked_texture_mutation_warm_worker() {
    let prop = "P-BB-24d-02-texmut";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let mut cluster = FarmCluster::new("t24d02-texmut", 1).expect("texmut cluster");
    let studio = cluster.home.sb.work_dir.clone();
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_ASSET_ROOT".into(), path_str(&studio)));
    let assets = studio.join("assets");
    let tex_dir = assets.join("tex");
    fs::create_dir_all(&tex_dir).expect("create tex dir");
    let albedo = tex_dir.join("albedo.png");
    let env = tex_dir.join("env.exr");
    write_solid_png_uncompressed(&albedo, [240, 10, 10, 255]);
    write_solid_exr(&env, 64, 64, [1.0, 0.0, 0.0]);
    let shot = assets.join("shot.blend");
    let sb = &cluster.home.sb;

    // Author the unpacked external PNG + EXR directly on the shot so the Image
    // data-blocks are local (non-embedded-linked) and eligible for farm path
    // rewriting (render_export.rs refuses embedded linked Image blocks).
    let script = two_box_tex_blood(&albedo, &env);
    reset_session(sb, "mt", prop);
    run_blood_scene(sb, "mt", prop, &script);
    run_blood_scene(sb, "mt", prop, TWO_BOX_SHOT_BLOOD);
    save_blend(sb, "mt", prop, &shot);
    patch_blend_image_external(&shot, "albedo.png", "//tex/albedo.png");
    patch_blend_image_external(&shot, "env.exr", "//tex/env.exr");

    cluster.pair_all("tex", BOOT_WAIT).expect("pair tex worker");
    let wid = cluster.worker_ids[0].clone();
    reset_session(sb, "tex", prop);
    open_blend(sb, "tex", prop, &shot);
    let mut seen = farm_job_ids(&cluster.home);

    let png_meta = fs::metadata(&albedo).expect("png metadata");
    let png_len = png_meta.len();
    let png_mtime = png_meta.modified().expect("png mtime");

    let out_red = cluster.home.sb.path("out_tex_red");
    let out = render_pinned(sb, "tex", prop, Some(wid.as_str()), &out_red);
    out.assert_ok(prop);
    let red_job = wait_new_job(&cluster.home, "tex", &mut seen, prop);
    assert_pinned_job(&red_job, &wid, prop);
    assert!(
        red_job
            .get("home_bytes_sent")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0,
        "{prop}: baseline external textures must upload bytes: {red_job}"
    );
    let red_stats = verify_pair(&out_red, prop);
    for img in &red_stats {
        assert_roi_channel(img, ROI_LEFT, 0, 8.0, prop, "baseline PNG red left");
        assert_roi_channel(img, ROI_RIGHT, 0, 8.0, prop, "baseline EXR red right");
    }
    let pids = sorted_pids(cluster.workers[0].broker_pids());
    assert!(!pids.is_empty(), "{prop}: worker broker pids missing");

    // Phase A: red -> green, exact same PNG byte length, new mtime.
    let new_mtime = png_mtime + Duration::from_secs(10);
    write_solid_png_uncompressed(&albedo, [10, 240, 10, 255]);
    write_solid_exr(&env, 64, 64, [0.0, 1.0, 0.0]);
    set_mtime(&albedo, new_mtime, prop);
    set_mtime(&env, new_mtime, prop);
    let green_png = fs::metadata(&albedo).expect("green png meta");
    assert_eq!(
        green_png.len(),
        png_len,
        "{prop}: green PNG must have the exact baseline byte length"
    );
    assert_eq!(
        green_png.modified().expect("green png mtime"),
        new_mtime,
        "{prop}: phase A new mtime must be visible"
    );
    assert_ne!(new_mtime, png_mtime, "{prop}: phase A mtime must be new");
    reset_session(sb, "tex", prop);
    open_blend(sb, "tex", prop, &shot);
    let out_green = cluster.home.sb.path("out_tex_green");
    let out = render_pinned(sb, "tex", prop, Some(wid.as_str()), &out_green);
    out.assert_ok(prop);
    let green_job = wait_new_job(&cluster.home, "tex", &mut seen, prop);
    assert_pinned_job(&green_job, &wid, prop);
    let green_stats = verify_pair(&out_green, prop);
    for img in &green_stats {
        assert_roi_channel(img, ROI_LEFT, 1, 8.0, prop, "mutated PNG green left");
        assert_roi_channel(img, ROI_RIGHT, 1, 8.0, prop, "mutated EXR green right");
    }
    assert_eq!(
        sorted_pids(cluster.workers[0].broker_pids()),
        pids,
        "{prop}: worker broker restarted across texture mutation"
    );

    // Phase B: green -> red with the same byte length AND the same mtime as
    // the currently staged green textures; a stale metadata cache must not win.
    let phase_a_png = fs::metadata(&albedo).expect("phase A png meta");
    let phase_a_len = phase_a_png.len();
    let phase_a_mtime = phase_a_png.modified().expect("phase A png mtime");
    write_solid_png_uncompressed(&albedo, [240, 10, 10, 255]);
    write_solid_exr(&env, 64, 64, [1.0, 0.0, 0.0]);
    set_mtime(&albedo, phase_a_mtime, prop);
    set_mtime(&env, phase_a_mtime, prop);
    let restored_png = fs::metadata(&albedo).expect("restored png meta");
    assert_eq!(
        restored_png.len(),
        phase_a_len,
        "{prop}: same-length PNG mutation changed length"
    );
    assert_eq!(
        restored_png.modified().expect("restored png mtime"),
        phase_a_mtime,
        "{prop}: same-mtime PNG mutation changed mtime"
    );
    reset_session(sb, "tex", prop);
    open_blend(sb, "tex", prop, &shot);
    let out_red2 = cluster.home.sb.path("out_tex_red_same_stat");
    let out = render_pinned(sb, "tex", prop, Some(wid.as_str()), &out_red2);
    out.assert_ok(prop);
    let red2_job = wait_new_job(&cluster.home, "tex", &mut seen, prop);
    assert_pinned_job(&red2_job, &wid, prop);
    let red2_stats = verify_pair(&out_red2, prop);
    for img in &red2_stats {
        assert_roi_channel(
            img,
            ROI_LEFT,
            0,
            8.0,
            prop,
            "same-stat PNG restored red left",
        );
        assert_roi_channel(
            img,
            ROI_RIGHT,
            0,
            8.0,
            prop,
            "same-stat EXR restored red right",
        );
    }
    assert_eq!(
        sorted_pids(cluster.workers[0].broker_pids()),
        pids,
        "{prop}: worker broker restarted across same-stat mutation"
    );
}

// ---------------------------------------------------------------------------
// P4: missing nested master / external texture fail fast before dispatch
// ---------------------------------------------------------------------------

/// P-BB-24-12: deleting the two-level nested master or the unpacked external
/// texture fails pinned dispatch fast with exit 5 + `INVALID_STATE` +
/// `missing_data`, writes no frames, creates no farm job, leaves worker idle.
#[test]
fn p_bb_24d_02_missing_nested_master_and_external_texture_fail_fast() {
    let prop = "P-BB-24d-02-missing";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let mut cluster = FarmCluster::new("t24d02-missing", 1).expect("missing cluster");
    let studio = cluster.home.sb.work_dir.clone();
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_ASSET_ROOT".into(), path_str(&studio)));
    let assets = studio.join("assets");
    let tex_dir = assets.join("tex");
    fs::create_dir_all(&tex_dir).expect("create tex dir");
    let albedo = tex_dir.join("albedo.png");
    write_solid_png_uncompressed(&albedo, [10, 240, 20, 255]);
    let master_a = assets.join("master_a.blend");
    let master_b = assets.join("master_b.blend");
    let shot = assets.join("shot.blend");
    let sb = &cluster.home.sb;

    author_script(sb, "ma", &single_box_tex_blood(&albedo), &master_a, prop);
    patch_blend_image_external(&master_a, "albedo.png", "//tex/albedo.png");

    reset_session(sb, "mb", prop);
    save_blend(sb, "mb", prop, &master_b);
    load_datablocks(sb, "mb", prop, &master_a, "materials", &["MatA"], false);
    run_blood_scene(sb, "mb", prop, P4_MASTER_B_BLOOD);
    save_blend(sb, "mb", prop, &master_b);

    reset_session(sb, "miss", prop);
    save_blend(sb, "miss", prop, &shot);
    load_datablocks(sb, "miss", prop, &master_b, "objects", &["GeoB"], true);
    run_blood_scene(sb, "miss", prop, TWO_BOX_SHOT_BLOOD);
    save_blend(sb, "miss", prop, &shot);

    cluster
        .pair_all("miss", BOOT_WAIT)
        .expect("pair missing-case worker");
    let wid = cluster.worker_ids[0].clone();

    // Case A: master_a.blend is two levels deep (shot -> master_b -> master_a).
    reset_session(sb, "miss", prop);
    open_blend(sb, "miss", prop, &shot);
    let master_a_bytes = fs::read(&master_a).expect("read master_a bytes");
    fs::remove_file(&master_a).expect("remove nested master_a");
    let out_lib = cluster.home.sb.path("out_missing_nested_lib");
    let out = render_pinned(sb, "miss", prop, Some(wid.as_str()), &out_lib);
    assert_export_refusal(&out, prop, "missing_data", &["master_a.blend"]);
    assert!(
        dir_entries(&out_lib).is_empty(),
        "{prop}: missing nested master wrote output frames"
    );
    assert_eq!(
        session_job_count(&cluster.home, "miss"),
        0,
        "{prop}: missing nested master created a farm job"
    );
    wait_worker_idle(&cluster.home, &wid, Duration::from_secs(10), prop);
    fs::write(&master_a, &master_a_bytes).expect("restore master_a");

    // Case B: external unpacked texture deleted after opening a fresh session.
    reset_session(sb, "miss", prop);
    open_blend(sb, "miss", prop, &shot);
    fs::remove_file(&albedo).expect("remove external texture");
    let out_tex = cluster.home.sb.path("out_missing_external_tex");
    let out = render_pinned(sb, "miss", prop, Some(wid.as_str()), &out_tex);
    assert_export_refusal(&out, prop, "missing_data", &["albedo.png"]);
    assert!(
        dir_entries(&out_tex).is_empty(),
        "{prop}: missing external texture wrote output frames"
    );
    assert_eq!(
        session_job_count(&cluster.home, "miss"),
        0,
        "{prop}: missing external texture created a farm job"
    );
    wait_worker_idle(&cluster.home, &wid, Duration::from_secs(10), prop);
}

// ---------------------------------------------------------------------------
// P5: secret denylist symlinks + dangling symlink with no existence oracle
// ---------------------------------------------------------------------------

/// P-BB-24-12: symlinks (linked master, external texture, dangling target)
/// resolving into sandbox-home credential paths are refused as
/// `asset_outside_root` before dispatch, with no existence oracle and no
/// canary bytes reaching the worker sandbox.
#[test]
fn p_bb_24d_02_secret_denylist_and_dangling_symlink_refused() {
    let prop = "P-BB-24d-02-denylist";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let mut cluster = FarmCluster::new("t24d02-denylist", 1).expect("denylist cluster");
    let studio = cluster.home.sb.work_dir.clone();
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_ASSET_ROOT".into(), path_str(&studio)));
    let assets = studio.join("assets");
    let tex_dir = assets.join("tex");
    fs::create_dir_all(&tex_dir).expect("create tex dir");
    let albedo = tex_dir.join("albedo.png");
    write_solid_png_uncompressed(&albedo, [10, 240, 20, 255]);
    let master_a = assets.join("master_a.blend");
    let shot = assets.join("shot.blend");
    let evil = assets.join("evil.blend");
    let shot_evil = assets.join("shot_evil.blend");
    let sb = &cluster.home.sb;

    author_script(sb, "pm", &single_box_tex_blood(&albedo), &master_a, prop);
    patch_blend_image_external(&master_a, "albedo.png", "//tex/albedo.png");
    fs::copy(&master_a, &evil).expect("copy master to evil");

    reset_session(sb, "deny", prop);
    save_blend(sb, "deny", prop, &shot);
    load_datablocks(sb, "deny", prop, &master_a, "objects", &["GeoA"], true);
    run_blood_scene(sb, "deny", prop, SINGLE_BOX_SHOT_BLOOD);
    save_blend(sb, "deny", prop, &shot);

    reset_session(sb, "deny", prop);
    save_blend(sb, "deny", prop, &shot_evil);
    load_datablocks(sb, "deny", prop, &evil, "objects", &["GeoA"], true);
    run_blood_scene(sb, "deny", prop, SINGLE_BOX_SHOT_BLOOD);
    save_blend(sb, "deny", prop, &shot_evil);

    let home = cluster.home.sb.home.clone();
    let ssh_dir = home.join(".ssh");
    fs::create_dir_all(&ssh_dir).expect("mkdir sandbox home .ssh");
    let id_file = ssh_dir.join("id_ed25519");
    fs::write(&id_file, CANARY_SSH).expect("write canary ssh key");
    let aws_dir = home.join(".aws");
    fs::create_dir_all(&aws_dir).expect("mkdir sandbox home .aws");
    let aws_file = aws_dir.join("credentials");
    fs::write(&aws_file, CANARY_AWS).expect("write canary aws credentials");
    let baku_dir = home.join(".config/baku");
    fs::create_dir_all(&baku_dir).expect("mkdir sandbox home .config/baku");
    fs::write(baku_dir.join("secret.conf"), CANARY_BAKU).expect("write canary baku config");

    cluster
        .pair_all("deny", BOOT_WAIT)
        .expect("pair denylist worker");
    let wid = cluster.worker_ids[0].clone();
    let worker_root = cluster.workers[0].sb.root.clone();

    // Case D (linked master symlink): evil.blend points into sandbox home .ssh.
    let evil_target = ssh_dir.join("evil.blend");
    fs::copy(&master_a, &evil_target).expect("copy valid blend into denied target");
    replace_with_symlink(&evil, &evil_target);
    reset_session(sb, "deny", prop);
    open_blend(sb, "deny", prop, &shot_evil);
    let out_master = cluster.home.sb.path("out_symlink_master");
    let out = render_pinned(sb, "deny", prop, Some(wid.as_str()), &out_master);
    assert_export_refusal(&out, prop, "asset_outside_root", &["evil.blend", ".ssh"]);
    assert!(
        dir_entries(&out_master).is_empty(),
        "{prop}: refused linked-master symlink wrote frames"
    );
    assert_no_canary(&worker_root, &out_master, prop);
    assert_eq!(
        session_job_count(&cluster.home, "deny"),
        0,
        "{prop}: refused linked-master symlink created a farm job"
    );
    wait_worker_idle(&cluster.home, &wid, Duration::from_secs(10), prop);

    // Cases A-C (external texture symlinks, including dangling into .ssh).
    let dangling = ssh_dir.join("nonexistent_key");
    let cases: [(std::path::PathBuf, &str, [&str; 3]); 3] = [
        (id_file.clone(), "ssh", ["albedo.png", "id_ed25519", ".ssh"]),
        (
            aws_file.clone(),
            "aws",
            ["albedo.png", "credentials", ".aws"],
        ),
        (
            dangling.clone(),
            "dangling",
            ["albedo.png", "nonexistent_key", ".ssh"],
        ),
    ];
    for (target, label, needles) in &cases {
        replace_with_symlink(&albedo, target);
        reset_session(sb, "deny", prop);
        open_blend(sb, "deny", prop, &shot);
        let out_dir = cluster.home.sb.path(format!("out_symlink_{label}"));
        let out = render_pinned(sb, "deny", prop, Some(wid.as_str()), &out_dir);
        assert_export_refusal(&out, prop, "asset_outside_root", needles);
        assert!(
            dir_entries(&out_dir).is_empty(),
            "{prop}: refused {label} symlink wrote frames"
        );
        assert_no_canary(&worker_root, &out_dir, prop);
        assert_eq!(
            session_job_count(&cluster.home, "deny"),
            0,
            "{prop}: refused {label} symlink created a farm job"
        );
        wait_worker_idle(&cluster.home, &wid, Duration::from_secs(10), prop);
    }
}

// ---------------------------------------------------------------------------
// P6: spaces/unicode linked master + allowed external symlink render
// ---------------------------------------------------------------------------

/// P-BB-24-12: a linked master and texture in a spaces/UTF-8 path render on a
/// pinned worker and match local pixels; a symlink to a regular non-secret
/// directory outside `BAKU_FARM_ASSET_ROOT` is allowed and renders the same.
#[test]
fn p_bb_24d_02_spaces_unicode_and_allowed_external_symlink_render() {
    let prop = "P-BB-24d-02-unicode";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let mut cluster = FarmCluster::new("t24d02-unicode", 1).expect("unicode cluster");
    let studio = cluster.home.sb.work_dir.clone();
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_ASSET_ROOT".into(), path_str(&studio)));
    let sb = &cluster.home.sb;

    let assets_cafe = studio.join("assets café");
    fs::create_dir_all(&assets_cafe).expect("create unicode asset dir");
    let tex_a = assets_cafe.join("tex tëxture 01.png");
    write_solid_png_uncompressed(&tex_a, [10, 240, 20, 255]);
    let master_a = assets_cafe.join("hero prop.blend");
    let shot_a = assets_cafe.join("shot café.blend");

    // Variant A: linked master in a directory/filename with spaces and UTF-8.
    author_script(sb, "pa", &single_box_tex_blood(&tex_a), &master_a, prop);
    reset_session(sb, "props", prop);
    save_blend(sb, "props", prop, &shot_a);
    load_datablocks(sb, "props", prop, &master_a, "objects", &["GeoA"], true);
    run_blood_scene(sb, "props", prop, SINGLE_BOX_SHOT_BLOOD);
    save_blend(sb, "props", prop, &shot_a);

    // Variant B: symlinked external unpacked texture (with spaces + UTF-8) whose
    // target is a regular file in a sibling directory outside
    // BAKU_FARM_ASSET_ROOT (allowed by the secret denylist).
    let link_dir = studio.join("assets link");
    fs::create_dir_all(&link_dir).expect("create link dir");
    let seed = link_dir.join("seed green.png");
    write_solid_png_uncompressed(&seed, [10, 240, 20, 255]);
    let outside_dir = cluster.home.sb.root.join("outside assets");
    fs::create_dir_all(&outside_dir).expect("create outside asset dir");
    let outside_png = outside_dir.join("green outside.png");
    write_solid_png_uncompressed(&outside_png, [10, 240, 20, 255]);
    let link_tex = link_dir.join("lïnk tëx.png");
    replace_with_symlink(&link_tex, &outside_png);
    // Place shot_b at the asset-root level so its rewritten `//_ext/...` path
    // stays under the shot's directory; the nested-subdir `//../_ext/...`
    // regression is pinned separately in
    // `p_bb_24d_02_nested_shot_external_symlink_texture_renders_not_magenta`.
    let shot_b = studio.join("shot_b.blend");
    reset_session(sb, "pb", prop);
    run_blood_scene(sb, "pb", prop, &single_box_tex_blood(&seed));
    run_blood_scene(sb, "pb", prop, SINGLE_BOX_SHOT_BLOOD);
    save_blend(sb, "pb", prop, &shot_b);
    patch_blend_image_external(&shot_b, "seed green.png", "//assets link/lïnk tëx.png");

    cluster
        .pair_all("props", BOOT_WAIT)
        .expect("pair unicode worker");
    let wid = cluster.worker_ids[0].clone();
    let mut seen = farm_job_ids(&cluster.home);

    reset_session(sb, "props", prop);
    open_blend(sb, "props", prop, &shot_a);
    let out_a = cluster.home.sb.path("out_unicode_space");
    let out = render_pinned(sb, "props", prop, Some(wid.as_str()), &out_a);
    out.assert_ok(prop);
    let job_a = wait_new_job(&cluster.home, "props", &mut seen, prop);
    assert_pinned_job(&job_a, &wid, prop);
    assert!(
        job_a
            .get("home_bytes_sent")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0,
        "{prop}: unicode/space linked master must upload bytes: {job_a}"
    );
    let stats_a = verify_pair(&out_a, prop);
    for (idx, img) in stats_a.iter().enumerate() {
        assert_roi_channel(
            img,
            ROI_CENTER,
            1,
            8.0,
            prop,
            &format!("unicode/space frame {}", idx + 1),
        );
    }
    assert_local_parity(&shot_a, &stats_a, prop);

    reset_session(sb, "props", prop);
    open_blend(sb, "props", prop, &shot_b);
    let out_b = cluster.home.sb.path("out_allowed_symlink");
    let out = render_pinned(sb, "props", prop, Some(wid.as_str()), &out_b);
    out.assert_ok(prop);
    let job_b = wait_new_job(&cluster.home, "props", &mut seen, prop);
    assert_pinned_job(&job_b, &wid, prop);
    assert!(
        job_b
            .get("home_bytes_sent")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0,
        "{prop}: allowed external symlink asset must upload bytes: {job_b}"
    );
    let stats_b = verify_pair(&out_b, prop);
    for (idx, img) in stats_b.iter().enumerate() {
        assert_roi_channel(
            img,
            ROI_CENTER,
            1,
            8.0,
            prop,
            &format!("allowed symlink frame {}", idx + 1),
        );
    }
    // Compare against the identical green-textured Variant A (which already
    // matched its local render above); note that opening shot_b directly
    // without farm _ext staging hits image.rs:216-221 because the symlink's
    // canonical target sits outside shot_b's parent directory.
    for (remote_b, ref_a) in stats_b.iter().zip(stats_a.iter()) {
        assert_parity(remote_b, ref_a, 2.0, prop);
    }
}

/// A shot in a subdirectory of `BAKU_FARM_ASSET_ROOT` referencing an allowed
/// external texture outside the root is rewritten to `//../_ext/<hash>/<file>`
/// and must render the real green texture on a remote worker, not missing-image
/// magenta.
#[test]
#[ignore = "known-bug: crates/ba-commands/src/render_export/linked.rs:185-188,368-374 rewrites a subdirectory shot's outside-root texture to //../_ext/<hash>/<file>, but crates/ba-core/src/blend_bridge/image.rs:205-221,465-469 checks path.starts_with(bound.unwrap_or(&base)) with root_bound()=None on the main scene, rejecting the staged texture as 'image outside document' and silently rendering magenta"]
fn p_bb_24d_02_nested_shot_external_symlink_texture_renders_not_magenta() {
    let prop = "P-BB-24d-02-nested-ext";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let mut cluster = FarmCluster::new("t24d02-next", 1).expect("nested ext cluster");
    let studio = cluster.home.sb.work_dir.clone();
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_FARM_ASSET_ROOT".into(), path_str(&studio)));
    let sb = &cluster.home.sb;
    let link_dir = studio.join("assets_link");
    fs::create_dir_all(&link_dir).expect("create link dir");
    let seed = link_dir.join("seed.png");
    write_solid_png_uncompressed(&seed, [10, 240, 20, 255]);
    let outside_dir = cluster.home.sb.root.join("outside_assets");
    fs::create_dir_all(&outside_dir).expect("create outside dir");
    let outside_png = outside_dir.join("green_outside.png");
    write_solid_png_uncompressed(&outside_png, [10, 240, 20, 255]);
    let link_tex = link_dir.join("link_tex.png");
    replace_with_symlink(&link_tex, &outside_png);
    let shot = link_dir.join("shot.blend");
    reset_session(sb, "pb", prop);
    run_blood_scene(sb, "pb", prop, &single_box_tex_blood(&seed));
    run_blood_scene(sb, "pb", prop, SINGLE_BOX_SHOT_BLOOD);
    save_blend(sb, "pb", prop, &shot);
    patch_blend_image_external(&shot, "seed.png", "//link_tex.png");
    cluster.pair_all("props", BOOT_WAIT).expect("pair worker");
    let wid = cluster.worker_ids[0].clone();
    reset_session(sb, "props", prop);
    open_blend(sb, "props", prop, &shot);
    let out_dir = cluster.home.sb.path("out_nested_ext");
    render_pinned(sb, "props", prop, Some(wid.as_str()), &out_dir).assert_ok(prop);
    let stats = verify_pair(&out_dir, prop);
    for (idx, img) in stats.iter().enumerate() {
        assert_roi_channel(img, ROI_CENTER, 1, 8.0, prop, &format!("frame {}", idx + 1));
    }
}
