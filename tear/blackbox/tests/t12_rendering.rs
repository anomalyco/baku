//! T12 — Still & sequence rendering (Workbench/Wireframe preview, Cycles CPU,
//! denoise, film transparency, EXR/AOV, bloom, sequence, contact sheet, warm/cold,
//! isolation, worker fail-closed, GPU variants).
//!
//! Black-box only: talks to `ba` / `ba-daemon` through the CLI, Blood scripts,
//! the v6 JSON-RPC socket, and independent file oracles (PNG/EXR/MP4).
#![cfg(unix)]

use ba_tear_bb::oracles::{
    ExrChannelStats, ExrInfo, ImageStats, file_sha256, image_diff, read_exr, read_image, read_mp4,
    write_sine_wav,
};
use ba_tear_bb::{
    Client, Daemon, DaemonOpts, ErrorCode, Sandbox, SandboxOpts, bb_property, require_cycles,
    require_edit_lib, require_gpu,
};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use tear_pbt::prelude::*;

// ---------------------------------------------------------------------------
// Shared scripts and helpers
// ---------------------------------------------------------------------------

/// Scene used by most tests: animated red emitter box + blue box + area light +
/// camera, Cycles scene engine, Standard view transform, frames 1..=4.
const SCENE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.frame_range(1, 4)?
    s.fps(24)?
    s.sky(0.01, 0.01, 0.02)?
    s.render_engine("CYCLES")?
    s.color_config(baku.ColorConfig { view_transform: "Standard", look: "", exposure: 0.0, gamma: 1.0 })?
    let red = s.material("Red", baku.pbr(0.8, 0.05, 0.05, 0.0, 0.5).emit(1.0, 0.05, 0.02, 8.0))?
    let blue = s.material("Blue", baku.pbr(0.05, 0.1, 0.8, 0.0, 0.5))?
    let _ = s.light(baku.area(120.0, 2.0).at(0.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5))?
    let o = s.box("RedBox", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(red)?
    let _ = s.box("BlueBox", 0.6, 0.6, 0.6)?.at(1.4, 0.4, 0.3)?.mat(blue)?
    let _ = o.key_loc(1u32, -0.6, 0.0, 0.5)?
    let _ = o.key_loc(2u32, 0.0, 0.0, 0.5)?
    let _ = o.key_loc(3u32, 0.6, 0.0, 0.5)?
    let _ = o.key_loc(4u32, 0.0, 0.0, 0.5)?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(35.0).at(0.0, -5.0, 1.2).look_at(0.0, 0.0, 0.5) })?
    s.frame(1u32)?
}
"#;

/// Worker-free Workbench/Wireframe preview scene rendered through the Blood FFI
/// (s.render Film.engine), parameterized by size, engine, object/camera offset and
/// output path so a PBT reuses one compiled script.
const PREVIEW_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let w = baku.arg_u32("w", 64u32)
    let h = baku.arg_u32("h", 48u32)
    let engine = baku.arg_str("engine", "WORKBENCH")
    let out = baku.arg_str("out", "preview.png")
    let x = baku.arg_f32("x", 0.0)
    let cx = baku.arg_f32("cx", 0.0)
    s.frame_range(1, 3)?
    s.sky(0.05, 0.06, 0.08)?
    let red = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let blue = s.material("Blue", baku.pbr(0.1, 0.2, 0.8, 0.0, 0.5))?
    let _ = s.light(baku.area(120.0, 2.0).at(0.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5))?
    let _ = s.box("RedBox", 1.0, 1.0, 1.0)?.at(x, 0.0, 0.5)?.mat(red)?
    let _ = s.box("BlueBox", 0.5, 0.5, 0.5)?.at(1.4, 0.3, 0.3)?.mat(blue)?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(35.0).at(cx, -5.0, 1.2).look_at(0.0, 0.0, 0.5) })?
    s.frame(1u32)?
    s.render(baku.Film { width: w, height: h, samples: 1u32, device: "CPU", engine: engine }, out, 1u32)?
}
"#;

/// Scene for the isolation test: static box, two camera markers (frames 4 and 5),
/// current frame 5; resolution/samples come from session.reset.
const ISOLATION_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.frame_range(1, 10)?
    s.fps(24)?
    s.sky(0.02, 0.02, 0.03)?
    s.render_engine("CYCLES")?
    let m = s.material("Clay", baku.pbr(0.7, 0.7, 0.7, 0.0, 0.5))?
    let _ = s.box("Box", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(m)?
    s.shot(baku.Shot { frame: 4u32, name: "F4", camera: baku.camera(35.0).at(0.0, -5.0, 1.2).look_at(0.0, 0.0, 0.5) })?
    s.shot(baku.Shot { frame: 5u32, name: "F5", camera: baku.camera(35.0).at(1.5, -5.0, 1.4).look_at(0.0, 0.0, 0.5) })?
    s.frame(5u32)?
}
"#;

fn start_supervised(sb: &Sandbox, session: &str) -> Daemon {
    Daemon::start_in(sb, DaemonOpts::supervised(session))
        .unwrap_or_else(|f| panic!("start supervised daemon {session}: {f:?}"))
}

fn start_supervised_gpu(sb: &Sandbox, session: &str) -> Daemon {
    Daemon::start_in(sb, DaemonOpts::supervised(session).gpu(true))
        .unwrap_or_else(|f| panic!("start supervised gpu daemon {session}: {f:?}"))
}

fn rpc_ok(client: &mut Client, cmd: &str, params: Value, prop: &str) -> Value {
    client
        .ok(cmd, params)
        .unwrap_or_else(|f| panic!("{prop}: {cmd} failed: {f:?}"))
}

fn rpc_err(
    client: &mut Client,
    cmd: &str,
    params: Value,
    prop: &str,
    code: ErrorCode,
) -> ba_tear_bb::ErrorBody {
    let reply = client
        .call(cmd, params)
        .unwrap_or_else(|f| panic!("{prop}: {cmd} transport error: {f:?}"));
    reply
        .expect_err(prop, code)
        .unwrap_or_else(|f| panic!("{prop}: {f:?}"))
}

fn run_scene(sb: &Sandbox, session: &str, script: &str, extra: &[&str]) {
    let out = sb
        .run_blood(session, script, extra)
        .unwrap_or_else(|e| panic!("run blood script: {e:#}"));
    out.assert_ok("P-BB-12-setup");
}

fn assert_png_file(path: &Path, prop: &str) -> ImageStats {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{prop}: read {}: {e}", path.display()));
    assert!(
        bytes.len() > 8 && bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "{prop}: {} is not a PNG file",
        path.display()
    );
    read_image(path).unwrap_or_else(|e| panic!("{prop}: decode {}: {e:#}", path.display()))
}

fn assert_stats_match(img: &ImageStats, stats: &Value, prop: &str) {
    assert_eq!(
        stats["width"].as_u64(),
        Some(u64::from(img.width)),
        "{prop}: stats width mismatch"
    );
    assert_eq!(
        stats["height"].as_u64(),
        Some(u64::from(img.height)),
        "{prop}: stats height mismatch"
    );
    let mean = stats["mean_luma"]
        .as_f64()
        .unwrap_or_else(|| panic!("{prop}: stats.mean_luma missing: {stats}"));
    let oracle = img.mean_luma / 255.0;
    assert!(
        (mean - oracle).abs() <= 0.002,
        "{prop}: stats mean_luma {mean} != independent oracle {oracle}"
    );
    let blank = stats["is_blank"]
        .as_bool()
        .unwrap_or_else(|| panic!("{prop}: stats.is_blank missing: {stats}"));
    assert!(!blank, "{prop}: rendered image reported is_blank=true");
    assert!(
        img.mean_luma > 0.5,
        "{prop}: independent oracle found blank image (mean luma {})",
        img.mean_luma
    );
    assert!(
        img.luma_stddev > 0.01,
        "{prop}: independent oracle found no contrast (stddev {})",
        img.luma_stddev
    );
}

fn leaf_channel<'a>(info: &'a ExrInfo, layer_needle: &str, leaf: &str) -> Option<&'a ExrChannelStats> {
    info.channels.iter().find_map(|(name, ch)| {
        let leaf_ok = name == leaf || name.ends_with(&format!(".{leaf}"));
        (leaf_ok && name.contains(layer_needle)).then_some(ch)
    })
}

fn assert_exr_finite(info: &ExrInfo, prop: &str) {
    for (name, ch) in &info.channels {
        assert_eq!(ch.nan_count, 0, "{prop}: NaN in EXR channel {name}");
        assert_eq!(ch.inf_count, 0, "{prop}: Inf in EXR channel {name}");
    }
}

fn expected_dims(width: u32, height: u32, percentage: u32) -> (u32, u32) {
    let w = ((u64::from(width) * u64::from(percentage)) / 100).max(1) as u32;
    let h = ((u64::from(height) * u64::from(percentage)) / 100).max(1) as u32;
    (w, h)
}

fn unique_path(sb: &Sandbox, name: &str) -> String {
    sb.path(name).to_string_lossy().into_owned()
}

/// P-BB-12-1: Workbench and wireframe CPU preview renders at arbitrary sizes are
/// valid PNGs, non-blank, have content contrast, and are byte-identical on repeat.
#[test]
fn p_bb_12_1_workbench_wireframe_preview_pbt() {
    let sb = Sandbox::new("t12-wb-pbt").expect("sandbox");
    let mut daemon = start_supervised(&sb, "wb");

    let mut case = 0u32;
    let prop = bb_property(
        "P-BB-12-1",
        6,
        gens::tuple((
            gens::constant_from(vec!["WORKBENCH", "WIREFRAME"]),
            gens::u32_range(24..=64),
            gens::u32_range(18..=48),
        )),
        |_cx, (engine, width, height)| {
            case += 1;
            let prop_id = format!("P-BB-12-1#{case}");
            let p1 = unique_path(&sb, &format!("wb_{case}_a.png"));
            let p2 = unique_path(&sb, &format!("wb_{case}_b.png"));
            let w = width.to_string();
            let h = height.to_string();
            for out in [p1.as_str(), p2.as_str()] {
                let res = sb
                    .run_blood_args(
                        "wb",
                        PREVIEW_BLOOD,
                        &["--reset", "--no-qa"],
                        &[("w", w.as_str()), ("h", h.as_str()), ("engine", engine), ("out", out)],
                    )
                    .unwrap_or_else(|e| panic!("{prop_id}: run preview: {e:#}"));
                prop_assert!(
                    res.success(),
                    "{}: preview {} render failed: {}",
                    prop_id,
                    engine,
                    res.summary()
                );
            }
            let img = assert_png_file(Path::new(&p1), &prop_id);
            prop_assert_eq!(img.width, width, "{}: PNG width", prop_id);
            prop_assert_eq!(img.height, height, "{}: PNG height", prop_id);
            prop_assert!(
                img.mean_luma > 0.5 && img.luma_stddev > 0.01,
                "{}: preview is blank (mean {} stddev {})",
                prop_id,
                img.mean_luma,
                img.luma_stddev
            );
            prop_assert!(
                img.distinct_colors >= 2,
                "{}: preview has only {} color(s)",
                prop_id,
                img.distinct_colors
            );
            let bytes1 = fs::read(&p1).expect("read first");
            let bytes2 = fs::read(&p2).expect("read second");
            prop_assert_eq!(
                bytes1,
                bytes2,
                "{}: repeated {} render is not byte-identical",
                prop_id,
                engine
            );
        },
    );
    prop.check();
    daemon.finish().expect("M-ALL-3: clean daemon teardown after workbench PBT");
}

/// P-BB-12-1: Wireframe differs from workbench, camera and object moves change
/// pixels, ba run --preset preview renders the requested size, and repeat renders
/// are byte-identical.
#[test]
fn p_bb_12_1_workbench_wireframe_camera_and_object_move() {
    let sb = Sandbox::new("t12-wb-move").expect("sandbox");
    let mut daemon = start_supervised(&sb, "move");

    let wb = unique_path(&sb, "m_wb.png");
    let wire = unique_path(&sb, "m_wire.png");
    let wb_repeat = unique_path(&sb, "m_wb_repeat.png");
    let wb_cam = unique_path(&sb, "m_wb_cam.png");
    let wb_obj = unique_path(&sb, "m_wb_obj.png");
    let run_wb = unique_path(&sb, "m_run_wb.png");

    let render = |out: &str, engine: &str, x: &str, cx: &str| {
        let out_cmd = sb
            .run_blood_args(
                "move",
                PREVIEW_BLOOD,
                &["--reset", "--no-qa"],
                &[
                    ("w", "64"),
                    ("h", "48"),
                    ("engine", engine),
                    ("x", x),
                    ("cx", cx),
                    ("out", out),
                ],
            )
            .unwrap_or_else(|e| panic!("run preview {engine}: {e:#}"));
        out_cmd.assert_ok("P-BB-12-1");
    };

    render(&wb, "WORKBENCH", "0.0", "0.0");
    render(&wb_repeat, "WORKBENCH", "0.0", "0.0");
    assert_eq!(
        fs::read(&wb).unwrap(),
        fs::read(&wb_repeat).unwrap(),
        "P-BB-12-1: repeat workbench render differs"
    );
    let wb_img = assert_png_file(Path::new(&wb), "P-BB-12-1");
    assert_eq!((wb_img.width, wb_img.height), (64, 48));
    assert!(wb_img.mean_luma > 0.5 && wb_img.luma_stddev > 0.01);

    render(&wire, "WIREFRAME", "0.0", "0.0");
    let wire_img = assert_png_file(Path::new(&wire), "P-BB-12-1");
    let diff = image_diff(&wb_img, &wire_img).expect("diff wireframe");
    assert!(
        diff.changed_frac > 0.005 && diff.mae > 0.05,
        "P-BB-12-1: wireframe must differ from workbench: {diff:?}"
    );

    // Camera move changes the framing and therefore the pixels.
    render(&wb_cam, "WORKBENCH", "0.0", "2.2");
    let cam_img = assert_png_file(Path::new(&wb_cam), "P-BB-12-1");
    let cam_diff = image_diff(&wb_img, &cam_img).expect("diff camera move");
    assert!(
        cam_diff.changed_frac > 0.05,
        "P-BB-12-1: camera move must change pixels: {cam_diff:?}"
    );

    // Object move changes the silhouette and therefore the pixels.
    render(&wb_obj, "WORKBENCH", "1.2", "0.0");
    let obj_img = assert_png_file(Path::new(&wb_obj), "P-BB-12-1");
    let obj_diff = image_diff(&wb_img, &obj_img).expect("diff object move");
    assert!(
        obj_diff.changed_frac > 0.01,
        "P-BB-12-1: object move must change pixels: {obj_diff:?}"
    );

    // ba run --preset workbench --render (post-render preview path, GPU-free CPU).
    let out = sb
        .run_blood(
            "move",
            SCENE_BLOOD,
            &[
                "--reset",
                "--no-qa",
                "--preset",
                "workbench",
                "--size",
                "48x36",
                "--render",
                &run_wb,
            ],
        )
        .expect("ba run --preset workbench --render");
    out.assert_ok("P-BB-12-1");
    let run_img = assert_png_file(Path::new(&run_wb), "P-BB-12-1");
    assert_eq!((run_img.width, run_img.height), (48, 36));
    assert!(run_img.mean_luma > 0.5, "P-BB-12-1: CLI preview render blank");

    daemon.finish().expect("M-ALL-3: clean daemon teardown");
}

/// P-BB-12-5: Cycles CPU still renders at varied tiny sizes/samples are valid
/// PNGs, non-blank, red-dominant on the emissive scene, deterministic on repeat,
/// and their stats match the independent PNG oracle.
#[test]
fn p_bb_12_5_cycles_cpu_png_pbt() {
    if require_cycles("P-BB-12-5").is_none() {
        return;
    }
    let sb = Sandbox::new("t12-cyc-pbt").expect("sandbox");
    let mut daemon = start_supervised(&sb, "cyc");
    run_scene(&sb, "cyc", SCENE_BLOOD, &["--reset", "--no-qa"]);

    let mut case = 0u32;
    let prop = bb_property(
        "P-BB-12-5",
        4,
        gens::tuple((
            gens::u32_range(32..=64),
            gens::u32_range(24..=48),
            gens::u32_range(1..=3),
            gens::constant_from(vec![50u32, 100u32]),
        )),
        |_cx, (width, height, samples, percentage)| {
            case += 1;
            let prop_id = format!("P-BB-12-5#{case}");
            let p1 = unique_path(&sb, &format!("cyc_{case}_a.png"));
            let p2 = unique_path(&sb, &format!("cyc_{case}_b.png"));
            let (exp_w, exp_h) = expected_dims(width, height, percentage);
            let mut client = daemon
                .client()
                .unwrap_or_else(|f| panic!("{prop_id}: connect: {f:?}"));
            let mut params = json!({
                "engine": "CYCLES",
                "device": "CPU",
                "frame": 2,
                "width": width,
                "height": height,
                "percentage": percentage,
                "samples": samples,
                "denoise": false,
                "file_format": "PNG",
                "path": p1,
            });
            let res = rpc_ok(&mut client, "render.frame", params.clone(), &prop_id);
            prop_assert_eq!(res["width"].as_u64(), Some(u64::from(exp_w)), "{}: width", prop_id);
            prop_assert_eq!(res["height"].as_u64(), Some(u64::from(exp_h)), "{}: height", prop_id);
            prop_assert_eq!(res["file_format"].as_str(), Some("PNG"), "{}: format", prop_id);
            prop_assert_eq!(res["samples"].as_u64(), Some(u64::from(samples)), "{}: samples", prop_id);
            let img = assert_png_file(Path::new(&p1), &prop_id);
            prop_assert_eq!(img.width, exp_w, "{}: PNG width", prop_id);
            prop_assert_eq!(img.height, exp_h, "{}: PNG height", prop_id);
            assert_stats_match(&img, &res["stats"], &prop_id);
            prop_assert!(
                img.max_rgb[0] >= 80,
                "{}: no bright red emitter pixel (max rgb {:?})",
                prop_id,
                img.max_rgb
            );
            let red_dominant = img.rgba.as_chunks::<4>().0.iter().any(|px| {
                px[0] >= 80 && f64::from(px[0]) > f64::from(px[2]) * 1.2
            });
            prop_assert!(
                red_dominant,
                "{}: no red-dominant emitter pixel (max rgb {:?})",
                prop_id,
                img.max_rgb
            );

            params["path"] = json!(p2);
            rpc_ok(&mut client, "render.frame", params, &prop_id);
            let img2 = assert_png_file(Path::new(&p2), &prop_id);
            let d = image_diff(&img, &img2).expect("diff repeat");
            prop_assert!(
                d.mae <= 1.5 && d.max_err <= 4,
                "{}: Cycles CPU repeat differs: {d:?}",
                prop_id
            );
        },
    );
    prop.check();
    daemon.finish().expect("M-ALL-3: clean daemon teardown after Cycles PBT");
}

/// P-BB-12-5: Cycles CPU denoise override on both render.frame and
/// `ba run --denoise/--no-denoise` succeeds, preserves dimensions, and produces
/// finite, non-blank output.
#[test]
fn p_bb_12_5_cycles_denoise_toggle_via_frame_and_run() {
    if require_cycles("P-BB-12-5").is_none() {
        return;
    }
    let sb = Sandbox::new("t12-denoise").expect("sandbox");
    let mut daemon = start_supervised(&sb, "den");
    run_scene(&sb, "den", SCENE_BLOOD, &["--reset", "--no-qa"]);
    let mut client = daemon.client().expect("client");

    let noisy = unique_path(&sb, "denoise_off.png");
    let clean = unique_path(&sb, "denoise_on.png");
    let mut base = json!({
        "engine": "CYCLES",
        "device": "CPU",
        "frame": 2,
        "width": 48,
        "height": 36,
        "samples": 1,
        "file_format": "PNG",
    });
    base["path"] = json!(noisy);
    base["denoise"] = json!(false);
    let r_off = rpc_ok(&mut client, "render.frame", base.clone(), "P-BB-12-5");
    base["path"] = json!(clean);
    base["denoise"] = json!(true);
    let r_on = rpc_ok(&mut client, "render.frame", base, "P-BB-12-5");

    let off = assert_png_file(Path::new(&noisy), "P-BB-12-5");
    let on = assert_png_file(Path::new(&clean), "P-BB-12-5");
    assert_eq!((off.width, off.height), (48, 36), "P-BB-12-5: denoise off dims");
    assert_eq!((on.width, on.height), (48, 36), "P-BB-12-5: denoise on dims");
    assert_stats_match(&off, &r_off["stats"], "P-BB-12-5");
    assert_stats_match(&on, &r_on["stats"], "P-BB-12-5");
    assert_eq!(r_on["samples"].as_u64(), Some(1), "P-BB-12-5: sample override echoed");

    // ba run --render with --no-denoise and --denoise (post_render path).
    let run_off = unique_path(&sb, "run_denoise_off.png");
    let run_on = unique_path(&sb, "run_denoise_on.png");
    let out = sb
        .run_blood(
            "den",
            SCENE_BLOOD,
            &[
                "--reset",
                "--no-qa",
                "--device",
                "CPU",
                "--at",
                "2",
                "--size",
                "32x24",
                "--spp",
                "1",
                "--no-denoise",
                "--render",
                &run_off,
            ],
        )
        .expect("ba run --no-denoise");
    let env_off = out.result().unwrap_or_else(|e| panic!("P-BB-12-5: {e:#}"));
    assert_eq!(env_off["ok"], true, "P-BB-12-5: ba run --no-denoise envelope");
    let img_run_off = assert_png_file(Path::new(&run_off), "P-BB-12-5");

    let out = sb
        .run_blood(
            "den",
            SCENE_BLOOD,
            &[
                "--reset",
                "--no-qa",
                "--device",
                "CPU",
                "--at",
                "2",
                "--size",
                "32x24",
                "--spp",
                "1",
                "--denoise",
                "--render",
                &run_on,
            ],
        )
        .expect("ba run --denoise");
    let env_on = out.result().unwrap_or_else(|e| panic!("P-BB-12-5: {e:#}"));
    assert_eq!(env_on["ok"], true, "P-BB-12-5: ba run --denoise envelope");
    let img_run_on = assert_png_file(Path::new(&run_on), "P-BB-12-5");
    assert_eq!((img_run_off.width, img_run_off.height), (32, 24));
    assert_eq!((img_run_on.width, img_run_on.height), (32, 24));
    assert!(img_run_off.mean_luma > 0.5, "P-BB-12-5: --no-denoise blank");
    assert!(img_run_on.mean_luma > 0.5, "P-BB-12-5: --denoise blank");

    daemon.finish().expect("M-ALL-3: clean daemon teardown");
}

/// P-BB-12-5: A warm render equals a repeat warm render and a cold daemon render
/// of the saved .blend of the same scene (Cycles CPU, no denoise, fixed frame).
#[test]
fn p_bb_12_5_warm_vs_cold_render_parity() {
    if require_cycles("P-BB-12-5").is_none() {
        return;
    }
    let sb = Sandbox::new("t12-warm-cold").expect("sandbox");
    let mut warm = start_supervised(&sb, "warm");
    run_scene(&sb, "warm", SCENE_BLOOD, &["--reset", "--no-qa"]);

    let warm1 = unique_path(&sb, "warm1.png");
    let warm2 = unique_path(&sb, "warm2.png");
    let blend = unique_path(&sb, "scene.blend");
    let cold_png = unique_path(&sb, "cold.png");

    let params = json!({
        "engine": "CYCLES",
        "device": "CPU",
        "frame": 2,
        "width": 32,
        "height": 24,
        "samples": 1,
        "denoise": false,
        "file_format": "PNG",
    });
    let mut p = params.clone();
    p["path"] = json!(warm1);
    let mut wc = warm.client().expect("warm client");
    rpc_ok(&mut wc, "render.frame", p, "P-BB-12-5");
    let mut p = params.clone();
    p["path"] = json!(warm2);
    rpc_ok(&mut wc, "render.frame", p, "P-BB-12-5");
    rpc_ok(&mut wc, "session.save", json!({"path": blend, "copy": true}), "P-BB-12-5");

    let mut cold = start_supervised(&sb, "cold");
    let mut cc = cold.client().expect("cold client");
    rpc_ok(&mut cc, "session.open", json!({"path": blend}), "P-BB-12-5");
    let mut p = params;
    p["path"] = json!(cold_png);
    rpc_ok(&mut cc, "render.frame", p, "P-BB-12-5");

    let w1 = assert_png_file(Path::new(&warm1), "P-BB-12-5");
    let w2 = assert_png_file(Path::new(&warm2), "P-BB-12-5");
    let c = assert_png_file(Path::new(&cold_png), "P-BB-12-5");
    assert_eq!((w1.width, w1.height), (32, 24));
    assert_eq!((c.width, c.height), (32, 24));
    let repeat = image_diff(&w1, &w2).expect("warm repeat diff");
    assert!(
        repeat.mae <= 1.5 && repeat.max_err <= 4,
        "P-BB-12-5: warm repeat render differs: {repeat:?}"
    );
    let parity = image_diff(&w1, &c).expect("warm cold diff");
    assert!(
        parity.mae <= 1.5 && parity.max_err <= 4,
        "P-BB-12-5: warm vs cold render differs: {parity:?}"
    );

    warm.finish().expect("M-ALL-3: warm teardown");
    cold.finish().expect("M-ALL-3: cold teardown");
}

/// P-BB-12-2: film_transparent yields alpha=0 background and alpha>0 object on
/// PNG, and alpha 0 background / alpha 1 object on single-layer OPEN_EXR.
#[test]
fn p_bb_12_2_film_transparent_png_and_exr() {
    if require_cycles("P-BB-12-2").is_none() {
        return;
    }
    let sb = Sandbox::new("t12-transparent").expect("sandbox");
    let mut daemon = start_supervised(&sb, "tr");
    run_scene(&sb, "tr", SCENE_BLOOD, &["--reset", "--no-qa"]);
    let mut client = daemon.client().expect("client");

    let png_t = unique_path(&sb, "transparent.png");
    let png_o = unique_path(&sb, "opaque.png");
    let exr_t = unique_path(&sb, "transparent.exr");
    let exr_o = unique_path(&sb, "opaque.exr");

    let base = json!({
        "engine": "CYCLES",
        "device": "CPU",
        "frame": 2,
        "width": 32,
        "height": 24,
        "samples": 1,
        "denoise": false,
        "file_format": "PNG",
    });
    let mut p = base.clone();
    p["path"] = json!(png_t);
    p["film_transparent"] = json!(true);
    rpc_ok(&mut client, "render.frame", p, "P-BB-12-2");
    let mut p = base.clone();
    p["path"] = json!(png_o);
    p["film_transparent"] = json!(false);
    rpc_ok(&mut client, "render.frame", p, "P-BB-12-2");

    let trans = assert_png_file(Path::new(&png_t), "P-BB-12-2");
    let opaque = assert_png_file(Path::new(&png_o), "P-BB-12-2");
    assert_eq!(trans.pixel(0, 0)[3], 0, "P-BB-12-2: transparent PNG corner must have alpha 0");
    assert_eq!(
        trans.pixel(trans.width - 1, trans.height - 1)[3],
        0,
        "P-BB-12-2: transparent PNG opposite corner must have alpha 0"
    );
    assert!(
        trans.non_transparent_frac > 0.02 && trans.non_transparent_frac < 0.9,
        "P-BB-12-2: transparent PNG must contain an alpha>0 object: {}",
        trans.non_transparent_frac
    );
    let mut solid_center = 0u32;
    for y in 6..18u32 {
        for x in 8..24u32 {
            if trans.pixel(x, y)[3] > 200 {
                solid_center += 1;
            }
        }
    }
    assert!(
        solid_center > 8,
        "P-BB-12-2: transparent PNG center should contain a solid alpha object, got {solid_center} pixels"
    );
    assert_eq!(opaque.pixel(0, 0)[3], 255, "P-BB-12-2: opaque PNG corner must have alpha 255");
    assert_eq!(
        opaque.pixel(opaque.width - 1, opaque.height - 1)[3],
        255,
        "P-BB-12-2: opaque PNG opposite corner must have alpha 255"
    );

    // Single-layer OPEN_EXR with film_transparent true/false.
    let mut p = base.clone();
    p["file_format"] = json!("OPEN_EXR");
    p["path"] = json!(exr_t);
    p["film_transparent"] = json!(true);
    let res = rpc_ok(&mut client, "render.frame", p, "P-BB-12-2");
    let mut p = base;
    p["file_format"] = json!("OPEN_EXR");
    p["path"] = json!(exr_o);
    p["film_transparent"] = json!(false);
    rpc_ok(&mut client, "render.frame", p, "P-BB-12-2");

    let info_t = read_exr(Path::new(&exr_t)).expect("read transparent EXR");
    let info_o = read_exr(Path::new(&exr_o)).expect("read opaque EXR");
    assert_eq!((info_t.width, info_t.height), (32, 24));
    assert_exr_finite(&info_t, "P-BB-12-2");
    assert_exr_finite(&info_o, "P-BB-12-2");
    let alpha_t = leaf_channel(&info_t, "", "A").expect("P-BB-12-2: EXR alpha channel");
    assert!(
        alpha_t.min <= 1e-4,
        "P-BB-12-2: transparent EXR background alpha min {} != 0",
        alpha_t.min
    );
    assert!(
        alpha_t.max > 0.5 && alpha_t.nonzero_count > 0,
        "P-BB-12-2: transparent EXR object alpha max {} <= 0.5",
        alpha_t.max
    );
    let alpha_o = leaf_channel(&info_o, "", "A").expect("P-BB-12-2: opaque EXR alpha channel");
    assert!(
        alpha_o.min >= 0.99,
        "P-BB-12-2: opaque EXR alpha min {} != 1",
        alpha_o.min
    );
    assert_eq!(
        res["sha256"].as_str(),
        Some(file_sha256(Path::new(&exr_t)).unwrap().as_str()),
        "P-BB-12-2: EXR result sha256 must match the written file"
    );

    daemon.finish().expect("M-ALL-3: clean daemon teardown");
}

/// P-BB-12-2: OPEN_EXR_MULTILAYER with AOV passes writes named layers with
/// finite depth/normal/albedo/emission channels, linear HDR beauty > 1.0 on the
/// bright emitter, and a consistent EXR window/sha256 receipt.
#[test]
fn p_bb_12_2_exr_multilayer_aov_channels_and_hdr() {
    if require_cycles("P-BB-12-2").is_none() {
        return;
    }
    let sb = Sandbox::new("t12-exr-aov").expect("sandbox");
    let mut daemon = start_supervised(&sb, "exr");
    run_scene(&sb, "exr", SCENE_BLOOD, &["--reset", "--no-qa"]);
    let mut client = daemon.client().expect("client");

    let out = unique_path(&sb, "aov_multilayer.exr");
    let w = 48u32;
    let h = 36u32;
    let res = rpc_ok(
        &mut client,
        "render.frame",
        json!({
            "engine": "CYCLES",
            "device": "CPU",
            "frame": 2,
            "width": w,
            "height": h,
            "samples": 2,
            "denoise": false,
            "file_format": "OPEN_EXR_MULTILAYER",
            "passes": ["beauty", "depth", "normal", "albedo", "emission"],
            "path": out,
        }),
        "P-BB-12-2",
    );
    assert_eq!(res["width"].as_u64(), Some(u64::from(w)));
    assert_eq!(res["height"].as_u64(), Some(u64::from(h)));
    assert_eq!(res["file_format"].as_str(), Some("OPEN_EXR_MULTILAYER"));
    assert_eq!(res["canvas"], json!([w, h]), "P-BB-12-2: canvas receipt");
    assert_eq!(
        res["displayWindow"],
        json!([0, 0, w - 1, h - 1]),
        "P-BB-12-2: displayWindow receipt"
    );
    assert_eq!(
        res["dataWindow"],
        json!([0, 0, w - 1, h - 1]),
        "P-BB-12-2: dataWindow receipt"
    );
    assert_eq!(
        res["sha256"].as_str(),
        Some(file_sha256(Path::new(&out)).unwrap().as_str()),
        "P-BB-12-2: EXR sha256 receipt"
    );
    let magic = fs::read(&out).expect("read exr");
    assert!(
        magic.len() > 8 && magic.starts_with(&[0x76, 0x2f, 0x31, 0x01]),
        "P-BB-12-2: {} is not an OpenEXR file",
        out
    );

    let info = read_exr(Path::new(&out)).expect("read multilayer EXR");
    assert_eq!((info.width, info.height), (w as usize, h as usize));
    assert_exr_finite(&info, "P-BB-12-2");
    assert!(
        info.layer_count >= 5,
        "P-BB-12-2: expected multilayer EXR with named AOV layers, got {} layers",
        info.layer_count
    );

    let combined_r = leaf_channel(&info, "Combined", "R").expect("P-BB-12-2: Combined.R");
    let combined_g = leaf_channel(&info, "Combined", "G").expect("P-BB-12-2: Combined.G");
    let combined_b = leaf_channel(&info, "Combined", "B").expect("P-BB-12-2: Combined.B");
    assert!(
        combined_r.max > 1.5,
        "P-BB-12-2: linear beauty should preserve HDR > 1.0 on the bright emitter, max R={}",
        combined_r.max
    );
    assert!(
        combined_g.nonzero_count > 0 && combined_b.nonzero_count > 0,
        "P-BB-12-2: beauty channels must contain scene content"
    );
    if let Some(a) = leaf_channel(&info, "Combined", "A") {
        assert!(
            a.min >= -1e-3 && a.max <= 1.001,
            "P-BB-12-2: beauty alpha out of 0..1: min {} max {}",
            a.min,
            a.max
        );
    }

    let depth = leaf_channel(&info, "Depth", "Z").expect("P-BB-12-2: Depth layer Z");
    assert!(
        depth.min >= 0.0 && depth.max.is_finite() && depth.max > 1.0,
        "P-BB-12-2: depth channel invalid: min {} max {}",
        depth.min,
        depth.max
    );
    assert!(depth.nonzero_count > 0, "P-BB-12-2: depth channel has no hit pixels");
    let center_idx = ((h / 2) * w + (w / 2)) as usize;
    let center_depth = depth.samples[center_idx];
    assert!(
        center_depth.is_finite() && center_depth > 0.5 && center_depth < 100.0,
        "P-BB-12-2: center depth {} is not a plausible hit distance",
        center_depth
    );
    assert!(
        depth.max >= center_depth,
        "P-BB-12-2: max depth {} should be >= center depth {}",
        depth.max,
        center_depth
    );

    let normal_channels: Vec<&ExrChannelStats> = info
        .channels
        .iter()
        .filter(|(k, _)| k.contains("Normal"))
        .map(|(_, v)| v)
        .collect();
    assert_eq!(
        normal_channels.len(),
        3,
        "P-BB-12-2: Normal layer must have 3 channels: {:?}",
        info.channels.keys().collect::<Vec<_>>()
    );
    for ch in &normal_channels {
        assert!(
            ch.min.abs() <= 1.5 && ch.max.abs() <= 1.5 && ch.nonzero_count > 0,
            "P-BB-12-2: normal channel out of range: min {} max {} nonzero {}",
            ch.min,
            ch.max,
            ch.nonzero_count
        );
    }

    let albedo_channels: Vec<&ExrChannelStats> = info
        .channels
        .iter()
        .filter(|(k, _)| k.contains("DiffCol"))
        .map(|(_, v)| v)
        .collect();
    assert_eq!(albedo_channels.len(), 3, "P-BB-12-2: albedo layer channels");
    assert!(
        albedo_channels.iter().all(|c| c.min >= -1e-3 && c.max < 4.0 && c.nonzero_count > 0),
        "P-BB-12-2: albedo channel values out of range"
    );
    let emit_channels: Vec<&ExrChannelStats> = info
        .channels
        .iter()
        .filter(|(k, _)| k.contains("Emit"))
        .map(|(_, v)| v)
        .collect();
    assert_eq!(emit_channels.len(), 3, "P-BB-12-2: emission layer channels");
    assert!(
        emit_channels.iter().any(|c| c.max > 1.0),
        "P-BB-12-2: emission AOV should capture the HDR emitter (>1.0)"
    );

    daemon.finish().expect("M-ALL-3: clean daemon teardown");
}

/// P-BB-12-6: render.frame bloom adds a halo around the bright emitter, honors
/// FOG_GLOW vs BLOOM and threshold, rejects invalid bloom parameters with
/// VALIDATION_ERROR, and leaves scene render settings unchanged.
#[test]
fn p_bb_12_6_bloom_halo_params_and_validation() {
    if require_cycles("P-BB-12-6").is_none() {
        return;
    }
    let sb = Sandbox::new("t12-bloom").expect("sandbox");
    let mut daemon = start_supervised(&sb, "bloom");
    run_scene(&sb, "bloom", SCENE_BLOOD, &["--reset", "--no-qa"]);
    let mut client = daemon.client().expect("client");

    let before = rpc_ok(&mut client, "scene.inspect", json!({}), "P-BB-12-6");
    let base = json!({
        "engine": "CYCLES",
        "device": "CPU",
        "frame": 2,
        "width": 64,
        "height": 48,
        "samples": 2,
        "denoise": false,
        "file_format": "PNG",
    });

    let off_p = unique_path(&sb, "bloom_off.png");
    let on_p = unique_path(&sb, "bloom_on.png");
    let fog_p = unique_path(&sb, "bloom_fog.png");
    let high_p = unique_path(&sb, "bloom_high_threshold.png");

    let mut p = base.clone();
    p["path"] = json!(off_p);
    p["bloom"] = json!(false);
    rpc_ok(&mut client, "render.frame", p, "P-BB-12-6");

    let mut p = base.clone();
    p["path"] = json!(on_p);
    p["bloom"] = json!(true);
    rpc_ok(&mut client, "render.frame", p, "P-BB-12-6");

    let mut p = base.clone();
    p["path"] = json!(fog_p);
    p["bloom"] = json!({"glare_type": "FOG_GLOW", "threshold": 1.0, "strength": 0.35, "size": 7, "quality": "HIGH"});
    rpc_ok(&mut client, "render.frame", p, "P-BB-12-6");

    let mut p = base;
    p["path"] = json!(high_p);
    p["bloom"] = json!({"glare_type": "BLOOM", "threshold": 80.0, "strength": 0.35, "size": 7, "quality": "HIGH"});
    rpc_ok(&mut client, "render.frame", p, "P-BB-12-6");

    let off = assert_png_file(Path::new(&off_p), "P-BB-12-6");
    let on = assert_png_file(Path::new(&on_p), "P-BB-12-6");
    let fog = assert_png_file(Path::new(&fog_p), "P-BB-12-6");
    let high = assert_png_file(Path::new(&high_p), "P-BB-12-6");
    let d_on = image_diff(&off, &on).expect("bloom diff");
    assert!(
        d_on.changed_frac > 0.002 && d_on.mae > 0.01,
        "P-BB-12-6: bloom did not change the image: {d_on:?}"
    );
    assert!(
        on.mean_luma > off.mean_luma + 0.0002,
        "P-BB-12-6: bloom halo should add light: off {} on {}",
        off.mean_luma,
        on.mean_luma
    );
    let d_fog = image_diff(&on, &fog).expect("fog glow diff");
    assert!(
        d_fog.changed_frac > 0.0005,
        "P-BB-12-6: FOG_GLOW must differ from BLOOM: {d_fog:?}"
    );
    assert!(
        high.mean_luma <= on.mean_luma + 0.0002,
        "P-BB-12-6: threshold 80 should suppress the emitter halo: high {} bloom {}",
        high.mean_luma,
        on.mean_luma
    );

    for bad in [
        json!({"size": 5}),
        json!({"size": 10}),
        json!({"glare_type": "STARBURST"}),
        json!({"quality": "ULTRA"}),
        json!({"threshold": -1.0}),
    ] {
        let err = rpc_err(
            &mut client,
            "render.frame",
            json!({
                "engine": "CYCLES",
                "device": "CPU",
                "width": 32,
                "height": 24,
                "samples": 1,
                "path": unique_path(&sb, "bad_bloom.png"),
                "bloom": bad,
            }),
            "P-BB-12-6",
            ErrorCode::ValidationError,
        );
        assert!(
            err.fix_hint.as_deref().is_some_and(|h| !h.is_empty()),
            "P-BB-12-6: validation error needs a fix_hint"
        );
    }
    assert!(
        !sb.path("bad_bloom.png").exists(),
        "P-BB-12-6: rejected bloom render must not write an output file"
    );

    let after = rpc_ok(&mut client, "scene.inspect", json!({}), "P-BB-12-6");
    for key in ["engine", "frame_current", "resolution", "samples", "camera"] {
        assert_eq!(
            after[key], before[key],
            "P-BB-12-6: scene.{key} changed after bloom renders"
        );
    }

    daemon.finish().expect("M-ALL-3: clean daemon teardown");
}

/// P-BB-12-4: render.sequence writes exactly the stepped/sparse frames requested,
/// creates missing output directories, animated frames differ, sparse results
/// equal the range render per frame, and invalid combinations are rejected.
#[test]
fn p_bb_12_4_render_sequence_pbt_range_step_sparse() {
    if require_cycles("P-BB-12-4").is_none() {
        return;
    }
    let sb = Sandbox::new("t12-seq-pbt").expect("sandbox");
    let mut daemon = start_supervised(&sb, "seq");
    run_scene(&sb, "seq", SCENE_BLOOD, &["--reset", "--no-qa"]);

    let mut case = 0u32;
    let prop = bb_property(
        "P-BB-12-4",
        4,
        gens::tuple((
            gens::u32_range(1..=2),
            gens::u32_range(1..=3),
            gens::u32_range(1..=2),
            gens::bool(),
        )),
        |_cx, (start, span, step, sparse)| {
            case += 1;
            let prop_id = format!("P-BB-12-4#{case}");
            let end = start + span;
            let expected: Vec<i64> = if sparse {
                vec![i64::from(start), i64::from(end)]
            } else {
                let mut f = start;
                let mut out = Vec::new();
                while f <= end {
                    out.push(i64::from(f));
                    f += step;
                }
                out
            };
            let out_dir = unique_path(&sb, &format!("seq_{case}/nested"));
            let mut client = daemon
                .client()
                .unwrap_or_else(|f| panic!("{prop_id}: connect: {f:?}"));
            let mut params = json!({
                "out_dir": out_dir,
                "width": 32,
                "height": 24,
                "samples": 1,
                "engine": "CYCLES",
                "device": "CPU",
                "file_format": "PNG",
                "denoise": false,
                "detail": true,
            });
            if sparse {
                params["frames"] = json!([end, start]);
            } else {
                params["frame_start"] = json!(start);
                params["frame_end"] = json!(end);
                params["frame_step"] = json!(step);
            }
            let res = rpc_ok(&mut client, "render.sequence", params, &prop_id);
            prop_assert_eq!(
                res["frames_rendered"].as_u64(),
                Some(expected.len() as u64),
                "{}: frames_rendered",
                prop_id
            );
            prop_assert_eq!(
                res["resolution"],
                json!([32, 24, 100]),
                "{}: resolution",
                prop_id
            );
            prop_assert!(matches!(res.get("file_format").and_then(Value::as_str), None | Some("PNG")), "{}: unexpected file_format: {}", prop_id, res["file_format"]);
            let rows = res["frames"].as_array().expect("frames array");
            prop_assert_eq!(rows.len(), expected.len(), "{}: frames rows", prop_id);
            let mut seen = Vec::new();
            for row in rows {
                let frame = row["frame"].as_i64().expect("frame row number");
                seen.push(frame);
                let p = row["path"].as_str().expect("frame row path");
                let img = assert_png_file(Path::new(p), &prop_id);
                prop_assert_eq!(img.width, 32, "{}: frame {} width", prop_id, frame);
                prop_assert_eq!(img.height, 24, "{}: frame {} height", prop_id, frame);
                prop_assert!(img.mean_luma > 0.5, "{}: frame {} is blank", prop_id, frame);
            }
            prop_assert_eq!(seen.clone(), expected, "{}: frame list", prop_id);
            let mut on_disk = Vec::new();
            if let Ok(rd) = fs::read_dir(&out_dir) {
                for e in rd.flatten() {
                    on_disk.push(e.file_name().to_string_lossy().into_owned());
                }
            }
            on_disk.sort();
            prop_assert_eq!(
                on_disk.len(),
                expected.len(),
                "{}: unexpected files in out_dir: {on_disk:?}",
                prop_id
            );
            for frame in &seen {
                let name = format!("frame_{frame:04}.png");
                prop_assert!(
                    on_disk.contains(&name),
                    "{}: missing {name} in {on_disk:?}",
                    prop_id
                );
            }
        },
    );
    prop.check();
    daemon.finish().expect("M-ALL-3: clean daemon teardown after sequence PBT");
}

/// P-BB-12-4: explicit sequence tests: animated object changes pixels across
/// frames, sparse frames match the range render, rejections are VALIDATION_ERROR,
/// and encode_mp4+audio writes a valid 2-track MP4 when the edit lib exists.
#[test]
fn p_bb_12_4_sequence_animation_sparse_mp4_and_audio() {
    if require_cycles("P-BB-12-4").is_none() {
        return;
    }
    let has_edit = require_edit_lib("P-BB-12-4").is_some();
    let sb = Sandbox::new("t12-seq").expect("sandbox");
    let mut daemon = start_supervised(&sb, "seqdet");
    run_scene(&sb, "seqdet", SCENE_BLOOD, &["--reset", "--no-qa"]);
    let mut client = daemon.client().expect("client");

    let range_dir = unique_path(&sb, "seq_range");
    let range = rpc_ok(
        &mut client,
        "render.sequence",
        json!({
            "out_dir": range_dir,
            "frame_start": 1,
            "frame_end": 3,
            "frame_step": 1,
            "width": 32,
            "height": 24,
            "samples": 1,
            "engine": "CYCLES",
            "device": "CPU",
            "file_format": "PNG",
            "denoise": false,
            "detail": true,
        }),
        "P-BB-12-4",
    );
    assert_eq!(range["frames_rendered"].as_u64(), Some(3));
    let f1 = assert_png_file(&Path::new(&range_dir).join("frame_0001.png"), "P-BB-12-4");
    let f2 = assert_png_file(&Path::new(&range_dir).join("frame_0002.png"), "P-BB-12-4");
    let f3 = assert_png_file(&Path::new(&range_dir).join("frame_0003.png"), "P-BB-12-4");
    let d12 = image_diff(&f1, &f2).expect("frame 1 vs 2");
    let d23 = image_diff(&f2, &f3).expect("frame 2 vs 3");
    let d13 = image_diff(&f1, &f3).expect("frame 1 vs 3");
    assert!(
        d12.changed_frac > 0.002 && d12.mae > 0.02,
        "P-BB-12-4: animated frame 1 vs 2 should differ: {d12:?}"
    );
    assert!(
        d23.changed_frac > 0.002 && d23.mae > 0.02,
        "P-BB-12-4: animated frame 2 vs 3 should differ: {d23:?}"
    );
    assert!(
        d13.mae > d12.mae || d13.changed_frac > 0.002,
        "P-BB-12-4: animated frame 1 vs 3 should differ: {d13:?}"
    );

    let sparse_dir = unique_path(&sb, "seq_sparse/deep");
    let sparse = rpc_ok(
        &mut client,
        "render.sequence",
        json!({
            "out_dir": sparse_dir,
            "frames": [3, 1],
            "width": 32,
            "height": 24,
            "samples": 1,
            "engine": "CYCLES",
            "device": "CPU",
            "file_format": "PNG",
            "denoise": false,
            "detail": true,
        }),
        "P-BB-12-4",
    );
    assert_eq!(sparse["frames_rendered"].as_u64(), Some(2));
    let s1 = assert_png_file(&Path::new(&sparse_dir).join("frame_0001.png"), "P-BB-12-4");
    let s3 = assert_png_file(&Path::new(&sparse_dir).join("frame_0003.png"), "P-BB-12-4");
    assert!(!Path::new(&sparse_dir).join("frame_0002.png").exists());
    let ds1 = image_diff(&f1, &s1).expect("sparse vs range frame 1");
    let ds3 = image_diff(&f3, &s3).expect("sparse vs range frame 3");
    assert!(
        ds1.mae <= 1.5 && ds1.max_err <= 4,
        "P-BB-12-4: sparse frame 1 != range frame 1: {ds1:?}"
    );
    assert!(
        ds3.mae <= 1.5 && ds3.max_err <= 4,
        "P-BB-12-4: sparse frame 3 != range frame 3: {ds3:?}"
    );

    let bad_dir = unique_path(&sb, "seq_bad");
    for params in [
        json!({"out_dir": bad_dir, "frames": [1, 2], "frame_start": 1, "frame_end": 2}),
        json!({"out_dir": bad_dir, "frame_start": 1, "frame_end": 2, "frame_step": 0}),
        json!({"out_dir": bad_dir, "frame_start": 1, "frame_end": 2, "file_format": "OPEN_EXR", "encode_mp4": "x.mp4"}),
        json!({"out_dir": bad_dir, "frame_start": 1, "frame_end": 2, "audio": unique_path(&sb, "no.mp4.wav")}),
    ] {
        rpc_err(
            &mut client,
            "render.sequence",
            params,
            "P-BB-12-4",
            ErrorCode::ValidationError,
        );
    }
    assert!(
        !Path::new(&bad_dir).exists(),
        "P-BB-12-4: rejected sequence must not create out_dir"
    );

    if has_edit {
        let wav = sb.path("tone.wav");
        write_sine_wav(&wav, 440.0, 48_000, 1, 0.25, 0.4).expect("write wav");
        let mp4_dir = unique_path(&sb, "seq_mp4");
        let res = rpc_ok(
            &mut client,
            "render.sequence",
            json!({
                "out_dir": mp4_dir,
                "frame_start": 1,
                "frame_end": 2,
                "frame_step": 1,
                "width": 32,
                "height": 24,
                "samples": 1,
                "engine": "CYCLES",
                "device": "CPU",
                "file_format": "PNG",
                "denoise": false,
                "fps": 24,
                "encode_mp4": "clip.mp4",
                "audio": wav.to_string_lossy(),
                "detail": true,
            }),
            "P-BB-12-4",
        );
        let video_path = Path::new(
            res["video_path"]
                .as_str()
                .unwrap_or_else(|| panic!("P-BB-12-4: video_path missing: {res}")),
        )
        .to_path_buf();
        assert!(
            video_path.is_file(),
            "P-BB-12-4: video {} does not exist",
            video_path.display()
        );
        let mp4 = read_mp4(&video_path).expect("parse MP4");
        assert!(mp4.has_ftyp && mp4.has_moov && mp4.has_mdat, "P-BB-12-4: MP4 boxes");
        let video = mp4.video_track().expect("P-BB-12-4: MP4 video track");
        assert_eq!(video.handler, "vide");
        assert_eq!(video.codec, "avc1");
        assert_eq!((video.width, video.height), (32, 24));
        assert!(video.sample_count >= 2, "P-BB-12-4: video sample_count");
        assert!(
            (video.duration_secs - 2.0 / 24.0).abs() < 0.06,
            "P-BB-12-4: video duration {} not ~2/24 s",
            video.duration_secs
        );
        let audio = mp4.audio_track().expect("P-BB-12-4: MP4 audio track");
        assert_eq!(audio.handler, "soun");
        assert_eq!(audio.codec, "mp4a");
        assert_eq!(audio.audio_channels, 2, "P-BB-12-4: AAC audio is 48 kHz stereo");
        assert_eq!(audio.audio_sample_rate, 48_000);
        assert!(
            audio.duration_secs > 0.04,
            "P-BB-12-4: audio duration {} too short",
            audio.duration_secs
        );
    }

    daemon.finish().expect("M-ALL-3: clean daemon teardown");
}

/// P-BB-12-3: contact sheet grid dimensions, cells.json rects/labels/frames and
/// non-blank tiles follow the layout equations for random frame counts, columns,
/// tile sizes, gutters and label positions.
#[test]
fn p_bb_12_3_contact_sheet_layout_pbt() {
    if require_cycles("P-BB-12-3").is_none() {
        return;
    }
    let sb = Sandbox::new("t12-sheet-pbt").expect("sandbox");
    let mut daemon = start_supervised(&sb, "sheet");
    run_scene(&sb, "sheet", SCENE_BLOOD, &["--reset", "--no-qa"]);

    let mut case = 0u32;
    let prop = bb_property(
        "P-BB-12-3",
        4,
        gens::tuple((
            gens::u32_range(16..=32),
            gens::u32_range(16..=32),
            gens::u32_range(1..=3),
            gens::u32_range(0..=4),
            gens::u32_range(1..=3),
            gens::constant_from(vec!["none", "above", "over"]),
        )),
        |_cx, (tile_w, tile_h, req_cols, gutter, n_frames, label_position)| {
            case += 1;
            let prop_id = format!("P-BB-12-3#{case}");
            let frames: Vec<u32> = (1..=n_frames).collect();
            let cols = req_cols.min(n_frames).max(1);
            let rows = n_frames.div_ceil(cols);
            let band = if label_position == "above" { 11u32 } else { 0u32 };
            let exp_w = cols * tile_w + (cols + 1) * gutter;
            let exp_h = rows * (tile_h + band) + (rows + 1) * gutter;
            let sheet = unique_path(&sb, &format!("sheet_{case}.png"));
            let mut client = daemon
                .client()
                .unwrap_or_else(|f| panic!("{prop_id}: connect: {f:?}"));
            let res = rpc_ok(
                &mut client,
                "render.contact_sheet",
                json!({
                    "path": sheet,
                    "frames": frames,
                    "cols": req_cols,
                    "tile_width": tile_w,
                    "tile_height": tile_h,
                    "gutter": gutter,
                    "label_scale": 1,
                    "label_position": label_position,
                    "samples": 1,
                    "device": "CPU",
                    "alpha": false,
                }),
                &prop_id,
            );
            prop_assert_eq!(res["width"].as_u64(), Some(u64::from(exp_w)), "{}: sheet width", prop_id);
            prop_assert_eq!(res["height"].as_u64(), Some(u64::from(exp_h)), "{}: sheet height", prop_id);
            prop_assert_eq!(res["cols"].as_u64(), Some(u64::from(cols)), "{}: cols", prop_id);
            prop_assert_eq!(res["rows"].as_u64(), Some(u64::from(rows)), "{}: rows", prop_id);
            let img = assert_png_file(Path::new(&sheet), &prop_id);
            prop_assert_eq!(img.width, exp_w, "{}: PNG width", prop_id);
            prop_assert_eq!(img.height, exp_h, "{}: PNG height", prop_id);

            let cells_path = res["cells"].as_str().expect("cells sidecar path");
            let doc: Value = serde_json::from_slice(
                &fs::read(cells_path).unwrap_or_else(|e| panic!("{}: read cells: {e}", prop_id)),
            )
            .unwrap_or_else(|e| panic!("{}: parse cells: {e}", prop_id));
            let cells = doc["cells"].as_array().expect("cells array");
            prop_assert_eq!(cells.len(), frames.len(), "{}: cell count", prop_id);
            for (i, cell) in cells.iter().enumerate() {
                let col = (i as u32) % cols;
                let row = (i as u32) / cols;
                let exp_x = gutter + col * (tile_w + gutter);
                let exp_y = gutter + row * (tile_h + band + gutter) + band;
                let expected_label = format!("F{:03}", frames[i]);
                prop_assert_eq!(cell["index"].as_u64(), Some(i as u64), "{}: cell index", prop_id);
                prop_assert_eq!(cell["row"].as_u64(), Some(u64::from(row)), "{}: cell row", prop_id);
                prop_assert_eq!(cell["col"].as_u64(), Some(u64::from(col)), "{}: cell col", prop_id);
                prop_assert_eq!(
                    cell["rect"],
                    json!([exp_x, exp_y, tile_w, tile_h]),
                    "{}: cell rect",
                    prop_id
                );
                prop_assert_eq!(
                    cell["frame"].as_u64(),
                    Some(u64::from(frames[i])),
                    "{}: cell frame",
                    prop_id
                );
                prop_assert_eq!(
                    cell["label"].as_str(),
                    Some(expected_label.as_str()),
                    "{}: cell label",
                    prop_id
                );
                prop_assert_eq!(
                    cell["blank"].as_bool(),
                    Some(false),
                    "{}: cell should not be blank",
                    prop_id
                );
            }
        },
    );
    prop.check();
    daemon.finish().expect("M-ALL-3: clean daemon teardown after sheet PBT");
}

/// P-BB-12-3: each contact sheet tile pixel-matches a standalone render.frame at
/// the same frame/size/preset, tiles differ across animated frames, and custom
/// labels are reported and validated.
#[test]
fn p_bb_12_3_contact_sheet_tiles_match_standalone_render() {
    if require_cycles("P-BB-12-3").is_none() {
        return;
    }
    let sb = Sandbox::new("t12-sheet-tiles").expect("sandbox");
    let mut daemon = start_supervised(&sb, "tiles");
    run_scene(&sb, "tiles", SCENE_BLOOD, &["--reset", "--no-qa"]);
    let mut client = daemon.client().expect("client");

    let tile = 16u32;
    let gutter = 2u32;
    let frames = vec![1u32, 2u32, 3u32];
    let sheet = unique_path(&sb, "tiles.png");
    let res = rpc_ok(
        &mut client,
        "render.contact_sheet",
        json!({
            "path": sheet,
            "frames": frames,
            "cols": 2,
            "tile_width": tile,
            "tile_height": tile,
            "gutter": gutter,
            "label_scale": 1,
            "label_position": "none",
            "samples": 1,
            "device": "CPU",
            "alpha": false,
        }),
        "P-BB-12-3",
    );
    assert_eq!(res["width"].as_u64(), Some(38));
    assert_eq!(res["height"].as_u64(), Some(38));
    let sheet_img = assert_png_file(Path::new(&sheet), "P-BB-12-3");
    assert_eq!((sheet_img.width, sheet_img.height), (38, 38));

    for (i, frame) in frames.iter().enumerate() {
        let tile_path = unique_path(&sb, &format!("standalone_{frame}.png"));
        rpc_ok(
            &mut client,
            "render.frame",
            json!({
                "engine": "CYCLES",
                "device": "CPU",
                "frame": frame,
                "width": tile,
                "height": tile,
                "samples": 1,
                "file_format": "PNG",
                "path": tile_path,
            }),
            "P-BB-12-3",
        );
        let standalone = assert_png_file(Path::new(&tile_path), "P-BB-12-3");
        let col = (i as u32) % 2;
        let row = (i as u32) / 2;
        let x0 = gutter + col * (tile + gutter);
        let y0 = gutter + row * (tile + gutter);
        for y in 0..tile {
            for x in 0..tile {
                let a = sheet_img.pixel(x0 + x, y0 + y);
                let b = standalone.pixel(x, y);
                let max_diff = (0..3)
                    .map(|c| (i32::from(a[c]) - i32::from(b[c])).unsigned_abs())
                    .max()
                    .unwrap_or(0);
                assert!(
                    max_diff <= 2,
                    "P-BB-12-3: sheet tile {i} pixel ({x},{y}) {a:?} != standalone {b:?}"
                );
            }
        }
    }

    let labeled = unique_path(&sb, "labeled.png");
    let lres = rpc_ok(
        &mut client,
        "render.contact_sheet",
        json!({
            "path": labeled,
            "frames": [1, 2],
            "cols": 2,
            "tile_width": 32,
            "tile_height": 32,
            "gutter": 0,
            "label_scale": 1,
            "label_position": "over",
            "labels": ["LEFT", "RIGHT"],
            "samples": 1,
            "device": "CPU",
            "alpha": false,
            "detail": true,
        }),
        "P-BB-12-3",
    );
    assert_eq!(lres["labels"], json!(["LEFT", "RIGHT"]), "P-BB-12-3: custom labels echoed");
    let cells_doc: Value = serde_json::from_slice(
        &fs::read(lres["cells"].as_str().expect("cells path")).expect("read cells"),
    )
    .expect("parse cells");
    let cells = cells_doc["cells"].as_array().expect("cells array");
    assert_eq!(cells[0]["label"].as_str(), Some("LEFT"));
    assert_eq!(cells[1]["label"].as_str(), Some("RIGHT"));

    let labels_bad = rpc_err(
        &mut client,
        "render.contact_sheet",
        json!({
            "path": unique_path(&sb, "bad_labels.png"),
            "frames": [1, 2],
            "labels": ["ONLY_ONE"],
        }),
        "P-BB-12-3",
        ErrorCode::ValidationError,
    );
    assert!(labels_bad.fix_hint.is_some());

    let labeled_img = assert_png_file(Path::new(&labeled), "P-BB-12-3");
    assert_eq!((labeled_img.width, labeled_img.height), (64, 32));
    let left = labeled_img.roi_mean(0, 0, 32, 32);
    let right = labeled_img.roi_mean(32, 0, 64, 32);
    assert!(
        (left[0] - right[0]).abs() > 0.2 || (left[1] - right[1]).abs() > 0.2,
        "P-BB-12-3: tile 1 and tile 2 look identical: left {left:?} right {right:?}"
    );

    daemon.finish().expect("M-ALL-3: clean daemon teardown");
}

/// P-BB-12-9: invalid render.frame params return stable error codes (CLI exit 2
/// and VALIDATION_ERROR, device GPU on a GPU-free daemon INVALID_STATE with a
/// BAKU_GPU=1 hint, scene guard INVALID_STATE), write no files, and neither
/// rejected nor successful override renders mutate scene frame/camera/settings.
#[test]
fn p_bb_12_9_render_isolation_and_error_contracts() {
    if require_cycles("P-BB-12-9").is_none() {
        return;
    }
    let sb = Sandbox::new("t12-isolation").expect("sandbox");
    let mut daemon = start_supervised(&sb, "iso");
    {
        let mut client = daemon.client().expect("client");
        rpc_ok(
            &mut client,
            "session.reset",
            json!({"width": 96, "height": 64, "samples": 5, "fps": 24}),
            "P-BB-12-9",
        );
    }
    run_scene(&sb, "iso", ISOLATION_BLOOD, &["--no-qa"]);

    let mut client = daemon.client().expect("client");
    let before = rpc_ok(&mut client, "scene.inspect", json!({}), "P-BB-12-9");
    assert_eq!(before["frame_current"], json!(5));
    assert_eq!(before["resolution"], json!([96, 64, 100]));
    assert_eq!(before["engine"], json!("CYCLES"));
    assert!(
        before["samples"].as_i64().is_some_and(|n| n > 0),
        "P-BB-12-9: scene.inspect samples missing: {before}"
    );
    let scene_name = before["scene_name"].as_str().expect("scene_name").to_owned();

    let bad_path = unique_path(&sb, "rejected.png");

    rpc_err(
        &mut client,
        "render.frame",
        json!({"preset": "not-a-preset", "path": bad_path}),
        "P-BB-12-9",
        ErrorCode::ValidationError,
    );
    let cli = sb
        .ba_json(
            "iso",
            "render.frame",
            &json!({"preset": "not-a-preset", "path": bad_path}),
        )
        .expect("ba render.frame bad preset");
    cli.assert_exit("P-BB-12-9", 2);
    assert_eq!(
        cli.err_code().as_deref(),
        Some("VALIDATION_ERROR"),
        "P-BB-12-9: CLI bad preset error code: {}",
        cli.summary()
    );

    rpc_err(
        &mut client,
        "render.frame",
        json!({"engine": "CYCLES", "device": "CPU", "width": 0, "height": 24, "path": bad_path}),
        "P-BB-12-9",
        ErrorCode::ValidationError,
    );
    rpc_err(
        &mut client,
        "render.frame",
        json!({"preset": "scene", "engine": "CYCLES", "device": "CPU", "file_format": "PNG", "passes": ["beauty"], "width": 32, "height": 24, "samples": 1, "path": bad_path}),
        "P-BB-12-9",
        ErrorCode::ValidationError,
    );
    let gpu_err = rpc_err(
        &mut client,
        "render.frame",
        json!({"preset": "scene", "engine": "CYCLES", "device": "GPU", "width": 32, "height": 24, "samples": 1, "path": bad_path}),
        "P-BB-12-9",
        ErrorCode::InvalidState,
    );
    assert!(
        gpu_err.fix_hint.as_deref().is_some_and(|h| h.contains("BAKU_GPU=1")),
        "P-BB-12-9: GPU-free device error must name BAKU_GPU=1 opt-in: {gpu_err:?}"
    );
    rpc_err(
        &mut client,
        "render.frame",
        json!({"engine": "CYCLES", "device": "CPU", "scene": "WrongSceneName", "width": 32, "height": 24, "path": bad_path}),
        "P-BB-12-9",
        ErrorCode::InvalidState,
    );
    assert!(
        !Path::new(&bad_path).exists(),
        "P-BB-12-9: rejected renders must not write an output file"
    );

    let mid = rpc_ok(&mut client, "scene.inspect", json!({}), "P-BB-12-9");
    for key in ["scene_name", "frame_current", "resolution", "samples", "engine", "camera", "output"] {
        assert_eq!(mid[key], before[key], "P-BB-12-9: failed renders mutated scene.{key}");
    }

    let ok_path = unique_path(&sb, "override_ok.png");
    let res = rpc_ok(
        &mut client,
        "render.frame",
        json!({
            "engine": "CYCLES",
            "device": "CPU",
            "frame": 4,
            "width": 32,
            "height": 24,
            "samples": 1,
            "film_transparent": true,
            "scene": scene_name,
            "path": ok_path,
        }),
        "P-BB-12-9",
    );
    assert_eq!(res["width"], json!(32));
    assert_eq!(res["height"], json!(24));
    assert_eq!(res["frame"], json!(4));
    let ok_img = assert_png_file(Path::new(&ok_path), "P-BB-12-9");
    assert_eq!((ok_img.width, ok_img.height), (32, 24));
    assert!(ok_img.mean_luma > 0.5, "P-BB-12-9: override render blank");

    let after = rpc_ok(&mut client, "scene.inspect", json!({}), "P-BB-12-9");
    for key in ["scene_name", "frame_current", "resolution", "samples", "engine", "camera", "output"] {
        assert_eq!(after[key], before[key], "P-BB-12-9: override render leaked scene.{key}");
    }

    daemon.finish().expect("M-ALL-3: clean daemon teardown");
}

/// P-BB-12-9 / P-BB-12-5: missing or non-executable BA_CYCLES_WORKER fails a
/// Cycles render closed with INVALID_STATE naming the env var, writes no file,
/// and does not prevent a worker-free workbench preview from rendering.
#[test]
fn p_bb_12_9_missing_and_bad_cycles_worker_fail_closed() {
    for kind in ["missing", "non-exec"] {
        let holder = if kind == "non-exec" {
            Some(Sandbox::new("t12-badworker-file").expect("holder sandbox"))
        } else {
            None
        };
        let worker_path = match &holder {
            Some(sb) => {
                let p = sb
                    .write_file("not_exec_worker", b"#!/bin/sh\nexit 0\n")
                    .expect("write non-exec worker");
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&p, fs::Permissions::from_mode(0o644)).expect("chmod 0644");
                p.to_string_lossy().into_owned()
            }
            None => "/nonexistent/ba-tear-bb-no-such-worker".to_owned(),
        };
        let sb = Sandbox::with_opts(
            &format!("t12-badworker-{kind}"),
            SandboxOpts {
                extra_env: vec![("BA_CYCLES_WORKER".into(), worker_path.clone())],
                ..SandboxOpts::default()
            },
        )
        .expect("sandbox with bad worker env");
        let mut daemon = start_supervised(&sb, "badworker");
        run_scene(&sb, "badworker", SCENE_BLOOD, &["--reset", "--no-qa"]);
        let mut client = daemon.client().expect("client");

        let bad_png = unique_path(&sb, &format!("bad_worker_{kind}.png"));
        let err = rpc_err(
            &mut client,
            "render.frame",
            json!({
                "engine": "CYCLES",
                "device": "CPU",
                "frame": 2,
                "width": 32,
                "height": 16,
                "samples": 1,
                "path": bad_png,
            }),
            "P-BB-12-9",
            ErrorCode::InvalidState,
        );
        assert!(
            err.message.contains("BA_CYCLES_WORKER") || err.message.contains(&worker_path),
            "P-BB-12-9: {kind} worker error must name BA_CYCLES_WORKER / path: {}",
            err.message
        );
        assert!(
            !Path::new(&bad_png).exists(),
            "P-BB-12-9: failed {kind} worker render must not write a file"
        );

        let wb_png = unique_path(&sb, &format!("preview_{kind}.png"));
        let out = sb
            .run_blood(
                "badworker",
                SCENE_BLOOD,
                &[
                    "--reset",
                    "--no-qa",
                    "--preset",
                    "workbench",
                    "--size",
                    "32x16",
                    "--render",
                    &wb_png,
                ],
            )
            .expect("ba run preview with bad worker env");
        out.assert_ok("P-BB-12-9");
        let img = assert_png_file(Path::new(&wb_png), "P-BB-12-9");
        assert_eq!((img.width, img.height), (32, 16));
        assert!(img.mean_luma > 0.5, "P-BB-12-9: worker-free preview blank");

        daemon.finish().expect("M-ALL-3: clean daemon teardown");
        drop(sb);
        drop(holder);
    }
}

/// P-BB-12-15: On a GPU-free direct daemon (BAKU_GPU=0, --no-gpu), Workbench
/// preview renders through JSON-RPC stay CPU-only at arbitrary sizes, presets
/// and device choices, contact sheets with ad-hoc views render Workbench on the
/// CPU, and every GPU-only render path fails closed with INVALID_STATE naming
/// BAKU_GPU=1 without writing a file or mutating scene state.
#[test]
fn p_bb_12_15_rpc_workbench_gpu_free_and_gpu_gate_pbt() {
    const PROP: &str = "P-BB-12-15";
    let sb = Sandbox::new("t12-wb-gpufree").expect("sandbox");
    let mut daemon = Daemon::start_in(&sb, DaemonOpts::direct("wb-gpu-free"))
        .expect("start direct GPU-free daemon");
    {
        let mut client = daemon.client().expect("client");
        rpc_ok(
            &mut client,
            "program.run",
            json!({"code": SCENE_BLOOD, "include_qa": false}),
            PROP,
        );
    }

    let mut case = 0u32;
    let prop = bb_property(
        PROP,
        8,
        gens::tuple((
            gens::u32_range(32..=96),
            gens::u32_range(32..=96),
            gens::u32_range(0..=2),
            gens::u32_range(0..=2),
        )),
        |_cx, (width, height, variant, device_choice)| {
            case += 1;
            let prop_id = format!("{PROP}#{case}");
            let out = unique_path(&sb, &format!("wb_gpu_free_{case}.png"));
            let mut params = json!({
                "width": width,
                "height": height,
                "path": out,
                "attach": "none",
            });
            match variant {
                0 => params["preset"] = json!("workbench"),
                1 => params["preset"] = json!("wireframe"),
                _ => params["engine"] = json!("BLENDER_WORKBENCH"),
            }
            match device_choice {
                0 => {}
                1 => params["device"] = json!("AUTO"),
                _ => params["device"] = json!("CPU"),
            }
            let mut client = daemon
                .client()
                .unwrap_or_else(|f| panic!("{prop_id}: connect: {f:?}"));
            let res = rpc_ok(&mut client, "render.frame", params, &prop_id);
            prop_assert_eq!(
                res["width"].as_u64(),
                Some(u64::from(width)),
                "{}: result width",
                prop_id
            );
            prop_assert_eq!(
                res["height"].as_u64(),
                Some(u64::from(height)),
                "{}: result height",
                prop_id
            );
            prop_assert_eq!(
                res["device"].as_str(),
                Some("CPU"),
                "{}: GPU-free Workbench render must report CPU",
                prop_id
            );
            let img = assert_png_file(Path::new(&out), &prop_id);
            prop_assert_eq!(img.width, width, "{}: PNG width", prop_id);
            prop_assert_eq!(img.height, height, "{}: PNG height", prop_id);
            prop_assert!(
                img.mean_luma > 0.5 && img.luma_stddev > 0.01,
                "{}: preview is blank (mean {} stddev {})",
                prop_id,
                img.mean_luma,
                img.luma_stddev
            );
            prop_assert!(
                img.distinct_colors >= 2,
                "{}: preview has only {} color(s)",
                prop_id,
                img.distinct_colors
            );
        },
    );
    prop.check();

    // render.contact_sheet with preset workbench and 1-2 ad-hoc views renders
    // its tiles on the CPU in the GPU-free session.
    for (views, exp_w) in [
        (
            vec![json!({
                "label": "Hero",
                "location": [0.0, -5.0, 2.0],
                "target": [0.0, 0.0, 0.5],
                "lens": 35
            })],
            48u32,
        ),
        (
            vec![
                json!({
                    "label": "Hero",
                    "location": [0.0, -5.0, 2.0],
                    "target": [0.0, 0.0, 0.5],
                    "lens": 35
                }),
                json!({
                    "label": "Side",
                    "location": [4.0, -5.0, 2.0],
                    "target": [0.0, 0.0, 0.5]
                }),
            ],
            96u32,
        ),
    ] {
        let prop_id = format!("{PROP}#sheet_{exp_w}");
        let sheet = unique_path(&sb, &format!("wb_sheet_{exp_w}.png"));
        let cols = views.len() as u32;
        let mut client = daemon
            .client()
            .unwrap_or_else(|f| panic!("{prop_id}: connect: {f:?}"));
        let res = rpc_ok(
            &mut client,
            "render.contact_sheet",
            json!({
                "preset": "workbench",
                "views": views,
                "cols": cols,
                "tile_width": 48,
                "tile_height": 36,
                "gutter": 0,
                "label_position": "none",
                "path": sheet,
            }),
            &prop_id,
        );
        assert_eq!(res["width"].as_u64(), Some(u64::from(exp_w)), "{prop_id}: sheet width");
        assert_eq!(res["height"].as_u64(), Some(36), "{prop_id}: sheet height");
        assert_eq!(res["cols"].as_u64(), Some(u64::from(cols)), "{prop_id}: sheet cols");
        let img = assert_png_file(Path::new(&sheet), &prop_id);
        assert_eq!((img.width, img.height), (exp_w, 36), "{prop_id}: PNG dims");
        assert!(
            img.mean_luma > 0.5 && img.luma_stddev > 0.01 && img.distinct_colors >= 2,
            "{prop_id}: sheet is blank (mean {} stddev {} colors {})",
            img.mean_luma,
            img.luma_stddev,
            img.distinct_colors
        );
    }

    // Every GPU-only render path fails closed on the GPU-free daemon before any
    // cycles worker is needed, with a BAKU_GPU=1 hint and no output file.
    let mut client = daemon.client().expect("client");
    let before = rpc_ok(&mut client, "scene.inspect", json!({}), PROP);
    let gated = [
        (
            "workbench_device_gpu",
            "render.frame",
            json!({"preset": "workbench", "device": "GPU", "width": 32, "height": 24, "path": unique_path(&sb, "gate_wb_gpu.png")}),
        ),
        (
            "workbench_device_optix",
            "render.frame",
            json!({"preset": "workbench", "device": "OPTIX", "width": 32, "height": 24, "path": unique_path(&sb, "gate_wb_optix.png")}),
        ),
        (
            "workbench_device_metal",
            "render.frame",
            json!({"preset": "workbench", "device": "METAL", "width": 32, "height": 24, "path": unique_path(&sb, "gate_wb_metal.png")}),
        ),
        (
            "wireframe_device_gpu",
            "render.frame",
            json!({"preset": "wireframe", "device": "GPU", "width": 32, "height": 24, "path": unique_path(&sb, "gate_wire_gpu.png")}),
        ),
        (
            "engine_workbench_device_gpu",
            "render.frame",
            json!({"engine": "BLENDER_WORKBENCH", "device": "GPU", "width": 32, "height": 24, "path": unique_path(&sb, "gate_eng_wb_gpu.png")}),
        ),
        (
            "cycles_device_gpu",
            "render.frame",
            json!({"preset": "scene", "engine": "CYCLES", "device": "GPU", "width": 32, "height": 24, "samples": 1, "path": unique_path(&sb, "gate_cycles_gpu.png")}),
        ),
        (
            "preset_eevee_fast",
            "render.frame",
            json!({"preset": "eevee_fast", "width": 32, "height": 24, "samples": 1, "path": unique_path(&sb, "gate_eevee_fast.png")}),
        ),
        (
            "preset_eevee_full",
            "render.frame",
            json!({"preset": "eevee_full", "width": 32, "height": 24, "samples": 1, "path": unique_path(&sb, "gate_eevee_full.png")}),
        ),
        (
            "engine_eevee",
            "render.frame",
            json!({"engine": "BLENDER_EEVEE", "width": 32, "height": 24, "samples": 1, "path": unique_path(&sb, "gate_eng_eevee.png")}),
        ),
        (
            "sheet_workbench_device_gpu",
            "render.contact_sheet",
            json!({
                "preset": "workbench",
                "device": "GPU",
                "views": [{
                    "label": "Hero",
                    "location": [0.0, -5.0, 2.0],
                    "target": [0.0, 0.0, 0.5],
                    "lens": 35
                }],
                "cols": 1,
                "tile_width": 32,
                "tile_height": 24,
                "gutter": 0,
                "label_position": "none",
                "path": unique_path(&sb, "gate_sheet_gpu.png")
            }),
        ),
    ];
    for (label, cmd, params) in gated {
        let prop_id = format!("{PROP}#gate_{label}");
        let path = params["path"].as_str().expect("gated path").to_owned();
        let err = rpc_err(&mut client, cmd, params, &prop_id, ErrorCode::InvalidState);
        assert!(
            err.fix_hint
                .as_deref()
                .is_some_and(|h| h.contains("BAKU_GPU=1")),
            "{prop_id}: GPU-free refusal hint must mention BAKU_GPU=1: {err:?}"
        );
        assert!(
            !Path::new(&path).exists(),
            "{prop_id}: rejected render must not write an output file"
        );
    }
    let after = rpc_ok(&mut client, "scene.inspect", json!({}), PROP);
    for key in ["engine", "frame_current", "resolution", "camera"] {
        assert_eq!(
            after[key], before[key],
            "{PROP}: preview or rejected renders mutated scene.{key}"
        );
    }

    daemon.finish().expect("M-ALL-3: clean daemon teardown after GPU-free Workbench PBT");
}

// ---------------------------------------------------------------------------
// GPU-required properties (only run with --gpu)
// ---------------------------------------------------------------------------

/// P-BB-12-13: GPU Workbench/Wireframe preview renders tiny frames non-blank,
/// wireframe differs from workbench, and repeat renders are stable.
#[test]
#[ignore = "gpu"]
fn gpu_workbench_wireframe_preview_pixels() {
    require_gpu("P-BB-12-13");
    let sb = Sandbox::new_gpu("t12-gpu-wb").expect("gpu sandbox");
    let mut daemon = start_supervised_gpu(&sb, "gpwb");
    run_scene(&sb, "gpwb", SCENE_BLOOD, &["--reset", "--no-qa"]);
    let mut client = daemon.client().expect("client");

    let wb = unique_path(&sb, "gpu_wb.png");
    let wb2 = unique_path(&sb, "gpu_wb2.png");
    let wire = unique_path(&sb, "gpu_wire.png");
    let mut p = json!({
        "preset": "workbench",
        "device": "GPU",
        "frame": 2,
        "width": 64,
        "height": 48,
        "path": wb,
    });
    let res = rpc_ok(&mut client, "render.frame", p.clone(), "P-BB-12-13");
    p["path"] = json!(wb2);
    rpc_ok(&mut client, "render.frame", p, "P-BB-12-13");
    rpc_ok(
        &mut client,
        "render.frame",
        json!({
            "preset": "wireframe",
            "device": "GPU",
            "frame": 2,
            "width": 64,
            "height": 48,
            "path": wire,
        }),
        "P-BB-12-13",
    );
    let img_wb = assert_png_file(Path::new(&wb), "P-BB-12-13");
    let img_wb2 = assert_png_file(Path::new(&wb2), "P-BB-12-13");
    let img_wire = assert_png_file(Path::new(&wire), "P-BB-12-13");
    assert_eq!((img_wb.width, img_wb.height), (64, 48));
    assert_stats_match(&img_wb, &res["stats"], "P-BB-12-13");
    let repeat = image_diff(&img_wb, &img_wb2).expect("gpu repeat");
    assert!(
        repeat.mae <= 1.0 && repeat.max_err <= 4,
        "P-BB-12-13: GPU workbench repeat differs: {repeat:?}"
    );
    let diff = image_diff(&img_wb, &img_wire).expect("gpu wire");
    assert!(
        diff.changed_frac > 0.005,
        "P-BB-12-13: GPU wireframe must differ from workbench: {diff:?}"
    );
    daemon.finish().expect("M-ALL-3: clean daemon teardown");
}

/// P-BB-12-14: GPU Cycles still renders tiny PNG and multilayer EXR AOV passes
/// non-blank with finite channels.
#[test]
#[ignore = "gpu"]
fn gpu_cycles_still_and_aov_exr() {
    require_gpu("P-BB-12-14");
    if require_cycles("P-BB-12-14").is_none() {
        return;
    }
    let sb = Sandbox::new_gpu("t12-gpu-cyc").expect("gpu sandbox");
    let mut daemon = start_supervised_gpu(&sb, "gpcyc");
    run_scene(&sb, "gpcyc", SCENE_BLOOD, &["--reset", "--no-qa"]);
    let mut client = daemon.client().expect("client");

    let png = unique_path(&sb, "gpu_cycles.png");
    let exr = unique_path(&sb, "gpu_cycles_aov.exr");
    let res = rpc_ok(
        &mut client,
        "render.frame",
        json!({
            "engine": "CYCLES",
            "device": "GPU",
            "frame": 2,
            "width": 64,
            "height": 48,
            "samples": 2,
            "denoise": false,
            "file_format": "PNG",
            "path": png,
        }),
        "P-BB-12-14",
    );
    let device = res["device"].as_str().unwrap_or("");
    assert!(
        !device.is_empty() && device != "CPU",
        "P-BB-12-14: GPU Cycles session resolved device {device:?}"
    );
    let img = assert_png_file(Path::new(&png), "P-BB-12-14");
    assert_eq!((img.width, img.height), (64, 48));
    assert_stats_match(&img, &res["stats"], "P-BB-12-14");

    rpc_ok(
        &mut client,
        "render.frame",
        json!({
            "engine": "CYCLES",
            "device": "GPU",
            "frame": 2,
            "width": 64,
            "height": 48,
            "samples": 2,
            "denoise": false,
            "file_format": "OPEN_EXR_MULTILAYER",
            "passes": ["beauty", "depth", "normal"],
            "path": exr,
        }),
        "P-BB-12-14",
    );
    let info = read_exr(Path::new(&exr)).expect("read GPU AOV EXR");
    assert_eq!((info.width, info.height), (64, 48));
    assert_exr_finite(&info, "P-BB-12-14");
    assert!(
        leaf_channel(&info, "Combined", "R").is_some(),
        "P-BB-12-14: GPU EXR missing Combined.R: {:?}",
        info.channels.keys().collect::<Vec<_>>()
    );
    assert!(
        leaf_channel(&info, "Depth", "Z").is_some(),
        "P-BB-12-14: GPU EXR missing Depth.Z"
    );
    assert!(
        leaf_channel(&info, "Normal", "R").is_some()
            || leaf_channel(&info, "Normal", "X").is_some(),
        "P-BB-12-14: GPU EXR missing Normal channel"
    );

    daemon.finish().expect("M-ALL-3: clean daemon teardown");
}
