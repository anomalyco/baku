//! T24-deep P-BB-24D-01: synthetic and live simulation bundle staging on
//! multi-worker Baku Farm (delta sim-slice restaging, save/reopen, cache
//! corruption failure and recovery, GPU liquid and coupled snow+liquid parity).
//!
//! 100% black-box: drives real `ba` and `ba-daemon` processes through CLI,
//! JSON sockets, Blood scripts, and rendered PNG/cache files.

use crate::farm_deep_common::*;
use ba_tear_bb::oracles::{ImageStats, file_sha256, image_diff, read_image};
use ba_tear_bb::{
    CmdOut, FarmCluster, FarmNode, Sandbox, bb_property, require_blood, require_cycles,
    require_gpu, run_command,
};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tear_pbt::prelude::*;

const FRAME_W: u32 = 128;
const FRAME_H: u32 = 128;
const FRAMES_1_TO_6: [u32; 6] = [1, 2, 3, 4, 5, 6];
const PBT_SETS: [[u32; 3]; 4] = [[1, 2, 3], [1, 3, 5], [2, 4, 6], [1, 4, 6]];

const FLUID_ONLY_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 6i32)?
    let _ = s.liquid(baku.Fluid { min: [-0.6, -0.6, 0.0], max: [0.6, 0.6, 1.2], grid: [16u32, 16u32, 16u32], fps: 24.0f32, first: 1u32, last: 6u32, particles_per_cell: 2u32, max_particles: 2000u32, radius: 0.05f32, couple_snow: false })?
    let _ = s.light(baku.point(600.0, 0.2).at(2.0, -2.0, 3.0))?
    s.sky(0.25, 0.25, 0.3)?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(45.0).at(0.0, -4.0, 2.0).look_at(0.0, 0.0, 0.4) })?
}
"#;

const GPU_LIQUID_LIVE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 5i32)?
    s.sky(0.02, 0.02, 0.02)?
    let _ = s.light(baku.point(500.0, 0.1).at(1.5, -2.0, 2.0))?
    let _ = s.liquid(baku.Fluid {
        look: baku.liquid(.ArterialBlood),
        min: [-0.35, -0.35, 0.0],
        max: [0.35, 0.35, 0.75],
        grid: [16u32, 16u32, 16u32],
        fps: 24.0f32,
        origin: [0.0, 0.0, 0.6],
        velocity: [0.0, 0.0, -1.8],
        radius: 0.12,
        first: 0u32,
        last: 5u32,
        particles_per_cell: 4u32,
        max_particles: 3000u32,
        max_whitewater: 256u32,
        couple_snow: false,
    })?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(50.0).at(0.0, -1.3, 0.42).look_at(0.0, 0.0, 0.35) })?
}
"#;

const GPU_COUPLED_LIVE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 5i32)?
    s.fps(24u32)?
    s.sky(0.12, 0.14, 0.18)?
    let ground = s.box("Ground", 0.8, 0.8, 0.1)?.at(0.0, 0.0, -0.05)?
    let _ = s.light(baku.point(600.0, 0.15).at(1.5, -2.0, 2.5))?
    let _ = s.snow(baku.Snow {
        materials: [baku.snow_packed()],
        cell: 0.05f32,
        min: [-0.45, -0.45, -0.1],
        max: [0.45, 0.45, 0.55],
        last_frame: 5u32,
        solids: [baku.SnowSolid.plane_z(0.0).with_grip(0.6, 300.0)],
        covers: [baku.SnowCover.on([ground], 0.08).within([-0.4, -0.4], [0.4, 0.4]).seed(4u32)],
        volumes: [baku.SnowVolume.ball([-0.1, 0.0, 0.5], 0.12).velocity([0.4, 0.0, -1.2]).rest(false)],
        couple_liquid: true,
    })?
    s.jet(baku.Fluid {
        look: baku.liquid(.Water),
        min: [-0.4, -0.4, -0.05],
        max: [0.4, 0.4, 0.6],
        grid: [16u32, 16u32, 16u32],
        fps: 24.0f32,
        particles_per_cell: 4u32,
        origin: [0.0, 0.0, 0.35],
        velocity: [0.0, 0.0, -2.5],
        radius: 0.08,
        first: 1u32,
        last: 5u32,
        max_particles: 3000u32,
        couple_snow: true,
    })?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(40.0).at(0.0, -2.0, 0.55).look_at(0.0, 0.0, 0.35) })?
}
"#;

fn live_snow_fluid_script(last_frame: u32, snow_cache: Option<&Path>) -> String {
    let cache_field = match snow_cache {
        Some(path) => format!("cache: \"{}\", ", blood_lit(&path_str(path))),
        None => String::new(),
    };
    format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(1i32, {last}i32)?
    let _ = s.snow(baku.Snow {{ {cache_field}last_frame: {last}u32, fps: 24.0f32, solids: [baku.SnowSolid.plane_z(0.0)], couple_liquid: false }})?
    let _ = s.liquid(baku.Fluid {{ min: [-0.6, -0.6, 0.0], max: [0.6, 0.6, 1.2], grid: [16u32, 16u32, 16u32], fps: 24.0f32, first: 1u32, last: {last}u32, particles_per_cell: 2u32, max_particles: 2000u32, radius: 0.05f32, couple_snow: false }})?
    let _ = s.light(baku.point(600.0, 0.2).at(2.0, -2.0, 3.0))?
    s.sky(0.25, 0.25, 0.3)?
    s.shot(baku.Shot {{ frame: 1u32, name: "Main", camera: baku.camera(45.0).at(0.0, -4.0, 2.0).look_at(0.0, 0.0, 0.4) }})?
}}
"#,
        last = last_frame,
        cache_field = cache_field
    )
}

// ---------------------------------------------------------------------------
// P-BB-24D-01: synthetic six-frame BSNOW002 + BFLUID01 multi-worker slices.
// ---------------------------------------------------------------------------

/// P-BB-24D-01: two-worker farm staged disjoint, overlapping/stride, and
/// unpinned distributed synthetic snow+liquid slices; every frame evolves,
/// reports fluid telemetry, and matches the local render oracle.
#[test]
fn p_bb_24d_01_sim_bundle_delta_slice_two_worker_stride_and_restage() {
    let prop = "P-BB-24D-01-STRIDE";
    if require_cycles(prop).is_none() {
        return;
    }
    require_blood(prop);

    let cluster = FarmCluster::new("t24d01-sim-stride", 2).expect("cluster");
    let snow_root = cluster.home.sb.path("snow_cache");
    fs::create_dir_all(&snow_root).expect("create snow root");
    let script = live_snow_fluid_script(6, Some(&snow_root));
    install_scene(&cluster.home.sb, "sim_author", prop, &script);
    let blend_path = cluster.home.sb.work_dir.join("sim.blend");
    save_session_to(&cluster.home.sb, "sim_author", prop, &blend_path);
    let (snow_dirs, liquid_dirs) = basimsrc_dirs(&blend_path, prop);
    assert_eq!(snow_dirs.len(), 1, "{prop}: expected one snow source: {snow_dirs:?}");
    assert_eq!(
        liquid_dirs.len(),
        1,
        "{prop}: expected one liquid source: {liquid_dirs:?}"
    );
    write_snow_series(&snow_dirs[0], &FRAMES_1_TO_6);
    write_liquid_series(&liquid_dirs[0], &FRAMES_1_TO_6);

    cluster
        .pair_all("sim", BOOT_WAIT)
        .unwrap_or_else(|e| panic!("{prop}: pair workers: {e:#}\n{}", cluster.home.dump_logs()));
    open_blend(&cluster.home.sb, "sim", prop, &blend_path);

    // Local render oracle for all six frames on an isolated non-farm sandbox.
    let local = Sandbox::new("t24d01-sim-stride-local").expect("local oracle sandbox");
    let local_snow_root = local.path("snow_cache");
    fs::create_dir_all(&local_snow_root).expect("create local snow root");
    let local_script = live_snow_fluid_script(6, Some(&local_snow_root));
    install_scene(&local, "sim_author", prop, &local_script);
    let local_blend = local.work_dir.join("sim.blend");
    save_session_to(&local, "sim_author", prop, &local_blend);
    let (local_snow, local_liquid) = basimsrc_dirs(&local_blend, prop);
    write_snow_series(&local_snow[0], &FRAMES_1_TO_6);
    write_liquid_series(&local_liquid[0], &FRAMES_1_TO_6);
    open_blend(&local, "oracle", prop, &local_blend);
    let oracle_out = local.path("oracle_out");
    let oracle_cmd = render_seq(
        &local,
        "oracle",
        prop,
        &oracle_out,
        "1,2,3,4,5,6",
        None,
        "CPU",
    );
    oracle_cmd.assert_ok(prop);
    let oracle = rendered_frames(&oracle_out, &FRAMES_1_TO_6, prop);
    for (i, a) in oracle.iter().enumerate() {
        for (j, b) in oracle.iter().enumerate().skip(i + 1) {
            assert_evolving(
                a,
                b,
                prop,
                &format!("oracle frames {} vs {}", i + 1, j + 1),
                0.01,
                0.5,
            );
        }
    }

    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();

    // Job A/B: disjoint slices on the two workers.
    let out_a = cluster.home.sb.path("out_w0_12");
    let job_a = render_and_job(&cluster.home, "sim", prop, &out_a, "1,2", Some(&wid0), "CPU");
    assert_pinned_job(&job_a, prop, 2, &wid0);
    assert_sim_telemetry(&job_a, prop, true);
    let stats_a = rendered_frames(&out_a, &[1, 2], prop);
    for (&frame, img) in [1u32, 2].iter().zip(&stats_a) {
        assert_image_parity(
            img,
            &oracle[(frame - 1) as usize],
            prop,
            &format!("W0 frames 1,2 frame {frame}"),
            1.0,
            0.02,
            32,
        );
    }

    let out_b = cluster.home.sb.path("out_w1_56");
    let job_b = render_and_job(&cluster.home, "sim", prop, &out_b, "5,6", Some(&wid1), "CPU");
    assert_pinned_job(&job_b, prop, 2, &wid1);
    assert_sim_telemetry(&job_b, prop, true);
    let stats_b = rendered_frames(&out_b, &[5, 6], prop);
    for (&frame, img) in [5u32, 6].iter().zip(&stats_b) {
        assert_image_parity(
            img,
            &oracle[(frame - 1) as usize],
            prop,
            &format!("W1 frames 5,6 frame {frame}"),
            1.0,
            0.02,
            32,
        );
    }

    // Job C: overlapping/stride restage on W0 ([2,4,6]).
    let out_c = cluster.home.sb.path("out_w0_246");
    let job_c = render_and_job(&cluster.home, "sim", prop, &out_c, "2,4,6", Some(&wid0), "CPU");
    assert_pinned_job(&job_c, prop, 3, &wid0);
    assert_sim_telemetry(&job_c, prop, true);
    let stats_c = rendered_frames(&out_c, &[2, 4, 6], prop);
    for (&frame, img) in [2u32, 4, 6].iter().zip(&stats_c) {
        assert_image_parity(
            img,
            &oracle[(frame - 1) as usize],
            prop,
            &format!("W0 restage frame {frame}"),
            1.0,
            0.02,
            32,
        );
    }
    // Restaged overlapping frame 2 matches the earlier W0 render of frame 2.
    assert_image_parity(
        &stats_c[0],
        &stats_a[1],
        prop,
        "overlapping frame 2 W0 job C vs job A",
        1.0,
        0.02,
        32,
    );

    // Job D: overlapping/stride restage on W1 ([1,3,5]).
    let out_d = cluster.home.sb.path("out_w1_135");
    let job_d = render_and_job(&cluster.home, "sim", prop, &out_d, "1,3,5", Some(&wid1), "CPU");
    assert_pinned_job(&job_d, prop, 3, &wid1);
    assert_sim_telemetry(&job_d, prop, true);
    let stats_d = rendered_frames(&out_d, &[1, 3, 5], prop);
    for (&frame, img) in [1u32, 3, 5].iter().zip(&stats_d) {
        assert_image_parity(
            img,
            &oracle[(frame - 1) as usize],
            prop,
            &format!("W1 restage frame {frame}"),
            1.0,
            0.02,
            32,
        );
    }
    // Restaged overlapping frame 5 matches the earlier W1 render of frame 5.
    assert_image_parity(
        &stats_d[2],
        &stats_b[0],
        prop,
        "overlapping frame 5 W1 job D vs job B",
        1.0,
        0.02,
        32,
    );

    // Job E: unpinned distributed six-frame sequence across the cluster.
    let out_dist = cluster.home.sb.path("out_dist");
    let job_dist = render_and_job(
        &cluster.home,
        "sim",
        prop,
        &out_dist,
        "1,2,3,4,5,6",
        None,
        "CPU",
    );
    assert_eq!(
        job_dist.get("stage").and_then(Value::as_str),
        Some("complete"),
        "{prop}: distributed job stage: {job_dist}"
    );
    assert_eq!(
        job_dist.get("total").and_then(Value::as_u64),
        Some(6),
        "{prop}: distributed job total: {job_dist}"
    );
    assert_eq!(
        job_dist.get("verified").and_then(Value::as_u64),
        Some(6),
        "{prop}: distributed job verified: {job_dist}"
    );
    assert_sim_telemetry(&job_dist, prop, false);
    let home_frames = job_dist
        .get("home_frames")
        .and_then(Value::as_u64)
        .unwrap_or(u64::MAX);
    let lanes = job_dist
        .get("lanes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut lane_sum = 0u64;
    let mut remote_verified = 0u64;
    for lane in &lanes {
        let verified = lane.get("verified").and_then(Value::as_u64).unwrap_or(0);
        lane_sum += verified;
        let id = lane.get("id").and_then(Value::as_str).unwrap_or("");
        if cluster.worker_ids.iter().any(|wid| wid == id) {
            remote_verified += verified;
        }
    }
    assert_eq!(
        home_frames + lane_sum,
        6,
        "{prop}: distributed verification must partition total: {job_dist}"
    );
    assert!(
        remote_verified > 0 && home_frames < 6,
        "{prop}: distributed job must use a remote worker lane: {job_dist}"
    );
    let stats_dist = rendered_frames(&out_dist, &FRAMES_1_TO_6, prop);
    for (&frame, img) in FRAMES_1_TO_6.iter().zip(&stats_dist) {
        assert_image_parity(
            img,
            &oracle[(frame - 1) as usize],
            prop,
            &format!("distributed frame {frame}"),
            1.0,
            0.02,
            32,
        );
    }
    for (i, a) in stats_dist.iter().enumerate() {
        for (j, b) in stats_dist.iter().enumerate().skip(i + 1) {
            assert_evolving(
                a,
                b,
                prop,
                &format!("distributed frames {} vs {}", i + 1, j + 1),
                0.01,
                0.5,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// P-BB-24D-01 PBT: arbitrary frame-subset restaging on one synthetic worker.
// ---------------------------------------------------------------------------

/// P-BB-24D-01: property over 2..=3-frame subsets (including reversed and
/// overlapping restages) of a six-frame BFLUID01-only scene; exact output set,
/// per-frame time evolution, and local-oracle parity hold on every trial.
#[test]
fn p_bb_24d_01_pbt_sim_bundle_frame_subset_restage() {
    let prop = "P-BB-24D-01-PBT";
    if require_cycles(prop).is_none() {
        return;
    }
    require_blood(prop);

    // Local oracle for the six synthetic fluid-only frames.
    let local = Sandbox::new("t24d01-sim-pbt-local").expect("local oracle sandbox");
    install_scene(&local, "sim_author", prop, FLUID_ONLY_BLOOD);
    let local_blend = local.work_dir.join("fluid.blend");
    save_session_to(&local, "sim_author", prop, &local_blend);
    let (local_snow, local_liquid) = basimsrc_dirs(&local_blend, prop);
    assert!(
        local_snow.is_empty(),
        "{prop}: fluid-only scene persisted a snow source: {local_snow:?}"
    );
    assert_eq!(
        local_liquid.len(),
        1,
        "{prop}: fluid-only scene persisted liquid sources: {local_liquid:?}"
    );
    write_liquid_series(&local_liquid[0], &FRAMES_1_TO_6);
    open_blend(&local, "oracle", prop, &local_blend);
    let oracle_out = local.path("oracle_out");
    let oracle_cmd = render_seq(
        &local,
        "oracle",
        prop,
        &oracle_out,
        "1,2,3,4,5,6",
        None,
        "CPU",
    );
    oracle_cmd.assert_ok(prop);
    let oracle = rendered_frames(&oracle_out, &FRAMES_1_TO_6, prop);
    for (i, a) in oracle.iter().enumerate() {
        for (j, b) in oracle.iter().enumerate().skip(i + 1) {
            assert_evolving(
                a,
                b,
                prop,
                &format!("local fluid oracle frames {} vs {}", i + 1, j + 1),
                0.001,
                0.05,
            );
        }
    }

    let cluster = FarmCluster::new("t24d01-sim-pbt", 1).expect("pbt cluster");
    cluster
        .pair_all("pbt", BOOT_WAIT)
        .unwrap_or_else(|e| panic!("{prop}: pair worker: {e:#}\n{}", cluster.home.dump_logs()));
    install_scene(&cluster.home.sb, "sim_author", prop, FLUID_ONLY_BLOOD);
    let blend_path = cluster.home.sb.work_dir.join("fluid.blend");
    save_session_to(&cluster.home.sb, "sim_author", prop, &blend_path);
    let (snow_dirs, liquid_dirs) = basimsrc_dirs(&blend_path, prop);
    assert!(
        snow_dirs.is_empty(),
        "{prop}: expected snow-free fluid scene: {snow_dirs:?}"
    );
    assert_eq!(liquid_dirs.len(), 1, "{prop}: expected one liquid source");
    write_liquid_series(&liquid_dirs[0], &FRAMES_1_TO_6);
    open_blend(&cluster.home.sb, "pbt", prop, &blend_path);
    let wid = cluster.worker_ids[0].clone();
    let mut case = 0u32;

    bb_property(
        "P-BB-24D-01-PBT",
        4,
        gens::tuple((gens::u32_range(0..=3), gens::bool())),
        |_cx, (set_idx, reverse)| {
            let base = PBT_SETS[(set_idx % 4) as usize];
            let mut frames: Vec<u32> = base.to_vec();
            if reverse {
                frames.reverse();
            }
            let csv = csv_frames(&frames);
            let out_a = cluster.home.sb.path(format!("pbt-a-{case}"));
            let job_a = render_and_job(
                &cluster.home,
                "pbt",
                prop,
                &out_a,
                &csv,
                Some(&wid),
                "CPU",
            );
            assert_pinned_job(&job_a, prop, 3, &wid);
            assert_sim_telemetry(&job_a, prop, true);
            let stats_a = rendered_frames(&out_a, &frames, prop);
            for (&frame, img) in frames.iter().zip(&stats_a) {
                assert_image_parity(
                    img,
                    &oracle[(frame - 1) as usize],
                    prop,
                    &format!("pbt trial {case} frame {frame}"),
                    1.0,
                    0.02,
                    32,
                );
            }
            for (i, a) in stats_a.iter().enumerate() {
                for (j, b) in stats_a.iter().enumerate().skip(i + 1) {
                    assert_evolving(
                        a,
                        b,
                        prop,
                        &format!("pbt trial {case} out_a frames {i} vs {j}"),
                        0.001,
                        0.05,
                    );
                }
            }

            // Reordered overlapping restage: reverse the base and drop one frame.
            let mut second: Vec<u32> = base.iter().rev().copied().collect();
            second.pop();
            let csv_b = csv_frames(&second);
            let out_b = cluster.home.sb.path(format!("pbt-b-{case}"));
            let job_b = render_and_job(
                &cluster.home,
                "pbt",
                prop,
                &out_b,
                &csv_b,
                Some(&wid),
                "CPU",
            );
            assert_pinned_job(&job_b, prop, 2, &wid);
            assert_sim_telemetry(&job_b, prop, true);
            let stats_b = rendered_frames(&out_b, &second, prop);
            for (&frame, img) in second.iter().zip(&stats_b) {
                assert_image_parity(
                    img,
                    &oracle[(frame - 1) as usize],
                    prop,
                    &format!("pbt trial {case} restage frame {frame}"),
                    1.0,
                    0.02,
                    32,
                );
                let pos = frames
                    .iter()
                    .position(|candidate| *candidate == frame)
                    .expect("overlapping restage frame present in first set");
                assert_image_parity(
                    img,
                    &stats_a[pos],
                    prop,
                    &format!("pbt trial {case} overlap frame {frame}"),
                    1.0,
                    0.02,
                    32,
                );
            }
            let diff_b = image_diff(&stats_b[0], &stats_b[1])
                .unwrap_or_else(|e| panic!("{prop}: trial {case} restage diff: {e:#}"));
            let changed = diff_b.changed_frac;
            let mae = diff_b.mae;
            prop_assert!(
                changed > 0.001 || mae > 0.05,
                "P-BB-24D-01-PBT: trial {case} restage frames did not evolve (changed={changed}, mae={mae})"
            );
            case += 1;
            Ok::<(), String>(())
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-24D-01: session.save relocation and reopen self-containment.
// ---------------------------------------------------------------------------

/// P-BB-24D-01: live snow+liquid session saves via session.save into a fresh
/// blendcache directory, a second save copies the synthetic cache byte-for-byte,
/// the original cache is deleted, and both the live and reopened sessions render
/// time-evolving frames matching the local oracle on a remote worker.
#[test]
fn p_bb_24d_01_sim_session_save_reopen_farm_evolution() {
    let prop = "P-BB-24D-01-SAVE";
    if require_cycles(prop).is_none() {
        return;
    }
    require_blood(prop);

    let cluster = FarmCluster::new("t24d01-sim-save", 1).expect("save cluster");
    cluster
        .pair_all("live", BOOT_WAIT)
        .unwrap_or_else(|e| panic!("{prop}: pair worker: {e:#}\n{}", cluster.home.dump_logs()));
    let live_script = live_snow_fluid_script(3, None);
    install_scene(&cluster.home.sb, "live", prop, &live_script);

    let shot_blend = cluster.home.sb.path("shot.blend");
    let saved = cluster
        .home
        .sb
        .ba_json(
            "live",
            "session.save",
            &json!({ "path": path_str(&shot_blend) }),
        )
        .unwrap_or_else(|e| panic!("{prop}: session.save shot.blend: {e:#}"));
    ok_json(&saved, prop);
    assert!(shot_blend.is_file(), "{prop}: shot.blend was not written");

    let (snow_dirs, liquid_dirs) = basimsrc_dirs(&shot_blend, prop);
    assert_eq!(snow_dirs.len(), 1, "{prop}: shot snow sources: {snow_dirs:?}");
    assert_eq!(
        liquid_dirs.len(),
        1,
        "{prop}: shot liquid sources: {liquid_dirs:?}"
    );
    let cache_root_shot = cluster.home.sb.path("blendcache_shot").join("snow");
    assert!(
        snow_dirs[0].starts_with(&cache_root_shot),
        "{prop}: snow cache {} not under {}",
        snow_dirs[0].display(),
        cache_root_shot.display()
    );
    assert!(
        liquid_dirs[0].starts_with(cache_root_shot.join("liquid")),
        "{prop}: liquid cache {} not under {}",
        liquid_dirs[0].display(),
        cache_root_shot.join("liquid").display()
    );

    write_snow_series(&snow_dirs[0], &[1, 2, 3]);
    write_liquid_series(&liquid_dirs[0], &[1, 2, 3]);
    let source_files = sim_cache_files(&[snow_dirs[0].as_path(), liquid_dirs[0].as_path()], prop);
    assert!(
        source_files.iter().any(|(rel, _)| rel.ends_with(".bsnow")),
        "{prop}: synthetic snow frames missing: {source_files:?}"
    );
    assert!(
        source_files.iter().any(|(rel, _)| rel.starts_with("chunks/")),
        "{prop}: synthetic snow chunks missing: {source_files:?}"
    );
    assert!(
        source_files.iter().any(|(rel, _)| rel.ends_with(".bfluid")),
        "{prop}: synthetic liquid frames missing: {source_files:?}"
    );

    let copy_blend = cluster.home.sb.path("copy.blend");
    let copied = cluster
        .home
        .sb
        .ba_json(
            "live",
            "session.save",
            &json!({ "path": path_str(&copy_blend) }),
        )
        .unwrap_or_else(|e| panic!("{prop}: session.save copy.blend: {e:#}"));
    ok_json(&copied, prop);
    assert!(copy_blend.is_file(), "{prop}: copy.blend was not written");

    let (copy_snow, copy_liquid) = basimsrc_dirs(&copy_blend, prop);
    assert_eq!(copy_snow.len(), 1, "{prop}: copy snow sources: {copy_snow:?}");
    assert_eq!(
        copy_liquid.len(),
        1,
        "{prop}: copy liquid sources: {copy_liquid:?}"
    );
    let cache_root_copy = cluster.home.sb.path("blendcache_copy").join("snow");
    assert!(
        copy_snow[0].starts_with(&cache_root_copy),
        "{prop}: copied snow cache {} not under {}",
        copy_snow[0].display(),
        cache_root_copy.display()
    );
    assert!(
        copy_liquid[0].starts_with(cache_root_copy.join("liquid")),
        "{prop}: copied liquid cache {} not under {}",
        copy_liquid[0].display(),
        cache_root_copy.join("liquid").display()
    );
    let copy_files = sim_cache_files(&[copy_snow[0].as_path(), copy_liquid[0].as_path()], prop);
    assert_eq!(
        copy_files.len(),
        source_files.len(),
        "{prop}: copied cache inventory differs: copy={copy_files:?} source={source_files:?}"
    );
    for (rel, digest) in &source_files {
        let copied_digest = copy_files
            .iter()
            .find_map(|(name, sha)| (name == rel).then_some(sha.clone()))
            .unwrap_or_else(|| panic!("{prop}: copied cache missing {rel}"));
        assert_eq!(
            &copied_digest, digest,
            "{prop}: copied cache file {rel} differs from source"
        );
    }

    // Remove the source cache directory, the original blend, and any auto cache
    // so only copy.blend and its sibling blendcache_copy can serve renders.
    fs::remove_dir_all(cluster.home.sb.path("blendcache_shot"))
        .unwrap_or_else(|e| panic!("{prop}: remove blendcache_shot: {e:#}"));
    fs::remove_file(&shot_blend).unwrap_or_else(|e| panic!("{prop}: remove shot.blend: {e:#}"));
    let auto_cache = cluster.home.sb.home.join(".cache/baku-sim");
    if auto_cache.exists() {
        fs::remove_dir_all(&auto_cache)
            .unwrap_or_else(|e| panic!("{prop}: remove auto cache: {e:#}"));
    }
    assert!(
        !cluster.home.sb.path("blendcache_shot").exists(),
        "{prop}: blendcache_shot still present"
    );

    let wid = cluster.worker_ids[0].clone();
    let out_live = cluster.home.sb.path("out_live");
    let job_live = render_and_job(&cluster.home, "live", prop, &out_live, "1,2,3", Some(&wid), "CPU");
    assert_pinned_job(&job_live, prop, 3, &wid);
    assert_sim_telemetry(&job_live, prop, true);
    let stats_live = rendered_frames(&out_live, &[1, 2, 3], prop);
    assert_evolving(
        &stats_live[0],
        &stats_live[1],
        prop,
        "live frames 1 vs 2",
        0.001,
        0.05,
    );
    assert_evolving(
        &stats_live[1],
        &stats_live[2],
        prop,
        "live frames 2 vs 3",
        0.001,
        0.05,
    );

    cluster
        .pair_all("reopen", BOOT_WAIT)
        .unwrap_or_else(|e| panic!("{prop}: pair reopen session: {e:#}\n{}", cluster.home.dump_logs()));
    open_blend(&cluster.home.sb, "reopen", prop, &copy_blend);
    let out_reopen = cluster.home.sb.path("out_reopen");
    let job_reopen = render_and_job(
        &cluster.home,
        "reopen",
        prop,
        &out_reopen,
        "1,2,3",
        Some(&wid),
        "CPU",
    );
    assert_pinned_job(&job_reopen, prop, 3, &wid);
    assert_sim_telemetry(&job_reopen, prop, true);
    let stats_reopen = rendered_frames(&out_reopen, &[1, 2, 3], prop);
    for (idx, img) in stats_reopen.iter().enumerate() {
        assert_image_parity(
            img,
            &stats_live[idx],
            prop,
            &format!("live vs reopen frame {}", idx + 1),
            1.0,
            0.02,
            32,
        );
    }

    // Local oracle render of the relocated copy blend.
    let local = Sandbox::new("t24d01-sim-save-local").expect("local oracle sandbox");
    open_blend(&local, "oracle", prop, &copy_blend);
    let oracle_out = local.path("oracle_out");
    let oracle_cmd = render_seq(
        &local,
        "oracle",
        prop,
        &oracle_out,
        "1,2,3",
        None,
        "CPU",
    );
    oracle_cmd.assert_ok(prop);
    let oracle = rendered_frames(&oracle_out, &[1, 2, 3], prop);
    for (idx, img) in stats_live.iter().enumerate() {
        assert_image_parity(
            img,
            &oracle[idx],
            prop,
            &format!("live vs local oracle frame {}", idx + 1),
            1.0,
            0.02,
            32,
        );
        assert_image_parity(
            &stats_reopen[idx],
            &oracle[idx],
            prop,
            &format!("reopen vs local oracle frame {}", idx + 1),
            1.0,
            0.02,
            32,
        );
    }
    assert_evolving(
        &oracle[0],
        &oracle[2],
        prop,
        "local oracle frames 1 vs 3",
        0.001,
        0.05,
    );
}

// ---------------------------------------------------------------------------
// P-BB-24D-01: missing/truncated sim cache failure and recovery.
// ---------------------------------------------------------------------------

/// P-BB-24D-01: missing liquid/snow frames fail preflight cleanly with
/// missing_data and zero outputs; a magic-only truncated liquid frame fails the
/// pinned worker cleanly as frame_assets_failed without writing frame 2 or
/// hanging; restoring the valid frame recovers a complete evolving render.
#[test]
fn p_bb_24d_01_sim_cache_missing_and_truncated_fail_clean_and_recover() {
    let prop = "P-BB-24D-01-FAIL";
    if require_cycles(prop).is_none() {
        return;
    }
    require_blood(prop);

    let cluster = FarmCluster::new("t24d01-sim-fail", 1).expect("fail cluster");
    let snow_root = cluster.home.sb.path("snow_cache");
    fs::create_dir_all(&snow_root).expect("create snow root");
    let script = live_snow_fluid_script(2, Some(&snow_root));
    install_scene(&cluster.home.sb, "sim_author", prop, &script);
    let blend_path = cluster.home.sb.work_dir.join("sim.blend");
    save_session_to(&cluster.home.sb, "sim_author", prop, &blend_path);
    let (snow_dirs, liquid_dirs) = basimsrc_dirs(&blend_path, prop);
    assert_eq!(snow_dirs.len(), 1, "{prop}: snow sources: {snow_dirs:?}");
    assert_eq!(liquid_dirs.len(), 1, "{prop}: liquid sources: {liquid_dirs:?}");
    let snow_dir = &snow_dirs[0];
    let liquid_dir = &liquid_dirs[0];
    write_snow_series(snow_dir, &[1, 2]);
    write_liquid_series(liquid_dir, &[1, 2]);

    cluster
        .pair_all("sim", BOOT_WAIT)
        .unwrap_or_else(|e| panic!("{prop}: pair worker: {e:#}\n{}", cluster.home.dump_logs()));
    open_blend(&cluster.home.sb, "sim", prop, &blend_path);
    let wid = cluster.worker_ids[0].clone();
    let liquid2 = liquid_dir.join("fluid_000002.bfluid");
    let snow2 = snow_dir.join("snow_000002.bsnow");

    // (a) Missing liquid frame 2: preflight fails missing_data with no job/output.
    fs::remove_file(&liquid2).unwrap_or_else(|e| panic!("{prop}: remove liquid frame 2: {e:#}"));
    let seen_missing = farm_job_ids(&cluster.home);
    let out_missing = cluster.home.sb.path("out_missing_liquid");
    let failed = render_seq(
        &cluster.home.sb,
        "sim",
        prop,
        &out_missing,
        "1,2",
        Some(&wid),
        "CPU",
    );
    let err = err_envelope_code(&failed, prop, "INVALID_STATE", 5);
    assert_eq!(
        err.pointer("/error/details/reason").and_then(Value::as_str),
        Some("missing_data"),
        "{prop}: missing liquid reason: {err}"
    );
    assert!(
        err.to_string().contains("fluid_000002.bfluid"),
        "{prop}: missing liquid error must name fluid_000002.bfluid: {err}"
    );
    assert_no_frame_outputs(&out_missing, prop);
    let new_jobs: Vec<String> = farm_job_ids(&cluster.home)
        .difference(&seen_missing)
        .cloned()
        .collect();
    assert!(
        new_jobs.is_empty(),
        "{prop}: missing-data failure must not create a farm job: {new_jobs:?}"
    );

    // (b) Missing snow frame 2: same clean preflight failure naming the file.
    write_liquid_series(liquid_dir, &[2]);
    fs::remove_file(&snow2).unwrap_or_else(|e| panic!("{prop}: remove snow frame 2: {e:#}"));
    let seen_snow = farm_job_ids(&cluster.home);
    let out_missing_snow = cluster.home.sb.path("out_missing_snow");
    let failed = render_seq(
        &cluster.home.sb,
        "sim",
        prop,
        &out_missing_snow,
        "1,2",
        Some(&wid),
        "CPU",
    );
    let err = err_envelope_code(&failed, prop, "INVALID_STATE", 5);
    assert_eq!(
        err.pointer("/error/details/reason").and_then(Value::as_str),
        Some("missing_data"),
        "{prop}: missing snow reason: {err}"
    );
    assert!(
        err.to_string().contains("snow_000002.bsnow"),
        "{prop}: missing snow error must name snow_000002.bsnow: {err}"
    );
    assert_no_frame_outputs(&out_missing_snow, prop);
    let new_jobs: Vec<String> = farm_job_ids(&cluster.home)
        .difference(&seen_snow)
        .cloned()
        .collect();
    assert!(
        new_jobs.is_empty(),
        "{prop}: missing snow must not create a farm job: {new_jobs:?}"
    );
    write_snow_series(snow_dir, &[2]);

    // (c) Magic-only 8-byte truncated liquid frame 2: pinned worker fails cleanly.
    fs::write(&liquid2, b"BFLUID01").unwrap_or_else(|e| panic!("{prop}: truncate liquid 2: {e:#}"));
    let out_trunc = cluster.home.sb.path("out_trunc");
    let failed = render_seq(
        &cluster.home.sb,
        "sim",
        prop,
        &out_trunc,
        "1,2",
        Some(&wid),
        "CPU",
    );
    let err = err_envelope_code(&failed, prop, "INVALID_STATE", 5);
    assert_eq!(
        err.pointer("/error/details/reason").and_then(Value::as_str),
        Some("worker_render_failed"),
        "{prop}: truncated liquid reason: {err}"
    );
    assert_eq!(
        err.pointer("/error/details/error_code").and_then(Value::as_str),
        Some("frame_assets_failed"),
        "{prop}: truncated liquid error_code: {err}"
    );
    assert!(
        !out_trunc.join("frame_0002.png").exists(),
        "{prop}: truncated liquid frame 2 was written as a PNG"
    );
    assert_no_temp(&dir_entries(&out_trunc), prop);
    let idle = wait_worker_idle(&cluster.home, &wid, BOOT_WAIT, prop);
    assert!(
        farm_worker(&idle, &wid).is_some_and(|w| w.get("state").and_then(Value::as_str) == Some("idle")),
        "{prop}: worker did not return idle after failure: {idle}"
    );

    // (d) Restore valid frame 2 and recover a complete evolving render.
    write_liquid_series(liquid_dir, &[2]);
    let out_ok = cluster.home.sb.path("out_ok");
    let job_ok = render_and_job(
        &cluster.home,
        "sim",
        prop,
        &out_ok,
        "1,2",
        Some(&wid),
        "CPU",
    );
    assert_pinned_job(&job_ok, prop, 2, &wid);
    assert_sim_telemetry(&job_ok, prop, true);
    let stats = rendered_frames(&out_ok, &[1, 2], prop);
    assert_evolving(
        &stats[0],
        &stats[1],
        prop,
        "recovered frames 1 vs 2",
        0.01,
        0.5,
    );
    let idle = wait_worker_idle(&cluster.home, &wid, BOOT_WAIT, prop);
    assert!(
        farm_worker(&idle, &wid).is_some_and(|w| w.get("state").and_then(Value::as_str) == Some("idle")),
        "{prop}: worker did not return idle after recovery: {idle}"
    );
}

// ---------------------------------------------------------------------------
// GPU: live liquid and coupled snow+liquid multi-worker farm parity.
// ---------------------------------------------------------------------------

/// P-BB-24D-01: live Blood `s.liquid` (no snow, no manual cache) renders on
/// two Metal workers, reuses cached frames, relocates its automatic BFLUID01
/// cache on session.save, and matches both local and reopened farm renders with
/// clearly time-evolving pixels.
#[test]
#[ignore = "gpu"]
fn gpu_bb_24d_01_live_liquid_two_worker_farm_and_save_parity() {
    let prop = "P-BB-24D-01-GPU-LIQUID";
    require_gpu(prop);
    if require_cycles(prop).is_none() {
        return;
    }
    require_blood(prop);

    let policy = json!({ "loopback": true, "device": "GPU" });
    let farm = GpuFarm::new(
        "t24d01-gpu-liquid",
        &policy,
        &[("w0", &policy, true), ("w1", &policy, true)],
    )
    .unwrap_or_else(|e| panic!("{prop}: create gpu farm: {e:#}"));
    if let Err(e) = farm.pair_all("gpu", BOOT_WAIT) {
        panic!("{prop}: pair gpu workers: {e:#}\n{}", farm.home.dump_logs());
    }
    let wid0 = farm.worker_ids[0].clone();
    let wid1 = farm.worker_ids[1].clone();

    install_scene(&farm.home.sb, "gpu", prop, GPU_LIQUID_LIVE_BLOOD);

    // Job A on W0: frames 1,3 solve and cache the live liquid on the GPU home.
    let out_a = farm.home.sb.path("out_w0_13");
    let job_a = render_and_job(&farm.home, "gpu", prop, &out_a, "1,3", Some(&wid0), "GPU");
    assert_pinned_job(&job_a, prop, 2, &wid0);
    assert_sim_telemetry(&job_a, prop, true);
    let stats_a = rendered_frames(&out_a, &[1, 3], prop);
    assert_evolving(
        &stats_a[0],
        &stats_a[1],
        prop,
        "gpu liquid frames 1 vs 3",
        0.001,
        0.05,
    );
    let auto_root = farm.home.sb.root.clone();
    let f1 = find_named(&auto_root, "fluid_000001.bfluid")
        .unwrap_or_else(|| panic!("{prop}: auto fluid_000001.bfluid missing under {}", auto_root.display()));
    let f3 = find_named(&auto_root, "fluid_000003.bfluid")
        .unwrap_or_else(|| panic!("{prop}: auto fluid_000003.bfluid missing under {}", auto_root.display()));
    for path in [&f1, &f3] {
        let bytes = fs::read(path).unwrap_or_else(|e| panic!("{prop}: read {}: {e:#}", path.display()));
        assert!(bytes.len() > 48, "{prop}: {} is not a full BFLUID01 frame", path.display());
        assert!(
            bytes.starts_with(b"BFLUID01"),
            "{prop}: {} lacks BFLUID01 magic",
            path.display()
        );
    }
    let f3_before = fs::read(&f3).unwrap_or_else(|e| panic!("{prop}: read frame 3: {e:#}"));
    let f3_sha_before = file_sha256(&f3).unwrap_or_else(|e| panic!("{prop}: hash frame 3: {e:#}"));

    // Job B on W1: overlapping cached frame 3 plus new frame 5.
    wait_worker_idle(&farm.home, &wid0, BOOT_WAIT, prop);
    wait_worker_idle(&farm.home, &wid1, BOOT_WAIT, prop);
    let out_b = farm.home.sb.path("out_w1_35");
    let job_b = render_and_job(&farm.home, "gpu", prop, &out_b, "3,5", Some(&wid1), "GPU");
    assert_pinned_job(&job_b, prop, 2, &wid1);
    assert_sim_telemetry(&job_b, prop, false);
    let stats_b = rendered_frames(&out_b, &[3, 5], prop);
    assert_image_parity(
        &stats_b[0],
        &stats_a[1],
        prop,
        "W1 vs W0 cached frame 3",
        2.0,
        0.05,
        32,
    );
    assert_evolving(
        &stats_b[0],
        &stats_b[1],
        prop,
        "gpu liquid frames 3 vs 5",
        0.001,
        0.05,
    );
    let f3_after = fs::read(&f3).unwrap_or_else(|e| panic!("{prop}: read frame 3 after job B: {e:#}"));
    assert_eq!(
        f3_after, f3_before,
        "{prop}: cached fluid_000003.bfluid was rewritten by second worker job"
    );
    assert_eq!(
        file_sha256(&f3).unwrap_or_else(|e| panic!("{prop}: hash frame 3 after: {e:#}")),
        f3_sha_before,
        "{prop}: cached frame 3 hash changed"
    );
    let f5 = find_named(&auto_root, "fluid_000005.bfluid")
        .unwrap_or_else(|| panic!("{prop}: auto fluid_000005.bfluid missing under {}", auto_root.display()));
    let f5_bytes = fs::read(&f5).unwrap_or_else(|e| panic!("{prop}: read frame 5: {e:#}"));
    assert!(f5_bytes.len() > 48, "{prop}: {} is not a full BFLUID01 frame", f5.display());
    assert!(f5_bytes.starts_with(b"BFLUID01"), "{prop}: {} lacks BFLUID01 magic", f5.display());
    let first_diff = image_diff(&stats_a[0], &stats_b[1])
        .unwrap_or_else(|e| panic!("{prop}: diff frames 1 vs 5: {e:#}"));
    assert!(
        first_diff.changed_frac > 0.01,
        "{prop}: live liquid froze between frames 1 and 5 (changed_frac={}, mae={})",
        first_diff.changed_frac,
        first_diff.mae
    );

    // session.save relocates the auto cache under blendcache_live_liquid.
    let blend = farm.home.sb.path("live_liquid.blend");
    let saved = farm
        .home
        .sb
        .ba_json(
            "gpu",
            "session.save",
            &json!({ "path": path_str(&blend) }),
        )
        .unwrap_or_else(|e| panic!("{prop}: session.save: {e:#}"));
    ok_json(&saved, prop);
    let (snow_dirs, liquid_dirs) = basimsrc_dirs(&blend, prop);
    assert!(
        snow_dirs.is_empty(),
        "{prop}: liquid-only scene persisted snow: {snow_dirs:?}"
    );
    assert_eq!(liquid_dirs.len(), 1, "{prop}: saved liquid sources: {liquid_dirs:?}");
    let cache_root = farm.home.sb.path("blendcache_live_liquid").join("snow/liquid");
    assert!(
        liquid_dirs[0].starts_with(&cache_root),
        "{prop}: saved liquid cache {} not under {}",
        liquid_dirs[0].display(),
        cache_root.display()
    );
    for frame in [1u32, 3, 5] {
        let path = liquid_dirs[0].join(format!("fluid_{frame:06}.bfluid"));
        assert!(
            path.is_file(),
            "{prop}: saved liquid cache missing frame {frame} at {}",
            path.display()
        );
    }
    let auto_home = farm.home.sb.home.join(".cache/baku-sim");
    if auto_home.exists() {
        fs::remove_dir_all(&auto_home)
            .unwrap_or_else(|e| panic!("{prop}: remove auto cache: {e:#}"));
    }
    assert!(
        liquid_dirs[0].join("fluid_000005.bfluid").is_file(),
        "{prop}: relocated frame 5 vanished after removing the auto cache"
    );

    // Reopen the saved blend in a fresh session and render frames 1,5 on W1.
    if let Err(e) = farm.pair_all("reopen", BOOT_WAIT) {
        panic!("{prop}: pair reopen: {e:#}\n{}", farm.home.dump_logs());
    }
    open_blend(&farm.home.sb, "reopen", prop, &blend);
    wait_worker_idle(&farm.home, &wid0, BOOT_WAIT, prop);
    wait_worker_idle(&farm.home, &wid1, BOOT_WAIT, prop);
    let out_reopen = farm.home.sb.path("out_reopen_15");
    let job_reopen = render_and_job(
        &farm.home,
        "reopen",
        prop,
        &out_reopen,
        "1,5",
        Some(&wid1),
        "GPU",
    );
    assert_pinned_job(&job_reopen, prop, 2, &wid1);
    assert_sim_telemetry(&job_reopen, prop, false);
    let stats_reopen = rendered_frames(&out_reopen, &[1, 5], prop);
    assert_image_parity(
        &stats_reopen[0],
        &stats_a[0],
        prop,
        "reopen frame 1 vs job A frame 1",
        2.0,
        0.05,
        32,
    );
    assert_image_parity(
        &stats_reopen[1],
        &stats_b[1],
        prop,
        "reopen frame 5 vs job B frame 5",
        2.0,
        0.05,
        32,
    );
    let reopen_diff = image_diff(&stats_reopen[0], &stats_reopen[1])
        .unwrap_or_else(|e| panic!("{prop}: diff reopen 1 vs 5: {e:#}"));
    assert!(
        reopen_diff.changed_frac > 0.01,
        "{prop}: reopened live liquid froze between frames 1 and 5 (changed_frac={})",
        reopen_diff.changed_frac
    );

    // Local GPU oracle with the same live script.
    let local = Sandbox::new_gpu("t24d01-gpu-liquid-local").expect("gpu local oracle");
    install_scene(&local, "oracle", prop, GPU_LIQUID_LIVE_BLOOD);
    let oracle_out = local.path("oracle_out");
    let oracle_cmd = render_seq(
        &local,
        "oracle",
        prop,
        &oracle_out,
        "1,3,5",
        None,
        "GPU",
    );
    oracle_cmd.assert_ok(prop);
    let oracle = rendered_frames(&oracle_out, &[1, 3, 5], prop);
    assert_image_parity(
        &stats_a[0],
        &oracle[0],
        prop,
        "farm frame 1 vs local oracle",
        2.0,
        0.35,
        64,
    );
    assert_image_parity(
        &stats_a[1],
        &oracle[1],
        prop,
        "farm frame 3 vs local oracle",
        2.0,
        0.35,
        64,
    );
    assert_image_parity(
        &stats_b[1],
        &oracle[2],
        prop,
        "farm frame 5 vs local oracle",
        2.0,
        0.35,
        64,
    );
    let oracle_diff = image_diff(&oracle[0], &oracle[2])
        .unwrap_or_else(|e| panic!("{prop}: diff oracle 1 vs 5: {e:#}"));
    assert!(
        oracle_diff.changed_frac > 0.01,
        "{prop}: local live liquid oracle froze between frames 1 and 5 (changed_frac={})",
        oracle_diff.changed_frac
    );
}

/// P-BB-24D-01: live coupled Snow + jet renders three evolving frames on two
/// Metal workers, writes coupled-key BSNOW002 and BFLUID01 caches (equal key
/// directory basenames), reuses them on the second worker, and matches a local
/// GPU render.
#[test]
#[ignore = "gpu"]
fn gpu_bb_24d_01_live_coupled_snow_and_liquid_farm_parity() {
    let prop = "P-BB-24D-01-GPU-COUPLED";
    require_gpu(prop);
    if require_cycles(prop).is_none() {
        return;
    }
    require_blood(prop);

    let policy = json!({ "loopback": true, "device": "GPU" });
    let farm = GpuFarm::new(
        "t24d01-gpu-coupled",
        &policy,
        &[("w0", &policy, true), ("w1", &policy, true)],
    )
    .unwrap_or_else(|e| panic!("{prop}: create gpu farm: {e:#}"));
    if let Err(e) = farm.pair_all("coupled", BOOT_WAIT) {
        panic!("{prop}: pair gpu workers: {e:#}\n{}", farm.home.dump_logs());
    }
    let wid0 = farm.worker_ids[0].clone();
    let wid1 = farm.worker_ids[1].clone();

    install_scene(&farm.home.sb, "coupled", prop, GPU_COUPLED_LIVE_BLOOD);

    let out_a = farm.home.sb.path("out_w0_135");
    let job_a = render_and_job(
        &farm.home,
        "coupled",
        prop,
        &out_a,
        "1,3,5",
        Some(&wid0),
        "GPU",
    );
    // On a shared-slot Metal host, a pinned GPU sequence may transparently
    // yield on GPU-slot/memory pressure and retry only the remaining frames
    // in a follow-up sub-job; sum verified frames across all "coupled" jobs
    // (all must have home_frames == 0 and run strictly on wid0).
    {
        let st = farm.home.status().expect("coupled home status");
        let rows: Vec<&Value> = st
            .pointer("/farm/jobs")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter(|j| j.get("session").and_then(Value::as_str) == Some("coupled"))
                    .collect()
            })
            .unwrap_or_default();
        let total_w0: u64 = rows.iter().map(|j| lane_verified(j, &wid0)).sum();
        let total_home: u64 = rows
            .iter()
            .filter_map(|j| j.get("home_frames").and_then(Value::as_u64))
            .sum();
        let total_sent: u64 = rows
            .iter()
            .filter_map(|j| j.get("home_bytes_sent").and_then(Value::as_u64))
            .sum();
        assert_eq!(total_home, 0, "{prop}: pinned coupled job ran on home: {rows:?}");
        assert!(total_w0 >= 3, "{prop}: expected wid0 to verify 3 frames: {rows:?}");
        assert!(total_sent > 0, "{prop}: expected positive home_bytes_sent: {rows:?}");
        assert_eq!(job_a.get("stage").and_then(Value::as_str), Some("complete"));
        assert_sim_telemetry(&job_a, prop, false);
    }
    let stats_a = rendered_frames(&out_a, &[1, 3, 5], prop);
    assert_evolving(
        &stats_a[0],
        &stats_a[2],
        prop,
        "coupled frames 1 vs 5",
        0.001,
        0.05,
    );
    assert_evolving(
        &stats_a[0],
        &stats_a[1],
        prop,
        "coupled frames 1 vs 3",
        0.001,
        0.05,
    );

    let blend = farm.home.sb.path("coupled.blend");
    let saved = farm
        .home
        .sb
        .ba_json(
            "coupled",
            "session.save",
            &json!({ "path": path_str(&blend) }),
        )
        .unwrap_or_else(|e| panic!("{prop}: session.save: {e:#}"));
    ok_json(&saved, prop);
    let (snow_dirs, liquid_dirs) = basimsrc_dirs(&blend, prop);
    assert_eq!(snow_dirs.len(), 1, "{prop}: saved snow sources: {snow_dirs:?}");
    assert_eq!(
        liquid_dirs.len(),
        1,
        "{prop}: saved liquid sources: {liquid_dirs:?}"
    );
    let cache_root = farm.home.sb.path("blendcache_coupled").join("snow");
    assert!(
        snow_dirs[0].starts_with(&cache_root),
        "{prop}: snow cache {} not under {}",
        snow_dirs[0].display(),
        cache_root.display()
    );
    assert!(
        liquid_dirs[0].starts_with(cache_root.join("liquid")),
        "{prop}: liquid cache {} not under {}",
        liquid_dirs[0].display(),
        cache_root.join("liquid").display()
    );
    assert_eq!(
        snow_dirs[0].file_name(),
        liquid_dirs[0].file_name(),
        "{prop}: coupled snow and liquid key basenames must match: {} vs {}",
        snow_dirs[0].display(),
        liquid_dirs[0].display()
    );
    for frame in [1u32, 3, 5] {
        let snow_path = snow_dirs[0].join(format!("snow_{frame:06}.bsnow"));
        let fluid_path = liquid_dirs[0].join(format!("fluid_{frame:06}.bfluid"));
        assert!(
            snow_path.is_file(),
            "{prop}: saved snow frame {frame} missing at {}",
            snow_path.display()
        );
        assert!(
            fluid_path.is_file(),
            "{prop}: saved liquid frame {frame} missing at {}",
            fluid_path.display()
        );
    }

    // Job B on the second Metal worker reuses the coupled cached frames 3,5.
    wait_worker_idle(&farm.home, &wid0, BOOT_WAIT, prop);
    wait_worker_idle(&farm.home, &wid1, BOOT_WAIT, prop);
    let out_b = farm.home.sb.path("out_w1_35");
    let job_b = render_and_job(
        &farm.home,
        "coupled",
        prop,
        &out_b,
        "3,5",
        Some(&wid1),
        "GPU",
    );
    assert_pinned_job(&job_b, prop, 2, &wid1);
    assert_sim_telemetry(&job_b, prop, false);
    let stats_b = rendered_frames(&out_b, &[3, 5], prop);
    assert_image_parity(
        &stats_b[0],
        &stats_a[1],
        prop,
        "coupled W1 vs W0 frame 3",
        2.0,
        0.05,
        32,
    );
    assert_image_parity(
        &stats_b[1],
        &stats_a[2],
        prop,
        "coupled W1 vs W0 frame 5",
        2.0,
        0.05,
        32,
    );

    // Local GPU oracle rendering the exact same saved coupled scene and cached
    // sim frames on home (isolates farm transfer/render parity from 1-spp
    // GPU-atomic particle-order jitter across two separate solves).
    let local = Sandbox::new_gpu("t24d01-gpu-coupled-local").expect("gpu local oracle");
    open_blend(&local, "oracle", prop, &blend);
    let oracle_out = local.path("oracle_out");
    let oracle_cmd = render_seq(
        &local,
        "oracle",
        prop,
        &oracle_out,
        "1,3,5",
        None,
        "GPU",
    );
    oracle_cmd.assert_ok(prop);
    let oracle = rendered_frames(&oracle_out, &[1, 3, 5], prop);
    for (idx, img) in stats_a.iter().enumerate() {
        assert_image_parity(
            img,
            &oracle[idx],
            prop,
            &format!("coupled farm vs local oracle frame index {idx}"),
            2.0,
            0.05,
            32,
        );
    }
    assert_evolving(
        &oracle[0],
        &oracle[2],
        prop,
        "local coupled oracle frames 1 vs 5",
        0.001,
        0.05,
    );
}

// ---------------------------------------------------------------------------
// Shared rendering, cache, image and sim-format helpers.
// ---------------------------------------------------------------------------

fn save_session_to(sb: &Sandbox, session: &str, prop: &str, path: &Path) {
    let saved = sb
        .ba_json(session, "session.save", &json!({ "path": path_str(path) }))
        .unwrap_or_else(|e| panic!("{prop}: session.save {}: {e:#}", path.display()));
    ok_json(&saved, prop);
    assert!(path.is_file(), "{prop}: {} was not written", path.display());
}

fn render_seq(
    sb: &Sandbox,
    session: &str,
    prop: &str,
    out: &Path,
    frames: &str,
    worker: Option<&str>,
    device: &str,
) -> CmdOut {
    let mut cmd = sb.ba_cmd();
    cmd.arg("--session")
        .arg(session)
        .arg("render.sequence")
        .arg("--out_dir")
        .arg(out)
        .arg("--frames")
        .arg(frames)
        .args([
            "--engine",
            "CYCLES",
            "--device",
            device,
            "--width",
            "128",
            "--height",
            "128",
            "--samples",
            "1",
            "--farm-calibration",
            "off",
        ]);
    if let Some(wid) = worker {
        cmd.args(["--worker", wid]);
    }
    run_command(cmd, None, Duration::from_secs(240))
        .unwrap_or_else(|e| panic!("{prop}: spawn render.sequence: {e:#}"))
}

fn render_and_job(
    home: &FarmNode,
    session: &str,
    prop: &str,
    out: &Path,
    frames: &str,
    worker: Option<&str>,
    device: &str,
) -> Value {
    let seen = farm_job_ids(home);
    let rendered = render_seq(&home.sb, session, prop, out, frames, worker, device);
    rendered.assert_ok(prop);
    wait_new_complete_job(home, session, &seen, BOOT_WAIT, prop)
}

fn csv_frames(frames: &[u32]) -> String {
    frames
        .iter()
        .map(|f| f.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn frame_png_set(out: &Path) -> Vec<u32> {
    let mut frames: Vec<u32> = fs::read_dir(out)
        .map(|entries| {
            entries
                .flatten()
                .filter_map(|entry| {
                    let name = entry.file_name();
                    let name = name.to_str()?;
                    let digits = name.strip_prefix("frame_")?.strip_suffix(".png")?;
                    digits.parse::<u32>().ok()
                })
                .collect()
        })
        .unwrap_or_default();
    frames.sort_unstable();
    frames
}

fn rendered_frames(out: &Path, expected: &[u32], prop: &str) -> Vec<ImageStats> {
    let mut sorted = expected.to_vec();
    sorted.sort_unstable();
    assert_eq!(
        frame_png_set(out),
        sorted,
        "{prop}: exact rendered frame set in {}",
        out.display()
    );
    assert_no_temp(&dir_entries(out), prop);
    expected
        .iter()
        .map(|&frame| {
            let path = out.join(format!("frame_{frame:04}.png"));
            assert!(
                path.is_file(),
                "{prop}: missing rendered frame {frame} at {}",
                path.display()
            );
            let img = read_image(&path)
                .unwrap_or_else(|e| panic!("{prop}: decode {}: {e:#}", path.display()));
            assert_eq!(
                (img.width, img.height),
                (FRAME_W, FRAME_H),
                "{prop}: frame {frame} has wrong dimensions {}x{}",
                img.width,
                img.height
            );
            assert!(
                img.non_black_frac > 0.05,
                "{prop}: frame {frame} is nearly blank (non_black_frac={})",
                img.non_black_frac
            );
            img
        })
        .collect()
}

fn assert_no_frame_outputs(dir: &Path, prop: &str) {
    let entries = dir_entries(dir);
    assert_no_temp(&entries, prop);
    assert!(
        !entries.iter().any(|name| name.ends_with(".png")),
        "{prop}: failed render wrote PNG frames in {}: {entries:?}",
        dir.display()
    );
}

fn assert_image_parity(
    a: &ImageStats,
    b: &ImageStats,
    prop: &str,
    label: &str,
    max_mae: f64,
    max_changed: f64,
    max_err: u8,
) {
    let diff =
        image_diff(a, b).unwrap_or_else(|e| panic!("{prop}: image_diff {label}: {e:#}"));
    assert!(
        diff.mae <= max_mae && diff.changed_frac <= max_changed && diff.max_err <= max_err,
        "{prop}: {label} parity exceeded (mae={:.3}/{max_mae:.3}, changed={:.4}/{max_changed:.4}, max_err={}/{max_err})",
        diff.mae,
        diff.changed_frac,
        diff.max_err
    );
}

fn assert_evolving(
    a: &ImageStats,
    b: &ImageStats,
    prop: &str,
    label: &str,
    min_changed: f64,
    min_mae: f64,
) {
    let diff =
        image_diff(a, b).unwrap_or_else(|e| panic!("{prop}: image_diff {label}: {e:#}"));
    assert!(
        diff.changed_frac > min_changed || diff.mae > min_mae,
        "{prop}: {label} did not evolve (changed_frac={:.4}, mae={:.3}, max_err={})",
        diff.changed_frac,
        diff.mae,
        diff.max_err
    );
}

fn lane_verified(job: &Value, wid: &str) -> u64 {
    job.get("lanes")
        .and_then(Value::as_array)
        .and_then(|lanes| {
            lanes.iter().find_map(|lane| {
                if lane.get("id").and_then(Value::as_str) == Some(wid) {
                    Some(lane.get("verified").and_then(Value::as_u64).unwrap_or(0))
                } else {
                    None
                }
            })
        })
        .unwrap_or(0)
}

fn assert_pinned_job(job: &Value, prop: &str, total: u64, wid: &str) {
    assert_eq!(
        job.get("stage").and_then(Value::as_str),
        Some("complete"),
        "{prop}: pinned job stage: {job}"
    );
    assert_eq!(
        job.get("total").and_then(Value::as_u64),
        Some(total),
        "{prop}: pinned job total: {job}"
    );
    assert_eq!(
        job.get("verified").and_then(Value::as_u64),
        Some(total),
        "{prop}: pinned job verified: {job}"
    );
    assert_eq!(
        job.get("home_frames")
            .and_then(Value::as_u64)
            .unwrap_or(u64::MAX),
        0,
        "{prop}: pinned job ran home frames: {job}"
    );
    assert_eq!(
        lane_verified(job, wid),
        total,
        "{prop}: pinned lane {wid} verified mismatch: {job}"
    );
}

fn assert_sim_telemetry(job: &Value, prop: &str, require_home_bytes: bool) {
    let fluid = job
        .get("fluid_sample_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    assert!(
        fluid > 0,
        "{prop}: fluid_sample_bytes must be positive: {job}"
    );
    let max_fluid = job
        .get("max_fluid_slice_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    assert!(
        max_fluid > 0,
        "{prop}: max_fluid_slice_bytes must be positive: {job}"
    );
    if require_home_bytes {
        let sent = job
            .get("home_bytes_sent")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        assert!(
            sent > 0,
            "{prop}: home_bytes_sent must be positive: {job}"
        );
    }
}

fn find_named(root: &Path, name: &str) -> Option<PathBuf> {
    walk_regular_files(root).into_iter().find(|path| {
        path.file_name().and_then(|part| part.to_str()) == Some(name)
    })
}

fn sim_cache_files(dirs: &[&Path], prop: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for dir in dirs {
        let files = walk_regular_files(dir);
        for path in files {
            let rel = path
                .strip_prefix(dir)
                .unwrap_or_else(|e| panic!("{prop}: {} outside {}: {e}", path.display(), dir.display()))
                .to_string_lossy()
                .replace('\\', "/");
            let digest = file_sha256(&path)
                .unwrap_or_else(|e| panic!("{prop}: hash {}: {e:#}", path.display()));
            out.push((rel, digest));
        }
    }
    out.sort();
    out
}

fn basimsrc_dirs(blend_path: &Path, prop: &str) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let blend = fs::read(blend_path)
        .unwrap_or_else(|e| panic!("{prop}: read {}: {e:#}", blend_path.display()));
    let (snow, liquid) = parse_basimsrc(&blend).unwrap_or_else(|| {
        panic!(
            "{prop}: saved scene {} has no parsable BASIMSRC trailer",
            blend_path.display()
        )
    });
    (
        snow.into_iter().map(PathBuf::from).collect(),
        liquid.into_iter().map(PathBuf::from).collect(),
    )
}

fn write_snow_series(dir: &Path, frames: &[u32]) {
    for &frame in frames {
        let f = frame as f32;
        write_snow_frame(dir, frame, -0.8 + 0.32 * (f - 1.0), 0.1 + 0.05 * f);
    }
}

fn write_liquid_series(dir: &Path, frames: &[u32]) {
    for &frame in frames {
        let f = frame as f32;
        write_bfluid_frame(dir, frame, -0.6 + 0.24 * (f - 1.0), 0.2);
    }
}

// ---------------------------------------------------------------------------
// BASIMSRC / BSNOW002 / BFLUID01 binary writers (verified against t24_9).
// ---------------------------------------------------------------------------

fn read_u32_le_at(bytes: &[u8], pos: usize) -> Option<u32> {
    let raw: [u8; 4] = bytes.get(pos..pos + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(raw))
}

fn read_str_at(bytes: &[u8], pos: usize) -> Option<(String, usize)> {
    let len = read_u32_le_at(bytes, pos)? as usize;
    let start = pos + 4;
    let raw = bytes.get(start..start + len)?;
    Some((std::str::from_utf8(raw).ok()?.to_owned(), start + len))
}

fn parse_basimsrc(blend: &[u8]) -> Option<(Vec<String>, Vec<String>)> {
    let magic = b"BASIMSRC";
    let start = blend
        .windows(magic.len())
        .position(|window| window == magic)?;
    let mut pos = start + 8;
    if read_u32_le_at(blend, pos)? != 1 {
        return None;
    }
    pos += 4;
    let snow_count = read_u32_le_at(blend, pos)? as usize;
    pos += 4;
    let mut snow_dirs = Vec::new();
    for _ in 0..snow_count {
        pos += 4;
        let (dir, next) = read_str_at(blend, pos)?;
        pos = next;
        snow_dirs.push(dir);
        pos += 4;
        pos += 4;
        let flags = read_u32_le_at(blend, pos)?;
        pos += 4;
        pos += 8;
        for _ in 0..3 {
            let (_, next) = read_str_at(blend, pos)?;
            pos = next;
        }
        if flags & 2 != 0 {
            let targets = read_u32_le_at(blend, pos)? as usize;
            pos += 4;
            for _ in 0..targets {
                pos += 4;
                let (_, next) = read_str_at(blend, pos)?;
                pos = next;
                pos += 8;
            }
        }
    }
    let liquid_count = read_u32_le_at(blend, pos)? as usize;
    pos += 4;
    let mut liquid_dirs = Vec::new();
    for _ in 0..liquid_count {
        pos += 4;
        let (dir, next) = read_str_at(blend, pos)?;
        pos = next;
        liquid_dirs.push(dir);
        pos += 4;
        for _ in 0..3 {
            let (_, next) = read_str_at(blend, pos)?;
            pos = next;
        }
    }
    Some((snow_dirs, liquid_dirs))
}

fn put_u32_at(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_f32_at(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64_at(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn write_snow_frame(dir: &Path, frame: u32, shift: f32, z: f32) {
    const PAD: u8 = 0xa5;
    let chunks_dir = dir.join("chunks");
    fs::create_dir_all(&chunks_dir).expect("create snow chunks dir");
    let mut v1 = vec![PAD; 256];
    let positions = 128usize;
    let normals = 176usize;
    let surface = 192usize;
    let velocities = 208usize;
    let indices = 240usize;
    let verts = [
        [-1.0_f32 + shift, -1.0_f32, z],
        [1.0_f32 + shift, -1.0_f32, z],
        [shift, 1.0_f32, z + 0.2_f32],
    ];
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for point in &verts {
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    for axis in 0..3 {
        put_f32_at(&mut v1, positions + axis * 4, min[axis]);
        put_f32_at(&mut v1, positions + 12 + axis * 4, max[axis]);
    }
    let mut scale = [0.0_f32; 3];
    for axis in 0..3 {
        let extent = max[axis] - min[axis];
        if extent > 0.0 {
            scale[axis] = 65535.0 / extent;
        }
    }
    for (idx, point) in verts.iter().enumerate() {
        let base = positions + 24 + idx * 6;
        for axis in 0..3 {
            let q = if scale[axis] > 0.0 {
                ((point[axis] - min[axis]) * scale[axis])
                    .round()
                    .clamp(0.0, 65535.0) as u16
            } else {
                0u16
            };
            v1[base + axis * 2..base + axis * 2 + 2].copy_from_slice(&q.to_le_bytes());
        }
    }
    for idx in 0..3 {
        let nb = normals + idx * 4;
        v1[nb..nb + 4].fill(0);
        let sb = surface + idx * 4;
        v1[sb..sb + 4].copy_from_slice(&[230, 230, 230, 255]);
    }
    v1[velocities..velocities + 18].fill(0);
    for (idx, value) in [0u32, 1, 2].iter().enumerate() {
        put_u32_at(&mut v1, indices + idx * 4, *value);
    }
    let checksum = blake3::hash(&v1[128..256]);
    v1[112..128].copy_from_slice(&checksum.as_bytes()[..16]);
    v1[0..8].copy_from_slice(b"BSNOW001");
    put_u32_at(&mut v1, 8, 1);
    put_u32_at(&mut v1, 12, 0);
    put_u32_at(&mut v1, 16, frame);
    put_u32_at(&mut v1, 20, 3);
    put_u32_at(&mut v1, 24, 3);
    put_u32_at(&mut v1, 28, 0);
    put_u32_at(&mut v1, 32, 1);
    put_u32_at(&mut v1, 36, frame);
    for axis in 0..3 {
        put_f32_at(&mut v1, 40 + axis * 4, min[axis]);
        put_f32_at(&mut v1, 52 + axis * 4, max[axis]);
    }
    put_u64_at(&mut v1, 64, 128);
    put_u64_at(&mut v1, 72, 176);
    put_u64_at(&mut v1, 80, 192);
    put_u64_at(&mut v1, 88, 208);
    put_u64_at(&mut v1, 96, 240);
    put_u64_at(&mut v1, 104, 256);

    let ranges = [
        (128usize, 176usize),
        (176, 192),
        (192, 208),
        (208, 240),
        (240, 256),
    ];
    let mut records: Vec<([u8; 32], u32)> = Vec::new();
    for (start, end) in ranges {
        let slice = &v1[start..end];
        let hash = *blake3::hash(slice).as_bytes();
        let blob_path = chunks_dir.join(format!("{}.bchk", hex_bytes(&hash)));
        if !blob_path.is_file() {
            let mut blob = Vec::with_capacity(1 + slice.len());
            blob.push(0u8);
            blob.extend_from_slice(slice);
            fs::write(&blob_path, &blob).expect("write snow chunk blob");
        }
        records.push((hash, slice.len() as u32));
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"BSNOW002");
    put_u32(&mut out, 2);
    put_u32(&mut out, 1);
    put_u32(&mut out, frame);
    put_u32(&mut out, records.len() as u32);
    put_u64(&mut out, 256);
    out.extend_from_slice(&v1[..128]);
    for (hash, len) in records {
        out.extend_from_slice(&hash);
        put_u32(&mut out, len);
    }
    fs::write(dir.join(format!("snow_{frame:06}.bsnow")), &out).expect("write snow frame");
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn quant_vec3(out: &mut Vec<u8>, vals: &[[f32; 3]]) {
    put_u32(out, vals.len() as u32);
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for v in vals {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(v[axis]);
            hi[axis] = hi[axis].max(v[axis]);
        }
    }
    for v in &lo {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in &hi {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let inv = [
        if hi[0] > lo[0] { 65535.0 / (hi[0] - lo[0]) } else { 0.0 },
        if hi[1] > lo[1] { 65535.0 / (hi[1] - lo[1]) } else { 0.0 },
        if hi[2] > lo[2] { 65535.0 / (hi[2] - lo[2]) } else { 0.0 },
    ];
    for axis in 0..3 {
        for v in vals {
            let q = ((v[axis] - lo[axis]) * inv[axis])
                .clamp(0.0, 65535.0)
                .round() as u16;
            out.extend_from_slice(&q.to_le_bytes());
        }
    }
}

fn encode_fluid_mesh(out: &mut Vec<u8>, positions: &[[f32; 3]]) {
    out.push(0u8);
    put_u32(out, 1);
    out.extend_from_slice(&0.0_f64.to_le_bytes());
    quant_vec3(out, positions);
    put_u32(out, 3);
    for _ in 0..3 {
        out.extend_from_slice(&0i16.to_le_bytes());
        out.extend_from_slice(&0i16.to_le_bytes());
    }
    let zeros = [[0.0_f32; 3]; 3];
    quant_vec3(out, &zeros);
    put_u32(out, 3);
    let indices = [0u32, 1, 2];
    let mut prev = 0i64;
    let mut zigzag = Vec::new();
    for idx in indices {
        let delta = i64::from(idx) - prev;
        prev = i64::from(idx);
        let d32 = delta as i32;
        zigzag.push(((d32 << 1) ^ (d32 >> 31)) as u32);
    }
    for lane in 0..4 {
        for value in &zigzag {
            out.push((value >> (lane * 8)) as u8);
        }
    }
}

fn write_bfluid_frame(dir: &Path, frame: u32, shift: f32, z: f32) {
    fs::create_dir_all(dir).expect("create liquid cache dir");
    let positions = [
        [shift - 0.5, -0.5, z],
        [shift + 0.5, -0.5, z],
        [shift, 0.5, z + 0.2],
    ];
    let mut raw = Vec::new();
    let presence = 0u8;
    raw.push(presence);
    encode_fluid_mesh(&mut raw, &positions);
    let digest = blake3::hash(&raw);
    let mut out = Vec::new();
    out.extend_from_slice(b"BFLUID01");
    put_u32(&mut out, 1);
    put_u32(&mut out, 1);
    put_u32(&mut out, frame);
    put_u32(&mut out, 0);
    put_u64(&mut out, raw.len() as u64);
    out.extend_from_slice(&digest.as_bytes()[..16]);
    out.extend_from_slice(&raw);
    fs::write(dir.join(format!("fluid_{frame:06}.bfluid")), &out).expect("write liquid frame");
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}
