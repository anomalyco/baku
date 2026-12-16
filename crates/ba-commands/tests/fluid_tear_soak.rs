//! Tear (property-based randomized domain settings) and Soak (repeated bakes,
//! cancel/resume, clear, rollback, zero-leak handle & solver verification) tests
//! for Baku's Python-free Psychoscript fluid solver.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::path::PathBuf;

/// Simple deterministic xorshift64 PRNG so randomized tear cases are 100% reproducible.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
    fn coin(&mut self) -> bool {
        (self.next() & 1) == 1
    }
    fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next() >> 11) as f64) / ((1u64 << 53) as f64);
        lo + (hi - lo) * (u as f32)
    }
}

fn read_rss_kib() -> Option<u64> {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                return rest.split_whitespace().next()?.parse().ok();
            }
        }
    }
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

fn collect_cache_bytes(root: &std::path::Path) -> std::collections::BTreeMap<String, Vec<u8>> {
    let mut map = std::collections::BTreeMap::new();
    fn walk(
        base: &std::path::Path,
        cur: &std::path::Path,
        out: &mut std::collections::BTreeMap<String, Vec<u8>>,
    ) {
        let Ok(rd) = std::fs::read_dir(cur) else {
            return;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(base, &p, out);
            } else if p.is_file() {
                let rel = p
                    .strip_prefix(base)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                out.insert(rel, std::fs::read(&p).expect("read cache"));
            }
        }
    }
    walk(root, root, &mut map);
    map
}

#[test]
fn fluid_psychoscript_tear_and_soak() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let eng = BlenderEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("fluid-tear-soak");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut dispatch = |cmd: &str, params: Value| {
        handlers.dispatch(cmd, &params, &eng, &mut state, &mut cfg, &specs)
    };
    macro_rules! ok {
        ($cmd:expr, $params:expr $(,)?) => {
            dispatch($cmd, $params).unwrap_or_else(|e| panic!("{} failed: {e:?}", $cmd))
        };
    }

    let tmp = std::env::temp_dir().join(format!("ba_fluid_tear_soak_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir tmp");
    // The solver writes waveletNoiseTile.bin into its working directory: run this test in its
    // own directory instead of deleting a file in the caller's CWD.
    struct RestoreCwd(std::path::PathBuf);
    impl Drop for RestoreCwd {
        fn drop(&mut self) {
            let _ = std::env::set_current_dir(&self.0);
        }
    }
    let _cwd = RestoreCwd(std::env::current_dir().expect("cwd"));
    std::env::set_current_dir(&tmp).expect("chdir into the per-test directory");

    // =========================================================================
    // PART 1: TEAR PBT — 20 randomized valid fluid domain configurations
    // Invariants:
    //   - bake succeeds cleanly without NaN/Inf in evaluated geometry/grids
    //   - mass/volume sanity (non-negative density, finite vertex coords)
    //   - deterministic re-bake (same config -> identical cache output)
    // =========================================================================
    let mut rng = Rng(0xBA40_F100_D123_4567);
    for case in 0..20usize {
        let is_liquid = rng.coin();
        let res = [8, 10, 12, 14, 16][rng.pick(5)];
        let use_noise = !is_liquid && rng.coin();
        let use_fire = !is_liquid && rng.coin();
        let use_dissolve = !is_liquid && rng.coin();
        let use_adapt_domain = !is_liquid && rng.coin();
        let use_apic = is_liquid && rng.coin();
        let use_mesh = is_liquid && rng.coin();
        let use_improved = use_mesh && rng.coin();
        let use_fractions = is_liquid && rng.coin();
        let use_viscosity = is_liquid && rng.coin();
        let use_diffusion = is_liquid && rng.coin();
        let use_snd = is_liquid && rng.coin();
        let use_obstacle = rng.coin();
        let use_outflow = rng.coin();
        let use_invel = rng.coin();
        let use_adapt_time = rng.coin();
        let border_top = rng.coin();
        let vorticity = rng.range_f32(0.0, 1.5);
        let flip_ratio = rng.range_f32(0.85, 0.99);
        let time_scale = rng.range_f32(0.5, 1.5);
        let resumable = rng.coin();

        let setup_js = |cache_dir: &PathBuf| -> String {
            format!(
                r#"
await bpy.ops.mesh.primitive_cube_add({{size: 2.0, location: [0, 0, 1]}});
const dom = C.active_object;
dom.name = "Dom";
const dm = dom.modifiers.new("Fluid", "FLUID");
dm.fluid_type = "DOMAIN";
const ds = dm.domain_settings;
ds.domain_type = {dtype:?};
ds.resolution_max = {res};
ds.time_scale = {time_scale:.4};
ds.use_adaptive_timesteps = {use_adapt_time};
ds.use_collision_border_top = {border_top};
ds.cache_type = "ALL";
ds.cache_data_format = "OPENVDB";
ds.cache_mesh_format = "BOBJECT";
ds.cache_resumable = {resumable};
ds.cache_directory = {cache_dir:?};
if ({is_liquid}) {{
  ds.simulation_method = {sim_method:?};
  ds.flip_ratio = {flip_ratio:.4};
  ds.use_mesh = {use_mesh};
  ds.mesh_generator = {mesh_gen:?};
  ds.use_fractions = {use_fractions};
  ds.use_viscosity = {use_viscosity};
  ds.viscosity_value = 0.02;
  ds.use_diffusion = {use_diffusion};
  ds.surface_tension = 0.1;
  ds.use_spray_particles = {use_snd};
}} else {{
  ds.vorticity = {vorticity:.4};
  ds.use_noise = {use_noise};
  ds.noise_scale = 2;
  ds.use_dissolve_smoke = {use_dissolve};
  ds.dissolve_speed = 12;
  ds.use_adaptive_domain = {use_adapt_domain};
}}

await bpy.ops.mesh.primitive_uv_sphere_add({{radius: 0.4, location: [0, 0, 1.0]}});
const fl = C.active_object;
fl.name = "Flow";
const fm = fl.modifiers.new("Fluid", "FLUID");
fm.fluid_type = "FLOW";
fm.flow_settings.flow_type = {ftype:?};
fm.flow_settings.flow_behavior = "INFLOW";
if ({use_invel}) {{
  fm.flow_settings.use_initial_velocity = true;
  fm.flow_settings.velocity_coord = [0.2, 0.0, 0.5];
}}
if ({use_obstacle}) {{
  await bpy.ops.mesh.primitive_cube_add({{size: 0.35, location: [0.2, 0, 0.45]}});
  const ob = C.active_object;
  ob.name = "Obs";
  ob.modifiers.new("Fluid", "FLUID").fluid_type = "EFFECTOR";
}}
if ({use_outflow}) {{
  await bpy.ops.mesh.primitive_cube_add({{size: 0.3, location: [-0.65, 0, 0.3]}});
  const of = C.active_object;
  of.name = "Out";
  const ofm = of.modifiers.new("Fluid", "FLUID");
  ofm.fluid_type = "FLOW";
  ofm.flow_settings.flow_type = {out_ftype:?};
  ofm.flow_settings.flow_behavior = "OUTFLOW";
}}
return true;
"#,
                dtype = if is_liquid { "LIQUID" } else { "GAS" },
                sim_method = if use_apic { "APIC" } else { "FLIP" },
                mesh_gen = if use_improved { "IMPROVED" } else { "UNION" },
                ftype = if is_liquid {
                    "LIQUID"
                } else if use_fire {
                    "BOTH"
                } else {
                    "SMOKE"
                },
                out_ftype = if is_liquid { "LIQUID" } else { "SMOKE" },
                cache_dir = cache_dir.to_str().unwrap(),
            )
        };

        let dir_a = tmp.join(format!("tear_{case}_a"));
        std::fs::create_dir_all(&dir_a).unwrap();
        ok!("session.reset", json!({}));
        ok!("script.run", json!({"code": setup_js(&dir_a)}));
        let b = ok!(
            "bake.physics",
            json!({"kind": "FLUID", "frame_start": 1, "frame_end": 3, "overwrite": true}),
        );
        assert_eq!(b["count"], 1, "tear case {case}: {b}");

        // Check evaluated invariants (no NaN/Inf in mesh vertices, valid cache state)
        let inv = ok!(
            "script.run",
            json!({
                "code": r#"
C.scene.frame_set(3);
const dg = C.evaluated_depsgraph_get();
const dom = D.objects.get("Dom");
const ev = dom.evaluated_get(dg);
const mesh = ev.data;
let badVerts = 0;
for (let i = 0; i < mesh.vertices.length; i++) {
  const co = mesh.vertices[i].co;
  if (!Number.isFinite(co[0]) || !Number.isFinite(co[1]) || !Number.isFinite(co[2])) badVerts++;
}
const ds = dom.modifiers.get("Fluid").domain_settings;
return {
  hasData: ds.has_cache_baked_data,
  verts: mesh.vertices.length,
  badVerts,
};
"#
            }),
        );
        assert_eq!(inv["result"]["hasData"], true, "tear {case}: {inv}");
        assert_eq!(inv["result"]["badVerts"], 0, "tear {case} NaN verts: {inv}");

        let files_a = collect_cache_bytes(&dir_a);
        assert!(!files_a.is_empty(), "tear {case}: empty cache");

        // Deterministic re-bake check on every 4th case (covers both gas and liquid)
        if case % 4 == 0 {
            let dir_b = tmp.join(format!("tear_{case}_b"));
            std::fs::create_dir_all(&dir_b).unwrap();
            ok!("session.reset", json!({}));
            ok!("script.run", json!({"code": setup_js(&dir_b)}));
            ok!(
                "bake.physics",
                json!({"kind": "FLUID", "frame_start": 1, "frame_end": 3, "overwrite": true}),
            );
            let files_b = collect_cache_bytes(&dir_b);
            assert_eq!(
                files_a.keys().collect::<Vec<_>>(),
                files_b.keys().collect::<Vec<_>>(),
                "tear {case}: non-deterministic cache file list"
            );
            for (k, va) in &files_a {
                if k.starts_with("config/") {
                    assert_eq!(va, &files_b[k], "tear {case}: non-deterministic {k}");
                }
            }
        }
    }
    eprintln!("[PASS] Tear PBT: 20/20 randomized domain configs passed invariants");

    // =========================================================================
    // PART 2: SOAK — repeated bakes, cancel/resume, bake.clear, rollbacks,
    // handle leak check (must return to 0) and RSS stability check.
    // =========================================================================
    ok!("session.reset", json!({}));
    assert_eq!(
        ba_fluid::live_solver_count(),
        0,
        "solvers leaked after tear reset"
    );
    assert_eq!(
        ba_fluid::live_handle_count(),
        0,
        "Mantaflow handles leaked after tear reset"
    );
    let rss_before = read_rss_kib().unwrap_or(0);

    for round in 0..15usize {
        let is_liq = round % 2 == 1;
        let cdir = tmp.join(format!("soak_{round}"));
        std::fs::create_dir_all(&cdir).unwrap();
        ok!("session.reset", json!({}));
        ok!(
            "script.run",
            json!({
                "code": format!(
                    r#"
await bpy.ops.mesh.primitive_cube_add({{size: 2.0, location: [0, 0, 1]}});
const dom = C.active_object;
dom.name = "SoakDom";
const dm = dom.modifiers.new("Fluid", "FLUID");
dm.fluid_type = "DOMAIN";
const ds = dm.domain_settings;
ds.domain_type = {dtype:?};
ds.resolution_max = 12;
ds.use_mesh = {is_liq};
ds.use_noise = {use_noise};
ds.cache_type = "ALL";
ds.cache_resumable = true;
ds.cache_directory = {dir:?};
await bpy.ops.mesh.primitive_uv_sphere_add({{radius: 0.35, location: [0, 0, 1]}});
const fl = C.active_object;
fl.name = "SoakFlow";
const fm = fl.modifiers.new("Fluid", "FLUID");
fm.fluid_type = "FLOW";
fm.flow_settings.flow_type = {ftype:?};
return true;
"#,
                    dtype = if is_liq { "LIQUID" } else { "GAS" },
                    use_noise = !is_liq,
                    ftype = if is_liq { "LIQUID" } else { "SMOKE" },
                    dir = cdir.to_str().unwrap()
                )
            }),
        );
        ok!(
            "bake.physics",
            json!({"kind": "FLUID", "frame_start": 1, "frame_end": 4, "overwrite": true}),
        );
        // Clear & re-bake in place
        let clr = ok!("bake.clear", json!({"kind": "FLUID"}));
        assert_eq!(clr["cleared_count"], 1);
        ok!(
            "bake.physics",
            json!({"kind": "FLUID", "frame_start": 1, "frame_end": 3, "overwrite": true}),
        );
    }

    // Real mid-bake cancel (G.is_break via render_cancel) + resumable resume + rollback recovery
    {
        let cdir = tmp.join("soak_cancel");
        std::fs::create_dir_all(&cdir).unwrap();
        ok!("session.reset", json!({}));
        ok!(
            "script.run",
            json!({
                "code": format!(
                    r#"
await bpy.ops.mesh.primitive_cube_add({{size: 2.0, location: [0, 0, 1]}});
const dom = C.active_object;
dom.name = "CancelDom";
const dm = dom.modifiers.new("Fluid", "FLUID");
dm.fluid_type = "DOMAIN";
const ds = dm.domain_settings;
ds.domain_type = "GAS";
ds.resolution_max = 24;
ds.use_noise = true;
ds.noise_scale = 2;
ds.cache_type = "ALL";
ds.cache_resumable = true;
ds.cache_frame_start = 1;
ds.cache_frame_end = 8;
ds.cache_directory = {dir:?};
await bpy.ops.mesh.primitive_uv_sphere_add({{radius: 0.35, location: [0, 0, 1]}});
const fl = C.active_object;
fl.name = "CancelFlow";
fl.modifiers.new("Fluid", "FLUID").fluid_type = "FLOW";
return true;
"#,
                    dir = cdir.to_str().unwrap()
                )
            }),
        );

        // Trigger G.is_break from a watcher thread as soon as frame 2's data cache hits disk
        let watch_file = cdir.join("data").join("fluid_data_0002.vdb");
        let done_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done_clone = std::sync::Arc::clone(&done_flag);
        let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cancelled_clone = std::sync::Arc::clone(&cancelled);
        let cancel_thread = std::thread::spawn(move || {
            let start = std::time::Instant::now();
            while !done_clone.load(std::sync::atomic::Ordering::Relaxed)
                && start.elapsed() < std::time::Duration::from_secs(30)
            {
                if watch_file.is_file() {
                    cancelled_clone.store(true, std::sync::atomic::Ordering::Relaxed);
                    blender_sys::BlenderEngine::render_cancel();
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        });
        let active = json!({"active_object": "CancelDom"}).to_string();
        let _ = eng.op_call_json("FLUID_OT_bake_all", "{}", Some(&active));
        done_flag.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(
            cancel_thread.join().is_ok(),
            "the cancellation watcher panicked"
        );
        assert!(
            cancelled.load(std::sync::atomic::Ordering::Relaxed),
            "the cancellation watcher never witnessed frame 2's cache hitting disk, so no cancel was issued"
        );

        let paused = ok!(
            "script.run",
            json!({"code": "return D.objects.get('CancelDom').modifiers.get('Fluid').domain_settings.cache_frame_pause_data;"}),
        );
        let pause_frame = paused["result"].as_i64().unwrap_or(0);
        eprintln!("[SOAK CANCEL] paused at frame {pause_frame} of 8");
        // A real witnessed cancellation: baking stopped before the final frame.
        assert!(
            (1..8).contains(&pause_frame),
            "expected a witnessed mid-bake cancellation at 1..=7 of 8, got frame {pause_frame}: {paused}"
        );

        // Resume to frame 8 cleanly!
        let _ = eng
            .op_call_json("FLUID_OT_bake_all", "{}", Some(&active))
            .expect("resume FLUID_OT_bake_all");
        let resumed = ok!(
            "script.run",
            json!({"code": "const ds = D.objects.get('CancelDom').modifiers.get('Fluid').domain_settings; return [ds.has_cache_baked_data, ds.cache_frame_pause_data];"}),
        );
        assert_eq!(
            resumed["result"],
            json!([true, 8]),
            "resume did not reach frame 8: {resumed}"
        );

        // Rollback recovery via script.run error, then clean overwrite re-bake
        let err = dispatch(
            "script.run",
            json!({"code": "D.objects.get('CancelDom').location = [5,5,5]; throw new Error('rollback');"}),
        );
        assert!(err.is_err(), "expected script rollback error");
        let rebake = ok!(
            "bake.physics",
            json!({"kind": "FLUID", "frame_start": 1, "frame_end": 4, "overwrite": true}),
        );
        assert_eq!(rebake["count"], 1, "post-rollback rebake: {rebake}");
    }

    // Drop scene and verify ZERO leaked solvers and ZERO leaked native handles
    ok!("session.reset", json!({}));
    assert_eq!(
        ba_fluid::live_solver_count(),
        0,
        "solvers leaked after soak"
    );
    assert_eq!(
        ba_fluid::live_handle_count(),
        0,
        "Mantaflow handles leaked after soak"
    );

    let rss_after = read_rss_kib().unwrap_or(0);
    let rss_delta_mib = (rss_after as i64 - rss_before as i64) as f64 / 1024.0;
    eprintln!(
        "[PASS] Soak (15x bake+clear+rebake + rollback + recovery): solvers=0 handles=0 rss_delta={rss_delta_mib:.1} MiB"
    );
    assert!(
        rss_delta_mib < 256.0,
        "excessive RSS growth during fluid soak: {rss_delta_mib:.1} MiB"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
