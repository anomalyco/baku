//! Per-domain persistent Psychoscript fluid solver session.

use crate::ffi::{self, BA_OK, BaFluidPointers};
use crate::host::{HandleTracker, build_fs_host, build_manta_host};
use psychoscript::{Compiled, Data, Limits, ProgramOptions, Runtime, Session};
use serde_json::Value;
use std::sync::{Arc, OnceLock};

const MANTA_JS: &str = include_str!("../js/manta.js");
const COMMON_JS: &str = include_str!("../js/common.js");
const SMOKE_JS: &str = include_str!("../js/smoke.js");
const LIQUID_JS: &str = include_str!("../js/liquid.js");
const ENTRY_JS: &str = include_str!("../js/entry.js");

fn bundled_source() -> String {
    let mut s = String::with_capacity(
        MANTA_JS.len() + COMMON_JS.len() + SMOKE_JS.len() + LIQUID_JS.len() + ENTRY_JS.len() + 16,
    );
    s.push_str(MANTA_JS);
    s.push('\n');
    s.push_str(COMMON_JS);
    s.push('\n');
    s.push_str(SMOKE_JS);
    s.push('\n');
    s.push_str(LIQUID_JS);
    s.push('\n');
    s.push_str(ENTRY_JS);
    s
}

fn compiled_solver() -> &'static Compiled {
    static COMPILED: OnceLock<Compiled> = OnceLock::new();
    COMPILED.get_or_init(|| {
        let rt = Runtime::make().limits(solver_limits()).offload(false);
        rt.compile(&bundled_source())
            .expect("bundled Psychoscript fluid solver failed to compile")
    })
}

fn solver_limits() -> Limits {
    Limits {
        max_steps: Some(100_000_000),
        max_heap_bytes: Some(256 << 20),
        max_value_depth: Some(128),
        ..Limits::default()
    }
}

pub struct FluidSession {
    session: Session,
    tracker: Arc<HandleTracker>,
}

impl FluidSession {
    pub fn new(solver_id: i32, cfg_json: &str, debug_level: i32) -> Result<Self, String> {
        let tracker = Arc::new(HandleTracker::default());
        let manta = build_manta_host(Arc::clone(&tracker));
        let fs = build_fs_host();
        let rt = Runtime::make()
            .globals(move |_| [("__manta", manta.clone()), ("__fs", fs.clone())])
            .limits(solver_limits())
            .offload(false);
        let compiled = compiled_solver();
        let (mut session, boot) = rt.session(compiled, &ProgramOptions::new());
        if let Err(diag) = boot.result {
            return Err(format!("Psychoscript fluid boot failed: {diag:?}"));
        }
        let outcome = session.call(
            "create",
            &[
                Data::from_json(&Value::from(solver_id)),
                Data::from(cfg_json),
                Data::from_json(&Value::from(debug_level)),
            ],
        );
        if let Err(diag) = outcome.result {
            return Err(format!("Psychoscript fluid create failed: {diag:?}"));
        }
        Ok(Self { session, tracker })
    }

    #[cfg(test)]
    pub fn new_with_hosts(
        solver_id: i32,
        cfg_json: &str,
        debug_level: i32,
        manta: psychoscript::HostValue,
        fs: psychoscript::HostValue,
    ) -> Result<Self, String> {
        let tracker = Arc::new(HandleTracker::mock());
        let rt = Runtime::make()
            .globals(move |_| [("__manta", manta.clone()), ("__fs", fs.clone())])
            .limits(solver_limits())
            .offload(false);
        let compiled = compiled_solver();
        let (mut session, boot) = rt.session(compiled, &ProgramOptions::new());
        if let Err(diag) = boot.result {
            return Err(format!("Psychoscript fluid boot failed: {diag:?}"));
        }
        let outcome = session.call(
            "create",
            &[
                Data::from_json(&Value::from(solver_id)),
                Data::from(cfg_json),
                Data::from_json(&Value::from(debug_level)),
            ],
        );
        if let Err(diag) = outcome.result {
            return Err(format!("Psychoscript fluid create failed: {diag:?}"));
        }
        Ok(Self { session, tracker })
    }

    pub fn init_component(&mut self, comp: i32, cfg_json: &str) -> Result<(), String> {
        let out = self.session.call(
            "initComponent",
            &[Data::from_json(&Value::from(comp)), Data::from(cfg_json)],
        );
        out.result
            .map(|_| ())
            .map_err(|d| format!("initComponent({comp}): {d:?}"))
    }

    pub fn update_variables(&mut self, cfg_json: &str) -> Result<(), String> {
        let out = self
            .session
            .call("updateVariables", &[Data::from(cfg_json)]);
        out.result
            .map(|_| ())
            .map_err(|d| format!("updateVariables: {d:?}"))
    }

    pub fn adapt_timestep(&mut self) -> Result<(), String> {
        let out = self.session.call("adaptTimestep", &[]);
        out.result
            .map(|_| ())
            .map_err(|d| format!("adaptTimestep: {d:?}"))
    }

    pub fn get_frame(&mut self) -> i32 {
        self.session
            .call("getFrame", &[])
            .json()
            .ok()
            .and_then(|v| v.as_i64())
            .unwrap_or(0) as i32
    }

    pub fn get_timestep(&mut self) -> f32 {
        self.session
            .call("getTimestep", &[])
            .json()
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.1) as f32
    }

    pub fn bake(
        &mut self,
        op_kind: i32,
        dir: &str,
        frame: i32,
        vol_fmt: &str,
        mesh_fmt: &str,
        resumable: bool,
    ) -> Result<(), String> {
        let out = self.session.call(
            "bake",
            &[
                Data::from_json(&Value::from(op_kind)),
                Data::from(dir),
                Data::from_json(&Value::from(frame)),
                Data::from(vol_fmt),
                Data::from(mesh_fmt),
                Data::from_json(&Value::from(resumable)),
            ],
        );
        out.result
            .map(|_| ())
            .map_err(|d| format!("bake(op={op_kind}, frame={frame}): {d:?}"))
    }

    pub fn write_cache(
        &mut self,
        op_kind: i32,
        dir: &str,
        frame: i32,
        vol_fmt: &str,
        resumable: bool,
    ) -> Result<(), String> {
        let out = self.session.call(
            "writeCache",
            &[
                Data::from_json(&Value::from(op_kind)),
                Data::from(dir),
                Data::from_json(&Value::from(frame)),
                Data::from(vol_fmt),
                Data::from_json(&Value::from(resumable)),
            ],
        );
        out.result
            .map(|_| ())
            .map_err(|d| format!("writeCache(op={op_kind}, frame={frame}): {d:?}"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn read_cache(
        &mut self,
        op_kind: i32,
        dir: &str,
        frame: i32,
        vol_fmt: &str,
        mesh_fmt: &str,
        resumable: bool,
        source_domain: bool,
    ) -> Result<(), String> {
        let out = self.session.call(
            "readCache",
            &[
                Data::from_json(&Value::from(op_kind)),
                Data::from(dir),
                Data::from_json(&Value::from(frame)),
                Data::from(vol_fmt),
                Data::from(mesh_fmt),
                Data::from_json(&Value::from(resumable)),
                Data::from_json(&Value::from(source_domain)),
            ],
        );
        out.result
            .map(|_| ())
            .map_err(|d| format!("readCache(op={op_kind}, frame={frame}): {d:?}"))
    }

    pub fn resolve_pointers(&mut self, cfg_json: &str) -> Result<BaFluidPointers, String> {
        let out = self
            .session
            .call("getPointerHandles", &[Data::from(cfg_json)]);
        let val = out
            .json()
            .map_err(|d| format!("getPointerHandles: {d:?}"))?;

        let ptr = |key: &str, kind: i32| -> u64 {
            let h = val.get(key).and_then(Value::as_u64).unwrap_or(0);
            if h == 0 {
                return 0;
            }
            let mut addr: u64 = 0;
            let rc = unsafe { ffi::ba_manta_data_ptr(h, kind, &mut addr) };
            if rc == BA_OK { addr } else { 0 }
        };

        Ok(BaFluidPointers {
            flags: ptr("flags", 0),
            phi_in: ptr("phi_in", 0),
            phi_static_in: ptr("phi_static_in", 0),
            velocity_x: ptr("velocity_x", 0),
            velocity_y: ptr("velocity_y", 0),
            velocity_z: ptr("velocity_z", 0),
            force_x: ptr("force_x", 0),
            force_y: ptr("force_y", 0),
            force_z: ptr("force_z", 0),
            pressure: ptr("pressure", 0),

            phi_out_in: ptr("phi_out_in", 0),
            phi_out_static_in: ptr("phi_out_static_in", 0),

            phi_obs_in: ptr("phi_obs_in", 0),
            phi_obs_static_in: ptr("phi_obs_static_in", 0),
            ob_velocity_x: ptr("ob_velocity_x", 0),
            ob_velocity_y: ptr("ob_velocity_y", 0),
            ob_velocity_z: ptr("ob_velocity_z", 0),
            num_obstacle: ptr("num_obstacle", 0),

            phi_guide_in: ptr("phi_guide_in", 0),
            guide_velocity_x: ptr("guide_velocity_x", 0),
            guide_velocity_y: ptr("guide_velocity_y", 0),
            guide_velocity_z: ptr("guide_velocity_z", 0),
            num_guide: ptr("num_guide", 0),

            in_velocity_x: ptr("in_velocity_x", 0),
            in_velocity_y: ptr("in_velocity_y", 0),
            in_velocity_z: ptr("in_velocity_z", 0),

            density: ptr("density", 0),
            density_in: ptr("density_in", 0),
            shadow: ptr("shadow", 0),
            emission_in: ptr("emission_in", 0),
            heat: ptr("heat", 0),
            heat_in: ptr("heat_in", 0),
            flame: ptr("flame", 0),
            fuel: ptr("fuel", 0),
            react: ptr("react", 0),
            fuel_in: ptr("fuel_in", 0),
            react_in: ptr("react_in", 0),
            color_r: ptr("color_r", 0),
            color_g: ptr("color_g", 0),
            color_b: ptr("color_b", 0),
            color_r_in: ptr("color_r_in", 0),
            color_g_in: ptr("color_g_in", 0),
            color_b_in: ptr("color_b_in", 0),

            density_high: ptr("density_high", 0),
            texture_u: ptr("texture_u", 0),
            texture_v: ptr("texture_v", 0),
            texture_w: ptr("texture_w", 0),
            texture_u2: ptr("texture_u2", 0),
            texture_v2: ptr("texture_v2", 0),
            texture_w2: ptr("texture_w2", 0),
            flame_high: ptr("flame_high", 0),
            fuel_high: ptr("fuel_high", 0),
            react_high: ptr("react_high", 0),
            color_r_high: ptr("color_r_high", 0),
            color_g_high: ptr("color_g_high", 0),
            color_b_high: ptr("color_b_high", 0),

            phi: ptr("phi", 0),
            flip_particle_data: ptr("flip_particle_data", 0),
            flip_particle_velocity: ptr("flip_particle_velocity", 0),

            mesh_nodes: ptr("mesh_nodes", 1),
            mesh_triangles: ptr("mesh_triangles", 2),
            mesh_velocities: ptr("mesh_velocities", 0),

            particle_data: ptr("particle_data", 0),
            particle_velocity: ptr("particle_velocity", 0),
            particle_life: ptr("particle_life", 0),
        })
    }

    pub fn destroy(&mut self) {
        let res = self.session.call("destroy", &[]);
        if let Err(e) = &res.result {
            eprintln!("[ba-fluid] JS destroy() error: {e:?}");
        }
        self.tracker.release_all_remaining();
    }
}

impl Drop for FluidSession {
    fn drop(&mut self) {
        self.destroy();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use psychoscript::{Args, HostCtx, HostFunction, HostValue, Val};
    use std::collections::HashSet;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn mock_cfg(is_liquid: bool) -> String {
        let smoke = !is_liquid;
        format!(
            r#"{{"using_smoke":{smoke},"using_liquid":{is_liquid},"using_colors":{smoke},"using_heat":{smoke},"using_fire":{smoke},"using_noise":{smoke},"using_obstacle":true,"using_guiding":true,"using_invel":true,"using_outflow":true,"using_log_dissolve":false,"using_dissolve":{smoke},"domain_closed":true,"bound_conditions":"","boundary_width":1,"delete_in_obstacle":true,"cache_resumable":true,"using_adaptive_time":true,"using_speedvectors":{is_liquid},"using_fractions":{is_liquid},"using_diffusion":{is_liquid},"using_mesh":{is_liquid},"using_improved_mesh":{is_liquid},"using_sndparts":{is_liquid},"sndparticle_boundary_delete":false,"sndparticle_boundary_pushout":true,"using_apic":{is_liquid},"using_viscosity":{is_liquid},"solver_dim":3,"res":16,"res_x":16,"res_y":16,"res_z":16,"guiding_res_x":16,"guiding_res_y":16,"guiding_res_z":16,"min_res_x":0,"min_res_y":0,"min_res_z":0,"base_res_x":16,"base_res_y":16,"base_res_z":16,"time_scale":1.0,"frame_length":0.1,"cfl":4.0,"dt":0.1,"timesteps_min":1,"timesteps_max":4,"time_total":0.0,"time_per_frame":0.0,"vorticity":0.5,"flame_vorticity":0.5,"noise_scale":2,"mesh_scale":2,"particle_scale":1,"wlt_str":1.0,"noise_pos_scale":2.0,"noise_time_anim":0.1,"color_r":0.7,"color_g":0.7,"color_b":0.7,"buoyancy_alpha":-0.001,"buoyancy_beta":0.1,"dissolve_speed":5,"burning_rate":0.75,"flame_smoke":1.0,"ignition_temp":1.5,"max_temp":3.0,"flame_smoke_color_x":0.7,"flame_smoke_color_y":0.7,"flame_smoke_color_z":0.7,"current_frame":1,"start_frame":1,"end_frame":5,"cache_data_format":".vdb","cache_mesh_format":".bobj.gz","cache_noise_format":".vdb","cache_particle_format":".vdb","cache_dir":"/tmp/mock","flip_ratio":0.97,"particle_randomness":0.1,"particle_number":2,"particle_minimum":8,"particle_maximum":16,"particle_radius":1.0,"fractions_threshold":0.05,"fractions_distance":0.5,"mesh_concave_upper":3.5,"mesh_concave_lower":0.4,"mesh_particle_radius":2.0,"mesh_smoothen_pos":1,"mesh_smoothen_neg":1,"particle_band_width":3.0,"sndparticle_tau_min_wc":2.0,"sndparticle_tau_max_wc":8.0,"sndparticle_tau_min_ta":5.0,"sndparticle_tau_max_ta":20.0,"sndparticle_tau_min_k":1.0,"sndparticle_tau_max_k":5.0,"sndparticle_k_wc":200.0,"sndparticle_k_ta":40.0,"sndparticle_k_b":0.5,"sndparticle_k_d":0.6,"sndparticle_l_min":10.0,"sndparticle_l_max":25.0,"sndparticle_potential_radius":2,"sndparticle_update_radius":1,"sndparticle_types":2,"surface_tension":0.1,"fluid_viscosity":0.000001,"domain_size":2.0,"guide_alpha":2.0,"guide_beta":5,"guide_factor":1.0,"gravity_x":0.0,"gravity_y":0.0,"gravity_z":-9.81,"vdb_compression":1,"vdb_precision":1,"vdb_clip":0.0001,"pp_particle_maximum":0,"viscosity_value":0.05,"active_drops":{is_liquid},"active_bubbles":false,"active_floats":false,"active_tracers":false,"is_break":false,"name_data":"fluid_data","name_noise":"fluid_noise","name_mesh":"fluid_mesh","name_particles":"fluid_particles","name_guiding":"fluid_guiding"}}"#
        )
    }

    type MockHosts = (
        HostValue,
        HostValue,
        Arc<Mutex<HashSet<u64>>>,
        Arc<Mutex<Vec<String>>>,
    );

    fn make_mock_hosts() -> MockHosts {
        let next_id = Arc::new(AtomicU64::new(1));
        let live = Arc::new(Mutex::new(HashSet::<u64>::new()));
        let log = Arc::new(Mutex::new(Vec::<String>::new()));

        let log1 = Arc::clone(&log);
        let call_fn = HostFunction::direct(move |ctx: &mut HostCtx<'_>, args: Args<'_>| {
            let name = ctx.text(args.get(0)).unwrap().into_owned();
            log1.lock().unwrap().push(format!("fn:{name}"));
            match name.as_str() {
                "getUvWeight" => Ok(Val::num(0.5)),
                "save" | "load" => Ok(Val::num(1.0)),
                _ => Ok(Val::null()),
            }
        });

        let next2 = Arc::clone(&next_id);
        let live2 = Arc::clone(&live);
        let log2 = Arc::clone(&log);
        let construct = HostFunction::direct(move |ctx: &mut HostCtx<'_>, args: Args<'_>| {
            let cls = ctx.text(args.get(0)).unwrap().into_owned();
            let id = next2.fetch_add(1, Ordering::Relaxed);
            live2.lock().unwrap().insert(id);
            log2.lock().unwrap().push(format!("new:{cls}#{id}"));
            Ok(Val::num(id as f64))
        });

        let next3 = Arc::clone(&next_id);
        let live3 = Arc::clone(&live);
        let log3 = Arc::clone(&log);
        let call_method = HostFunction::direct(move |ctx: &mut HostCtx<'_>, args: Args<'_>| {
            let h = args.get(0).as_f64().unwrap() as u64;
            assert!(
                live3.lock().unwrap().contains(&h),
                "use-after-free handle {h}"
            );
            let method = ctx.text(args.get(1)).unwrap().into_owned();
            log3.lock().unwrap().push(format!("m:{method}"));
            if method == "create" {
                let id = next3.fetch_add(1, Ordering::Relaxed);
                live3.lock().unwrap().insert(id);
                let obj = ctx.object();
                ctx.set(obj, "__manta_handle", Val::num(id as f64))?;
                return Ok(obj);
            }
            if method == "getMax" {
                return Ok(Val::num(1.0));
            }
            if method == "save" || method == "load" {
                return Ok(Val::num(1.0));
            }
            Ok(Val::null())
        });

        let live4 = Arc::clone(&live);
        let get_prop = HostFunction::direct(move |ctx: &mut HostCtx<'_>, args: Args<'_>| {
            let h = args.get(0).as_f64().unwrap() as u64;
            assert!(live4.lock().unwrap().contains(&h), "getProp UAF {h}");
            let prop = ctx.text(args.get(1)).unwrap().into_owned();
            match prop.as_str() {
                "timestep" => Ok(Val::num(0.1)),
                "frame" => Ok(Val::num(1.0)),
                "timePerFrame" => Ok(Val::num(0.0)),
                _ => Ok(Val::num(0.0)),
            }
        });

        let live5 = Arc::clone(&live);
        let set_prop = HostFunction::direct(move |_ctx: &mut HostCtx<'_>, args: Args<'_>| {
            let h = args.get(0).as_f64().unwrap() as u64;
            assert!(live5.lock().unwrap().contains(&h), "setProp UAF {h}");
            Ok(Val::undefined())
        });

        let live6 = Arc::clone(&live);
        let release = HostFunction::direct(move |_ctx: &mut HostCtx<'_>, args: Args<'_>| {
            let h = args.get(0).as_f64().unwrap() as u64;
            live6.lock().unwrap().remove(&h);
            Ok(Val::undefined())
        });

        let manta = HostValue::Object(vec![
            ("callFn".into(), HostValue::Function(call_fn)),
            ("construct".into(), HostValue::Function(construct)),
            ("callMethod".into(), HostValue::Function(call_method)),
            ("getProp".into(), HostValue::Function(get_prop)),
            ("setProp".into(), HostValue::Function(set_prop)),
            ("release".into(), HostValue::Function(release)),
        ]);

        let exists =
            HostFunction::direct(|_ctx: &mut HostCtx<'_>, _args: Args<'_>| Ok(Val::bool(true)));
        let mkdir_all =
            HostFunction::direct(|_ctx: &mut HostCtx<'_>, _args: Args<'_>| Ok(Val::bool(true)));
        let fs = HostValue::Object(vec![
            ("exists".into(), HostValue::Function(exists)),
            ("mkdirAll".into(), HostValue::Function(mkdir_all)),
        ]);

        (manta, fs, live, log)
    }

    #[test]
    fn bundled_psychoscript_solver_compiles_cleanly() {
        let _compiled = compiled_solver();
    }

    #[test]
    fn smoke_and_liquid_full_pipeline_zero_handle_leaks() {
        // Full smoke + fire + heat + colors + noise + obstacle + guiding + invel + outflow
        {
            let cfg = mock_cfg(false);
            let (manta, fs, live, log) = make_mock_hosts();
            let mut s = FluidSession::new_with_hosts(1, &cfg, 0, manta, fs).unwrap();
            for comp in [0, 2, 4, 5, 7, 14, 17, 18, 15, 1, 3, 6, 8] {
                s.init_component(comp, &cfg).unwrap();
            }
            assert!(live.lock().unwrap().len() > 40);
            s.update_variables(&cfg).unwrap();
            s.adapt_timestep().unwrap();
            s.bake(0, "/tmp/mock/data", 1, ".vdb", "", false).unwrap();
            s.bake(1, "/tmp/mock/noise", 1, ".vdb", "", false).unwrap();
            s.bake(4, "/tmp/mock/guiding", 1, ".vdb", "", true).unwrap();
            s.write_cache(0, "/tmp/mock/data", 1, ".vdb", true).unwrap();
            s.write_cache(1, "/tmp/mock/noise", 1, ".vdb", true)
                .unwrap();
            s.read_cache(0, "/tmp/mock/data", 1, ".vdb", "", true, false)
                .unwrap();
            s.read_cache(1, "/tmp/mock/noise", 1, ".vdb", "", true, false)
                .unwrap();
            s.read_cache(4, "/tmp/mock/guiding", 1, ".vdb", "", false, false)
                .unwrap();
            s.read_cache(4, "/tmp/mock/data", 1, ".vdb", "", false, true)
                .unwrap();
            s.destroy();
            assert_eq!(live.lock().unwrap().len(), 0, "smoke leaked mock handles");
            assert!(log.lock().unwrap().iter().any(|x| x == "fn:applyNoiseVec3"));
            assert!(
                log.lock()
                    .unwrap()
                    .iter()
                    .any(|x| x == "fn:PD_fluid_guiding")
            );
        }

        // Full liquid APIC + viscosity + curvature + fractions + mesh + speedvec + secondary particles
        {
            let cfg = mock_cfg(true);
            let (manta, fs, live, log) = make_mock_hosts();
            let mut s = FluidSession::new_with_hosts(2, &cfg, 0, manta, fs).unwrap();
            for comp in [0, 9, 14, 17, 18, 19, 20, 10, 11, 12, 13, 15, 16] {
                s.init_component(comp, &cfg).unwrap();
            }
            assert!(live.lock().unwrap().len() > 50);
            s.update_variables(&cfg).unwrap();
            s.adapt_timestep().unwrap();
            s.bake(0, "/tmp/mock/data", 1, ".vdb", "", false).unwrap();
            s.bake(2, "/tmp/mock/mesh", 1, ".vdb", ".bobj.gz", false)
                .unwrap();
            s.bake(3, "/tmp/mock/particles", 1, ".vdb", "", true)
                .unwrap();
            s.write_cache(0, "/tmp/mock/data", 1, ".vdb", true).unwrap();
            s.read_cache(0, "/tmp/mock/data", 1, ".vdb", "", true, false)
                .unwrap();
            s.read_cache(2, "/tmp/mock/mesh", 1, ".vdb", ".bobj.gz", false, false)
                .unwrap();
            s.read_cache(3, "/tmp/mock/particles", 1, ".vdb", "", true, false)
                .unwrap();
            s.destroy();
            assert_eq!(live.lock().unwrap().len(), 0, "liquid leaked mock handles");
            assert!(
                log.lock()
                    .unwrap()
                    .iter()
                    .any(|x| x == "fn:apicMapPartsToMAC")
            );
            assert!(
                log.lock()
                    .unwrap()
                    .iter()
                    .any(|x| x == "fn:improvedParticleLevelset")
            );
            assert!(
                log.lock()
                    .unwrap()
                    .iter()
                    .any(|x| x == "fn:flipUpdateSecondaryParticles")
            );
        }
    }

    #[test]
    fn flip_union_mesh_and_negative_frames() {
        let cfg = mock_cfg(true)
            .replace("\"using_apic\":true", "\"using_apic\":false")
            .replace(
                "\"using_improved_mesh\":true",
                "\"using_improved_mesh\":false",
            )
            .replace("\"using_guiding\":true", "\"using_guiding\":false")
            .replace("\"using_fractions\":true", "\"using_fractions\":false")
            .replace("\"using_diffusion\":true", "\"using_diffusion\":false")
            .replace("\"using_viscosity\":true", "\"using_viscosity\":false")
            .replace("\"using_sndparts\":true", "\"using_sndparts\":false")
            .replace(
                "\"cache_data_format\":\".vdb\"",
                "\"cache_data_format\":\".uni\"",
            );
        let (manta, fs, live, log) = make_mock_hosts();
        let mut s = FluidSession::new_with_hosts(3, &cfg, 0, manta, fs).unwrap();
        for comp in [0, 9, 14, 17, 18, 10, 11] {
            s.init_component(comp, &cfg).unwrap();
        }
        s.update_variables(&cfg).unwrap();
        s.adapt_timestep().unwrap();
        s.bake(0, "/tmp/mock/data", -1, ".uni", "", false).unwrap();
        s.bake(2, "/tmp/mock/mesh", -1, ".uni", ".obj", false)
            .unwrap();
        s.write_cache(0, "/tmp/mock/data", -1, ".uni", false)
            .unwrap();
        s.read_cache(0, "/tmp/mock/data", -1, ".uni", "", false, false)
            .unwrap();
        s.destroy();
        assert_eq!(live.lock().unwrap().len(), 0, "FLIP leaked mock handles");
        let calls = log.lock().unwrap();
        assert!(calls.iter().any(|x| x == "fn:flipVelocityUpdate"));
        assert!(calls.iter().any(|x| x == "fn:unionParticleLevelset"));
        assert!(calls.iter().any(|x| x == "fn:solvePressure"));
    }
}
