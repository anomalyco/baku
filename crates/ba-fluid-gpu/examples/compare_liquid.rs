//! Matched warm-frame timings, excluding shaders, initialization and meshing.
//! cargo run -p ba-fluid-gpu --release --example compare_liquid
//! Append `-- --hose` for the 400×210×240 blood shot (16 preroll + 1 frame).
//! On Linux set BA_FLUID_TIMINGS=1 for per-stage GPU ms on stderr.
use ba_fluid_gpu::{
    DomainConfig, FluidError, FluidResult, LiquidRecipe,
    bench_scene::blood_wall_splat_and_crown_splash, emitter::LiquidEmitter, session::FluidSession,
};
use serde_json::json;

fn main() -> FluidResult<()> {
    match std::env::args().nth(1).as_deref() {
        Some("--hose") => return blood_hose(),
        None => {}
        _ => {
            return Err(FluidError::InvalidConfig(
                "usage: compare_liquid [--hose]".into(),
            ));
        }
    }
    for side in [false, true] {
        let (mut d, sources, walls) = blood_wall_splat_and_crown_splash([64; 3], 150_000);
        d.liquid.v6 = side;
        d.liquid.foam.enabled = false;
        d.liquid.enable_morton_sort = false;
        d.liquid.whitewater.enabled = false;
        d.min_substeps = 2;
        d.max_substeps = 2;
        d.fps = 240.;
        d.meshing.max_vertices = 300_000;
        d.meshing.max_triangles = 600_000;
        let mut sim = FluidSession::new();
        sim.init_domain(d)?;
        for source in sources {
            sim.add_emitter(source)?;
        }
        for wall in walls {
            sim.add_obstacle(wall)?;
        }
        let mut step = Vec::new();
        let mut peak = 0;
        for frame in 0..16 {
            let stats = sim.step_frame()?.liquid.unwrap();
            assert_eq!(stats.substeps, 2);
            peak = peak.max(stats.particle_count);
            if frame >= 4 {
                step.push(stats.step_ms);
            }
        }
        step.sort_by(f64::total_cmp);
        let mesh = sim.extract_mesh()?;
        assert!(!mesh.is_empty());
        println!(
            "v6={side} 64³ pressure budget=16, stress budget=4, 2 substeps, foam off, peak={peak}, mean_ms={:.3} median_ms={:.3} live_bytes={} scale={} mesh_triangles={}",
            step.iter().sum::<f64>() / step.len() as f64,
            (step[5] + step[6]) * 0.5,
            sim.liquid_live_bytes(),
            sim.surface_scale(),
            mesh.triangle_count()
        );
    }
    Ok(())
}

/// v6-cinema/height/v6-blood, with the same recipe defaults and scene clock
/// as ba.fluid.solve. Only the solver selection changes between runs.
fn blood_hose() -> FluidResult<()> {
    const PREROLL: u32 = 16;
    let mut domain = DomainConfig {
        resolution: [400, 210, 240],
        domain_min: [-0.13, -0.06825, 0.0],
        domain_max: [0.13, 0.06825, 0.156],
        fps: 560.0,
        max_substeps: 48,
        ..Default::default()
    };
    domain.memory_budget.max_vram_bytes = 12_000_000_000;
    LiquidRecipe::resolve(
        None,
        json!({
            "preset": "blood", "narrow_band": false, "surface_particles_per_cell": 6,
            "lip_inlet": true, "max_particles": 1_100_000, "pressure_iters": 16,
            "meshing": {"surface_scale": 2},
            "whitewater": {
                "enabled": true, "max_particles": 210_000, "velocity_threshold": 3,
                "radius_min_m": 0.000072, "radius_max_m": 0.00038,
                "air_shear": {"rate": 24, "weber": 0.27, "eject": 0.19}
            },
            "optics": {
                "base_color": [0.43, 0.004, 0.009, 1], "absorption": [26, 470, 370],
                "transmission_weight": 0.62, "roughness": 0.113, "micro_ripple_strength": 0.016
            }
        }),
    )?
    .apply(&mut domain);
    // Scene frame 1 ends step 17. Start 0 is the preroll sentinel; the
    // inclusive end window is zero-based, while nozzle keys use end-of-step time.
    let hose: LiquidEmitter = serde_json::from_value(json!({
        "id": "hose", "enabled": true, "continuous": true,
        "shape": {"Jet": {
            "origin": [-0.098, 0, 0.066], "direction": [6.5, 0, 0.82], "radius": 0.0054
        }},
        "initial_velocity": [6.5, 0, 0.82], "particles_per_cell": 6, "jitter": 0.54,
        "start_frame": 0, "end_frame": 90 + PREROLL - 1,
        "keyframes": [{
            "frame": PREROLL, "turbulence": 0.082, "spread": 0.032, "turbulence_scale": 0.0032
        }]
    }))
    .map_err(|e| FluidError::InvalidConfig(e.to_string()))?;

    for side in [false, true] {
        domain.liquid.v6 = side;
        let mut sim = FluidSession::new();
        sim.init_domain(domain.clone())?;
        sim.set_receivers(&[])?;
        sim.add_emitter(hose.clone())?;
        let mut total_ms = 0.0;
        let mut total_substeps = 0;
        for _ in 0..PREROLL {
            let stats = sim.step_frame()?.liquid.unwrap();
            total_ms += stats.step_ms;
            total_substeps += stats.substeps;
        }
        let stats = sim.step_frame()?.liquid.unwrap();
        let mesh = sim.extract_mesh()?;
        assert!(!mesh.is_empty());
        println!(
            "v6={side} hose 400×210×240 pressure budget=16, 560 fps, preroll={PREROLL}, mean_incl_preroll_ms={:.3} total_substeps={} frame_ms={:.3} frame_substeps={} particles={} whitewater={} live_bytes={} scale={} mesh_triangles={}",
            (total_ms + stats.step_ms) / f64::from(PREROLL + 1),
            total_substeps + stats.substeps,
            stats.step_ms,
            stats.substeps,
            stats.particle_count,
            stats.whitewater_count,
            sim.liquid_live_bytes(),
            sim.surface_scale(),
            mesh.triangle_count()
        );
    }
    Ok(())
}
