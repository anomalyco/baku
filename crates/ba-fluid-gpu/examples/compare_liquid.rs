//! Matched warm-frame timings, excluding shaders, initialization and meshing.
//! cargo run -p ba-fluid-gpu --release --example compare_liquid
use ba_fluid_gpu::{
    FluidResult, bench_scene::blood_wall_splat_and_crown_splash, session::FluidSession,
};

fn main() -> FluidResult<()> {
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
            "v6={side} 64³ 16 pressure iterations, 4 viscous sweeps, 2 substeps, foam off, peak={peak}, mean_ms={:.3} median_ms={:.3} live_bytes={} scale={} mesh_triangles={}",
            step.iter().sum::<f64>() / step.len() as f64,
            (step[5] + step[6]) * 0.5,
            sim.liquid_live_bytes(),
            sim.surface_scale(),
            mesh.triangle_count()
        );
    }
    Ok(())
}
