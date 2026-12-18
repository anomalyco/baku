//! BA_RAIN_TIMINGS=1 cargo run -p ba-fluid-gpu --example surface_rain
//! Pass a rain cache directory to measure its projected water footprint instead.
use ba_fluid_gpu::{
    gpu_context::GpuContext,
    precipitation::{Bead, RainConfig, RainSequence, SurfaceSolver},
};
use glam::DVec3;
use serde_json::json;
use std::{error::Error, path::Path, time::Instant};

fn main() -> Result<(), Box<dyn Error>> {
    if let Some(path) = std::env::args_os().nth(1) {
        return shoreline(Path::new(&path));
    }
    let config = RainConfig::resolve(&json!({
        "preset":"heavy_downpour","surface_drops":{
            "preset":"glass_rain","width_m":3.44,"height_m":2.46,
            "count":28000,"sliding":3000,"subdivisions":12,"preroll_frames":0
        }
    }))?;
    let ctx = GpuContext::acquire()?;
    let pane = config.surface_drops.as_ref().unwrap();
    let mut sim = SurfaceSolver::new(ctx.clone(), pane, config.seed)?;
    let count = |state: &[Bead]| {
        let active = state.iter().filter(|b| b.body[2] > 0.).count();
        let moving = state
            .iter()
            .filter(|b| b.body[2] > 0. && b.motion[2] > 0.)
            .count();
        let volume = state
            .iter()
            .map(|b| f64::from(b.body[2]) + f64::from(b.trail[2]))
            .sum::<f64>();
        let ancestry: f64 = state.iter().map(|b| f64::from(b.history[3])).sum();
        let trails = state.iter().filter(|b| b.trail[2] > 0.).count();
        json!({"active":active, "sliding":moving, "volume_mm3":volume,"merge_ancestry":ancestry,"trails":trails})
    };
    let initial = count(&sim.read()?);
    let step = |sim: &mut SurfaceSolver| sim.step(config.fps.recip(), config.wind, None);
    for _ in 0..5 {
        step(&mut sim)?;
    }
    let first = count(&sim.read()?);
    let mut times = Vec::new();
    let start = Instant::now();
    for _ in 0..48 {
        step(&mut sim)?;
        times.push(
            sim.gpu_ms()?
                .ok_or("set BA_RAIN_TIMINGS=1 on a timestamp-query adapter")?,
        );
    }
    let wall = start.elapsed().as_secs_f64() * 1000. / times.len() as f64;
    let last = count(&sim.read()?);
    times.sort_by(f64::total_cmp);
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let median = (times[23] + times[24]) / 2.;
    println!(
        "{}",
        json!({
            "name":ctx.summary.name,"backend":ctx.summary.backend,"frames":times.len(),
            "slots":pane.count,"initial":initial,"first":first,"last":last,
            "gpu_ms":mean,"median_gpu_ms":median,"p95_gpu_ms":times[45],
            "timed_wall_ms":wall,"slot_steps_s":1000.*f64::from(pane.count)/mean
        })
    );
    Ok(())
}

// Clip upward-facing triangles against the road, then integrate projected
// XY area, independently of the solver's own wet/dry classification.
fn visible_area(triangle: [DVec3; 3]) -> f64 {
    let mut out = [DVec3::ZERO; 4];
    let mut len = 0;
    let mut a = triangle[2];
    for b in triangle {
        if (a.z < 0.) != (b.z < 0.) {
            out[len] = a.lerp(b, a.z / (a.z - b.z));
            len += 1;
        }
        if b.z >= 0. {
            out[len] = b;
            len += 1;
        }
        a = b;
    }
    (2..len)
        .map(|i| (out[i - 1] - out[0]).cross(out[i] - out[0]).z.max(0.) * 0.5)
        .sum()
}

fn shoreline(dir: &Path) -> Result<(), Box<dyn Error>> {
    let seq = RainSequence::open(dir)?;
    let config = &seq.config;
    let z = config.puddle.as_ref().map_or(0., |p| p.road_z);
    let mut series = Vec::new();
    for frame in seq.first..=seq.last {
        let state = seq.load(dir, frame)?;
        let surface = state.water_surface(config).ok_or("missing shallow water")?;
        let rim = surface.scalars.iter().find(|(n, _)| *n == "rain_rim");
        let mut area = 0.;
        for tri in surface.mesh.indices.as_chunks::<3>().0 {
            let ids = tri.map(|id| id as usize);
            if let Some((_, values)) = rim
                && ids.iter().map(|&i| values[i]).sum::<f32>() >= 1.5
            {
                continue;
            }
            let vertices = ids.map(|i| {
                let [x, y, h] = surface.mesh.positions[i];
                DVec3::new(f64::from(x), f64::from(y), f64::from(h) - f64::from(z))
            });
            area += visible_area(vertices);
        }
        let waves = &state.water[state.water.len() / 2..];
        let rms = (waves.iter().map(|w| f64::from(w[0]).powi(2)).sum::<f64>() / waves.len() as f64)
            .sqrt();
        series.push(json!({"frame":frame,"area":area,"rms_mm":1000.*rms}));
    }
    println!("{}", serde_json::to_string(&series)?);
    Ok(())
}
