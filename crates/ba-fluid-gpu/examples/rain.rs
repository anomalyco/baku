//! Run with BA_RAIN_TIMINGS=1. Times the actual GPU exposure and export path.
use ba_fluid_gpu::{
    FluidResult,
    gpu_context::GpuContext,
    precipitation::{PrecipitationField, RainConfig},
};
use serde_json::json;
use std::time::Instant;

fn main() -> FluidResult<()> {
    // A monodisperse calibration storm with a ten-frame terminal transit.
    // Offsetting the floor by the surface height keeps the full receiver wet.
    let speed = 9.65_f32 - 10.3 * (-1.2_f32).exp();
    let h = speed * 10. / 24.;
    let config = RainConfig::resolve(&json!({
        "preset":"heavy_downpour","fps":24,"min_mm":2.0,"max_mm":2.0,
        "drops":100000,"domain_min":[-4.,-4.,0.],"domain_max":[4.,4.,h],
        "wind":[0.,0.],"gust":0.0,"shear":0.0,"splash":1.0,
        "canopies":[{"min":[-3.5,0.],"max":[-2.,2.],"height":h*0.5}],
        "shallow_water":{"resolution":[512,512],"origin_xy":[-4.,-4.],"size_xy":[8.,8.],
             "surface_z":0.0,"base_depth_m":0.008,"substeps_per_frame":3}
    }))?;
    let ctx = GpuContext::acquire()?;
    let mut field = PrecipitationField::new(config)?;
    let mut gpu = [0.; 5];
    let (mut export, mut sim, mut impacts, mut visible, mut splash) =
        (0., 0., 0_u64, 0_usize, 0_usize);
    const FRAMES: u32 = 48;
    field.frame(1)?;
    let start = Instant::now();
    for i in 2..=FRAMES + 1 {
        let frame = field.frame(i)?;
        let timing = field.timing;
        let times = timing
            .gpu_ms
            .expect("enable BA_RAIN_TIMINGS=1 on a timestamp-query capable device");
        for (a, b) in gpu.iter_mut().zip(times) {
            *a += b;
        }
        sim += timing.simulation_ms;
        export += timing.export_ms;
        impacts += u64::from(timing.impacts);
        let primary = frame.streaks.iter().filter(|s| s.motion[3] < 2.).count();
        visible += primary;
        splash += frame.streaks.len() - primary;
    }
    let frames = f64::from(FRAMES);
    let wall_ms = start.elapsed().as_secs_f64() * 1000. / frames;
    println!(
        "{}",
        json!({
            "name":ctx.summary.name,"backend":ctx.summary.backend,"frames":FRAMES,
            "streams":100000,"primary":visible as f64/frames,"secondary":splash as f64/frames,
            "impacts":impacts as f64/frames,"wall_ms":wall_ms,"sim_wall_ms":sim/frames,
            "export_ms":export/frames,"gpu_ms":gpu.iter().sum::<f64>()/frames,
            "gpu_stages":gpu.map(|t|t/frames),"streams_s":100_000_000./wall_ms
        })
    );
    Ok(())
}
