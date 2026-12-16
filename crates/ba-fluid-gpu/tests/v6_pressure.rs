use ba_fluid_gpu::{
    gpu_context::GpuContext, liquid_solver::measure_mac_pressure_wave_residual,
    measure_mgpcg_wave_residual,
};

#[test]
fn multigrid_long_wave_and_neumann_tank() {
    let ctx = GpuContext::acquire().unwrap();
    eprintln!("{:?}", ctx.summary);
    let mut worst = 0.0f64;
    for (dims, period) in [([32, 19, 17], 32), ([64, 32, 32], 64), ([24, 24, 24], 4)] {
        let (a, b) = measure_mac_pressure_wave_residual(ctx.clone(), dims, period, 24).unwrap();
        eprintln!("SOR {dims:?} period {period}: {}", b / a);
        for closed in [false, true] {
            let (initial, residual) =
                measure_mgpcg_wave_residual(ctx.clone(), dims, period, 24, closed).unwrap();
            eprintln!(
                "MGPCG {dims:?} period {period} closed {closed}: {}",
                residual / initial
            );
            assert!(initial > 0. && residual.is_finite());
            worst = worst.max(residual / initial);
        }
    }
    assert!(worst < 1e-4);
}
