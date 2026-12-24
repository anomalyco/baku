//! Many threads may ask for the GPU at once.
use ba_fluid_gpu::gpu_context::{GpuContext, gpu_available};

#[test]
fn threads_can_look_for_the_gpu_together() {
    let gate = std::sync::Barrier::new(16);
    std::thread::scope(|s| {
        for _ in 0..16 {
            s.spawn(|| {
                gate.wait();
                if gpu_available() {
                    drop(GpuContext::acquire().unwrap());
                }
            });
        }
    });
}