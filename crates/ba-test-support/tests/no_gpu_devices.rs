//! A process that never touched the GPU is observed holding no GPU device: an empty list, not an
//! error. Its own test binary, because the GPU test opens the GPU in its process.

#[test]
fn a_process_without_a_gpu_has_no_devices_open() {
    let devices = ba_test_support::gpu_devices_open(std::process::id())
        .expect("observe this process's GPU devices");
    assert!(
        devices.is_empty(),
        "the test process opened GPU devices: {devices:?}"
    );
}
