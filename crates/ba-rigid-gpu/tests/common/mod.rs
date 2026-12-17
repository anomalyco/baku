type Gpu = (wgpu::Device, wgpu::Queue);

pub fn gpu() -> Gpu {
    let backend = if cfg!(target_os = "macos") {
        wgpu::Backends::METAL
    } else if cfg!(windows) {
        wgpu::Backends::DX12
    } else {
        wgpu::Backends::VULKAN
    };
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backend;
    #[cfg(windows)]
    if let Some(compiler) = wgpu::Dx12Compiler::from_env() {
        desc.backend_options.dx12.shader_compiler = compiler;
    }
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .unwrap();
    let info = adapter.get_info();
    assert_ne!(info.device_type, wgpu::DeviceType::Cpu);
    eprintln!("hardware: {} {:?}", info.name, info.backend);
    let mut settings = wgpu::DeviceDescriptor::default();
    let timestamps =
        wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
    if std::env::var_os("BA_RIGID_TIMINGS").is_some() && adapter.features().contains(timestamps) {
        settings.required_features = timestamps;
    }
    pollster::block_on(adapter.request_device(&settings)).unwrap()
}
