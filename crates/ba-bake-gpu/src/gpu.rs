use super::*;
use anyhow::Context;
use std::{
    sync::{Mutex, OnceLock, mpsc},
    time::Duration,
};
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline, util::DeviceExt};

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    bake: ComputePipeline,
    pad: ComputePipeline,
    clock: Option<(wgpu::QuerySet, Buffer)>,
}

fn buffer(d: &wgpu::Device, size: u64, usage: Usage) -> Buffer {
    d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage,
        mapped_at_creation: false,
    })
}
fn upload<T: bytemuck::Pod>(d: &wgpu::Device, values: &[T], usage: Usage) -> Buffer {
    d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(values),
        usage,
    })
}

impl Gpu {
    fn new() -> Result<Self> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
        #[cfg(windows)]
        if let Some(compiler) = wgpu::Dx12Compiler::from_env() {
            desc.backend_options.dx12.shader_compiler = compiler;
        }
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))?;
        let info = adapter.get_info();
        let features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_features: features,
                ..Default::default()
            }))?;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = |name: &'static str, code: &'static str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let bake = pipeline("bake.maps", include_str!("bake.wgsl"));
        let pad = pipeline("bake.margin", include_str!("pad.wgsl"));
        if let Some(error) = pollster::block_on(scope.pop()) {
            anyhow::bail!("{error}");
        }
        let clock = (!features.is_empty()).then(|| {
            (
                device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: None,
                    ty: wgpu::QueryType::Timestamp,
                    count: 16,
                }),
                buffer(&device, 256, Usage::QUERY_RESOLVE | Usage::COPY_SRC),
            )
        });
        Ok(Self {
            device,
            queue,
            name: format!("{} ({})", info.name, info.backend),
            bake,
            pad,
            clock,
        })
    }
    fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &ComputePipeline,
        buffers: &[&Buffer],
        groups: [u32; 2],
        timer: [Option<u32>; 2],
    ) {
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: self
                .clock
                .as_ref()
                .filter(|_| timer.iter().any(Option::is_some))
                .map(|(q, _)| wgpu::ComputePassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: timer[0],
                    end_of_pass_write_index: timer[1],
                }),
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(groups[0], groups[1], 1);
    }
    fn collect(
        &self,
        mut encoder: wgpu::CommandEncoder,
        src: &Buffer,
        staging: &Buffer,
        (out, len): (&mut Vec<u32>, usize),
        readback: &mut f64,
        queries: u32,
    ) -> Result<Option<f64>> {
        let bytes = (len * 4) as u64;
        encoder.copy_buffer_to_buffer(src, 0, staging, 0, bytes);
        let offset = bytes.next_multiple_of(8);
        let size = if self.clock.is_some() {
            u64::from(queries) * 8
        } else {
            0
        };
        if let Some((query, buf)) = &self.clock
            && queries > 0
        {
            encoder.resolve_query_set(query, 0..queries, buf, 0);
            encoder.copy_buffer_to_buffer(buf, 0, staging, offset, size);
        }
        let submitted = self.queue.submit([encoder.finish()]);
        let slice = staging.slice(..offset + size);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submitted),
            timeout: Some(Duration::from_secs(120)),
        })?;
        rx.recv_timeout(Duration::from_secs(5))??;
        let start = Instant::now();
        let mapped = slice.get_mapped_range()?;
        out.extend_from_slice(bytemuck::cast_slice(&mapped[..bytes as usize]));
        let ms = self.clock.as_ref().and_then(|_| {
            let ticks: &[u64] = bytemuck::cast_slice(&mapped[offset as usize..]);
            let elapsed = ticks
                .as_chunks::<2>()
                .0
                .iter()
                .try_fold(0u64, |acc, [a, b]| Some(acc + b.checked_sub(*a)?))?;
            Some(elapsed as f64 * self.queue.get_timestamp_period() as f64 * 1e-6)
        });
        drop(mapped);
        staging.unmap();
        *readback += start.elapsed().as_secs_f64() * 1000.;
        Ok(ms)
    }
    fn execute(&self, scene: geometry::Scene, s: &Settings, build_ms: f64) -> Result<Bake> {
        let d = &self.device;
        let mut metrics = Metrics {
            adapter: self.name.clone(),
            build_ms,
            ..Default::default()
        };
        let low = upload(d, &scene.low, Usage::STORAGE);
        let high = upload(d, &scene.high, Usage::STORAGE);
        let nodes = upload(d, &scene.nodes, Usage::STORAGE);
        let bins = upload(d, &scene.bins, Usage::STORAGE);
        let tiles = upload(d, &scene.tiles, Usage::STORAGE);
        let n = s.resolution;
        let seed_bytes = (n * n * 4) as u64;
        let usage = Usage::STORAGE | Usage::COPY_SRC;
        let mut seed = buffer(d, seed_bytes, usage);
        let stride = s.maps.len() * if s.format == Format::Png8 { 1 } else { 3 };
        // Bound the storage binding and per-submit ray budget on DX12/Metal.
        let batch = (128 * 1024 * 1024 / (64 * stride * 4))
            .min(16384)
            .min(scene.tiles.len());
        let bytes = (batch * 64 * stride * 4) as u64;
        let pixels = buffer(d, bytes, usage);
        let staging = buffer(
            d,
            bytes.max(seed_bytes).next_multiple_of(8) + 128,
            Usage::MAP_READ | Usage::COPY_DST,
        );
        let mut data = Vec::with_capacity(scene.tiles.len() * 64 * stride);
        let flags = scene.self_bake as u32
            | (s.directx as u32) << 1
            | ((s.maps.contains(&Map::Ao) || s.maps.contains(&Map::BentNormal)) as u32) << 2
            | (s.maps.contains(&Map::Thickness) as u32) << 3;
        for start in (0..scene.tiles.len()).step_by(batch) {
            let end = (start + batch).min(scene.tiles.len());
            let mut params = [u32::MAX; 24];
            params[..12].copy_from_slice(&[
                n,
                s.aa,
                s.ao_samples,
                flags,
                s.ao_distance.to_bits(),
                s.max_ray_distance.to_bits(),
                scene.bias.to_bits(),
                s.max_ray_distance.max(s.cage_extrusion).to_bits(),
                start as u32,
                end as u32,
                stride as u32,
                s.format as u32,
            ]);
            for (i, m) in s.maps.iter().enumerate() {
                params[12 + i] = *m as u32;
            }
            let config = upload(d, &params, Usage::UNIFORM);
            let mut enc = d.create_command_encoder(&Default::default());
            let count = (end - start) as u32;
            self.dispatch(
                &mut enc,
                &self.bake,
                &[&config, &low, &high, &nodes, &bins, &tiles, &pixels, &seed],
                [count.min(1024), count.div_ceil(1024)],
                [Some(0), Some(1)],
            );
            let dest = count as usize * 64 * stride;
            if let Some(ms) = self.collect(
                enc,
                &pixels,
                &staging,
                (&mut data, dest),
                &mut metrics.readback_ms,
                2,
            )? {
                *metrics.gpu_ms.get_or_insert(0.) += ms;
            }
        }
        let mut enc = d.create_command_encoder(&Default::default());
        let mut queries = 0;
        if s.margin_px > 0 {
            let mut scratch = buffer(d, seed_bytes, usage);
            let mut jump = 1;
            loop {
                let cfg = upload(d, &[n, s.margin_px, jump, 0], Usage::UNIFORM);
                self.dispatch(
                    &mut enc,
                    &self.pad,
                    &[&cfg, &seed, &scratch],
                    [n.div_ceil(8); 2],
                    [Some(queries), Some(queries + 1)],
                );
                queries += 2;
                std::mem::swap(&mut seed, &mut scratch);
                if jump == 0 {
                    break;
                }
                jump = if jump * 2 <= s.margin_px { jump * 2 } else { 0 };
            }
        }
        let mut seeds = Vec::with_capacity((n * n) as usize);
        if s.margin_px == 0 {
            // Resolve a copy only; no timestamp query was written this pass.
            metrics.padding_ms = Some(0.);
        }
        let time = self.collect(
            enc,
            &seed,
            &staging,
            (&mut seeds, (n * n) as usize),
            &mut metrics.readback_ms,
            queries,
        )?;
        if s.margin_px > 0 {
            metrics.padding_ms = time;
        }
        metrics.covered = seeds
            .iter()
            .enumerate()
            .filter(|(i, v)| **v == *i as u32 + 1)
            .count() as u32;
        ensure!(
            metrics.covered > 0,
            "projection missed every texel; check UVs, transforms and cage distances"
        );
        let mut lookup = vec![0; n.div_ceil(8).pow(2) as usize];
        for (i, t) in scene.tiles.iter().enumerate() {
            lookup[*t as usize] = i as u32;
        }
        Ok(Bake {
            metrics,
            settings: s.clone(),
            data,
            seeds,
            lookup,
        })
    }
}

pub(crate) fn run(scene: geometry::Scene, s: &Settings, build_ms: f64) -> Result<Bake> {
    static GPU: OnceLock<Mutex<Option<Gpu>>> = OnceLock::new();
    let mut guard = GPU
        .get_or_init(Default::default)
        .lock()
        .map_err(|_| anyhow::anyhow!("GPU bake lock poisoned"))?;
    if guard.is_none() {
        *guard = Some(Gpu::new().context("initializing GPU baker")?);
    }
    let gpu = guard.as_ref().unwrap();
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let result = gpu.execute(scene, s, build_ms);
    if let Some(error) = pollster::block_on(scope.pop()) {
        anyhow::bail!("{error}");
    }
    result
}
