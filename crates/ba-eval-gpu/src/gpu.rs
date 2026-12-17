use super::Pass;
use anyhow::{Result, ensure};
use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock, mpsc},
    time::Duration,
};
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline, Device, Queue, util::DeviceExt};

// One row per frame. Large meshes tile into z without exceeding 65535
// workgroups in any dimension. Only three storage bindings per dispatch.
const COMMON: &str = r#"
@group(0) @binding(0) var<storage,read> src:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read_write> dst:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> data:array<u32>;
@group(0) @binding(3) var<uniform> dims:vec4<u32>;
fn point(base:u32,i:u32)->vec3<f32> { return src[base+i].xyz; }
fn f(k:u32)->f32 { return bitcast<f32>(data[k]); }

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    let i = id.x + id.z*dims.z;
    if (i < dims.y) {
        dst[id.y*dims.y+i] = vec4<f32>(evaluate(i,id.y+dims.w,id.y*dims.x), 1.0);
    }
}
"#;

struct Context {
    device: Device,
    queue: Queue,
    name: String,
    pipelines: HashMap<&'static str, ComputePipeline>,
}

impl Context {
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
        ensure!(
            info.device_type != wgpu::DeviceType::Cpu,
            "software adapter: {}",
            info.name
        );
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;
        Ok(Self {
            device,
            queue,
            name: format!("{} ({})", info.name, info.backend),
            pipelines: HashMap::new(),
        })
    }

    fn pipeline(&mut self, shader: &'static str) -> Result<ComputePipeline> {
        if let Some(p) = self.pipelines.get(shader) {
            return Ok(p.clone());
        }
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("mesh.evaluate"),
                source: wgpu::ShaderSource::Wgsl(format!("{COMMON}\n{shader}").into()),
            });
        let p = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("mesh.evaluate"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        if let Some(e) = pollster::block_on(scope.pop()) {
            anyhow::bail!("{e}");
        }
        self.pipelines.insert(shader, p.clone());
        Ok(p)
    }
}

fn upload<T: bytemuck::Pod>(device: &Device, values: &[T], usage: Usage) -> Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(values),
        usage,
    })
}

struct Dispatch {
    dims: Buffer,
    pipeline: ComputePipeline,
    bindings: wgpu::BindGroup,
    groups: [u32; 3],
}

pub(super) struct Batch {
    device: Device,
    queue: Queue,
    pub adapter: String,
    steps: Vec<Dispatch>,
    output: [Buffer; 2],
    bytes: u64,
    frames: u32,
    offset: u32,
    staging: Buffer,
}

type Points = Vec<[f32; 3]>;
impl Batch {
    pub fn new(
        positions: &[[f32; 3]],
        passes: &[Pass],
        frames: usize,
        budget: u64,
    ) -> Result<Self> {
        static GPU: OnceLock<Mutex<Option<Context>>> = OnceLock::new();
        let mut gpu = GPU
            .get_or_init(Default::default)
            .lock()
            .map_err(|_| anyhow::anyhow!("GPU unavailable"))?;
        if gpu.is_none() {
            *gpu = Some(Context::new()?);
        }
        let ctx = gpu.as_mut().unwrap();
        let limits = ctx.device.limits();
        let binding = limits.max_storage_buffer_binding_size;
        let n = positions.len();
        let count = passes.last().unwrap().count;
        let bytes = (16 * count * frames) as u64;
        let max_count = passes.iter().map(|p| p.count).max().unwrap().max(n);
        let scratch = (16 * max_count * frames) as u64;
        let copies = if passes.len() == 1 { frames } else { 1 };
        let mut total = (16 * n * copies) as u64 + 2 * scratch + 2 * bytes;
        ensure!(
            scratch <= binding && 2 * bytes <= limits.max_buffer_size,
            "batch exceeds adapter limits"
        );
        for p in passes {
            let size = 4 * p.data.len() as u64;
            ensure!(
                size > 0 && size <= binding && p.count > 0 && p.repeats > 0,
                "invalid kernel or oversized storage binding"
            );
            total += size + 16 * p.repeats as u64;
        }
        ensure!(total <= budget, "VRAM budget exceeded: {total} > {budget}");
        let pipelines = passes
            .iter()
            .map(|p| ctx.pipeline(p.shader))
            .collect::<Result<Vec<_>>>()?;
        let d = &ctx.device;
        let validation = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom = d.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = |size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let initial: Vec<[f32; 4]> = positions
            .iter()
            .cycle()
            .take(n * copies)
            .map(|&[x, y, z]| [x, y, z, 1.])
            .collect();
        let mut src = upload(d, &initial, Usage::STORAGE | Usage::COPY_SRC);
        let work = [(); 2].map(|()| buffer(scratch, Usage::STORAGE | Usage::COPY_SRC));
        let staging = buffer(2 * bytes, Usage::COPY_DST | Usage::MAP_READ);
        let mut steps = Vec::new();
        let mut stride = if copies == frames { n } else { 0 };
        let mut previous = src.clone();
        for (pass, pipeline) in passes.iter().zip(pipelines) {
            let table = upload(d, &pass.data, Usage::STORAGE);
            let groups = (pass.count as u32).div_ceil(128);
            let x = groups.min(limits.max_compute_workgroups_per_dimension);
            for _ in 0..pass.repeats {
                let dst = &work[steps.len() % 2];
                let dims = upload(
                    d,
                    &[stride as u32, pass.count as u32, 128 * x, 0],
                    Usage::UNIFORM | Usage::COPY_DST,
                );
                let entries = [&src, dst, &table, &dims]
                    .into_iter()
                    .enumerate()
                    .map(|(i, b)| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: b.as_entire_binding(),
                    })
                    .collect::<Vec<_>>();
                let bindings = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                });
                steps.push(Dispatch {
                    dims,
                    pipeline: pipeline.clone(),
                    bindings,
                    groups: [x, frames as u32, groups.div_ceil(x)],
                });
                previous = src;
                src = dst.clone();
                stride = pass.count;
            }
        }
        let errors = [
            pollster::block_on(oom.pop()),
            pollster::block_on(validation.pop()),
        ];
        if let Some(e) = errors.into_iter().flatten().next() {
            anyhow::bail!("{e}");
        }
        Ok(Self {
            device: d.clone(),
            queue: ctx.queue.clone(),
            adapter: ctx.name.clone(),
            steps,
            output: [previous, src],
            bytes,
            frames: frames as u32,
            offset: 0,
            staging,
        })
    }

    pub fn run(&mut self, frame: Option<u32>) -> Result<(Points, Points)> {
        let first = frame.unwrap_or(0);
        ensure!(first < self.frames, "frame outside pose batch");
        if first != self.offset {
            for step in &self.steps {
                self.queue
                    .write_buffer(&step.dims, 12, bytemuck::bytes_of(&first));
            }
            self.offset = first;
        }
        let bytes = if frame.is_some() {
            self.bytes / u64::from(self.frames)
        } else {
            self.bytes
        };
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for step in &self.steps {
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.bindings, &[]);
                let [x, y, z] = step.groups;
                pass.dispatch_workgroups(x, if frame.is_some() { 1 } else { y }, z);
            }
        }
        for (i, buf) in self.output.iter().enumerate() {
            encoder.copy_buffer_to_buffer(buf, 0, &self.staging, bytes * i as u64, bytes);
        }
        let submitted = self.queue.submit([encoder.finish()]);
        let slice = self.staging.slice(..2 * bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let read = || -> Result<(Points, Points)> {
            self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(submitted),
                timeout: Some(Duration::from_secs(120)),
            })?;
            rx.recv_timeout(Duration::from_secs(5))??;
            let mapped = slice.get_mapped_range()?;
            let (a, b) = mapped.split_at(bytes as usize);
            let unpack = |bytes: &[u8]| -> Result<Points> {
                let points: &[[f32; 4]] = bytemuck::cast_slice(bytes);
                ensure!(
                    points.as_flattened().iter().all(|x| x.is_finite()),
                    "non-finite GPU result"
                );
                Ok(points.iter().map(|&[x, y, z, _]| [x, y, z]).collect())
            };
            Ok((unpack(a)?, unpack(b)?))
        };
        let result = read();
        self.staging.unmap();
        result
    }
}
