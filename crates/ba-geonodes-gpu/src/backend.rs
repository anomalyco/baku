use anyhow::{Result, anyhow, bail, ensure};
use ba_fluid_gpu::gpu_context::GpuContext;
use bytemuck::Pod;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, mpsc},
    time::Duration,
};
use wgpu::{BufferUsages as Usage, util::DeviceExt};

struct Device {
    recording: Option<Mutex<Vec<Step>>>,
    context: Arc<GpuContext>,
    // Field kernels can vary per graph. Bound the cache for long-lived sessions.
    pipelines: Mutex<HashMap<String, wgpu::ComputePipeline>>,
}

#[derive(Clone)]
pub struct Engine(Option<Arc<Device>>);

#[derive(Clone)]
enum Storage<T> {
    Cpu(Arc<Vec<T>>),
    Gpu {
        context: Arc<GpuContext>,
        buffer: wgpu::Buffer,
        len: usize,
    },
}

/// Cheap handle. Cloning a mesh never copies its geometry.
#[derive(Clone)]
pub struct Buf<T>(Storage<T>);

impl<T> Buf<T> {
    pub fn len(&self) -> usize {
        match &self.0 {
            Storage::Cpu(s) => s.len(),
            Storage::Gpu { len, .. } => *len,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn cpu(&self) -> Result<&[T]> {
        match &self.0 {
            Storage::Cpu(s) => Ok(s),
            _ => bail!("expected CPU buffer"),
        }
    }
    pub fn buffer(&self) -> Option<&wgpu::Buffer> {
        match &self.0 {
            Storage::Gpu { buffer, .. } => Some(buffer),
            _ => None,
        }
    }
}
pub(crate) trait Binding {
    fn bind(&self, device: &GpuContext) -> Result<&wgpu::Buffer>;
}
impl<T> Binding for Buf<T> {
    fn bind(&self, device: &GpuContext) -> Result<&wgpu::Buffer> {
        if let Storage::Gpu {
            context, buffer, ..
        } = &self.0
            && std::ptr::eq(&**context, device)
        {
            return Ok(buffer);
        }
        bail!("buffer belongs to a different backend or device")
    }
}

impl Engine {
    pub fn cpu() -> Self {
        Self(None)
    }
    pub fn gpu() -> Result<Self> {
        let context = GpuContext::acquire()?;
        let info = &context.summary;
        ensure!(
            info.device_type != "Cpu" && info.max_storage_buffers >= 8,
            "unsupported adapter {}",
            info.name
        );
        Ok(Self(Some(Arc::new(Device {
            context,
            pipelines: Mutex::default(),
            recording: None,
        }))))
    }
    pub fn auto() -> Self {
        Self::gpu().unwrap_or_else(|_| Self::cpu())
    }
    pub(crate) fn is_recording(&self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|device| device.recording.is_some())
    }
    pub fn is_gpu(&self) -> bool {
        self.0.is_some()
    }
    pub fn adapter_name(&self) -> &str {
        self.0.as_ref().map_or("CPU", |d| &d.context.summary.name)
    }
    fn device(&self) -> Result<&Device> {
        self.0.as_deref().ok_or_else(|| anyhow!("GPU required"))
    }
    pub fn upload<T: Pod>(&self, data: &[T]) -> Result<Buf<T>> {
        if !self.is_gpu() {
            return self.upload_owned(data.to_vec());
        }
        self.create(data.len(), Some(data))
    }
    /// Transfer a completed staging vector without copying its elements
    /// into a second allocation on the CPU backend.
    pub fn upload_owned<T: Pod>(&self, data: Vec<T>) -> Result<Buf<T>> {
        if self.is_gpu() {
            self.create(data.len(), Some(&data))
        } else {
            Ok(Buf(Storage::Cpu(Arc::new(data))))
        }
    }

    pub(crate) fn alloc<T: Pod>(&self, len: usize) -> Result<Buf<T>> {
        if len == 0 && !self.is_gpu() {
            return self.upload(&[]);
        }
        self.create(len, None)
    }
    pub(crate) fn filled(&self, len: usize, value: u32) -> Result<Buf<u32>> {
        if !self.is_gpu() {
            return self.upload_owned(vec![value; len]);
        }
        let out = self.alloc(len)?;
        if value != 0 {
            let constant = self.upload(&[value])?;
            self.dispatch(
                "fill attribute",
                r#"
@group(0) @binding(0) var<storage,read> value:u32;
@group(0) @binding(1) var<storage,read_write> output:array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
    if id.x < arrayLength(&output){output[id.x]=value;}
}"#,
                len,
                &[&constant, &out],
            )?;
        }
        Ok(out)
    }

    pub(crate) fn concatenate<'a, T: Pod>(
        &self,
        parts: impl Iterator<Item = &'a Buf<T>>,
    ) -> Result<Buf<T>> {
        let parts: Vec<_> = parts.collect();
        let len = parts.iter().map(|b| b.len()).sum();
        if !self.is_gpu() {
            let mut data = Vec::with_capacity(len);
            for part in parts {
                data.extend_from_slice(part.cpu()?);
            }
            return Ok(Buf(Storage::Cpu(data.into())));
        }
        let ctx = &self.device()?.context;
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        let out = self.alloc(len)?;
        let dst = out.bind(ctx)?;
        let mut offset = 0;
        for part in parts.into_iter().filter(|p| !p.is_empty()) {
            let src = part.bind(ctx)?;
            if let Some(steps) = &self.device()?.recording {
                steps
                    .lock()
                    .map_err(|_| anyhow!("invalid recording"))?
                    .push(Step::Copy {
                        src: src.clone(),
                        dst: dst.clone(),
                        offset,
                    });
            }
            encoder.copy_buffer_to_buffer(src, 0, dst, offset, src.size());
            offset += src.size();
        }
        ctx.queue.submit([encoder.finish()]);
        Ok(out)
    }
    fn create<T: Pod>(&self, len: usize, initial: Option<&[T]>) -> Result<Buf<T>> {
        let ctx = &self.device()?.context;
        let size = len
            .max(1)
            .checked_mul(size_of::<T>())
            .ok_or_else(|| anyhow!("buffer size overflow"))? as u64;
        ensure!(
            size > 0
                && size.is_multiple_of(4)
                && size
                    <= ctx
                        .summary
                        .max_buffer_size
                        .min(ctx.summary.max_storage_buffer_binding_size),
            "invalid storage size: {size}"
        );
        let usage = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = match initial {
            Some(data) if len != 0 => {
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: None,
                        contents: bytemuck::cast_slice(data),
                        usage,
                    })
            }
            _ => ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            }),
        };
        if let Some(error) = pollster::block_on(scope.pop()) {
            bail!("{error}")
        }
        Ok(Buf(Storage::Gpu {
            context: ctx.clone(),
            buffer,
            len,
        }))
    }
    pub(crate) fn dispatch(
        &self,
        label: &str,
        source: &str,
        count: usize,
        buffers: &[&dyn Binding],
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let gpu = self.device()?;
        let ctx = &gpu.context;
        let device = &ctx.device;
        let groups = count.div_ceil(64);
        ensure!(
            groups <= device.limits().max_compute_workgroups_per_dimension as usize,
            "{label}: too many workgroups"
        );
        let entries = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| {
                Ok(wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.bind(ctx)?.as_entire_binding(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut cache = gpu
            .pipelines
            .lock()
            .map_err(|_| anyhow!("pipeline cache unavailable"))?;
        let pipeline = if let Some(p) = cache.get(source) {
            p.clone()
        } else {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            if let Some(error) = pollster::block_on(scope.pop()) {
                bail!("{label}: {error}")
            }
            if cache.len() >= 128 {
                cache.clear();
            }
            cache.insert(source.to_owned(), pipeline.clone());
            pipeline
        };
        drop(cache);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups as u32, 1, 1);
        }
        let commands = encoder.finish();
        if let Some(error) = pollster::block_on(scope.pop()) {
            bail!("{label}: {error}")
        }
        if let Some(steps) = &gpu.recording {
            steps
                .lock()
                .map_err(|_| anyhow!("invalid recording"))?
                .push(Step::Compute(pipeline, bind, groups as u32));
        }
        ctx.queue.submit([commands]);
        Ok(())
    }
    pub fn wait(&self) -> Result<()> {
        if let Some(gpu) = &self.0 {
            gpu.context.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(120)),
            })?;
        }
        Ok(())
    }
    /// Explicit host synchronization at the consumer boundary.
    pub fn download<T: Pod>(&self, data: &Buf<T>) -> Result<Vec<T>> {
        if !self.is_gpu() {
            return Ok(data.cpu()?.to_vec());
        }
        ensure!(
            self.device()?.recording.is_none(),
            "readback during graph recording"
        );
        let ctx = &self.device()?.context;
        let src = data.bind(ctx)?;
        if data.is_empty() {
            return Ok(Vec::new());
        }
        let stage = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("geonodes readback"),
            size: src.size(),
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(src, 0, &stage, 0, src.size());
        ctx.queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::channel();
        let slice = stage.slice(..);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv_timeout(Duration::from_secs(5))??;
        let mut out = vec![T::zeroed(); data.len()];
        bytemuck::cast_slice_mut(&mut out).copy_from_slice(&slice.get_mapped_range()?);
        stage.unmap();
        Ok(out)
    }
}
enum Step {
    Compute(wgpu::ComputePipeline, wgpu::BindGroup, u32),
    Copy {
        src: wgpu::Buffer,
        dst: wgpu::Buffer,
        offset: u64,
    },
}

/// A fixed-connectivity graph with pinned resources. Each submission refreshes
/// the same output buffers. Callers may consume them directly on the shared queue.
pub struct Program<T> {
    engine: Engine,
    steps: Vec<Step>,
    output: T,
}

impl<T> Program<T> {
    pub fn output(&self) -> &T {
        &self.output
    }

    /// Encode the complete graph into a single submission. No resource
    /// allocation, topology reconstruction or mapping between dispatches.
    pub fn run(&self) -> Result<&T> {
        let ctx = &self.engine.device()?.context;
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        let mut steps = self.steps.iter().peekable();
        while let Some(step) = steps.peek() {
            match step {
                Step::Copy { src, dst, offset } => {
                    encoder.copy_buffer_to_buffer(src, 0, dst, *offset, src.size());
                    steps.next();
                }
                Step::Compute(..) => {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    while let Some(Step::Compute(p, b, n)) = steps.peek() {
                        pass.set_pipeline(p);
                        pass.set_bind_group(0, b, &[]);
                        pass.dispatch_workgroups(*n, 1, 1);
                        steps.next();
                    }
                }
            }
        }
        ctx.queue.submit([encoder.finish()]);
        Ok(&self.output)
    }
}

impl Engine {
    /// Record one evaluation and retain its bindings for animated inputs.
    /// Downloads are forbidden during planning: topology must stay static.
    pub fn prepare<T>(&self, build: impl FnOnce(&Engine) -> Result<T>) -> Result<Program<T>> {
        let context = self.device()?.context.clone();
        let recorder = Self(Some(Arc::new(Device {
            context,
            pipelines: Mutex::default(),
            recording: Some(Mutex::default()),
        })));
        let output = build(&recorder)?;
        let steps = recorder
            .device()?
            .recording
            .as_ref()
            .ok_or_else(|| anyhow!("missing recorder"))?
            .lock()
            .map_err(|_| anyhow!("invalid recording"))?
            .drain(..)
            .collect();
        Ok(Program {
            engine: self.clone(),
            steps,
            output,
        })
    }

    /// Refresh a resident input in place before submitting another frame.
    /// All handles to this storage observe the update in queue order.
    pub fn update<T: Pod>(&self, buffer: &Buf<T>, values: &[T]) -> Result<()> {
        let ctx = &self.device()?.context;
        ensure!(
            values.len() == buffer.len(),
            "changing input length requires a new plan"
        );
        if !values.is_empty() {
            ctx.queue
                .write_buffer(buffer.bind(ctx)?, 0, bytemuck::cast_slice(values));
        }
        Ok(())
    }
}
