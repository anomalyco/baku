//! Small explicit layer over `wgpu` compute: named buffers, kernels, bind groups.
use crate::SnowResult;
use ba_fluid_gpu::gpu_context::GpuContext;
use wgpu::{Buffer, BufferUsages as Usage};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Access {
    Uniform,
    Read,
    Write,
}

pub(crate) struct Kernel {
    pub pipeline: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
}

fn layout_entry(binding: u32, access: Access, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: match access {
                Access::Uniform => wgpu::BufferBindingType::Uniform,
                Access::Read => wgpu::BufferBindingType::Storage { read_only: true },
                Access::Write => wgpu::BufferBindingType::Storage { read_only: false },
            },
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn dynamic_layout(ctx: &GpuContext) -> wgpu::BindGroupLayout {
    ctx.device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("snow substep"),
            entries: &[layout_entry(0, Access::Uniform, true)],
        })
}

impl Kernel {
    pub fn new(
        ctx: &GpuContext,
        module: &wgpu::ShaderModule,
        entry: &str,
        bindings: &[(u32, Access)],
        substep: Option<&wgpu::BindGroupLayout>,
    ) -> Self {
        let entries: Vec<_> = bindings
            .iter()
            .map(|&(b, a)| layout_entry(b, a, false))
            .collect();
        let layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(entry),
                entries: &entries,
            });
        let mut groups = vec![Some(&layout)];
        groups.extend(substep.map(Some));
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &groups,
                immediate_size: 0,
            });
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: true,
                    ..Default::default()
                },
                cache: None,
            });
        Self { pipeline, layout }
    }

    pub fn bind(&self, ctx: &GpuContext, buffers: &[(u32, &Buffer)]) -> wgpu::BindGroup {
        let entries: Vec<_> = buffers
            .iter()
            .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &entries,
        })
    }
}

/// The solver's own shaders index only buffers they sized, so the generated
/// bounds checks and loop guards are left out of optimised builds.
pub(crate) fn shader(ctx: &GpuContext, label: &str, source: &str) -> wgpu::ShaderModule {
    if cfg!(debug_assertions) {
        return ctx.create_shader(label, source);
    }
    let descriptor = wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    };
    // SAFETY: every index is derived from counts that the passes clamp to the
    // capacity of the buffer they address, and every loop is bounded by them.
    unsafe {
        ctx.device
            .create_shader_module_trusted(descriptor, wgpu::ShaderRuntimeChecks::unchecked())
    }
}

pub(crate) fn storage(
    ctx: &GpuContext,
    label: &'static str,
    bytes: u64,
    extra: Usage,
) -> SnowResult<Buffer> {
    let size = bytes.max(16).next_multiple_of(16);
    let limit = ctx
        .summary
        .max_storage_buffer_binding_size
        .min(ctx.summary.max_buffer_size);
    if size > limit {
        return Err(crate::SnowError::Overflow {
            kind: label,
            needed: size,
            capacity: limit,
        });
    }
    Ok(ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC | extra,
        mapped_at_creation: false,
    }))
}

/// Host-visible copy target that is kept between frames: allocating and
/// faulting in tens of megabytes costs more than filling them.
#[derive(Default)]
pub(crate) struct Staging(Option<Buffer>);

/// Waits for all queued GPU work on `ctx` to complete so destroyed buffers are
/// reclaimed promptly by the backend allocator.
pub(crate) fn poll_wait(ctx: &GpuContext) {
    let _ = ctx.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(std::time::Duration::from_secs(60)),
    });
}

/// Uploads `bytes` at `offset`, flushing in 64 MiB slices for large transfers so
/// `wgpu`'s internal staging belt does not retain a multi-gigabyte spike.
pub(crate) fn write_chunked(ctx: &GpuContext, buffer: &Buffer, offset: u64, bytes: &[u8]) {
    const CHUNK: usize = 64 * 1024 * 1024;
    if bytes.is_empty() {
        return;
    }
    if bytes.len() <= CHUNK {
        ctx.queue.write_buffer(buffer, offset, bytes);
        return;
    }
    let mut at = 0usize;
    while at < bytes.len() {
        let end = (at + CHUNK).min(bytes.len());
        ctx.queue
            .write_buffer(buffer, offset + at as u64, &bytes[at..end]);
        ctx.queue.submit([]);
        poll_wait(ctx);
        at = end;
    }
}

impl Staging {
    pub fn bytes(&self) -> u64 {
        self.0.as_ref().map_or(0, Buffer::size)
    }

    pub fn release(&mut self) {
        if let Some(buffer) = self.0.take() {
            buffer.destroy();
        }
    }

    /// Copies the leading bytes of each source, back to back, and hands the
    /// mapped memory to `f`.
    pub fn read<T>(
        &mut self,
        ctx: &GpuContext,
        sources: &[(&Buffer, u64)],
        f: impl FnOnce(&[u8]) -> T,
    ) -> SnowResult<T> {
        let ranges: Vec<_> = sources.iter().map(|&(b, n)| (b, 0u64, n)).collect();
        self.read_ranges(ctx, &ranges, f)
    }

    /// Copies `(buffer, offset, len)` slices back to back and hands the mapped
    /// memory to `f`.
    pub fn read_ranges<T>(
        &mut self,
        ctx: &GpuContext,
        sources: &[(&Buffer, u64, u64)],
        f: impl FnOnce(&[u8]) -> T,
    ) -> SnowResult<T> {
        let total: u64 = sources.iter().map(|(_, _, n)| n.next_multiple_of(4)).sum();
        let size = total.max(4);
        if self.0.as_ref().is_none_or(|b| b.size() < size) {
            self.release();
            self.0 = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("snow staging"),
                size: (size + size / 8).next_multiple_of(4),
                usage: Usage::MAP_READ | Usage::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let Some(buffer) = &self.0 else {
            return Err(gpu_error("snow staging buffer is missing"));
        };
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        let mut at = 0;
        for &(source, offset, bytes) in sources {
            let bytes = bytes.next_multiple_of(4);
            if bytes > 0 {
                encoder.copy_buffer_to_buffer(source, offset, buffer, at, bytes);
            }
            at += bytes;
        }
        ctx.queue.submit([encoder.finish()]);
        let slice = buffer.slice(..size);
        let (send, receive) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            // The receiver outlives the wait below.
            let _ = send.send(r);
        });
        ctx.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(60)),
            })
            .map_err(|e| gpu_error(&format!("snow read-back: {e}")))?;
        receive
            .recv()
            .map_err(|e| gpu_error(&format!("snow read-back: {e}")))?
            .map_err(|e| gpu_error(&format!("snow read-back: {e}")))?;
        let view = slice
            .get_mapped_range()
            .map_err(|e| gpu_error(&format!("snow read-back: {e}")))?;
        let out = f(&view[..total as usize]);
        drop(view);
        buffer.unmap();
        Ok(out)
    }
}

fn gpu_error(what: &str) -> crate::SnowError {
    ba_fluid_gpu::FluidError::GpuExecution(what.into()).into()
}

/// Optional per-pass GPU times, summed by label. Enabled by `BA_SNOW_TIMINGS=1`.
pub(crate) struct Clock {
    queries: wgpu::QuerySet,
    ticks: Buffer,
    labels: std::sync::Mutex<Vec<&'static str>>,
}

const QUERIES: u32 = 4096;

impl Clock {
    pub fn new(ctx: &GpuContext) -> Option<Self> {
        if !ctx
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            || std::env::var_os("BA_SNOW_TIMINGS").is_none()
        {
            return None;
        }
        Some(Self {
            queries: ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("snow timing"),
                ty: wgpu::QueryType::Timestamp,
                count: QUERIES,
            }),
            ticks: ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("snow timing"),
                size: u64::from(QUERIES) * 8,
                usage: Usage::QUERY_RESOLVE | Usage::COPY_SRC,
                mapped_at_creation: false,
            }),
            labels: Default::default(),
        })
    }

    pub fn begin(&self) {
        self.labels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub fn writes(&self, label: &'static str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let mut labels = self.labels.lock().unwrap_or_else(|e| e.into_inner());
        let i = labels.len() as u32 * 2;
        if i + 2 > QUERIES {
            return None;
        }
        labels.push(label);
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(i),
            end_of_pass_write_index: Some(i + 1),
        })
    }

    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        let n = self.labels.lock().unwrap_or_else(|e| e.into_inner()).len() as u32 * 2;
        if n > 0 {
            encoder.resolve_query_set(&self.queries, 0..n, &self.ticks, 0);
        }
    }

    pub fn read(&self, ctx: &GpuContext) -> SnowResult<Vec<(&'static str, f64)>> {
        let labels = self.labels.lock().unwrap_or_else(|e| e.into_inner());
        let ticks = ctx.read_buffer_typed::<u64>(&self.ticks, labels.len() * 2)?;
        let ms = f64::from(ctx.queue.get_timestamp_period()) * 1e-6;
        let mut out: Vec<(&'static str, f64)> = Vec::new();
        for (label, t) in labels.iter().zip(ticks.as_chunks::<2>().0) {
            let spent = t[1].saturating_sub(t[0]) as f64 * ms;
            match out.iter_mut().find(|(l, _)| l == label) {
                Some((_, sum)) => *sum += spent,
                None => out.push((label, spent)),
            }
        }
        Ok(out)
    }
}
