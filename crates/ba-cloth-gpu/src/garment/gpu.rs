//! Thin layer over `wgpu` compute. Group 0 is the shared cloth state with a
//! per-substep offset, group 1 belongs to the stage that owns the kernel.
use crate::Result;
use ba_fluid_gpu::gpu_context::GpuContext;
use wgpu::{Buffer, BufferUsages as Usage};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Access {
    Uniform,
    Read,
    Write,
}

/// Records the work of a frame and counts it. Setting what is already set and
/// starting no groups at all costs time too, so neither is passed on.
pub(crate) struct ComputePass<'a> {
    pass: wgpu::ComputePass<'a>,
    pipeline: Option<wgpu::ComputePipeline>,
    groups: [Option<(wgpu::BindGroup, Vec<u32>)>; 2],
    pub dispatches: u32,
}

impl<'a> ComputePass<'a> {
    pub fn new(pass: wgpu::ComputePass<'a>) -> Self {
        Self {
            pass,
            pipeline: None,
            groups: [None, None],
            dispatches: 0,
        }
    }

    pub fn set_pipeline(&mut self, pipeline: &wgpu::ComputePipeline) {
        if self.pipeline.as_ref() != Some(pipeline) {
            self.pass.set_pipeline(pipeline);
            self.pipeline = Some(pipeline.clone());
        }
    }

    pub fn set_bind_group(&mut self, index: u32, group: &wgpu::BindGroup, offsets: &[u32]) {
        let last = &mut self.groups[index as usize];
        if !matches!(last, Some((g, o)) if g == group && o == offsets) {
            self.pass.set_bind_group(index, group, offsets);
            *last = Some((group.clone(), offsets.to_vec()));
        }
    }

    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        if x * y * z > 0 {
            self.pass.dispatch_workgroups(x, y, z);
            self.dispatches += 1;
        }
    }

    pub fn dispatch_workgroups_indirect(&mut self, sizes: &Buffer, offset: u64) {
        self.pass.dispatch_workgroups_indirect(sizes, offset);
        self.dispatches += 1;
    }
}

/// Bindings are numbered in order. `dynamic` gives binding 0 an offset.
pub(crate) fn layout(
    ctx: &GpuContext,
    label: &str,
    entries: &[Access],
    dynamic: bool,
) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = (0..)
        .zip(entries)
        .map(|(binding, access)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match access {
                    Access::Uniform => wgpu::BufferBindingType::Uniform,
                    Access::Read => wgpu::BufferBindingType::Storage { read_only: true },
                    Access::Write => wgpu::BufferBindingType::Storage { read_only: false },
                },
                has_dynamic_offset: dynamic && binding == 0,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    ctx.device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &entries,
        })
}

pub(crate) fn bind(
    ctx: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<_> = (0..)
        .zip(buffers)
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &entries,
    })
}

/// Compiles `source` behind the shared declarations of `core.wgsl`.
pub(crate) fn shader(ctx: &GpuContext, label: &str, source: &str) -> wgpu::ShaderModule {
    let source = [include_str!("core.wgsl"), source].concat();
    if cfg!(debug_assertions) {
        return ctx.create_shader(label, &source);
    }
    let descriptor = wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    };
    // SAFETY: kernels index only with counts and ids that were checked when the
    // buffers were built, and every loop is bounded by those counts.
    unsafe {
        ctx.device
            .create_shader_module_trusted(descriptor, wgpu::ShaderRuntimeChecks::unchecked())
    }
}

pub(crate) fn kernel(
    ctx: &GpuContext,
    module: &wgpu::ShaderModule,
    entry: &str,
    shared: &wgpu::BindGroupLayout,
    own: Option<&wgpu::BindGroupLayout>,
) -> wgpu::ComputePipeline {
    let mut groups = vec![Some(shared)];
    groups.extend(own.map(Some));
    let layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(entry),
            bind_group_layouts: &groups,
            immediate_size: 0,
        });
    ctx.device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module,
            entry_point: Some(entry),
            // Clearing the memory of every workgroup takes longer than most kernels.
            // They write what they read.
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        })
}

/// Zeroed storage for `len` elements of `T`, at least one.
pub(crate) fn storage<T>(
    ctx: &GpuContext,
    label: &str,
    len: usize,
    extra: Usage,
) -> Result<Buffer> {
    let size = (len.max(1) * size_of::<T>()).next_multiple_of(16) as u64;
    let limit = ctx
        .summary
        .max_storage_buffer_binding_size
        .min(ctx.summary.max_buffer_size);
    if size > limit {
        return Err(format!(
            "'{label}' needs {size} bytes, this GPU binds at most {limit}"
        ));
    }
    Ok(ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC | extra,
        mapped_at_creation: false,
    }))
}

pub(crate) fn upload<T: bytemuck::Pod>(
    ctx: &GpuContext,
    label: &str,
    data: &[T],
) -> Result<Buffer> {
    let buffer = storage::<T>(ctx, label, data.len(), Usage::empty())?;
    if !data.is_empty() {
        ctx.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(data));
    }
    Ok(buffer)
}
