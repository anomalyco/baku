//! GPU animation for a contiguous prefix of the collider vertices. Later
//! vertices can be evaluated meshes and already simulated inner garments.
use crate::{Point, Result};
use bytemuck::{Pod, Zeroable, cast_slice};
use wgpu::{BufferUsages as Usage, util::DeviceExt};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BindVertex {
    rest: [f32; 4],
    joints: [u32; 4],
    weights: [f32; 4],
}
impl BindVertex {
    pub fn new([x, y, z]: Point, joints: [u32; 4], weights: [f32; 4]) -> Self {
        Self {
            rest: [x, y, z, 1.],
            joints,
            weights,
        }
    }
    pub fn rigid(p: Point, joint: u32) -> Self {
        Self::new(p, [joint; 4], [1., 0., 0., 0.])
    }
}

pub type PaletteMatrix = [f32; 16];

pub(super) struct Animation {
    pub(super) vertices: usize,
    previous: Vec<PaletteMatrix>,
    pub stationary: bool,
    palette: wgpu::Buffer,
    bounds: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    kernels: [wgpu::ComputePipeline; 3],
    groups: [u32; 3],
}

impl super::Solver {
    /// Bind once, before the first advance. The constructor's initial body
    /// positions provide frame zero; subsequent uploads omit this prefix.
    pub fn bind_colliders(
        &mut self,
        vertices: &[BindVertex],
        initial: &[PaletteMatrix],
    ) -> Result<()> {
        if self.skin.is_some() || self.transfers != 0 || self.queued != 0 {
            return Err("bind colliders before stepping".into());
        }
        let n = self.topology.rest.len();
        if vertices.is_empty()
            || vertices.len() > self.motion.len() - n
            || initial.is_empty()
            || initial.iter().flatten().any(|x| !x.is_finite())
            || vertices.iter().any(|v| {
                v.rest.iter().any(|x| !x.is_finite())
                    || v.weights.iter().any(|x| !(0.0..=1.).contains(x))
                    || (v.weights.iter().sum::<f32>() - 1.).abs() > 1e-5
                    || v.joints.iter().any(|&i| i as usize >= initial.len())
            })
        {
            return Err("invalid cloth collider bindings".into());
        }
        let device = &self.context.device;
        let limits = device.limits();
        let max = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let bind_data = cast_slice::<_, u8>(vertices);
        let palette_data = cast_slice::<_, u8>(initial);
        let extra = (bind_data.len() + palette_data.len() + 40) as u64;
        let records = self.uniform.size() / self.stride as u64;
        if self.bytes + extra > u64::from(self.settings.budget_mb.min(2048)) << 20
            || [
                bind_data.len() as u64,
                palette_data.len() as u64,
                self.uniform.size(),
            ]
            .into_iter()
            .any(|s| s > max)
            || records.div_ceil(128) > u64::from(limits.max_compute_workgroups_per_dimension)
        {
            return Err("cloth skin buffers exceed device or VRAM budget".into());
        }
        let init = |label, contents, usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let binds = init("collider rest", bind_data, Usage::STORAGE);
        let palette = init(
            "collider joints",
            palette_data,
            Usage::STORAGE | Usage::COPY_DST,
        );
        let bounds = init("collider bounds", &[0; 8], Usage::STORAGE | Usage::COPY_DST);
        let info = [
            n as u32,
            n as u32,
            self.faces.len() as u32,
            self.settings.substeps,
            (self.stride / 4) as u32,
            records as u32,
            0,
            0,
        ];
        let config = init("collider config", cast_slice(&info), Usage::UNIFORM);
        let buffers = [
            &binds,
            &palette,
            &self.animation,
            &self.indices,
            &bounds,
            &self.uniform,
            &config,
        ];
        let layout_entries: [_; 7] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if i == 6 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage {
                        read_only: matches!(i, 0 | 1 | 3),
                    }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("collider skin"),
            entries: &layout_entries,
        });
        let entries: [_; 7] = std::array::from_fn(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buffers[i].as_entire_binding(),
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("collider skin"),
            layout: &bgl,
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("collider skin"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let shader = self
            .context
            .create_shader("skinning", include_str!("skin.wgsl"));
        let kernels = ["deform", "measure", "update_steps"].map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        self.skin = Some(Animation {
            vertices: vertices.len(),
            previous: initial.to_vec(),
            stationary: false,
            palette,
            bounds,
            bindings,
            kernels,
            groups: [
                vertices.len() as u32,
                self.faces.len() as u32,
                records as u32,
            ]
            .map(|v| v.div_ceil(128)),
        });
        self.bytes += extra;
        Ok(())
    }
}

impl Animation {
    pub fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        matrices: &[PaletteMatrix],
    ) -> Result<()> {
        if self.previous.len() != matrices.len()
            || matrices.iter().flatten().any(|x| !x.is_finite())
        {
            return Err("invalid collider bone palette".into());
        }
        self.stationary = self.previous == matrices;
        self.previous.copy_from_slice(matrices);
        queue.write_buffer(&self.palette, 0, cast_slice(matrices));
        encoder.clear_buffer(&self.bounds, 0, None);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("collider motion and hash bounds"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.bindings, &[]);
        for (kernel, n) in self.kernels.iter().zip(self.groups) {
            if n > 0 {
                pass.set_pipeline(kernel);
                pass.dispatch_workgroups(n, 1, 1);
            }
        }
        Ok(())
    }
}
