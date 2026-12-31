//! One producer per object, shared by every garment / tetrahedral layer.
//! The queue serializes pose writes, evaluation, endpoint generation and
//! each layer's device-local copy before the next pose overwrites the buffers.
use crate::{Point, Result, points};
use ba_eval_gpu::{Mesh, Modifier, Pose, Resident};
use ba_fluid_gpu::gpu_context::GpuContext;
use glam::Mat4;
use std::sync::Arc;
use wgpu::{Buffer, BufferUsages as Usage};

pub struct Collider {
    context: Arc<GpuContext>,
    eval: Option<Resident>,
    admitted: std::collections::VecDeque<Pose>,
    local: Buffer,
    transform: Buffer,
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    pub(super) motion: Buffer,
    bytes: u64,
}

impl Collider {
    /// Compile a fixed-topology GPU source, or allocate a Blender upload
    /// source (`None`). Both use exactly the same world and sweep kernel.
    pub fn new(count: usize, source: Option<(&Mesh, &[Modifier])>, budget: u64) -> Result<Self> {
        let min_bytes = u64::try_from(count)
            .ok()
            .and_then(|count| count.checked_mul(48))
            .and_then(|bytes| bytes.checked_add(80))
            .ok_or("collider too large")?;
        if count == 0 || budget < min_bytes {
            return Err("collider size or VRAM budget exceeded".into());
        }
        let context = GpuContext::acquire().map_err(|e| e.to_string())?;
        let d = &context.device;
        let limits = d.limits();
        let size = count as u64 * 32;
        if u32::try_from(count).is_err()
            || size
                > limits
                    .max_buffer_size
                    .min(limits.max_storage_buffer_binding_size)
            || (count as u32).div_ceil(128) > limits.max_compute_workgroups_per_dimension
        {
            return Err("collider exceeds device limits".into());
        }
        let mut bytes = size + 80;
        let eval = source
            .map(|(mesh, stack)| Resident::new(d, &context.queue, mesh, stack, budget - bytes))
            .transpose()
            .map_err(|e| e.to_string())?;
        let buffer = |size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("collider"),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let local = if let Some(e) = &eval {
            if e.len() != count {
                return Err("modifier topology differs from Blender".into());
            }
            bytes += e.bytes();
            e.positions().clone()
        } else {
            bytes += size / 2;
            buffer(size / 2, Usage::STORAGE | Usage::COPY_DST)
        };
        let transform = buffer(80, Usage::UNIFORM | Usage::COPY_DST);
        let motion = buffer(size, Usage::STORAGE | Usage::COPY_SRC);
        let shader = context.create_shader("collider motion", include_str!("collider.wgsl"));
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("world motion"),
            layout: None,
            module: &shader,
            entry_point: Some("world_motion"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bindings = Self::bind(d, &pipeline, &local, &motion, &transform);
        Ok(Self {
            context,
            eval,
            admitted: Default::default(),
            local,
            transform,
            pipeline,
            bindings,
            motion,
            bytes,
        })
    }

    fn bind(
        d: &wgpu::Device,
        pipeline: &wgpu::ComputePipeline,
        local: &Buffer,
        motion: &Buffer,
        transform: &Buffer,
    ) -> wgpu::BindGroup {
        let buffers = [local, motion, transform];
        let entries: [_; 3] = std::array::from_fn(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buffers[i].as_entire_binding(),
        });
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("collider motion"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Retire the current sweep without reading an unevaluated hidden mesh.
    pub fn hide(&mut self) -> Result<()> {
        self.submit(
            self.context
                .device
                .create_command_encoder(&Default::default()),
            Mat4::IDENTITY,
            false,
        )
    }

    /// Preflight all visible poses, without touching either sweep endpoint.
    /// The bind comparison and every Shrinkwrap pass set the same sticky
    /// word. Keep only admitted input palettes, never a take of vertex data.
    pub fn admit_take(
        &mut self,
        poses: Vec<Pose>,
        world: Mat4,
        expected: &[Point],
        budget: u64,
        cancelled: impl Fn() -> bool,
    ) -> Result<()> {
        self.admitted.clear();
        let (first, rest) = poses.split_first().ok_or("empty collider take")?;
        if !world.inverse().is_finite() {
            return Err("singular collider transform".into());
        }
        let d = &self.context.device;
        let q = &self.context.queue;
        let mut encoder = d.create_command_encoder(&Default::default());
        let eval = self.eval.as_mut().ok_or("expected a resident collider")?;
        eval.encode(&mut encoder, first)
            .map_err(|e| e.to_string())?;
        let status = eval
            .ambiguity_status()
            .ok_or("expected a Shrinkwrap collider")?
            .clone();
        q.write_buffer(
            &self.transform,
            0,
            bytemuck::bytes_of(&world.to_cols_array()),
        );
        self.verify(&mut encoder, expected, budget, &status)?;
        let mut submitted = q.submit([encoder.finish()]);
        let eval = self.eval.as_mut().unwrap();
        for (i, pose) in rest.iter().enumerate() {
            // Bound pending writes/command buffers and the work in front
            // of the final map. A fence neither clears nor reads status.
            if (i + 1).is_multiple_of(128) {
                d.poll(wgpu::PollType::Wait {
                    submission_index: Some(submitted),
                    timeout: None,
                })
                .map_err(|e| e.to_string())?;
            }
            if cancelled() {
                return Err("Collider sampling cancelled".into());
            }
            let mut encoder = d.create_command_encoder(&Default::default());
            eval.encode_accumulating(&mut encoder, pose)
                .map_err(|e| e.to_string())?;
            submitted = q.submit([encoder.finish()]);
        }
        if self
            .context
            .read_buffer_typed::<u32>(&status, 1)
            .map_err(|e| e.to_string())?[0]
            != 0
        {
            return Err("ambiguous SHRINKWRAP nearest surfaces or bind projection".into());
        }
        self.admitted = poses.into();
        Ok(())
    }

    /// No vertex readback. Submit before returning so a following frame cannot
    /// overwrite an unsubmitted pose, even when multiple solvers are queued.
    pub fn evaluate(&mut self, pose: Pose, world: Mat4, visible: bool) -> Result<()> {
        if !visible {
            return self.hide();
        }
        if !world.inverse().is_finite() {
            return Err("singular collider transform".into());
        }
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&Default::default());
        let eval = self.eval.as_mut().ok_or("expected a resident collider")?;
        // Never authorize an unseen pose (visibility changes, drivers, etc.).
        // Replay the exact preflight inputs, even for signed zero.
        if let Some(approved) = self.admitted.pop_front() {
            if approved != pose {
                self.admitted.clear();
                return Err("SHRINKWRAP pose changed after admission".into());
            }
            eval.encode(&mut encoder, &approved)
                .map_err(|e| e.to_string())?;
            return self.submit(encoder, world, true);
        }
        eval.encode(&mut encoder, &pose)
            .map_err(|e| e.to_string())?;
        if let Some(status) = eval.ambiguity_status() {
            // Commit motion only after admission. If this frame first crosses
            // a medial axis, Blender must sweep from the last good endpoint.
            self.context.queue.submit([encoder.finish()]);
            let ambiguous = self
                .context
                .read_buffer_typed::<u32>(status, 1)
                .map_err(|e| e.to_string())?[0];
            if ambiguous != 0 {
                return Err("ambiguous SHRINKWRAP nearest surfaces".into());
            }
            encoder = self
                .context
                .device
                .create_command_encoder(&Default::default());
        }
        self.submit(encoder, world, visible)
    }

    /// Whole-object fallback. A later unsupported pose (e.g. DQ bone scale)
    /// can switch to Blender without losing the previous device endpoint.
    pub fn upload(&mut self, local: &[Point], world: Mat4, visible: bool) -> Result<()> {
        if !visible {
            return self.hide();
        }
        if !world.inverse().is_finite() {
            return Err("singular collider transform".into());
        }
        points(local, (self.motion.size() / 32) as usize)?;
        let d = &self.context.device;
        self.admitted.clear();
        if self.eval.take().is_some() {
            self.local = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Blender fallback"),
                size: self.motion.size() / 2,
                usage: Usage::STORAGE | Usage::COPY_DST,
                mapped_at_creation: false,
            });
            self.bindings = Self::bind(
                d,
                &self.pipeline,
                &self.local,
                &self.motion,
                &self.transform,
            );
        }
        let packed = local
            .iter()
            .map(|&p| super::pack(p, 1.))
            .collect::<Vec<_>>();
        self.context
            .queue
            .write_buffer(&self.local, 0, bytemuck::cast_slice(&packed));
        self.submit(
            d.create_command_encoder(&Default::default()),
            world,
            visible,
        )
    }

    fn submit(&self, mut encoder: wgpu::CommandEncoder, world: Mat4, visible: bool) -> Result<()> {
        let mut data = [0f32; 20];
        data[..16].copy_from_slice(&world.to_cols_array());
        data[16] = if visible {
            world.determinant().signum()
        } else {
            2.
        };
        let q = &self.context.queue;
        q.write_buffer(&self.transform, 0, bytemuck::cast_slice(&data));
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bindings, &[]);
            pass.dispatch_workgroups((self.motion.size() / 32).div_ceil(128) as u32, 1, 1);
        }
        q.submit([encoder.finish()]);
        Ok(())
    }

    /// Diagnostic oracle only. The solver consumes `motion` directly.
    pub fn read_positions(&self) -> Result<Vec<Point>> {
        let pairs = self
            .context
            .read_buffer_typed::<[[f32; 4]; 2]>(&self.motion, (self.motion.size() / 32) as usize)
            .map_err(|e| e.to_string())?;
        if pairs.iter().any(|p| p[1][3] == 3.) {
            return Err("invalid collider output".into());
        }
        Ok(pairs.iter().map(|p| [p[1][0], p[1][1], p[1][2]]).collect())
    }
}

impl Collider {
    /// Reject a discontinuous Shrinkwrap projection before muting Blender.
    /// This checks the bind pose only; it cannot certify unseen future poses.
    pub fn check_bind_pose(&self, expected: &[Point], budget: u64) -> Result<()> {
        let d = &self.context.device;
        let status = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("collider rejection"),
            size: 4,
            usage: Usage::STORAGE | Usage::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = d.create_command_encoder(&Default::default());
        self.verify(&mut encoder, expected, budget, &status)?;
        self.context.queue.submit([encoder.finish()]);
        if self
            .context
            .read_buffer_typed::<u32>(&status, 1)
            .map_err(|e| e.to_string())?[0]
            != 0
        {
            return Err("ambiguous SHRINKWRAP bind projection".into());
        }
        Ok(())
    }

    fn verify(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        expected: &[Point],
        budget: u64,
        status: &Buffer,
    ) -> Result<()> {
        use wgpu::util::DeviceExt;
        points(expected, (self.motion.size() / 32) as usize)?;
        if self.bytes + self.motion.size() / 2 + 8 > budget {
            return Err("collider parity check exceeds VRAM budget".into());
        }
        let d = &self.context.device;
        let packed = expected
            .iter()
            .map(|&p| super::pack(p, 1.))
            .collect::<Vec<_>>();
        let reference = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Blender bind pose"),
            contents: bytemuck::cast_slice(&packed),
            usage: Usage::STORAGE,
        });
        let module = self
            .context
            .create_shader("collider admission", include_str!("parity.wgsl"));
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("collider admission"),
            layout: None,
            module: &module,
            entry_point: Some("verify"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffers = [&self.local, &reference, status, &self.transform];
        let bindings = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("collider admission"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &std::array::from_fn::<_, 4, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffers[i].as_entire_binding(),
            }),
        });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups((expected.len() as u32).div_ceil(128), 1, 1);
        }
        Ok(())
    }
}
