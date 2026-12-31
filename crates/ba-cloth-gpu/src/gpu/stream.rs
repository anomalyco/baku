//! Final world-space cloth snapshot -> Cycles. Positions and angle-weighted
//! vertex normals never leave the solver device. Only immutable topology is
//! uploaded by the host. A failed export leaves the capture available to drain.
use super::*;

impl Solver {
    /// As `new`, with a native export-capable queue. If unavailable, use
    /// the ordinary solver and materialize the resulting shape keys.
    pub fn new_for_render(
        topology: Topology,
        settings: Settings,
        body: &[Point],
        triangles: &[Face],
    ) -> Result<Self> {
        let context = GpuContext::for_interop().map_err(|e| e.to_string())?;
        Self::with_context(topology, settings, body, triangles, Some(context))
    }

    /// Export the pending `enqueue` result, preserving the capture until the
    /// caller has confirmed consumption. Faces must match the cloth topology
    /// (not collider faces). A four-byte validity reduction preserves XPBD's
    /// instability/overflow checks without transferring any geometry.
    pub fn render_surface(
        &self,
        triangles: &[Face],
    ) -> Result<Option<ba_fluid_gpu::interop::Export>> {
        if self.queued != 1 || self.model.embedded != 0 || triangles.is_empty() {
            return Err("expected one pending cloth frame".into());
        }
        let n = self.model.inv.len();
        faces(triangles, n)?;
        let indices = std::mem::size_of_val(triangles) as u64;
        let bytes = (n as u64).saturating_mul(16).saturating_add(indices);
        let ctx = &self.context;
        let max_binding = ctx.summary.max_storage_buffer_binding_size;
        if u32::try_from(n).is_err()
            || u32::try_from(triangles.len()).is_err()
            || bytes > max_binding
            || indices > ctx.device.limits().max_buffer_size
            || self
                .bytes
                .saturating_add(bytes)
                .saturating_add(indices)
                .saturating_add(4)
                > crate::budget_bytes(self.settings.budget_mb)
        {
            return Ok(None);
        }
        let index = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cloth surface triangles"),
                contents: cast_slice(triangles),
                usage: Usage::STORAGE,
            });
        let status = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloth stream validity"),
            size: 4,
            usage: Usage::STORAGE | Usage::COPY_SRC,
            mapped_at_creation: false,
        });
        let shader = ctx.create_shader("cloth render", include_str!("stream.wgsl"));
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cloth render"),
                layout: None,
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                cache: None,
            });
        // SAFETY: output length exactly covers the three packed columns.
        // No binding survives this closure; every word is assigned once.
        let export = unsafe {
            ba_fluid_gpu::interop::Export::produce(ctx, bytes, |out, encoder| {
                let inputs = [&self.snapshot, &self.incident, &index, out, &status];
                let entries: [_; 5] = std::array::from_fn(|i| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: inputs[i].as_entire_binding(),
                });
                let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                });
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups((n.max(triangles.len()) as u32).div_ceil(128), 1, 1);
            })
        };
        if export.is_some()
            && ctx
                .read_buffer_typed::<u32>(&status, 1)
                .map_err(|e| e.to_string())?[0]
                != 0
        {
            return Err("invalid XPBD snapshot; refusing to stream".into());
        }
        Ok(export)
    }
    /// A successful consuming render retires the capture without a readback.
    pub fn discard_rendered_frame(&mut self) -> Result<()> {
        if self.queued != 1 {
            return Err("expected one pending cloth frame".into());
        }
        self.queued = 0;
        Ok(())
    }
}
