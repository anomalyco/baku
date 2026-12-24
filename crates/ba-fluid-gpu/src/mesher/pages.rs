//! V6 keeps the virtual lookup table dense, but sizes the physical 8³ pool
//! from the GPU's compaction count. Only a high-water change needs a replay.
use super::*;

const PAGE: u64 = 512;
const SAMPLE_BYTES: u64 = SDF_FIXED_STRIDE + 2 * SDF_SCALAR_STRIDE + SURF_VEL_STRIDE;
const PAGE_BYTES: u64 = PAGE * SAMPLE_BYTES + 4; // includes physical -> virtual
// Keep a bounded compaction window even when the author allows just
// one shell. It shares MC vertex storage and the staging allocation.
pub(super) const DROP_WINDOW: u64 = 4096;

pub(super) const INITIAL_PAGES: u32 = 256;

impl DomainConfig {
    /// Peak including outputs and their largest possible readback. Reserve at
    /// least one real page so validation fails if even that will not fit.
    pub(crate) fn v6_surface_bytes(&self, other: u64) -> u64 {
        let fixed = self.surface_fixed_bytes();
        // Leave an eighth of the free space for scene-dependent resources
        // (e.g. automatic wetting charts, sized after domain preflight).
        let cap_bytes = if self.memory_budget.is_auto() {
            u64::MAX
        } else {
            self.memory_budget.max_vram_bytes
        };
        let free = cap_bytes.saturating_sub(other).saturating_sub(fixed);
        let pages = ((free - free / 8) / PAGE_BYTES)
            .min(self.virtual_pages())
            .min(self.binding_pages(u64::MAX))
            .max(1);
        fixed.saturating_add(pages * PAGE_BYTES)
    }

    fn virtual_pages(&self) -> u64 {
        self.resolution
            .into_iter()
            .map(|n| u64::from(n.div_ceil(4)))
            .fold(1, u64::saturating_mul)
    }

    fn surface_fixed_bytes(&self) -> u64 {
        // Page zero is always air. The forward table and count precede
        // the variable-sized reverse table and four atomic splat lanes.
        let common = PAGE * SAMPLE_BYTES
            + VOLUME_BYTES
            + 16
            + TRI_TABLE_ENTRIES * 4
            + COUNTERS_BYTES
            + DISPATCH_ARGS_BYTES
            + 2 * size_of::<GpuSurfaceParams>() as u64
            + SUMMARY_BYTES
            + 2 * (u64::from(self.meshing.max_vertices).max(DROP_WINDOW) * VERTEX_STRIDE
                + u64::from(self.meshing.max_triangles) * 3 * INDEX_STRIDE);
        common.saturating_add(self.virtual_pages().saturating_add(1).saturating_mul(4))
    }

    fn binding_pages(&self, allowed: u64) -> u64 {
        // Keep byte offsets representable on byte-addressed backends. This
        // limit applies to *physical* samples, never the virtual fine lattice.
        let start = self
            .virtual_pages()
            .saturating_add(1)
            .saturating_mul(4)
            .saturating_add(PAGE * SDF_FIXED_STRIDE);
        allowed.min(u64::from(u32::MAX)).saturating_sub(start) / (PAGE * SDF_FIXED_STRIDE + 4)
    }

    pub(super) fn page_pool(&self, allowed: u64) -> FluidResult<(u32, u64)> {
        let mut solver = self.clone();
        solver.meshing.enabled = false;
        let other = solver.estimate_vram_bytes();
        let fixed = self.surface_fixed_bytes();
        let pages =
            ((self.v6_surface_bytes(other) - fixed) / PAGE_BYTES).min(self.binding_pages(allowed));
        if pages == 0 {
            return Err(FluidError::BufferOverflow {
                kind: "surface brick table and one live page",
                needed: 4 * (2 + self.virtual_pages()) + 2 * PAGE * SDF_FIXED_STRIDE,
                capacity: allowed,
            });
        }
        let peak = fixed + pages * PAGE_BYTES;
        let requested_bytes = other.saturating_add(peak);
        let budget_bytes = if self.memory_budget.is_auto() {
            u64::MAX
        } else {
            self.memory_budget.max_vram_bytes
        };
        if requested_bytes > budget_bytes {
            return Err(FluidError::MemoryBudgetExceeded {
                requested_bytes,
                budget_bytes,
                context: "half-pitch surface brick pool".into(),
            });
        }
        Ok((pages as u32, peak))
    }
}

impl GpuMesher {
    pub(super) fn grow_pages(&mut self, needed: u32) -> FluidResult<()> {
        if needed <= self.band[3] || needed > self.page_limit {
            return Err(FluidError::BufferOverflow {
                kind: "half-pitch surface bricks",
                needed: u64::from(needed),
                capacity: u64::from(self.page_limit),
            });
        }
        // The count is exact. Give the next moving front a little room
        // without doubling a multi-GiB allocation.
        let cap = (needed + needed.div_ceil(4)).min(self.page_limit);
        self.band[3] = cap;
        self.cells = (u64::from(cap) + 1) * PAGE;
        self.active_capacity = self.cells;
        let header = u64::from(1 + self.band[2] + cap) * 4;
        self.surface_groups = None;
        self.mc_field_a = None;
        self.mc_field_b = None;
        // The summary readback has fenced the previous dispatch. Destroy
        // before allocating: cached bind groups can still hold old handles.
        for buffer in [&self.sdf_fixed, &self.sdf_a, &self.sdf_b, &self.surf_vel] {
            buffer.destroy();
        }
        let storage = |label, size| {
            self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        self.sdf_fixed = storage(
            "fluid-mesher-sdf-fixed",
            header + self.cells * SDF_FIXED_STRIDE,
        );
        self.sdf_a = storage("fluid-mesher-sdf-a", self.cells * SDF_SCALAR_STRIDE);
        self.sdf_b = storage("fluid-mesher-sdf-b", self.cells * SDF_SCALAR_STRIDE);
        self.surf_vel = storage(
            "fluid-mesher-surface-velocity",
            self.cells * SURF_VEL_STRIDE,
        );
        self.active_cells = if self.config.meshing.sdf_smoothing_iters.is_multiple_of(2) {
            self.sdf_b.clone()
        } else {
            self.sdf_a.clone()
        };
        self.dispatch_group = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid-mesher-dispatch"),
                layout: &self.dispatch_pipeline.get_bind_group_layout(0),
                entries: &[
                    buffer_entry(0, &self.counters),
                    buffer_entry(1, &self.mc_dispatch_args),
                    buffer_entry(2, &self.active_cells),
                ],
            });
        debug_assert!(self.live_buffer_bytes() <= self.reserved_bytes);
        Ok(())
    }
}
