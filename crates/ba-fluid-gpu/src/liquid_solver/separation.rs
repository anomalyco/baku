//! V6 primary-marker passes. The fixed grid is dead before P2G: reuse it
//! for half-cell heads. Per-marker links index a frozen position snapshot.
//!
//! The tail of the counters buffer carries RK3 velocity through shared
//! collider drift without a ninth storage binding or repacking particles.
//! Its allocation is included in the total returned by `bytes`.

use super::*;

// Scalar layout of Marker in separation.wgsl (including its support cache).
const MARKER_BYTES: u64 = 40;

pub(super) fn chord_bytes(domain: &DomainConfig) -> u64 {
    if domain.liquid.v6 {
        12_u64.saturating_mul(u64::from(domain.liquid.max_particles))
    } else {
        0
    }
}

pub(super) fn bytes(domain: &DomainConfig) -> u64 {
    if domain.liquid.v6 {
        MARKER_BYTES
            .saturating_mul(u64::from(domain.liquid.max_particles))
            .saturating_add(chord_bytes(domain))
    } else {
        0
    }
}

pub(super) struct Separation {
    bind: Vec<wgpu::BindGroup>,
    clear: wgpu::ComputePipeline,
    bin: wgpu::ComputePipeline,
    relax: wgpu::ComputePipeline,
    cells: u32,
}

impl Separation {
    pub(super) fn new(
        ctx: &GpuContext,
        grid: &GridBuffers,
        particles: &wgpu::Buffer,
        uniforms: &LiquidUniforms,
        stride: u64,
        domain: &DomainConfig,
    ) -> FluidResult<Self> {
        let device = &ctx.device;
        let snapshot = create_buffer(
            device,
            "liquid separation snapshot",
            MARKER_BYTES.saturating_mul(u64::from(domain.liquid.max_particles)),
            wgpu::BufferUsages::STORAGE,
            device.limits().max_buffer_size,
        )?;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("liquid separation"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, true),
            ],
        });
        let bind = (0..domain.max_substeps.max(1))
            .map(|step| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("liquid separation"),
                    layout: &layout,
                    entries: &[
                        ranged_binding(
                            0,
                            &uniforms.sim,
                            u64::from(step) * 3 * stride,
                            size_of::<GpuSimParams>() as u64,
                        ),
                        storage_binding(1, particles),
                        storage_binding(2, &grid.fixed),
                        storage_binding(3, &snapshot),
                        storage_binding(4, &grid.obs_sdf),
                    ],
                })
            })
            .collect();
        let module = compile_module(ctx, "separation", crate::shaders::SEPARATION)?;
        let pipeline = pipeline_layout(device, "liquid separation", &layout);
        let build = |entry| build_pipeline(device, entry, &pipeline, &module, entry);
        Ok(Self {
            bind,
            clear: build("clear_bins")?,
            bin: build("bin_markers")?,
            relax: build("relax_markers")?,
            cells: domain.resolution.iter().product(),
        })
    }

    pub(super) fn encode(&self, pass: &mut wgpu::ComputePass<'_>, sim_index: usize, count: u32) {
        if count == 0 {
            return;
        }
        let bind = &self.bind[sim_index];
        let groups = flat_groups(count, GRID_WORKGROUP_SIZE);
        dispatch(
            pass,
            "clear bins",
            &self.clear,
            bind,
            flat_groups(8 * self.cells, GRID_WORKGROUP_SIZE),
        );
        dispatch(pass, "bin markers", &self.bin, bind, groups);
        dispatch(pass, "Jacobi separation", &self.relax, bind, groups);
    }
}
