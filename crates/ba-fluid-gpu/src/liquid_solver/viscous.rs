//! Staggered backward-Euler stress, between the two pressure projections.
//! The pressure stencil's lifetime ends at projection. Reuse its backing
//! store for one material field and one Jacobi iterate, both 16 B per face.
//! The frozen velocity lives in vel_rhs.xyz; its occupancy lane survives.
use super::*;

pub(super) fn bytes(_domain: &DomainConfig) -> u64 {
    0
}

pub(super) struct Viscous {
    bind: Vec<wgpu::BindGroup>,
    freeze: wgpu::ComputePipeline,
    sweep: [wgpu::ComputePipeline; 2],
    groups: (u32, u32, u32),
    iterations: u32,
}

impl Viscous {
    pub(super) fn new(
        ctx: &GpuContext,
        grid: &GridBuffers,
        uniforms: &LiquidUniforms,
        stride: u64,
        domain: &DomainConfig,
    ) -> FluidResult<Self> {
        let device = &ctx.device;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("liquid viscous stress"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, true),
            ],
        });
        let bind = (0..domain.max_substeps.max(1))
            .map(|step| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("liquid viscous stress"),
                    layout: &layout,
                    entries: &[
                        ranged_binding(
                            0,
                            &uniforms.sim,
                            u64::from(step) * 3 * stride,
                            size_of::<GpuSimParams>() as u64,
                        ),
                        storage_binding(1, &grid.vel),
                        storage_binding(2, &grid.vel_rhs),
                        storage_binding(3, &grid.fixed),
                        storage_binding(4, &grid.obs_sdf),
                        storage_binding(5, &grid.obs_vel),
                    ],
                })
            })
            .collect();
        let module = compile_module(ctx, "viscous", crate::shaders::VISCOUS)?;
        let pipeline = pipeline_layout(device, "liquid viscous stress", &layout);
        let sweep = |scratch: bool| {
            specialized(
                device,
                "liquid stress Jacobi",
                &pipeline,
                &module,
                "jacobi",
                &[("READ_SCRATCH", f64::from(scratch))],
            )
        };
        let [x, y, z] = domain.resolution.map(|n| n + 1);
        Ok(Self {
            bind,
            freeze: build_pipeline(device, "freeze stress", &pipeline, &module, "freeze")?,
            sweep: [sweep(false)?, sweep(true)?],
            groups: (x.div_ceil(WORKGROUP_SIZE), y, z),
            iterations: domain.liquid.viscosity_iters,
        })
    }

    pub(super) fn encode(&self, pass: &mut wgpu::ComputePass<'_>, sim_index: usize) {
        let bind = &self.bind[sim_index];
        dispatch(
            pass,
            "freeze projected stress",
            &self.freeze,
            bind,
            self.groups,
        );
        // Freeze seeds both iterates. Count down so the last dispatch
        // always reads scratch and writes grid.vel, even for one sweep.
        for left in (1..=self.iterations).rev() {
            dispatch(
                pass,
                "implicit stress",
                &self.sweep[(left & 1) as usize],
                bind,
                self.groups,
            );
        }
    }
}
