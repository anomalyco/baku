//! Matrix-free, mass-preconditioned CG for staggered symmetric stress.
//! The first 32 bytes per face of fixed-point P2G storage are dead here:
//! reuse them for p, Ap, frozen viscosity and apertures. The residual fits
//! in vel_rhs.xyz, leaving occupancy, mixture data and the FLIP snapshot live.
use super::*;

fn bricks(domain: &DomainConfig) -> [u32; 3] {
    domain.resolution.map(|n| (n + 1).div_ceil(8))
}

fn schedule_bytes(domain: &DomainConfig) -> u64 {
    // Seven scalar words, one origin and two half-brick sums per brick.
    let count = bricks(domain)
        .map(u64::from)
        .into_iter()
        .fold(1_u64, |acc, n| acc.saturating_mul(n));
    (12_u64).saturating_mul(count).saturating_add(28)
}

pub(super) fn bytes(domain: &DomainConfig) -> u64 {
    schedule_bytes(domain).saturating_add(12)
}

pub(super) struct Viscous {
    bind: Vec<wgpu::BindGroup>,
    control: wgpu::BindGroup,
    args: wgpu::Buffer,
    freeze: wgpu::ComputePipeline,
    size_bricks: wgpu::ComputePipeline,
    start: wgpu::ComputePipeline,
    beta: wgpu::ComputePipeline,
    direction: wgpu::ComputePipeline,
    apply: wgpu::ComputePipeline,
    alpha: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
    groups: [u32; 3],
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
        let schedule = create_buffer(
            device,
            "stress bricks and partial dots",
            schedule_bytes(domain),
            wgpu::BufferUsages::STORAGE,
            ctx.summary.max_storage_buffer_binding_size,
        )?;
        let args = create_buffer(
            device,
            "stress dispatch",
            12,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            ctx.summary.max_buffer_size,
        )?;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("liquid viscous stress"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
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
                        storage_binding(6, &schedule),
                    ],
                })
            })
            .collect();
        // Never bind the indirect buffer as storage in a dispatch that uses it.
        let scalar_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("stress CG scalars"),
            entries: &[storage_entry(6, false), storage_entry(7, false)],
        });
        let control = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stress CG scalars"),
            layout: &scalar_layout,
            entries: &[storage_binding(6, &schedule), storage_binding(7, &args)],
        });
        let module = compile_module(ctx, "viscous", crate::shaders::VISCOUS)?;
        let pipeline = pipeline_layout(device, "liquid viscous stress", &layout);
        let scalar = pipeline_layout(device, "stress CG scalars", &scalar_layout);
        let make = |entry: &str| build_pipeline(device, entry, &pipeline, &module, entry);
        let reduce = |entry: &str| build_pipeline(device, entry, &scalar, &module, entry);
        Ok(Self {
            bind,
            control,
            args,
            freeze: make("freeze")?,
            size_bricks: reduce("size_bricks")?,
            start: make("start")?,
            beta: reduce("beta")?,
            direction: make("direction")?,
            apply: make("apply_matrix")?,
            alpha: reduce("alpha")?,
            update: make("update")?,
            groups: bricks(domain),
            iterations: domain.liquid.viscosity_iters,
        })
    }

    pub(super) fn encode(&self, pass: &mut wgpu::ComputePass<'_>, sim_index: usize) {
        let bind = &self.bind[sim_index];
        let [x, y, z] = self.groups;
        dispatch(pass, "freeze stress", &self.freeze, bind, (x, y, z));
        let scalar = |pass: &mut wgpu::ComputePass<'_>, kernel: &wgpu::ComputePipeline| {
            pass.set_pipeline(kernel);
            pass.set_bind_group(0, &self.control, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        };
        let active = |pass: &mut wgpu::ComputePass<'_>, kernel: &wgpu::ComputePipeline| {
            pass.set_pipeline(kernel);
            pass.set_bind_group(0, bind, &[]);
            pass.dispatch_workgroups_indirect(&self.args, 0);
        };
        scalar(pass, &self.size_bricks);
        active(pass, &self.start);
        for iteration in 0..self.iterations {
            scalar(pass, &self.beta);
            if iteration != 0 {
                active(pass, &self.direction);
            }
            active(pass, &self.apply);
            scalar(pass, &self.alpha);
            active(pass, &self.update);
        }
    }
}
