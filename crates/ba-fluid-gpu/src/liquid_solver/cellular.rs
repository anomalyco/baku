//! Surface XPBD on the resident foam pool. The MAC accumulator is dead
//! between G2P and optical history, so bins don't need another grid.
use super::*;

const ITERATIONS: usize = 5;

pub(super) fn bytes(domain: &DomainConfig) -> u64 {
    // Two snapshots of (position, accumulated lambda) and one delta lambda.
    u64::from(domain.liquid.whitewater.max_particles).saturating_mul(2 * 16 + 4)
}

pub(super) struct Cellular {
    binds: Vec<[wgpu::BindGroup; 2]>,
    clear: wgpu::ComputePipeline,
    seed: wgpu::ComputePipeline,
    constrain: wgpu::ComputePipeline,
    correct: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    cells: u32,
    capacity: u32,
}

impl Cellular {
    pub(super) fn new(
        ctx: &GpuContext,
        grid: &GridBuffers,
        whitewater: &wgpu::Buffer,
        uniforms: &LiquidUniforms,
        stride: u64,
        domain: &DomainConfig,
    ) -> FluidResult<Self> {
        let device = &ctx.device;
        let capacity = domain.liquid.whitewater.max_particles;
        // All three bindings are smaller than the checked PackedDrop pool.
        let make = |name, width: u64| {
            create_buffer(
                device,
                name,
                u64::from(capacity).saturating_mul(width),
                wgpu::BufferUsages::STORAGE,
                device.limits().max_buffer_size,
            )
        };
        let snapshots = [make("foam even", 16)?, make("foam odd", 16)?];
        let lambda = make("foam delta lambda", 4)?;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cellular foam"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(5, false),
                storage_entry(6, true),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        });
        let binds = (0..uniforms.sim.size() / (3 * stride))
            .map(|step| {
                std::array::from_fn(|side| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("cellular foam"),
                        layout: &layout,
                        entries: &[
                            ranged_binding(
                                0,
                                &uniforms.sim,
                                step * 3 * stride,
                                size_of::<GpuSimParams>() as u64,
                            ),
                            storage_binding(1, whitewater),
                            storage_binding(2, &grid.vel),
                            storage_binding(5, &grid.fixed),
                            storage_binding(6, &snapshots[side]),
                            storage_binding(7, &snapshots[1 - side]),
                            storage_binding(8, &lambda),
                        ],
                    })
                })
            })
            .collect();
        let module = compile_module(ctx, "cellular foam", crate::shaders::CELLULAR)?;
        let pipeline = pipeline_layout(device, "cellular foam", &layout);
        let build = |name| build_pipeline(device, name, &pipeline, &module, name);
        Ok(Self {
            binds,
            clear: build("clear_foam_bins")?,
            seed: build("bin_foam")?,
            constrain: build("foam_lambda")?,
            correct: build("foam_correct")?,
            finish: build("foam_finish")?,
            cells: domain.resolution.into_iter().product(),
            capacity,
        })
    }

    pub(super) fn encode(&self, pass: &mut wgpu::ComputePass<'_>, sim_index: usize) {
        let bind = &self.binds[sim_index];
        let pool = flat_groups(self.capacity, WORKGROUP_SIZE);
        dispatch(
            pass,
            "clear foam bins",
            &self.clear,
            &bind[1],
            flat_groups(self.cells, GRID_WORKGROUP_SIZE),
        );
        // The seed writes snapshot zero, the first Jacobi read side.
        dispatch(pass, "bin foam", &self.seed, &bind[1], pool);
        for iteration in 0..ITERATIONS {
            let pair = &bind[iteration % 2];
            dispatch(pass, "foam density", &self.constrain, pair, pool);
            dispatch(pass, "foam projection", &self.correct, pair, pool);
        }
        dispatch(
            pass,
            "foam velocity",
            &self.finish,
            &bind[ITERATIONS % 2],
            pool,
        );
    }
}
