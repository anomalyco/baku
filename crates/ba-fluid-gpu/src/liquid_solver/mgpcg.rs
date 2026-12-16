//! GPU-only geometric multigrid preconditioned conjugate gradient.
//! A level stores a single symmetric conductance per positive face, plus
//! the diagonal (including air). The fine grid reuses the assembly buffer.
use super::*;

struct Level {
    bind: wgpu::BindGroup,
    groups: (u32, u32, u32),
}

pub(super) struct Mgpcg {
    levels: Vec<Level>,
    coarsen: wgpu::ComputePipeline,
    residual: wgpu::ComputePipeline,
    compatibility: wgpu::ComputePipeline,
    balance: wgpu::ComputePipeline,
    red: wgpu::ComputePipeline,
    black: wgpu::ComputePipeline,
    restrict: wgpu::ComputePipeline,
    prolong: wgpu::ComputePipeline,
    dot_rz: wgpu::ComputePipeline,
    beta: wgpu::ComputePipeline,
    direction: wgpu::ComputePipeline,
    apply_matrix: wgpu::ComputePipeline,
    alpha: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
    read_gauge: wgpu::ComputePipeline,
    pin_gauge: wgpu::ComputePipeline,
}

fn hierarchy(mut dims: [u32; 3]) -> (Vec<[u32; 4]>, u32) {
    let mut levels = Vec::new();
    let mut offset = 0;
    loop {
        levels.push([dims[0], dims[1], dims[2], offset]);
        offset += dims.into_iter().product::<u32>();
        if dims.into_iter().max().unwrap() <= 4 {
            break;
        }
        dims = dims.map(|n| n.div_ceil(2));
    }
    (levels, offset)
}

fn sizes(n: u32, total: u32) -> [u64; 4] {
    let n = u64::from(n);
    let total = u64::from(total);
    [8 * (total + n), 16 * (total - n), 16 * n.div_ceil(128), 48]
}

pub(super) fn bytes(dims: [u32; 3]) -> u64 {
    let (levels, total) = hierarchy(dims);
    sizes(dims.into_iter().product(), total)
        .into_iter()
        .sum::<u64>()
        + levels.len() as u64 * 48
}

impl Mgpcg {
    pub(super) fn new(
        ctx: &GpuContext,
        grid: &GridBuffers,
        dims: [u32; 3],
        mixed: bool,
    ) -> FluidResult<Self> {
        let device = &ctx.device;
        let (geometry, total) = hierarchy(dims);
        let n = dims.into_iter().product::<u32>();
        let [work, graph, sums, state] = sizes(n, total);
        let alloc = |label: &str, size| {
            create_buffer(
                device,
                label,
                size,
                wgpu::BufferUsages::STORAGE,
                ctx.summary.max_storage_buffer_binding_size,
            )
        };
        let work = alloc("PCG vectors", work)?;
        let graph = alloc("Galerkin coarse rows", graph)?;
        let sums = alloc("PCG partial reductions", sums)?;
        let state = alloc("PCG scalars", state)?;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MGPCG"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        });
        let mut levels = Vec::new();
        for (index, &fine) in geometry.iter().enumerate() {
            let next = geometry.get(index + 1).copied().unwrap_or_default();
            let params = [fine, next, [n, total, u32::from(mixed), n.div_ceil(128)]];
            let uniform = create_buffer(
                device,
                "MGPCG level",
                48,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                ctx.summary.max_buffer_size,
            )?;
            ctx.queue.write_buffer(&uniform, 0, bytes_of(&params));
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("MGPCG level"),
                layout: &layout,
                entries: &[
                    ranged_binding(0, &uniform, 0, 48),
                    ranged_binding(1, &grid.fixed, 0, u64::from(n) * 16),
                    storage_binding(2, &grid.pressure),
                    storage_binding(3, &work),
                    storage_binding(4, &graph),
                    storage_binding(5, &sums),
                    storage_binding(6, &state),
                ],
            });
            levels.push(Level {
                bind,
                groups: flat_groups(fine[0] * fine[1] * fine[2], 128),
            });
        }
        let shader = compile_module(ctx, "mgpcg", crate::shaders::MGPCG)?;
        let pipeline = pipeline_layout(device, "MGPCG", &layout);
        let make = |entry: &str| build_pipeline(device, entry, &pipeline, &shader, entry);
        Ok(Self {
            levels,
            coarsen: make("coarsen")?,
            residual: make("residual")?,
            compatibility: make("compatibility")?,
            balance: make("balance")?,
            red: make("red")?,
            black: make("black")?,
            restrict: make("restrict_residual")?,
            prolong: make("prolong")?,
            dot_rz: make("dot_rz")?,
            beta: make("beta")?,
            direction: make("direction")?,
            apply_matrix: make("apply_matrix")?,
            alpha: make("alpha")?,
            update: make("update")?,
            read_gauge: make("read_gauge")?,
            pin_gauge: make("pin_gauge")?,
        })
    }

    pub(super) fn solve(&self, pass: &mut wgpu::ComputePass<'_>, iterations: u32) {
        let mut run = |kernel: &wgpu::ComputePipeline, l: usize, (x, y, z)| {
            pass.set_pipeline(kernel);
            pass.set_bind_group(0, &self.levels[l].bind, &[]);
            pass.dispatch_workgroups(x, y, z);
        };
        let groups = |l: usize| self.levels[l].groups;
        let last = self.levels.len() - 1;
        let single = (1, 1, 1);
        for l in 0..last {
            run(&self.coarsen, l, groups(l + 1));
        }
        run(&self.residual, 0, groups(0));
        run(&self.compatibility, 0, single);
        run(&self.balance, 0, groups(0));
        for _ in 0..iterations {
            // Reverse the smoothing order on ascent: PCG requires a
            // symmetric preconditioner. Restriction also clears coarse z.
            for l in 0..last {
                run(&self.red, l, groups(l));
                run(&self.black, l, groups(l));
                run(&self.restrict, l, groups(l + 1));
            }
            for _ in 0..3 {
                run(&self.red, last, groups(last));
                run(&self.black, last, groups(last));
            }
            run(&self.red, last, groups(last));
            for l in (0..last).rev() {
                run(&self.prolong, l, groups(l));
                run(&self.black, l, groups(l));
                run(&self.red, l, groups(l));
            }
            run(&self.dot_rz, 0, groups(0));
            run(&self.beta, 0, single);
            run(&self.direction, 0, groups(0));
            run(&self.apply_matrix, 0, groups(0));
            run(&self.alpha, 0, single);
            run(&self.update, 0, groups(0));
        }
        run(&self.read_gauge, 0, single);
        run(&self.pin_gauge, 0, groups(0));
    }
}
