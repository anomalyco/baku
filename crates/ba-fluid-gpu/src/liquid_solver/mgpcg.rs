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
    tail: usize,
    args: wgpu::Buffer,
    scheduler: wgpu::BindGroup,
    schedule: wgpu::ComputePipeline,
    coarse_cycle: wgpu::ComputePipeline,
    link: wgpu::ComputePipeline,
    source: wgpu::ComputePipeline,
    component_mode: wgpu::ComputePipeline,
    component_gauge: wgpu::ComputePipeline,
    linear: bool,
    beta_bind: wgpu::BindGroup,
    coarsen: wgpu::ComputePipeline,
    residual: wgpu::ComputePipeline,
    compatibility: wgpu::ComputePipeline,
    balance: wgpu::ComputePipeline,
    presmooth: wgpu::ComputePipeline,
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

fn sizes(n: u32, total: u32, tiles: u32) -> [u64; 4] {
    let n = u64::from(n);
    let total = u64::from(total);
    [
        8_u64.saturating_mul(total.saturating_add(n)),
        16_u64.saturating_mul(total.saturating_sub(n)),
        64_u64.saturating_mul(u64::from(tiles)),
        64,
    ]
}

pub(super) fn bytes(dims: [u32; 3]) -> u64 {
    let (levels, total) = hierarchy(dims);
    let n = dims.into_iter().product::<u32>();
    let tiles = dims.map(|x| x.div_ceil(8)).into_iter().product();
    sizes(n, total, tiles)
        .into_iter()
        .fold(0_u64, u64::saturating_add)
        .saturating_add((levels.len() as u64).saturating_mul(48))
        .saturating_add((12_u64).saturating_mul(u64::from(n)))
        .saturating_add(96)
}

impl Mgpcg {
    pub(super) fn new(
        ctx: &GpuContext,
        grid: &GridBuffers,
        dims: [u32; 3],
        mixed: bool,
        budget: u32,
    ) -> FluidResult<Self> {
        let device = &ctx.device;
        let (geometry, total) = hierarchy(dims);
        let n = dims.into_iter().product::<u32>();
        let tiles = dims.map(|x| x.div_ceil(8)).into_iter().product();
        let [work, graph, sums, state] = sizes(n, total, tiles);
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
        let links = alloc("PCG connected components", (12_u64).saturating_mul(u64::from(n)))?;
        let args = create_buffer(
            device,
            "PCG active dispatch",
            96,
            wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE,
            ctx.summary.max_buffer_size,
        )?;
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
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        });
        let mut levels = Vec::new();
        let mut uniforms = Vec::new();
        for (index, &fine) in geometry.iter().enumerate() {
            let next = geometry.get(index + 1).copied().unwrap_or_default();
            let params = [fine, next, [n, total, u32::from(mixed), index as u32]];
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
                    storage_binding(7, &grid.tiles),
                    storage_binding(8, &links),
                ],
            });
            uniforms.push(uniform);
            levels.push(Level {
                bind,
                groups: if index < 4 {
                    flat_groups(tiles * (512 >> (index * 3)), 128)
                } else {
                    flat_groups(fine[0] * fine[1] * fine[2], 128)
                },
            });
        }
        let shader = compile_module(ctx, "mgpcg", crate::shaders::MGPCG)?;
        let pipeline = pipeline_layout(device, "MGPCG", &layout);
        // Density jumps need the stronger transfer even at a low budget.
        let linear = mixed || budget > 16;
        let make = |entry: &str| {
            specialized(
                device,
                entry,
                &pipeline,
                &shader,
                entry,
                &[("LINEAR_TRANSFER", f64::from(linear))],
            )
        };
        let aux_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("PCG indirect scheduling"),
            entries: &[
                uniform_entry(0),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(9, false),
            ],
        });
        let aux = pipeline_layout(device, "PCG scheduling", &aux_layout);
        let scheduler = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("PCG indirect scheduling"),
            layout: &aux_layout,
            entries: &[
                ranged_binding(0, &uniforms[0], 0, 48),
                storage_binding(5, &sums),
                storage_binding(6, &state),
                storage_binding(7, &grid.tiles),
                storage_binding(9, &args),
            ],
        });
        let tail = geometry
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, d)| d[..3].iter().all(|&n| n <= 16))
            .unwrap()
            .0;
        Ok(Self {
            levels,
            tail,
            args,
            beta_bind: scheduler.clone(),
            scheduler,
            schedule: build_pipeline(device, "PCG compact tiles", &aux, &shader, "schedule")?,
            linear,
            coarse_cycle: make("coarse_cycle")?,
            link: make("link_components")?,
            source: make("component_source")?,
            component_mode: make("component_mode")?,
            component_gauge: make("component_gauge")?,
            coarsen: make("coarsen")?,
            residual: make("residual")?,
            compatibility: make("compatibility")?,
            balance: make("balance")?,
            presmooth: make("presmooth")?,
            red: make("red")?,
            black: make("black")?,
            restrict: make("restrict_residual")?,
            prolong: make("prolong")?,
            dot_rz: make("dot_rz")?,
            beta: specialized(
                device,
                "PCG relative tolerance",
                &aux,
                &shader,
                "beta",
                &[("RELATIVE_RHO", if linear { 1e-12 } else { 1e-6 })],
            )?,
            direction: make("direction")?,
            apply_matrix: make("apply_matrix")?,
            alpha: make("alpha")?,
            update: make("update")?,
            read_gauge: make("read_gauge")?,
            pin_gauge: make("pin_gauge")?,
        })
    }

    pub(super) fn solve(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        iterations: u32,
        reuse: bool,
        components: bool,
        timing: Option<&timing::Timing>,
    ) {
        let one = (1, 1, 1);
        dispatch(
            pass,
            "stable pressure worklist",
            &self.schedule,
            &self.scheduler,
            one,
        );
        let direct = |pass: &mut wgpu::ComputePass<'_>,
                      kernel: &wgpu::ComputePipeline,
                      l: usize,
                      (x, y, z)| {
            pass.set_pipeline(kernel);
            pass.set_bind_group(0, &self.levels[l].bind, &[]);
            pass.dispatch_workgroups(x, y, z);
        };
        let active = |pass: &mut wgpu::ComputePass<'_>,
                      kernel: &wgpu::ComputePipeline,
                      l: usize,
                      grid: usize| {
            if grid < 4 && self.levels[grid].groups.0 > 2048 {
                pass.set_pipeline(kernel);
                pass.set_bind_group(0, &self.levels[l].bind, &[]);
                pass.dispatch_workgroups_indirect(&self.args, 16 * grid as u64);
            } else {
                direct(pass, kernel, l, self.levels[grid].groups);
            }
        };
        if !reuse {
            for l in 0..self.levels.len() - 1 {
                direct(pass, &self.coarsen, l, self.levels[l + 1].groups);
            }
        }
        active(pass, &self.residual, 0, 0);
        if components {
            direct(pass, &self.component_mode, 0, one);
            active(pass, &self.link, 0, 0);
            active(pass, &self.source, 0, 0);
        } else {
            direct(pass, &self.compatibility, 0, one);
        }
        active(pass, &self.balance, 0, 0);
        if let Some(t) = timing {
            t.stamp(pass, "mg-setup");
        }
        for _ in 0..iterations {
            for l in 0..self.tail {
                active(pass, &self.presmooth, l, l);
                if self.linear {
                    active(pass, &self.red, l, l);
                    active(pass, &self.black, l, l);
                }
                active(pass, &self.restrict, l, l + 1);
            }
            if let Some(t) = timing {
                t.stamp(pass, "mg-descend");
            }
            pass.set_pipeline(&self.coarse_cycle);
            pass.set_bind_group(0, &self.levels[self.tail].bind, &[]);
            pass.dispatch_workgroups_indirect(&self.args, 80);
            if let Some(t) = timing {
                t.stamp(pass, "mg-coarse");
            }
            for l in (0..self.tail).rev() {
                active(pass, &self.prolong, l, l);
                if self.linear {
                    active(pass, &self.black, l, l);
                    active(pass, &self.red, l, l);
                }
                active(pass, &self.black, l, l);
                if l > 0 {
                    active(pass, &self.red, l, l);
                }
            }
            if let Some(t) = timing {
                t.stamp(pass, "mg-ascend");
            }
            active(pass, &self.dot_rz, 0, 0);
            pass.set_pipeline(&self.beta);
            pass.set_bind_group(0, &self.beta_bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            active(pass, &self.direction, 0, 0);
            active(pass, &self.apply_matrix, 0, 0);
            direct(pass, &self.alpha, 0, one);
            active(pass, &self.update, 0, 0);
            if let Some(t) = timing {
                t.stamp(pass, "mg-pcg");
            }
        }
        if components {
            pass.set_pipeline(&self.component_gauge);
            pass.set_bind_group(0, &self.levels[0].bind, &[]);
            pass.dispatch_workgroups_indirect(&self.args, 64);
        } else {
            direct(pass, &self.read_gauge, 0, one);
        }
        pass.set_pipeline(&self.pin_gauge);
        pass.set_bind_group(0, &self.levels[0].bind, &[]);
        pass.dispatch_workgroups_indirect(&self.args, 64);
    }
}
