//! A grid owns the deep interior, particles own the free surface and
//! the four-cell collar of solid boundaries. Rebalance at frame boundaries;
//! the matched MAC projection and conservative grid advection run every CFL step.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BandStats {
    pub retired: u32,
    pub reseeded: u32,
    pub refined: u32,
    pub grid_cells: u32,
    pub grid_volume_m3: f64,
    pub particle_volume_m3: f64,
    pub deferred_seeds: u32,
    pub deferred_splits: u32,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Params {
    dims: [u32; 4],
    origin: [f32; 4],
    step: [f32; 4],
}

pub(super) const STATS_BYTES: u64 = 64;
pub(super) struct Band {
    params: wgpu::Buffer,
    pub allocated_bytes: u64,
    pub cells: wgpu::Buffer,
    pub stats: wgpu::Buffer,
    bind: wgpu::BindGroup,
    couple: wgpu::ComputePipeline,
    transport: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    commit: wgpu::ComputePipeline,
    even: wgpu::ComputePipeline,
    odd: wgpu::ComputePipeline,
    merge: wgpu::ComputePipeline,
    classify: wgpu::ComputePipeline,
    scan: wgpu::ComputePipeline,
    rank: wgpu::ComputePipeline,
    pack: wgpu::ComputePipeline,
    seed: wgpu::ComputePipeline,
    count: u32,
}

pub(super) fn bytes(n: u64, cap: u64) -> u64 {
    n.saturating_mul(16)
        .saturating_add(cap.saturating_mul(8))
        .saturating_add(n.max(cap).div_ceil(128).saturating_mul(16))
        .saturating_add(STATS_BYTES)
        .saturating_add(size_of::<Params>() as u64)
}

impl Band {
    pub(super) fn new(
        ctx: &GpuContext,
        grid: &GridBuffers,
        particles: &wgpu::Buffer,
        count: u32,
        cap: u32,
        mixed: bool,
    ) -> FluidResult<Self> {
        let device = &ctx.device;
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let make = |label, size, usage| {
            create_buffer(device, label, size, usage, device.limits().max_buffer_size)
        };
        let cells = make(
            "band cell volumes",
            u64::from(count).saturating_mul(16),
            storage,
        )?;
        let slots = make(
            "band slot ranks",
            u64::from(cap).saturating_mul(8),
            storage,
        )?;
        let prefix = make(
            "band block counts",
            u64::from(count.max(cap).div_ceil(128)).saturating_mul(16),
            storage,
        )?;
        let stats = make("band stats", STATS_BYTES, storage)?;
        let params = make(
            "band params",
            size_of::<Params>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("liquid band layout"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, false),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("liquid band"),
            layout: &layout,
            entries: &[
                ranged_binding(0, &params, 0, params.size()),
                storage_binding(1, particles),
                storage_binding(2, &grid.vel),
                storage_binding(3, &grid.fixed),
                storage_binding(4, &grid.obs_sdf),
                storage_binding(5, &cells),
                storage_binding(6, &prefix),
                storage_binding(7, &slots),
                storage_binding(8, &stats),
            ],
        });
        let module = compile_module(ctx, "narrow_band", crate::shaders::NARROW_BAND)?;
        let pipeline = pipeline_layout(device, "liquid band", &layout);
        let build = |name| build_pipeline(device, name, &pipeline, &module, name);
        Ok(Self {
            allocated_bytes: cells.size()
                + slots.size()
                + prefix.size()
                + stats.size()
                + params.size(),
            cells,
            stats,
            params,
            bind,
            count,
            couple: specialized(
                device,
                "couple_grid",
                &pipeline,
                &module,
                "couple_grid",
                &[("PHASES", f64::from(mixed))],
            )?,
            commit: build("commit_transport")?,
            transport: build("transport_grid")?,
            finish: build("finish_transport")?,
            even: build("depth_even")?,
            odd: build("depth_odd")?,
            merge: build("merge_candidates")?,
            classify: build("classify_markers")?,
            scan: build("scan_counts")?,
            rank: build("rank_markers")?,
            pack: build("pack_markers")?,
            seed: build("seed_band")?,
        })
    }

    pub(super) fn prepare(&self, solver: &GpuLiquidSolver, dt: f32) {
        let [x, y, z] = solver.dims;
        let [a, b, c] = solver.domain.domain_min;
        let dx = solver.dx;
        let params = Params {
            dims: [x, y, z, solver.particle_count],
            origin: [a, b, c, dx],
            step: [
                dt / dx,
                solver.liquid.rest_density * dx.powi(3),
                solver.liquid.surface_particles_per_cell as f32,
                solver.domain.max_speed,
            ],
        };
        solver
            .queue()
            .write_buffer(&self.params, 0, bytes_of(&params));
    }
    pub(super) fn couple(&self, pass: &mut wgpu::ComputePass<'_>) {
        dispatch(
            pass,
            "liquid grid interior",
            &self.couple,
            &self.bind,
            flat_groups(self.count, 128),
        );
    }
    pub(super) fn advect(&self, pass: &mut wgpu::ComputePass<'_>, last: bool) {
        let cells = flat_groups(self.count, 128);
        dispatch(
            pass,
            "interior face flux",
            &self.transport,
            &self.bind,
            cells,
        );
        dispatch(
            pass,
            "interior volume",
            if last { &self.finish } else { &self.commit },
            &self.bind,
            cells,
        );
    }
    pub(super) fn rebalance(&self, pass: &mut wgpu::ComputePass<'_>, n: u32) {
        let cells = flat_groups(self.count, 128);
        for _ in 0..2 {
            dispatch(pass, "surface distance", &self.even, &self.bind, cells);
            dispatch(pass, "surface distance", &self.odd, &self.bind, cells);
        }
        let combined = flat_groups(self.count.max(n), 128);
        dispatch(
            pass,
            "merge candidates",
            &self.merge,
            &self.bind,
            flat_groups(n, 128),
        );
        dispatch(
            pass,
            "band classification",
            &self.classify,
            &self.bind,
            combined,
        );
        dispatch(pass, "band budget", &self.scan, &self.bind, (1, 1, 1));
        dispatch(pass, "band ranks", &self.rank, &self.bind, combined);
        dispatch(
            pass,
            "compact markers",
            &self.pack,
            &self.bind,
            flat_groups(n, 128),
        );
        dispatch(pass, "surface resampling", &self.seed, &self.bind, combined);
    }
}

impl BandStats {
    pub(super) fn read(s: [u32; 16], dx: f32) -> (u32, Self) {
        let volume = |i: usize| {
            ((u64::from(s[i + 1]) << 32) | u64::from(s[i])) as f64 * f64::from(dx).powi(3) / 196608.
        };
        (
            s[0] + s[1] + s[2],
            Self {
                retired: s[3],
                reseeded: s[1],
                refined: s[2],
                grid_cells: s[10],
                grid_volume_m3: volume(6),
                particle_volume_m3: volume(8),
                deferred_seeds: s[4] - s[1],
                deferred_splits: s[5] - s[2],
            },
        )
    }
}
