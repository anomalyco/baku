//! Precipitation dispatch and receiver orchestration. Only export maps streaks.
use super::{RainConfig, RainFrame, Streak, params::Params};
use crate::{
    FluidError, FluidResult,
    capillary::{entry, storage},
    gpu_context::GpuContext,
    shallow_water::ShallowWaterSolver,
    thin_film::ThinFilmSolver,
};
use std::{sync::Arc, time::Instant};
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline};

/// Opt-in pass times (BA_RAIN_TIMINGS=1) and the wall time of the last export.
#[derive(Default, Debug, Clone, Copy)]
pub struct RainTiming {
    pub gpu_ms: Option<[f64; 5]>,
    pub simulation_ms: f64,
    pub export_ms: f64,
    pub impacts: u32,
}

struct Clock {
    queries: wgpu::QuerySet,
    ticks: Buffer,
}

impl Clock {
    fn new(ctx: &GpuContext) -> Option<Self> {
        if !ctx
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return None;
        }
        let label = Some("rain timing");
        let queries = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label,
            ty: wgpu::QueryType::Timestamp,
            count: 10,
        });
        let ticks = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label,
            size: 80,
            usage: Usage::QUERY_RESOLVE | Usage::COPY_SRC,
            mapped_at_creation: false,
        });
        Some(Self { queries, ticks })
    }

    fn pass(&self, index: u32) -> wgpu::ComputePassDescriptor<'_> {
        wgpu::ComputePassDescriptor {
            label: Some("rain"),
            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                query_set: &self.queries,
                beginning_of_pass_write_index: Some(index * 2),
                end_of_pass_write_index: Some(index * 2 + 1),
            }),
        }
    }

    fn read(&self, ctx: &GpuContext, water: bool) -> FluidResult<[f64; 5]> {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.resolve_query_set(&self.queries, 0..if water { 10 } else { 6 }, &self.ticks, 0);
        ctx.queue.submit(Some(enc.finish()));
        let t = ctx.read_buffer_typed::<u64>(&self.ticks, 10)?;
        let factor = f64::from(ctx.queue.get_timestamp_period()) * 1e-6;
        Ok(std::array::from_fn(|i| {
            t[2 * i + 1].saturating_sub(t[2 * i]) as f64 * factor
        }))
    }
}

pub struct PrecipitationField {
    ctx: Arc<GpuContext>,
    config: RainConfig,
    params: Params,
    uniform: Buffer,
    group: wgpu::BindGroup,
    kernels: [ComputePipeline; 3],
    output: Buffer,
    deposits: Buffer,
    totals: Buffer,
    water: Option<ShallowWaterSolver>,
    film: Option<ThinFilmSolver>,
    last: u32,
    clock: Option<Clock>,
    pub timing: RainTiming,
}

impl PrecipitationField {
    pub fn new(config: RainConfig) -> FluidResult<Self> {
        config.validate()?;
        let ctx = GpuContext::acquire()?;
        let device = &ctx.device;
        let water = config
            .shallow_water
            .clone()
            .map(|c| ShallowWaterSolver::new(ctx.clone(), c))
            .transpose()?;
        let film = config
            .thin_film
            .clone()
            .map(|c| ThinFilmSolver::new(ctx.clone(), c))
            .transpose()?;
        let params = Params::new(&config);
        let buf = |name: &str, size: u64, usage: Usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let uniform = buf(
            "rain parameters",
            size_of::<Params>() as u64,
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let mut roofs = vec![[0.; 8]; config.canopies.len().max(1)];
        for (row, canopy) in roofs.iter_mut().zip(&config.canopies) {
            row[..2].copy_from_slice(&canopy.min);
            row[2..4].copy_from_slice(&canopy.max);
            row[4] = canopy.height;
        }
        let canopy = buf(
            "rain canopy",
            roofs.len() as u64 * 32,
            Usage::STORAGE | Usage::COPY_DST,
        );
        ctx.queue
            .write_buffer(&canopy, 0, bytemuck::cast_slice(&roofs));
        let n = u64::from(config.drops);
        let [x, y, u, v] = params.dims;
        let scratch = buf(
            "rain active lanes",
            5 * n * size_of::<Streak>() as u64,
            Usage::STORAGE,
        );
        let output = buf(
            "rain shutter exposures",
            5 * n * size_of::<Streak>() as u64,
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let deposits = buf(
            "rain fixed point impacts",
            u64::from(x * y + u * v) * 8,
            Usage::STORAGE | Usage::COPY_DST,
        );
        let totals = buf(
            "rain ranks and group offsets",
            4 * (2 + n + n.div_ceil(128)),
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        );
        let a = buf("rain empty water", 16, Usage::STORAGE);
        let b = buf("rain empty film", 16, Usage::STORAGE);

        let label = Some("rain");
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut settings = storage(0, true);
        settings.ty = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[
                settings,
                storage(1, true),
                storage(2, false),
                storage(3, false),
                storage(4, false),
                storage(5, false),
                storage(6, false),
                storage(7, false),
            ],
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout: &layout,
            entries: &[
                entry(0, &uniform),
                entry(1, &canopy),
                entry(2, &scratch),
                entry(3, &output),
                entry(4, &deposits),
                entry(
                    5,
                    water.as_ref().map_or(&a, ShallowWaterSolver::rain_forcing),
                ),
                entry(6, film.as_ref().map_or(&b, ThinFilmSolver::rain_forcing)),
                entry(7, &totals),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = ctx.create_shader("precipitation", crate::shaders::PRECIPITATION);
        let kernels = ["emit", "prefix", "resolve"].map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(FluidError::GpuExecution(format!("precipitation: {err}")));
        }
        let clock = Clock::new(&ctx);
        Ok(Self {
            ctx,
            config,
            params,
            uniform,
            group,
            kernels,
            output,
            deposits,
            totals,
            water,
            film,
            last: 0,
            clock,
            timing: RainTiming::default(),
        })
    }

    fn simulate(&mut self, frame: u32) -> FluidResult<()> {
        self.params.counts[2] = frame;
        self.ctx
            .queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.params));
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.deposits, 0, None);
        enc.clear_buffer(&self.totals, 0, Some(8));
        let [x, y, u, v] = self.params.dims;
        for (i, items) in [self.config.drops, 1, self.config.drops.max(x * y + u * v)]
            .into_iter()
            .enumerate()
        {
            let desc = self
                .clock
                .as_ref()
                .map(|c| c.pass(i as u32))
                .unwrap_or_default();
            let mut pass = enc.begin_compute_pass(&desc);
            pass.set_pipeline(&self.kernels[i]);
            pass.set_bind_group(0, &self.group, &[]);
            // Sheet grids may span more than one dispatch row. Stream
            // and prefix passes are bounded to 1954 and one group.
            crate::capillary::dispatch_sheet(&mut pass, items.div_ceil(128));
        }

        self.ctx.queue.submit(Some(enc.finish()));
        if let Some(w) = &mut self.water {
            w.step_rain(
                self.config.fps.recip(),
                self.clock.as_ref().map(|c| [c.pass(3), c.pass(4)]),
            )?;
        }
        if let Some(f) = &mut self.film {
            f.step_rain(self.config.fps.recip())?;
        }
        self.last = frame;
        Ok(())
    }

    /// Absolute, one-based sample. Replay only when there is a receiver.
    pub fn frame(&mut self, frame: u32) -> FluidResult<RainFrame> {
        self.frame_until(frame, || false)
    }

    pub(super) fn frame_until(
        &mut self,
        frame: u32,
        cancelled: impl Fn() -> bool,
    ) -> FluidResult<RainFrame> {
        if !(1..=1_048_574).contains(&frame) {
            return Err(FluidError::InvalidConfig(
                "rain frames must be in 1..=1048574".into(),
            ));
        }
        let start = Instant::now();
        if self.water.is_some() || self.film.is_some() {
            if frame < self.last {
                *self = Self::new(self.config.clone())?;
            }
            for f in self.last + 1..=frame {
                if cancelled() {
                    return Err(FluidError::Cancelled);
                }
                self.simulate(f)?;
            }
        } else {
            self.simulate(frame)?;
        }
        let simulation_ms = start.elapsed().as_secs_f64() * 1000.;
        let export = Instant::now();
        let counts = self.ctx.read_buffer_typed::<u32>(&self.totals, 2)?;
        let impacts = counts[0];
        let count = counts[1];
        if count > 5 * self.config.drops {
            return Err(FluidError::GpuExecution(
                "rain prefix exceeded stream capacity".into(),
            ));
        }
        let streaks = self
            .ctx
            .read_buffer_typed::<Streak>(&self.output, count as usize)?;
        let water = self
            .water
            .as_ref()
            .map(ShallowWaterSolver::render_state)
            .transpose()?
            .unwrap_or_default();
        let film = self
            .film
            .as_ref()
            .map(ThinFilmSolver::render_state)
            .transpose()?
            .unwrap_or_default();
        let gpu_ms = self
            .clock
            .as_ref()
            .map(|clock| clock.read(&self.ctx, self.water.is_some()))
            .transpose()?;
        self.timing = RainTiming {
            simulation_ms,
            export_ms: export.elapsed().as_secs_f64() * 1000.,
            gpu_ms,
            impacts,
        };
        Ok(RainFrame {
            frame,
            streaks,
            water,
            film,
        })
    }
}
