use super::*;
use anyhow::Context;
use std::{sync::mpsc, time::Duration};
use wgpu::{Buffer, BufferUsages as Usage, util::DeviceExt};

struct Pass {
    kernel: usize,
    size: Size,
    group: wgpu::BindGroup,
    params: Buffer,
}

// Queue writes and submissions are ordered together. The intermediate surfaces
// are shared, but each outstanding copy needs its own host-visible buffer.
struct Pool {
    key: (Size, Size, Grade),
    inputs: [Buffer; 2],
    passes: Vec<Pass>,
    packed: Buffer,
    free: Vec<Buffer>,
}

pub struct Pending<'a> {
    gpu: &'a Gpu,
    size: Size,
    readback: Buffer,
    submission: wgpu::SubmissionIndex,
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        self.readback.unmap();
        if let Ok(mut pool) = self.gpu.pool.lock()
            && let Some(pool) = pool.as_mut()
        {
            pool.free.push(self.readback.clone());
            self.gpu.available.notify_all();
        }
    }
}

pub struct Gpu {
    available: std::sync::Condvar,
    pool: std::sync::Mutex<Option<Pool>>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub name: String,
    kernels: [wgpu::ComputePipeline; 5],
    clock: Option<(wgpu::QuerySet, Buffer)>,
}
pub struct Output {
    pub image: RgbImage,
    pub kernel_ms: Option<f64>,
}

fn buffer(d: &wgpu::Device, size: u64, usage: Usage) -> Buffer {
    d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage,
        mapped_at_creation: false,
    })
}
fn upload<T: bytemuck::Pod>(d: &wgpu::Device, data: &[T], usage: Usage) -> Buffer {
    d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(data),
        usage,
    })
}

impl Plan {
    pub fn check_budget(&self, cap: u64) -> Result<()> {
        let mid = area([self.dst[0], self.src[1]]);
        let src = area(self.src);
        let dst = area(self.dst);
        let levels: usize = self.levels.iter().copied().map(area).sum();
        let tables = (self.x.0.len() + self.y.0.len()) * 8
            + if self.grade.look.is_some() {
                65 * 65 * 65 * 16
            } else {
                16
            };
        // Includes wgpu upload staging, both pyramid directions and uniforms.
        let bytes = (6 * src + mid + dst + 2 * levels) * 16 + dst * 12 + tables * 2 + 16384;
        ensure!(bytes as u64 <= cap, "compositor GPU memory budget exceeded");
        Ok(())
    }
}

impl Gpu {
    pub fn new() -> Result<Self> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
        #[cfg(windows)]
        if let Some(c) = wgpu::Dx12Compiler::from_env() {
            desc.backend_options.dx12.shader_compiler = c;
        }
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))?;
        let info = adapter.get_info();
        ensure!(info.device_type != wgpu::DeviceType::Cpu, "software GPU");
        let features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_features: features,
                ..Default::default()
            }))?;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("edit compositor"),
            source: wgpu::ShaderSource::Wgsl(include_str!("compose.wgsl").into()),
        });
        let kernels = ["horizontal", "vertical", "down", "up", "finish"].map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                module: &module,
                layout: None,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            anyhow::bail!("{e}");
        }
        let clock = (!features.is_empty()).then(|| {
            (
                device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: None,
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                }),
                buffer(&device, 256, Usage::QUERY_RESOLVE | Usage::COPY_SRC),
            )
        });
        Ok(Self {
            available: Default::default(),
            pool: Default::default(),
            device,
            queue,
            name: format!("{} ({})", info.name, info.backend),
            kernels,
            clock,
        })
    }

    fn allocate(&self, plan: &Plan) -> Result<Pool> {
        let d = &self.device;
        let [w, h] = plan.dst;
        let [_, sh] = plan.src;
        let limit = d.limits().max_storage_buffer_binding_size;
        ensure!(
            [plan.src, plan.dst, [w, sh]]
                .into_iter()
                .all(|s| area(s) as u64 * 16 <= limit),
            "compositor exceeds binding limits"
        );
        let mut passes = Vec::new();
        let pixels = |s| buffer(d, area(s) as u64 * 16, Usage::STORAGE);
        let [a, b] = [(); 2].map(|_| {
            buffer(
                d,
                area(plan.src) as u64 * 16,
                Usage::STORAGE | Usage::COPY_DST,
            )
        });
        let mid = pixels([w, sh]);
        let base = pixels([w, h]);
        let bytes = area(plan.dst) as u64 * 4;
        let packed = buffer(d, bytes, Usage::STORAGE | Usage::COPY_SRC);
        let readback = (0..2)
            .map(|_| {
                buffer(
                    d,
                    bytes.next_multiple_of(8) + 16,
                    Usage::MAP_READ | Usage::COPY_DST,
                )
            })
            .collect();
        let mut dispatch = |k: usize, params: Params, s: Size, bindings: &[(u32, &Buffer)]| {
            let cfg = upload(d, &[params], Usage::UNIFORM | Usage::COPY_DST);
            let pipeline = &self.kernels[k];
            let entries: Vec<_> = std::iter::once(&(0, &cfg))
                .chain(bindings)
                .map(|&(binding, b)| wgpu::BindGroupEntry {
                    binding,
                    resource: b.as_entire_binding(),
                })
                .collect();
            let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            passes.push(Pass {
                kernel: k,
                size: s,
                group,
                params: cfg,
            });
        };
        let mut p = plan.params(Blend::Single);
        dispatch(
            0,
            p,
            [w, sh],
            &[
                (1, &a),
                (2, &b),
                (3, &mid),
                (4, &upload(d, &plan.x.0, Usage::STORAGE)),
            ],
        );
        dispatch(
            1,
            p,
            [w, h],
            &[
                (1, &mid),
                (3, &base),
                (4, &upload(d, &plan.y.0, Usage::STORAGE)),
            ],
        );
        let mut pyramid = vec![base.clone()];
        let mut s = [w, h];
        for &level in &plan.levels {
            let next = pixels(level);
            p.size = [s[0], s[1], level[0], level[1]];
            dispatch(2, p, level, &[(1, pyramid.last().unwrap()), (3, &next)]);
            pyramid.push(next);
            p.lift[3] = 0.;
            s = level;
        }
        let mut glow = pyramid.pop().unwrap();
        while pyramid.len() > 1 {
            let fine = pyramid.pop().unwrap();
            let level = plan.levels[pyramid.len() - 1];
            let next = pixels(level);
            p.size = [s[0], s[1], level[0], level[1]];
            dispatch(3, p, level, &[(1, &fine), (2, &glow), (3, &next)]);
            glow = next;
            s = level;
        }
        p.size = [s[0], s[1], w, h];
        let table = upload(d, view::lut(plan.grade.look), Usage::STORAGE);
        dispatch(
            4,
            p,
            [w, h],
            &[(1, &base), (2, &glow), (5, &packed), (6, &table)],
        );
        Ok(Pool {
            key: (plan.src, plan.dst, plan.grade),
            inputs: [a, b],
            passes,
            packed,
            free: readback,
        })
    }

    /// Two slots permit the next upload and dispatch before the previous
    /// readback is consumed. A resolution/grade change requires draining both.
    pub fn submit(&self, plan: &Plan, f: &Frame<'_>, cap: u64) -> Result<Pending<'_>> {
        self.enqueue(plan, f, cap, false)
    }

    // Export may have more decode workers than slots. Queue pressure must
    // not pick a different rounding path for the same plate on each run.
    // Only the internal callers have a separate consumer or finish immediately;
    // public submit remains nonblocking when a caller owns both tickets.
    pub(super) fn enqueue(
        &self,
        plan: &Plan,
        f: &Frame<'_>,
        cap: u64,
        wait: bool,
    ) -> Result<Pending<'_>> {
        plan.validate(f)?;
        plan.check_budget(cap)?;
        let unavailable = |_| anyhow::anyhow!("compositor unavailable");
        let mut guard = self.pool.lock().map_err(unavailable)?;
        let key = (plan.src, plan.dst, plan.grade);
        if wait {
            guard = self
                .available
                .wait_while(guard, |pool| {
                    pool.as_ref()
                        .is_some_and(|p| p.free.is_empty() || (p.key != key && p.free.len() != 2))
                })
                .map_err(unavailable)?;
        }
        if guard.as_ref().is_none_or(|p| p.key != key) {
            ensure!(
                guard.as_ref().is_none_or(|p| p.free.len() == 2),
                "compositor busy"
            );
            *guard = None;
            *guard = Some(self.allocate(plan)?);
        }
        let pool = guard.as_mut().unwrap();
        let readback = pool.free.pop().context("compositor busy")?;
        self.queue
            .write_buffer(&pool.inputs[0], 0, bytemuck::cast_slice(f.a));
        if !matches!(f.blend, Blend::Single) {
            self.queue
                .write_buffer(&pool.inputs[1], 0, bytemuck::cast_slice(f.b));
        }
        self.queue.write_buffer(
            &pool.passes[0].params,
            16,
            bytemuck::bytes_of(&f.blend.weights()),
        );
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for step in &pool.passes {
            let k = step.kernel;
            let s = step.size;
            let mut pass =
                encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: self.clock.as_ref().filter(|_| k == 0 || k == 4).map(
                        |(q, _)| wgpu::ComputePassTimestampWrites {
                            query_set: q,
                            beginning_of_pass_write_index: (k == 0).then_some(0),
                            end_of_pass_write_index: (k == 4).then_some(1),
                        },
                    ),
                });
            pass.set_pipeline(&self.kernels[k]);
            pass.set_bind_group(0, &step.group, &[]);
            pass.dispatch_workgroups(s[0].div_ceil(16), s[1].div_ceil(8), 1);
        }
        let bytes = area(plan.dst) as u64 * 4;
        encoder.copy_buffer_to_buffer(&pool.packed, 0, &readback, 0, bytes);
        let offset = bytes.next_multiple_of(8);
        if let Some((q, b)) = &self.clock {
            encoder.resolve_query_set(q, 0..2, b, 0);
            encoder.copy_buffer_to_buffer(b, 0, &readback, offset, 16);
        }
        let submission = self.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        Ok(Pending {
            gpu: self,
            size: plan.dst,
            readback,
            submission,
            rx,
        })
    }
    pub fn render(&self, plan: &Plan, f: &Frame<'_>, cap: u64) -> Result<Output> {
        self.submit(plan, f, cap)?.finish()
    }
}

impl Pending<'_> {
    pub fn finish(self) -> Result<Output> {
        let [w, h] = self.size;
        let bytes = area(self.size) * 4;
        let offset = bytes.next_multiple_of(8);
        self.gpu.device.poll(wgpu::PollType::Wait {
            submission_index: Some(self.submission.clone()),
            timeout: Some(Duration::from_secs(60)),
        })?;
        self.rx.recv_timeout(Duration::from_secs(5))??;
        let mapped = self.readback.slice(..).get_mapped_range()?;
        let kernel_ms = self.gpu.clock.as_ref().and_then(|_| {
            let times: &[u64] = bytemuck::cast_slice(&mapped[offset..]);
            times[1]
                .checked_sub(times[0])
                .map(|t| t as f64 * self.gpu.queue.get_timestamp_period() as f64 * 1e-6)
        });
        let mut image = RgbImage::new(w, h);
        for (out, px) in image
            .as_mut()
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(mapped[..bytes].as_chunks::<4>().0)
        {
            out.copy_from_slice(&px[..3]);
        }
        Ok(Output { image, kernel_ms })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires native wgpu hardware"]
    fn concurrent_export_workers_share_two_slots() -> Result<()> {
        let gpu = Gpu::new()?;
        let plans = [
            Plan::new([13, 7], [25, 9], Grade::default())?,
            Plan::new([13, 7], [7, 3], Grade::default())?,
        ];
        let frame = Frame {
            a: &[[0.18, 0.04, 0.01, 1.]; 91],
            b: &[],
            blend: Blend::Single,
        };
        let gate = std::sync::Barrier::new(6);
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..6)
                .map(|i| {
                    let plan = &plans[i % 2];
                    let (gpu, frame, gate) = (&gpu, &frame, &gate);
                    scope.spawn(move || -> Result<()> {
                        gate.wait();
                        let first = gpu.enqueue(plan, frame, 1 << 20, true)?.finish()?.image;
                        let second = gpu.enqueue(plan, frame, 1 << 20, true)?.finish()?.image;
                        assert_eq!(first, second);
                        assert_eq!([first.width(), first.height()], plan.dst);
                        Ok(())
                    })
                })
                .collect();
            for job in jobs {
                job.join().unwrap()?;
            }
            Ok(())
        })
    }
}
