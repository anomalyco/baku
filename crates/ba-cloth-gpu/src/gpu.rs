use crate::{Face, Point, Result, Settings, Topology, faces, points};
use ba_fluid_gpu::gpu_context::GpuContext;
use bytemuck::{Pod, Zeroable, cast_slice};
use glam::Vec3;
use std::sync::Arc;
use wgpu::{BufferUsages as Usage, util::DeviceExt};

type V = [f32; 4];
fn pack(p: Point, w: f32) -> V {
    [p[0], p[1], p[2], w]
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Step {
    gravity: V,
    wind: V,
    air: V,
    distances: V,
    time: V,
    counts: [u32; 4],
    batch: [u32; 4],
}
const SHADER: &str = include_str!("cloth.wgsl");
pub struct Solver {
    context: Arc<GpuContext>,
    topology: Topology,
    settings: Settings,
    faces: Vec<Face>,
    motion: Vec<[V; 2]>,
    particles: wgpu::Buffer,
    animation: wgpu::Buffer,
    uniform: wgpu::Buffer,
    grid: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    pipelines: [wgpu::ComputePipeline; 6],
    buckets: u32,
    stride: usize,
    pub bytes: u64,
}

impl Solver {
    pub fn new(
        topology: Topology,
        settings: Settings,
        body: &[Point],
        triangles: &[Face],
    ) -> Result<Self> {
        settings.validate()?;
        if body.len() > 2_000_000 || triangles.len() > 4_000_000 {
            return Err("collider too large".into());
        }
        points(body, body.len())?;
        faces(triangles, body.len())?;
        let n = topology.rest.len();
        let m = triangles.len();
        let buckets = (n.max(m) * 2).next_power_of_two();
        let grid_words = 2 * buckets + n + 8 * m;
        let steps = settings.substeps as usize
            * (1 + settings.iterations as usize * topology.batches.len());
        let sizes = [
            n * 48,
            topology.constraints.len() * 32,
            (n + body.len()) * 32,
            topology.incident.len() * 4,
            m.max(1) * 16,
            grid_words * 4,
            n * 16,
        ];
        let budget = u64::from(settings.budget_mb.min(2048)) << 20;
        let required =
            |stride: usize| (sizes.iter().sum::<usize>() + steps * stride + sizes[0]) as u64;
        if required(256) > budget {
            return Err("cloth VRAM budget exceeded".into());
        }
        let context = GpuContext::acquire().map_err(|e| e.to_string())?;
        let device = &context.device;
        let limit = device.limits();
        let stride =
            size_of::<Step>().next_multiple_of(limit.min_uniform_buffer_offset_alignment as usize);
        let bytes = required(stride);
        if bytes > budget
            || limit.max_storage_buffers_per_shader_stage < 7
            || sizes.iter().any(|&s| {
                s as u64
                    > limit
                        .max_storage_buffer_binding_size
                        .min(limit.max_buffer_size)
            })
            || (steps * stride) as u64 > limit.max_buffer_size
        {
            return Err("cloth allocation exceeds GPU limits".into());
        }
        let particles: Vec<_> = topology
            .rest
            .iter()
            .enumerate()
            .map(|(i, &p)| [pack(p, topology.inv[i]), pack(p, 0.), [0.; 4]])
            .collect();
        let motion: Vec<_> = topology
            .rest
            .iter()
            .chain(body)
            .enumerate()
            .map(|(i, &p)| [pack(p, topology.pins.get(i).copied().unwrap_or(0.)); 2])
            .collect();
        let mut indices: Vec<_> = triangles.iter().map(|&[a, b, c]| [a, b, c, 0]).collect();
        if indices.is_empty() {
            indices.push([0; 4])
        }
        let init = |label, contents| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
            })
        };
        let particles = init("cloth vertices", cast_slice(&particles));
        let rules = init("cloth constraints", cast_slice(&topology.constraints));
        let animation = init("cloth motion", cast_slice(&motion));
        let incident = init("one ring", cast_slice(&topology.incident));
        let collider = init("body triangles", cast_slice(&indices));
        let alloc = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cloth scratch"),
                size: size as u64,
                usage: usage | Usage::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let grid = alloc(sizes[5], Usage::STORAGE);
        let snap = alloc(sizes[6], Usage::STORAGE);
        let uniform = alloc(steps * stride, Usage::UNIFORM);
        let buffers = [
            &uniform, &particles, &rules, &animation, &incident, &collider, &grid, &snap,
        ];
        let layout_entries: [_; 8] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if i == 0 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage {
                        read_only: (3..=5).contains(&i),
                    }
                },
                has_dynamic_offset: i == 0,
                min_binding_size: None,
            },
            count: None,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloth"),
            entries: &layout_entries,
        });
        let entries: [_; 8] = std::array::from_fn(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: if i == 0 {
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform,
                    offset: 0,
                    size: wgpu::BufferSize::new(size_of::<Step>() as u64),
                })
            } else {
                buffers[i].as_entire_binding()
            },
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloth"),
            layout: &bgl,
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cloth"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let shader = context.create_shader("cloth", SHADER);
        let pipelines = [
            "freeze",
            "predict",
            "distance_rule",
            "hinge",
            "scatter",
            "resolve",
        ]
        .map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        Ok(Self {
            context,
            topology,
            settings,
            faces: triangles.to_vec(),
            motion,
            particles,
            animation,
            uniform,
            grid,
            bindings,
            pipelines,
            buckets: buckets as u32,
            stride,
            bytes,
        })
    }
    pub fn adapter(&self) -> String {
        format!(
            "{} ({})",
            self.context.summary.name, self.context.summary.backend
        )
    }

    /// Advance one frame. Pin and body endpoints are interpolated in world
    /// space. No per-color host synchronization or intermediate readback.
    pub fn advance(&mut self, targets: &[Point], body: &[Point]) -> Result<Vec<Point>> {
        let n = self.topology.rest.len();
        let s = self.settings;
        let f = self.topology.fabric;
        points(targets, n)?;
        points(body, self.motion.len() - n)?;
        let mut travel = 0f32;
        for (i, (pair, &p)) in self
            .motion
            .iter_mut()
            .zip(targets.iter().chain(body))
            .enumerate()
        {
            pair[0] = pair[1];
            if i >= n {
                travel = travel.max(Vec3::from_slice(&pair[0]).distance(p.into()));
            }
            pair[1] = pack(p, pair[0][3]);
        }
        // Linear interpolation cannot exceed either endpoint's max span.
        let mut span = 0f32;
        for face in &self.faces {
            for k in [0, 1] {
                let [a, b, c] = face.map(|i| Vec3::from_slice(&self.motion[n + i as usize][k]));
                span = span.max((a.max(b).max(c) - a.min(b).min(c)).max_element());
            }
        }
        let steps = s.substeps as f32;
        let dt = 1. / (s.fps * steps);
        let band = s.thickness * 2. + travel / steps;
        let pitch = 1.001 * (span + 2. * band);
        let q = &self.context.queue;
        q.write_buffer(&self.animation, 0, cast_slice(&self.motion));
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&Default::default());
        let mut params = vec![0u8; self.uniform.size() as usize];
        let mut cursor = 0;
        let mut push = |step: &Step| {
            let offset = cursor;
            params[offset..offset + size_of::<Step>()].copy_from_slice(bytemuck::bytes_of(step));
            cursor += self.stride;
            offset as u32
        };
        let count = n as u32;
        let bodies = self.faces.len() as u32;
        for k in 0..s.substeps {
            let mut step = Step {
                gravity: pack(s.gravity, dt),
                wind: pack(s.wind, (-dt * s.damping).exp()),
                air: [f.drag, f.lift, f.friction, s.speed_limit],
                distances: [s.thickness, s.self_distance, s.pin_compliance, pitch],
                time: [(k + 1) as f32 / steps, k as f32 / steps, band, 0.],
                counts: [count, bodies, self.buckets - 1, 0],
                batch: [0; 4],
            };
            encoder.clear_buffer(&self.grid, 0, Some(8 * u64::from(self.buckets)));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("XPBD substep"),
                timestamp_writes: None,
            });
            let base = push(&step);
            pass.set_bind_group(0, &self.bindings, &[base]);
            for p in &self.pipelines[..2] {
                pass.set_pipeline(p);
                pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
            }
            for sweep in 0..s.iterations {
                step.counts[3] = sweep;
                let mut current = None;
                for b in &self.topology.batches {
                    if current != Some(b.bend) {
                        pass.set_pipeline(&self.pipelines[2 + usize::from(b.bend)]);
                        current = Some(b.bend);
                    }
                    step.batch = [b.start, b.count, 0, 0];
                    pass.set_bind_group(0, &self.bindings, &[push(&step)]);
                    pass.dispatch_workgroups(b.count.div_ceil(128), 1, 1);
                }
            }
            pass.set_pipeline(&self.pipelines[4]);
            pass.dispatch_workgroups(count.max(bodies).div_ceil(128), 1, 1);
            pass.set_pipeline(&self.pipelines[5]);
            pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
        }
        q.write_buffer(&self.uniform, 0, &params);
        q.submit([encoder.finish()]);
        let data = self
            .context
            .read_buffer_typed::<[V; 3]>(&self.particles, n)
            .map_err(|e| e.to_string())?;
        if data.iter().any(|p| p[2][3] != 0.) {
            return Err("unstable cloth state; refusing to bake".into());
        }
        Ok(data
            .into_iter()
            .enumerate()
            // Keep the supplied bits even when the backend flushes subnormals.
            .map(|(i, p)| {
                if self.topology.inv[i] == 0. {
                    targets[i]
                } else {
                    [p[0][0], p[0][1], p[0][2]]
                }
            })
            .collect())
    }
}
