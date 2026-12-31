mod collider;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod stream;
pub use collider::Collider;
mod skin;
use crate::{Face, Point, Result, Settings, Topology, faces, points};
use ba_fluid_gpu::gpu_context::GpuContext;
use bytemuck::{Pod, Zeroable, cast_slice};
use glam::Vec3;
pub use skin::{BindVertex, PaletteMatrix};
use std::sync::{Arc, OnceLock};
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
    follow: V,
    counts: [u32; 4],
    batch: [u32; 4],
}
const FABRIC: &str = concat!(include_str!("cloth.wgsl"), include_str!("fabric.wgsl"));
const SOLID: &str = concat!(
    include_str!("cloth.wgsl"),
    include_str!("softbody/tet.wgsl")
);

pub(crate) struct Model {
    pub inv: Vec<f32>,
    pub batches: Vec<crate::topology::Batch>,
    pub air: Point,
    pub embedded: usize,
    pub reinforced: bool,
}
impl Model {
    fn output_len(&self) -> usize {
        if self.embedded == 0 {
            self.inv.len()
        } else {
            self.embedded
        }
    }
}

pub(crate) struct Input<'a> {
    pub model: Model,
    pub initial: &'a [Point],
    pub pins: &'a [f32],
    pub rules: &'a [u8],
    pub incident: &'a [u8],
}
struct Kernels {
    predict: wgpu::ComputePipeline,
    project: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,

    finish: wgpu::ComputePipeline,
    transfer: Option<wgpu::ComputePipeline>,
    cloth: Option<ClothKernels>,
}
struct ClothKernels {
    resolve: wgpu::ComputePipeline,
    freeze: wgpu::ComputePipeline,
    hinge: wgpu::ComputePipeline,
    polish: wgpu::ComputePipeline,
    residual: wgpu::ComputePipeline,
    recover: wgpu::ComputePipeline,
    strain: wgpu::ComputePipeline,
    accelerate: wgpu::ComputePipeline,
    refresh: wgpu::ComputePipeline,
    curvature: wgpu::ComputePipeline,
}
pub struct Solver {
    capture: wgpu::Buffer,
    capacity: usize,
    queued: usize,
    pub upload_ms: f64,
    pub readback_ms: f64,
    pub transfers: usize,
    context: Arc<GpuContext>,
    model: Model,
    settings: Settings,
    faces: Vec<Face>,
    indices: wgpu::Buffer,
    skin: Option<skin::Animation>,
    motion: Vec<[V; 2]>,
    snapshot: wgpu::Buffer,
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    incident: wgpu::Buffer,
    animation: wgpu::Buffer,
    uniform: wgpu::Buffer,
    uniform_scratch: Vec<u8>,
    grid: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    pipelines: Arc<Kernels>,
    first_frame: bool,
    launch: bool,
    buckets: u32,
    stride: usize,
    pub bytes: u64,
}

// Only closed, consistently oriented components can unambiguously
// recover a vertex which starts behind the surface. Open garments keep
// the moving crossing test. The fourth index is unused by skinning.
fn collider_indices(faces: &[Face], body: &[Point], solid: bool) -> Vec<[u32; 4]> {
    if faces.is_empty() {
        return vec![[0; 4]];
    }
    let mut out: Vec<_> = faces.iter().map(|&[a, b, c]| [a, b, c, 0]).collect();
    if solid {
        return out;
    }
    let n = body.len();
    let mut parents: Vec<_> = (0..n).collect();
    fn root(parents: &mut [usize], mut v: usize) -> usize {
        while parents[v] != v {
            parents[v] = parents[parents[v]];
            v = parents[v];
        }
        v
    }
    let mut edges = std::collections::HashMap::<(u32, u32), (u32, i32)>::new();
    for &[a, b, c] in faces {
        for (x, y) in [(a, b), (b, c), (c, a)] {
            let u = root(&mut parents, x as usize);
            let v = root(&mut parents, y as usize);
            parents[u] = v;
            let edge = edges.entry((x.min(y), x.max(y))).or_default();
            edge.0 += 1;
            edge.1 += if x < y { 1 } else { -1 };
        }
    }
    let mut closed = vec![true; n];
    for ((a, _), pair) in edges {
        if pair != (2, 0) {
            closed[root(&mut parents, a as usize)] = false;
        }
    }
    // Positive signed volume distinguishes an outward shell from
    // reversed winding or a double-sided sheet. Use a local origin.
    let mut volume = vec![0f64; n];
    for &[a, b, c] in faces {
        let id = root(&mut parents, a as usize);
        let origin = Vec3::from(body[id]).as_dvec3();
        let [x, y, z] = [a, b, c].map(|i| Vec3::from(body[i as usize]).as_dvec3() - origin);
        volume[id] += x.dot(y.cross(z));
    }
    for f in &mut out {
        let id = root(&mut parents, f[0] as usize);
        f[3] = u32::from(closed[id] && volume[id] > 1e-12);
    }
    out
}
impl Solver {
    pub fn new(
        topology: Topology,
        settings: Settings,
        body: &[Point],
        triangles: &[Face],
    ) -> Result<Self> {
        Self::with_context(topology, settings, body, triangles, None)
    }

    fn with_context(
        topology: Topology,
        settings: Settings,
        body: &[Point],
        triangles: &[Face],
        context: Option<Arc<GpuContext>>,
    ) -> Result<Self> {
        let f = topology.fabric;
        Self::build_on(
            Input {
                model: Model {
                    inv: topology.inv,
                    batches: topology.batches,
                    air: [f.drag, f.lift, f.friction],
                    embedded: 0,
                    reinforced: false,
                },
                initial: &topology.rest,
                pins: &topology.pins,
                rules: cast_slice(&topology.constraints),
                incident: cast_slice(&topology.incident),
            },
            settings,
            body,
            triangles,
            context,
        )
    }
    pub(crate) fn build(
        input: Input<'_>,
        settings: Settings,
        body: &[Point],
        triangles: &[Face],
    ) -> Result<Self> {
        Self::build_on(input, settings, body, triangles, None)
    }
    fn build_on(
        input: Input<'_>,
        settings: Settings,
        body: &[Point],
        triangles: &[Face],
        context: Option<Arc<GpuContext>>,
    ) -> Result<Self> {
        let model = input.model;
        let solid = model.embedded != 0;
        settings.validate(solid)?;
        let output = model.output_len();
        points(body, body.len())?;
        faces(triangles, body.len())?;
        let n = model.inv.len();
        let m = triangles.len();
        if u32::try_from(n).is_err()
            || u32::try_from(m).is_err()
            || u32::try_from(body.len()).is_err()
            || u32::try_from(output).is_err()
        {
            return Err("collider too large".into());
        }
        let layout = || -> Option<(usize, [usize; 8], usize)> {
            let buckets = n.max(m).checked_mul(2)?.checked_next_power_of_two()?;
            u32::try_from(buckets).ok()?;
            let grid_words = buckets
                .checked_mul(3)?
                .checked_add(n)?
                .checked_add(m.checked_mul(8)?)?;
            let steps = usize::try_from(settings.substeps)
                .ok()?
                .checked_mul(
                    usize::try_from(settings.iterations.min(2))
                        .ok()?
                        .checked_mul(model.batches.len())?
                        .checked_add(1)?,
                )?;
            let sizes = [
                n.checked_mul(48)?,
                input.rules.len(),
                n.checked_add(body.len())?.checked_mul(32)?,
                input.incident.len(),
                m.max(1).checked_mul(16)?,
                grid_words.checked_mul(4)?,
                n.max(output).checked_mul(16)?,
                n.checked_mul(if solid { 16 } else { 48 })?,
            ];
            Some((buckets, sizes, steps))
        };
        let (buckets, sizes, steps) = layout().ok_or("collider too large")?;
        let budget = crate::budget_bytes(settings.budget_mb);
        // Stage compact positions plus the validity flag. Limit any single
        // readback to 16 MiB and account for both GPU and staging copies.
        let capacity = (16 * 1024 * 1024 / (16 * output.max(1))).clamp(1, 16);
        let capture_bytes = capacity
            .checked_mul(16)
            .and_then(|v| v.checked_mul(output))
            .ok_or("collider too large")?;
        let required = |stride: usize| -> Option<(u64, usize)> {
            let base = sizes
                .iter()
                .try_fold(0u64, |acc, &s| acc.checked_add(s as u64))?;
            let uniform = steps.checked_mul(stride)?;
            let uniform_bytes = u64::try_from(uniform).ok()?;
            let capture = (capture_bytes as u64).checked_mul(2)?;
            Some((
                base.checked_add(uniform_bytes)?.checked_add(capture)?,
                uniform,
            ))
        };
        if required(256).ok_or("collider too large")?.0 > budget {
            return Err("XPBD VRAM budget exceeded".into());
        }
        let shared_context = context.is_none();
        let context = match context {
            Some(ctx) => ctx,
            None => GpuContext::acquire().map_err(|e| e.to_string())?,
        };
        let device = &context.device;
        let limit = device.limits();
        let stride =
            size_of::<Step>().next_multiple_of(limit.min_uniform_buffer_offset_alignment as usize);
        let (bytes, uniform_len) = required(stride).ok_or("collider too large")?;
        let uniform_bytes = u64::try_from(uniform_len).map_err(|_| "collider too large")?;
        if n.max(m).max(output).div_ceil(128) > limit.max_compute_workgroups_per_dimension as usize
            || bytes > budget
            || limit.max_storage_buffers_per_shader_stage < 8
            || sizes.iter().any(|&s| {
                s as u64
                    > limit
                        .max_storage_buffer_binding_size
                        .min(limit.max_buffer_size)
            })
            || uniform_bytes > limit.max_buffer_size
        {
            return Err("XPBD allocation exceeds GPU limits".into());
        }
        let particles: Vec<_> = input
            .initial
            .iter()
            .enumerate()
            .map(|(i, &p)| [pack(p, model.inv[i]), pack(p, 0.), [0.; 4]])
            .collect();
        let motion: Vec<_> = input
            .initial
            .iter()
            .chain(body)
            .enumerate()
            .map(|(i, &p)| [pack(p, input.pins.get(i).copied().unwrap_or(0.)); 2])
            .collect();
        let indices = collider_indices(triangles, body, solid);
        let init = |label, contents| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
            })
        };
        let particles = init("cloth vertices", cast_slice(&particles));
        let rules = init("XPBD constraints", input.rules);
        let animation = init("cloth motion", cast_slice(&motion));
        let incident = init("mesh connectivity", input.incident);
        let collider = init("body triangles", cast_slice(&indices));
        let alloc = |size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cloth scratch"),
                size,
                usage: usage | Usage::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let capture = alloc(capture_bytes as u64, Usage::COPY_SRC);
        let grid = alloc(sizes[5] as u64, Usage::STORAGE);
        let snap = alloc(sizes[6] as u64, Usage::STORAGE | Usage::COPY_SRC);
        let planes = alloc(sizes[7] as u64, Usage::STORAGE);
        let uniform = alloc(uniform_bytes, Usage::UNIFORM | Usage::STORAGE);
        let buffers = [
            &uniform, &particles, &rules, &animation, &incident, &collider, &grid, &snap, &planes,
        ];
        let compile = |ctx: &GpuContext| {
            let dev = &ctx.device;
            let layout_entries: [_; 9] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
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
            let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cloth"),
                entries: &layout_entries,
            });
            let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("cloth"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let shader = ctx.create_shader("XPBD", if solid { SOLID } else { FABRIC });
            let kernel = |name| {
                dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&layout),
                    module: &shader,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            let kernels = Arc::new(Kernels {
                predict: kernel("predict"),
                project: kernel(if solid { "tetra" } else { "distance_rule" }),
                scatter: kernel("scatter"),
                finish: kernel("finish"),
                transfer: solid.then(|| kernel("embed")),
                cloth: (!solid).then(|| ClothKernels {
                    resolve: kernel("resolve"),
                    freeze: kernel("freeze"),
                    hinge: kernel("hinge"),
                    polish: kernel("polish"),
                    residual: kernel("residual"),
                    recover: kernel("recover"),
                    strain: kernel("strain"),
                    accelerate: kernel("accelerate"),
                    refresh: kernel("refresh"),
                    curvature: kernel("curvature"),
                }),
            });
            (bgl, kernels)
        };
        // Cache compiled solid pipelines on the shared GPU context so repeated
        // scene-free SoftSolver builds do not recompile WGSL every call.
        static SOLID_CACHE: OnceLock<(Arc<GpuContext>, wgpu::BindGroupLayout, Arc<Kernels>)> =
            OnceLock::new();
        let (bgl, pipelines) = if solid && shared_context {
            let cached = SOLID_CACHE.get_or_init(|| {
                let (bgl, kernels) = compile(&context);
                (context.clone(), bgl, kernels)
            });
            if Arc::ptr_eq(&cached.0, &context) {
                (cached.1.clone(), cached.2.clone())
            } else {
                compile(&context)
            }
        } else {
            compile(&context)
        };
        let entries: [_; 9] = std::array::from_fn(|i| wgpu::BindGroupEntry {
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
        Ok(Self {
            capture,
            capacity,
            queued: 0,
            upload_ms: 0.,
            readback_ms: 0.,
            transfers: 0,
            context,
            model,
            settings,
            faces: triangles.to_vec(),
            indices: collider,
            skin: None,
            motion,
            snapshot: snap,
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            incident,
            animation,
            uniform_scratch: vec![0u8; uniform_len],
            uniform,
            grid,
            bindings,
            pipelines,
            first_frame: true,
            launch: false,
            buckets: buckets as u32,
            stride,
            bytes,
        })
    }
    /// Switch to finite attachment strength when animated anchors would
    /// prescribe an infeasible upper bound. Keep this policy for the take.
    pub fn relax_pins(&mut self) {
        self.first_frame |= !self.settings.relax_pins;
        self.settings.relax_pins = true;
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
        if self.queued != 0 {
            return Err("Drain pending frames before synchronous advance".into());
        }
        self.enqueue(targets, body)?;
        let mut frame = self.drain()?.remove(0);
        if !self.settings.relax_pins {
            for (i, &inv) in self.model.inv.iter().enumerate() {
                // Backends may flush subnormal coordinates in arithmetic.
                if inv == 0. {
                    frame[i] = targets[i];
                }
            }
        }
        Ok(frame)
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Add the speed of the targets once, at the start of the next frame, for a
    /// body that is already moving when a take begins. What still swings after
    /// settling keeps its own motion.
    pub fn launch(&mut self) {
        self.launch = true;
    }

    /// Encode all substeps without waiting for GPU completion. The next
    /// scene update can run concurrently with this submission.
    pub fn enqueue(&mut self, targets: &[Point], body: &[Point]) -> Result<()> {
        self.enqueue_palette(targets, body, &[])
    }

    pub fn enqueue_palette(
        &mut self,
        targets: &[Point],
        body: &[Point],
        palette: &[PaletteMatrix],
    ) -> Result<()> {
        if self.skin.is_none() && !palette.is_empty() {
            return Err("unexpected collider palette".into());
        }
        if self.queued >= self.capacity {
            return Err("Cloth capture window full".into());
        }
        let n = self.model.inv.len();
        let s = self.settings;
        let launch = std::mem::take(&mut self.launch);
        let [drag, lift, friction] = self.model.air;
        let embedded = self.model.embedded as u32;
        points(targets, n)?;
        let skin_count = self.skin.as_ref().map_or(0, |s| s.vertices);
        let tail = n + skin_count;
        points(body, self.motion.len() - tail)?;
        let mut travel = 0f32;
        let (cloth, colliders) = self.motion.split_at_mut(n);
        for (i, (pair, &p)) in cloth
            .iter_mut()
            .chain(&mut colliders[skin_count..])
            .zip(targets.iter().chain(body))
            .enumerate()
        {
            pair[0] = pair[1];
            if i >= n && skin_count == 0 {
                travel = travel.max(Vec3::from_slice(&pair[0]).distance(p.into()));
            }
            pair[1] = pack(p, pair[0][3]);
        }
        // Linear interpolation cannot exceed either endpoint's max span.
        let mut span = 0f32;
        if skin_count == 0 {
            for face in &self.faces {
                for k in [0, 1] {
                    let [a, b, c] = face.map(|i| Vec3::from_slice(&self.motion[n + i as usize][k]));
                    span = span.max((a.max(b).max(c) - a.min(b).min(c)).max_element());
                }
            }
        }
        let steps = s.substeps as f32;
        let dt = 1. / (s.fps * steps);
        let reach = if self.first_frame && s.relax_pins {
            4.
        } else {
            2.
        };
        let band = s.thickness * reach
            + travel / steps
            + if embedded > 0 { dt * s.speed_limit } else { 0. };
        let pitch = 1.001 * (span + 2. * band);
        let q = &self.context.queue;
        let now = std::time::Instant::now();

        let mut encoder = self
            .context
            .device
            .create_command_encoder(&Default::default());
        if let Some(skin) = &mut self.skin {
            skin.encode(&mut encoder, q, palette, &self.animation, n)?;
            q.write_buffer(&self.animation, 0, cast_slice(&self.motion[..n]));
            if tail < self.motion.len() {
                q.write_buffer(
                    &self.animation,
                    (tail * size_of::<[V; 2]>()) as u64,
                    cast_slice(&self.motion[tail..]),
                );
            }
        } else {
            q.write_buffer(&self.animation, 0, cast_slice(&self.motion));
        }
        self.upload_ms += now.elapsed().as_secs_f64() * 1000.;
        let params = &mut self.uniform_scratch;
        let stride = self.stride;
        let mut cursor = 0;
        let mut push = |step: &Step| {
            let offset = cursor;
            params[offset..offset + size_of::<Step>()].copy_from_slice(bytemuck::bytes_of(step));
            cursor += stride;
            offset as u32
        };
        let count = n as u32;
        let bodies = self.faces.len() as u32;
        let reinforced = u32::from(self.model.reinforced);
        let bindings = &self.bindings;
        let pipelines = &self.pipelines;
        let batches = &self.model.batches;
        let buckets = self.buckets;
        let first_frame = self.first_frame;
        let mut encode_substep = |pass: &mut wgpu::ComputePass<'_>, k: u32| {
            let mut step = Step {
                gravity: pack(s.gravity, dt),
                wind: pack(s.wind, (-dt * s.damping).exp()),
                air: [drag, lift, friction, s.speed_limit],
                distances: [s.thickness, s.self_distance, s.pin_compliance, pitch],
                time: [
                    (k + 1) as f32 / steps,
                    k as f32 / steps,
                    band,
                    if s.relax_pins { 1. } else { 0. },
                ],
                // The first targets may lie off the rest shape, which is no motion.
                follow: [
                    if first_frame && !launch { 0. } else { s.follow },
                    f32::from(u8::from(k == 0 && launch)),
                    0.,
                    0.,
                ],
                counts: [count, bodies, buckets - 1, 0],
                batch: [0, 0, embedded, reinforced],
            };
            let base = push(&step);
            pass.set_bind_group(0, bindings, &[base]);
            if let Some(c) = &pipelines.cloth {
                pass.set_pipeline(&c.freeze);
                pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
            }
            pass.set_pipeline(&pipelines.predict);
            pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
            let first_batch = base + stride as u32;
            let mut current = None;
            for sweep in 0..s.iterations {
                step.counts[3] = sweep;
                for (index, b) in batches.iter().enumerate() {
                    if current != Some(b.bend) {
                        let kernel = match (&pipelines.cloth, b.bend, s.relax_pins) {
                            (Some(c), true, true) => &c.curvature,
                            (Some(c), true, false) => &c.hinge,
                            _ => &pipelines.project,
                        };
                        pass.set_pipeline(kernel);
                        current = Some(b.bend);
                    }
                    step.batch = [b.start, b.count, embedded, reinforced];
                    // All sweeps after multiplier reset share uniforms.
                    let offset = if sweep < 2 {
                        push(&step)
                    } else {
                        first_batch + ((batches.len() + index) * stride) as u32
                    };
                    pass.set_bind_group(0, bindings, &[offset]);
                    pass.dispatch_workgroups(b.count.div_ceil(128), 1, 1);
                }
            }
            // Solids need only the moving triangle grid. There are no
            // neighbor reads: resolve each contact directly in finish.
            let grid_count = if embedded != 0 {
                bodies
            } else {
                count.max(bodies)
            };
            if grid_count != 0 {
                pass.set_pipeline(&pipelines.scatter);
                pass.dispatch_workgroups(grid_count.div_ceil(128), 1, 1);
            }
            if let Some(c) = &pipelines.cloth {
                pass.set_pipeline(&c.resolve);
                pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
            }
            if let Some(c) = &pipelines.cloth
                && s.relax_pins
            {
                pass.set_pipeline(&c.strain);
                // Distribute convergence over physical substeps. Never
                // extrapolate past a contact or kick the next frame with
                // a frame-end fit residual.
                // Resolve rare, long chains of taut constraints before
                // their samples become the next layer's collider. The
                // looser residual bound leaves converged poses untouched.
                let rounds = if k + 1 == s.substeps { 368 } else { 112 };
                for j in 0..rounds {
                    if j == 112 {
                        pass.set_pipeline(&c.residual);
                    } else if j == 36 {
                        pass.set_pipeline(&c.polish);
                    } else if j < 32 {
                        pass.set_pipeline(if j == 0 {
                            &c.freeze
                        } else if j % 12 == 0 && bodies > 0 {
                            &c.refresh
                        } else {
                            &c.accelerate
                        });
                        pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
                        pass.set_pipeline(&c.strain);
                    }
                    for (idx, b) in batches.iter().take_while(|b| !b.bend).enumerate() {
                        pass.set_bind_group(
                            0,
                            bindings,
                            &[first_batch + idx as u32 * stride as u32],
                        );
                        pass.dispatch_workgroups(b.count.div_ceil(128), 1, 1);
                    }
                }
                if bodies > 0 {
                    pass.set_pipeline(&c.freeze);
                    pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
                    pass.set_pipeline(&c.recover);
                    pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
                }
            }
            pass.set_pipeline(&pipelines.finish);
            pass.dispatch_workgroups(count.div_ceil(128), 1, 1);
            if k + 1 == s.substeps
                && let Some(kernel) = &pipelines.transfer
            {
                pass.set_pipeline(kernel);
                pass.dispatch_workgroups(embedded.div_ceil(128), 1, 1);
            }
        };
        // Solids without colliders only use grid[0] as a sticky validity flag;
        // clear those 4 bytes once and keep every substep in one compute pass.
        if embedded != 0 && bodies == 0 {
            encoder.clear_buffer(&self.grid, 0, Some(4));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("XPBD solid frame"),
                timestamp_writes: None,
            });
            for k in 0..s.substeps {
                encode_substep(&mut pass, k);
            }
        } else {
            for k in 0..s.substeps {
                encoder.clear_buffer(&self.grid, 0, Some(12 * u64::from(buckets)));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("XPBD substep"),
                    timestamp_writes: None,
                });
                encode_substep(&mut pass, k);
            }
        }
        let size = (self.model.output_len() * 16) as u64;
        encoder.copy_buffer_to_buffer(
            &self.snapshot,
            0,
            &self.capture,
            self.queued as u64 * size,
            size,
        );
        let now = std::time::Instant::now();
        q.write_buffer(&self.uniform, 0, &self.uniform_scratch[..cursor]);
        self.upload_ms += now.elapsed().as_secs_f64() * 1000.;
        q.submit([encoder.finish()]);
        self.first_frame = false;
        self.queued += 1;
        Ok(())
    }
    pub fn drain(&mut self) -> Result<Vec<Vec<Point>>> {
        if self.queued == 0 {
            return Ok(vec![]);
        }
        let now = std::time::Instant::now();
        let n = self.model.output_len();
        let data = self
            .context
            .read_buffer_typed::<V>(&self.capture, n * self.queued)
            .map_err(|e| e.to_string())?;
        self.queued = 0;
        self.readback_ms += now.elapsed().as_secs_f64() * 1000.;
        self.transfers += 1;
        if data.iter().any(|p| p[3] == 2.) {
            return Err(
                "XPBD contact grid overloaded; split dense or overlapping colliders".into(),
            );
        }
        if data.iter().any(|p| p[3] != 0.) {
            return Err("unstable XPBD state; refusing to bake".into());
        }
        Ok(data
            .chunks_exact(n)
            .map(|sample| sample.iter().map(|p| [p[0], p[1], p[2]]).collect())
            .collect())
    }
}

#[test]
fn only_outward_closed_components_support_initial_recovery() {
    let body = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let faces = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
    let flags = |faces: &[Face]| {
        collider_indices(faces, &body, false)
            .into_iter()
            .map(|f| f[3])
            .collect::<Vec<_>>()
    };
    assert_eq!(flags(&faces), [1; 4]);
    assert_eq!(flags(&faces.map(|[a, b, c]| [a, c, b])), [0; 4]);
    assert_eq!(flags(&faces[..3]), [0; 3]);
    assert_eq!(flags(&[[0, 1, 2], [0, 2, 1]]), [0; 2]);
}
