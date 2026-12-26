use crate::{
    Bending, Error, Guide, Plane, Pose, Rod, Settings, Surface, WGSL, axial_phase, directors,
};
use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};
use std::{
    sync::mpsc,
    time::{Duration, Instant},
};
use wgpu::{BufferUsages as Usage, util::DeviceExt};
type V = [f32; 4];
fn pack(x: [f32; 3], v: f32) -> V {
    [x[0], x[1], x[2], v]
}
const UNIT_MASS: f32 = 1e-7;
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Element {
    root_l: V,
    hinge: V,
    kappa: V,
    physical: V,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Particle {
    p: V,
    velocity: V,
    director: V,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Step {
    old_q: V,
    new_q: V,
    anchor: V,
    delta: V,
    air: V,
    gravity: V,
    load: V,
    drag: V,
    surface: V,
    slip: V,
    grid: V,
    ramp: V,
    wall: V,
    wall_v: V,
    load_axis: V,
    info: [u32; 4],
    flags: [u32; 4],
    dispatch: [u32; 4],
}

pub(crate) fn dispatch_2d(groups: u32, max_dim: u32) -> (u32, u32) {
    let limit = max_dim.max(1);
    if groups <= limit {
        (groups.max(1), 1)
    } else {
        (limit, groups.div_ceil(limit))
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Diagnostics {
    /// Sum of actual nonlinear iterations over every group and substep.
    pub projections: u64,
    /// Sequential, non-overlapping CPU wall intervals. Includes scheduling.
    pub prepare_ms: f64,
    pub submit_ms: f64,
    pub wait_ms: f64,
    pub decode_ms: f64,
    pub peak_strain: f32,
    pub peak_residual: f32,
    pub penetration: f32,
    pub max_speed: f32,
    pub contacts: u32,
    pub iterations: u32,
    pub substeps: u32,
}
#[derive(Debug)]
pub struct Frame {
    /// World XYZ plus unwrapped roll. Use relative for high-precision offsets.
    pub vertices: Vec<V>,
    pub relative: Vec<[f32; 3]>,
    pub reactions: Vec<[f32; 3]>,
    pub diagnostics: Diagnostics,
    pub gpu_ms: Option<f64>,
    pub segments: usize,
}
impl Frame {
    pub fn qualify(&self, elastic: bool) -> Result<(), Error> {
        let d = self.diagnostics;
        if d.penetration > 0.00005 {
            return Err(Error::Gpu(format!(
                "infeasible or unverified swept contact ({:.4} mm)",
                1000. * d.penetration
            )));
        }
        if d.peak_residual >= 0.001 || (!elastic && d.peak_strain >= 0.001) {
            return Err(Error::Gpu(format!("unconverged substep: {d:?}")));
        }
        Ok(())
    }
    pub fn local_offsets(
        &self,
        guides: &[Guide],
        pose: &Pose,
        scale: f32,
    ) -> Result<Vec<[f32; 3]>, Error> {
        self.offsets(
            &guides.iter().map(Rod::from).collect::<Vec<_>>(),
            pose,
            scale,
        )
    }
    pub fn offsets(&self, rods: &[Rod], pose: &Pose, scale: f32) -> Result<Vec<[f32; 3]>, Error> {
        if !scale.is_finite()
            || scale <= 0.
            || self.relative.len() != rods.len().saturating_mul(self.segments + 1)
        {
            return Err(Error::Invalid("incompatible frame, guide count or scale"));
        }
        pose.validate()?;
        let q = Quat::from_array(pose.rotation).normalize().conjugate();
        let mut out = Vec::with_capacity(self.relative.len());
        for (g, p) in rods
            .iter()
            .zip(self.relative.chunks_exact(self.segments + 1))
        {
            if p.len() != g.points.len() {
                return Err(Error::Invalid("changed material discretization"));
            }
            out.push([0.; 3]);
            for (&x, &y) in p[1..].iter().zip(&g.points[1..]) {
                let v = (q * Vec3::from(x) - Vec3::from(y)) / scale;
                if !v.is_finite() {
                    return Err(Error::Invalid("nonfinite offset"));
                }
                out.push(v.to_array());
            }
        }
        Ok(out)
    }
    /// Rest-to-current material rotations in the actor's local frame. The
    /// three columns per edge are an XYZ-compatible director cache.
    pub fn transforms(&self, rods: &[Rod], pose: &Pose) -> Result<Vec<[f32; 3]>, Error> {
        let mut rows = Vec::with_capacity(rods.len() * self.segments * 3);
        let q = Quat::from_array(pose.rotation).normalize().conjugate();
        let mut in_bind = Vec::new();
        let mut out_phase = Vec::new();
        if self.relative.len() != rods.len() * (self.segments + 1) {
            return Err(Error::Invalid("wrong director count"));
        }
        for (i, g) in rods.iter().enumerate() {
            let k = i * (self.segments + 1);
            let p: Vec<_> = self.relative[k..k + 1 + self.segments]
                .iter()
                .map(|&p| (q * Vec3::from(p)).to_array())
                .collect();
            in_bind.clear();
            out_phase.clear();
            let mut phi = 0.;
            for j in 0..self.segments {
                phi += g.roll.get(j).copied().unwrap_or(0.) as f64;
                in_bind.push(phi);
                out_phase.push(self.vertices[k + j + 1][3] as f64);
            }
            // Continue the bind normal through a tangent reversal, rather than
            // selecting a new world axis independently at each knot.
            let bind = directors(&g.points, Quat::IDENTITY, &in_bind)?;
            let anchor = bind[0] * Quat::from_rotation_z(-in_bind[0] as f32);
            let current = directors(&p, anchor, &out_phase)?;
            for (a, b) in bind.iter().zip(current) {
                let r = (b * a.conjugate()).normalize();
                for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                    rows.push((r * axis).to_array())
                }
            }
        }
        Ok(rows)
    }
}

pub struct Solver {
    device: wgpu::Device,
    queue: wgpu::Queue,
    uniform: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    grid: wgpu::Buffer,
    field: wgpu::Buffer,
    field_history: Option<wgpu::Buffer>,
    spheres_buf: wgpu::Buffer,
    output: wgpu::Buffer,
    staging: wgpu::Buffer,
    scatter: wgpu::ComputePipeline,
    solve: wgpu::ComputePipeline,
    timing: Option<(wgpu::QuerySet, wgpu::Buffer)>,
    last: Pose,
    settings: Settings,
    anchors: Vec<Vec3>,
    phase: Vec<f32>,
    n: usize,
    stride: u32,
    grid_params: V,
    plane: Option<Plane>,
    surface: Option<Surface>,
    failed: bool,
}
impl Solver {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        guides: &[Guide],
        pose: &Pose,
        s: Settings,
    ) -> Result<Self, Error> {
        Self::new_rods(
            device,
            queue,
            &guides.iter().map(Rod::from).collect::<Vec<_>>(),
            pose,
            s,
            None,
            None,
        )
    }
    pub fn new_rods(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rods: &[Rod],
        pose: &Pose,
        s: Settings,
        plane: Option<Plane>,
        surface: Option<&Surface>,
    ) -> Result<Self, Error> {
        s.validate()?;
        pose.validate()?;
        if rods.is_empty() || u32::try_from(rods.len()).is_err() {
            return Err(Error::Invalid("guide count out of range"));
        }
        let n = rods[0].points.len().saturating_sub(1);
        if rods.iter().any(|r| r.points.len() != n + 1) || !matches!(n, 16 | 32 | 64 | 128) {
            return Err(Error::Invalid(
                "uniform 16, 32, 64 or 128 intervals per batch required",
            ));
        }
        if let Some(w) = plane
            && (!Vec3::from(w.normal).is_normalized()
                || !w.height.is_finite()
                || !crate::bounded(w.velocity, 100.))
        {
            return Err(Error::Invalid("invalid contact plane"));
        }
        if let Some(surf) = surface {
            validate_surface(surf)?
        }
        let limits = device.limits();
        let op_bytes = (n as u64)
            .checked_mul(n as u64)
            .and_then(|v| v.checked_mul(rods.len() as u64))
            .and_then(|v| v.checked_mul(8))
            .ok_or(Error::Invalid("rod operator size overflow"))?;
        let grid_bytes = 32u64.pow(3) * 32;
        let field_bytes = surface.map_or(32, |h| h.field.len() as u64 * 32);
        let sphere_bytes = (pose.spheres.len().max(1) as u64) * 32;
        let max_size = op_bytes.max(grid_bytes).max(field_bytes).max(sphere_bytes);
        let (_, rod_gy) = dispatch_2d(rods.len() as u32, limits.max_compute_workgroups_per_dimension);
        let total_edges = u32::try_from(rods.len().saturating_mul(n))
            .map_err(|_| Error::Invalid("edge count overflow"))?;
        let (_, scat_gy) = dispatch_2d(
            total_edges.div_ceil(128),
            limits.max_compute_workgroups_per_dimension,
        );
        if limits.max_storage_buffers_per_shader_stage < 7
            || limits.max_compute_invocations_per_workgroup < 128
            || limits.max_compute_workgroup_size_x < 128
            || limits.max_compute_workgroup_storage_size < 96 * n as u32
            || rod_gy > limits.max_compute_workgroups_per_dimension
            || scat_gy > limits.max_compute_workgroups_per_dimension
            || max_size > limits.max_storage_buffer_binding_size
            || max_size > limits.max_buffer_size
        {
            return Err(Error::Invalid(
                "adapter cannot hold this rod batch; partition by resolution",
            ));
        }
        let q = Quat::from_array(pose.rotation).normalize();
        let mut state = Vec::new();
        let mut params = Vec::new();
        let mut response = Vec::new();
        let mut phase = Vec::new();
        let mut anchors = Vec::new();
        let h = 1. / (s.fps * s.substeps as f32);
        let mut total = 0.;
        let mut bound: f32 = 0.;
        for rod in rods {
            let b = Bending::new(rod, &s)?;
            let length = b.lengths.iter().sum::<f64>() as f32;
            total += length * rod.population;
            bound = bound.max(length + Vec3::from(rod.points[0]).length());
            let root = rod.points[0];
            anchors.push(Vec3::from(root));
            let angles = axial_phase(rod, s.fibre, s.end_torque);
            let basis = directors(&rod.points, Quat::IDENTITY, &angles)?;
            let rest = if rod.rest.is_empty() {
                None
            } else {
                let mut z = Vec3::ZERO;
                let mut pts = vec![[0.; 3]];
                for &t in &rod.rest {
                    z += Vec3::from(t);
                    pts.push(z.to_array());
                }
                Some(directors(
                    &pts,
                    Quat::IDENTITY,
                    &axial_phase(rod, s.fibre, 0.),
                )?)
            };
            state.push(Particle {
                p: pack((q * Vec3::from(root)).to_array(), 0.),
                velocity: pack(rod.velocity, 0.),
                director: q.to_array(),
            });
            phase.push(0.);
            for i in 0..n {
                state.push(Particle {
                    p: pack((q * Vec3::from(rod.points[i + 1])).to_array(), 0.),
                    velocity: pack(rod.velocity, 0.),
                    director: (q * basis[i]).to_array(),
                });
                phase.push(angles[i] as f32);
                let diff = if let Some(t) = &rest
                    && i > 0
                {
                    t[i - 1].conjugate() * (Vec3::from(rod.rest[i]) - Vec3::from(rod.rest[i - 1]))
                } else {
                    Vec3::ZERO
                };
                let alpha = if s.elastic {
                    (b.lengths[i] / s.fibre.ea()) as f32 * UNIT_MASS / (h * h)
                } else {
                    0.
                };
                params.push(Element {
                    root_l: pack(root, b.lengths[i] as f32),
                    hinge: pack(rod.binding.axis(), b.hinge as f32),
                    kappa: pack(diff.to_array(), 0.),
                    physical: [
                        UNIT_MASS / b.mass[i] as f32,
                        1. / b.mass[i] as f32,
                        rod.population,
                        alpha,
                    ],
                });
            }
            for k in 0..n {
                for i in 0..n {
                    response.push([b.inverse[i * n + k] as f32, b.influence[i * n + k] as f32]);
                }
            }
        }
        let pitch = s.pitch.max(bound / 14.);
        // Fixed-point mass budget: even all contributors at ±48 m/s in
        // a single cell fit i32, including rounding of all four deposits.
        let fixed = 32_000_000. / total;
        let grid_params = [
            pitch,
            fixed,
            1. - (-s.coupling * h).exp(),
            s.fibre.diameter as f32 / (pitch * pitch * fixed),
        ];
        let empty = |label: &'static str, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let upload = |label: &'static str, contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: Usage::STORAGE,
            })
        };
        let align = limits.min_uniform_buffer_offset_alignment.max(1);
        let stride = (size_of::<Step>() as u32).div_ceil(align) * align;
        let uniform = empty(
            "rod time",
            u64::from(stride) * u64::from(s.substeps),
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let element = upload("arc and material", bytemuck::cast_slice(&params));
        let particles = upload("state", bytemuck::cast_slice(&state));
        let operator = upload("implicit curvature", bytemuck::cast_slice(&response));
        let grid = empty(
            "mass and projected area",
            grid_bytes,
            Usage::STORAGE | Usage::COPY_DST,
        );
        let field = empty(
            "wardrobe surface",
            field_bytes,
            Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        );
        // Keep the last chart on device. Only the new pose crosses the
        // host bus. A separate staging copy avoids aliasing the two slices.
        let field_history = surface.map(|initial| {
            queue.write_buffer(&field, 0, bytemuck::cast_slice(&initial.field));
            empty(
                "previous pose",
                field_bytes / 2,
                Usage::COPY_SRC | Usage::COPY_DST,
            )
        });
        let spheres_buf = empty(
            "collider spheres",
            sphere_bytes,
            Usage::STORAGE | Usage::COPY_DST,
        );
        let bytes = (rods.len() * (n + 3) * size_of::<V>()) as u64;
        let output = empty(
            "positions and diagnostics",
            bytes,
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let staging = empty("readback", bytes + 16, Usage::MAP_READ | Usage::COPY_DST);
        let timing = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| {
                let query = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("guide pass"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                });
                (
                    query,
                    empty("queries", 16, Usage::QUERY_RESOLVE | Usage::COPY_SRC),
                )
            });
        let layout_entries: [_; 8] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if i == 0 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage {
                        read_only: matches!(i, 1 | 3 | 5 | 7),
                    }
                },
                has_dynamic_offset: i == 0,
                min_binding_size: None,
            },
            count: None,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rods"),
            entries: &layout_entries,
        });
        let buffers = [
            &uniform,
            &element,
            &particles,
            &operator,
            &grid,
            &field,
            &output,
            &spheres_buf,
        ];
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
            label: Some("rod buffers"),
            layout: &bgl,
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rods"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rods.wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                WGSL.replace("const N=32u;", &format!("const N={n}u;"))
                    .into(),
            ),
        });
        let pipeline = |name: &'static str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let solver = Self {
            device: device.clone(),
            queue: queue.clone(),
            uniform,
            bindings,
            grid,
            field,
            field_history,
            spheres_buf,
            output,
            staging,
            scatter: pipeline("scatter"),
            solve: pipeline("rods"),
            timing,
            last: pose.clone(),
            settings: s,
            anchors,
            phase,
            n,
            stride,
            grid_params,
            plane,
            surface: surface.cloned(),
            failed: false,
        };
        solver.validate_pins(pose, surface)?;
        Ok(solver)
    }
    fn validate_pins(&self, p: &Pose, surf: Option<&Surface>) -> Result<(), Error> {
        for &v in &self.anchors {
            let x = Vec3::from(p.world_point(v.to_array()));
            if p.spheres.iter().any(|&[a, b, c, r]| {
                x.distance(Vec3::new(a, b, c)) < r + self.settings.margin - 1e-6
            }) || self.plane.is_some_and(|w| {
                x.dot(Vec3::from(w.normal)) - w.height < self.settings.margin - 1e-6
            }) || surf
                .and_then(|f| f.sample(x))
                .is_some_and(|(gap, _)| gap < self.settings.margin - 1e-5)
            {
                return Err(Error::Gpu(format!(
                    "infeasible anchor {v:?}, world {x:?}: {:?}",
                    surf.and_then(|f| f.sample(x))
                )));
            }
        }
        Ok(())
    }
    pub fn advance(&mut self, p: &Pose) -> Result<Frame, Error> {
        self.advance_with_surface(p, None)
    }
    pub fn advance_with_surface(
        &mut self,
        p: &Pose,
        surface: Option<&Surface>,
    ) -> Result<Frame, Error> {
        let frame = self.measure(p, surface)?;
        if let Err(e) = frame.qualify(self.settings.elastic) {
            self.failed = true;
            return Err(e);
        }
        Ok(frame)
    }
    /// Diagnostic path: also returns samples that fail the residual threshold.
    /// An exporter must call Frame::qualify before publication.
    pub fn measure(&mut self, p: &Pose, surface: Option<&Surface>) -> Result<Frame, Error> {
        self.measure_reusing(p, surface, None)
    }

    /// Synchronous capture with optional caller-owned storage. A returned
    /// sample can go back into the ring once its geometry has been consumed.
    /// No previous position, velocity or frame content is used as input.
    pub fn measure_reusing(
        &mut self,
        p: &Pose,
        surface: Option<&Surface>,
        recycle: Option<Frame>,
    ) -> Result<Frame, Error> {
        let entered = Instant::now();
        if self.failed {
            return Err(Error::Invalid(
                "discard failed take; construct a fresh solver",
            ));
        }
        p.validate()?;
        let prev = &self.last;
        if p.spheres.len() != prev.spheres.len()
            || p.spheres
                .iter()
                .zip(&prev.spheres)
                .any(|(a, b)| a[3] != b[3])
        {
            return Err(Error::Invalid("moving collider set changed"));
        }
        match (&self.surface, surface) {
            (Some(a), Some(b))
                if a.width == b.width
                    && a.height == b.height
                    && a.pitch == b.pitch
                    && a.min_x == b.min_x
                    && a.min_z == b.min_z =>
            {
                validate_surface(b)?;
            }
            (None, None) => {}
            _ => return Err(Error::Invalid("contact atlas changed layout")),
        }
        self.validate_pins(p, surface)?;
        let o = self.settings;
        let first = Quat::from_array(prev.rotation).normalize();
        let mut next = Quat::from_array(p.rotation).normalize();
        if first.dot(next) < 0. {
            next = -next;
        }
        let old = Vec3::from(prev.origin);
        let shift = Vec3::from(p.origin) - old;
        let h = 1. / (o.fps * o.substeps as f32);
        let beta = 0.5 * o.air_density * o.fibre.diameter as f32 / o.fibre.mass_per_metre() as f32;
        let coupled = o.coupling > 0.
            || o.pressure > 0.
            || self.anchors.len() > 1 && o.air_density * o.exposure > 0.;
        let mut u = Step {
            old_q: first.to_array(),
            new_q: next.to_array(),
            anchor: pack(prev.origin, 0.),
            delta: pack(shift.to_array(), 0.),
            air: pack(p.wind, h),
            gravity: pack(o.gravity, UNIT_MASS),
            load: pack(o.tip_force, o.pressure),
            drag: [
                beta * o.cross_drag,
                beta * o.axial_drag,
                o.exposure,
                (-h * o.viscosity).exp(),
            ],
            slip: [
                o.margin,
                o.friction,
                o.kinetic,
                o.fibre.diameter as f32 * 0.5,
            ],
            grid: self.grid_params,
            info: [
                self.anchors.len() as u32,
                o.iterations,
                p.spheres.len() as u32,
                0,
            ],
            ..Step::zeroed()
        };
        u.load_axis[0] = 0.5 * o.fibre.mass_per_metre() as f32;
        u.grid[0] += (shift.length() / 14.).min(1.);
        u.grid[3] *= (self.grid_params[0] / u.grid[0]).powi(2);
        u.flags[3] = u32::from(coupled);
        u.surface[3] = 8.;
        let max_dim = self.device.limits().max_compute_workgroups_per_dimension;
        let (rod_gx, rod_gy) = dispatch_2d(u.info[0], max_dim);
        let (scat_gx, scat_gy) = dispatch_2d((self.n as u32 * u.info[0]).div_ceil(128), max_dim);
        u.dispatch = [rod_gx, scat_gx, 0, 0];
        if !p.spheres.is_empty() {
            let mut packed = Vec::with_capacity(p.spheres.len() * 2);
            let local = |v: V| pack((Vec3::new(v[0], v[1], v[2]) - old).to_array(), v[3]);
            for (&a, &b) in prev.spheres.iter().zip(&p.spheres) {
                packed.push(local(a));
                packed.push(local(b));
            }
            self.queue
                .write_buffer(&self.spheres_buf, 0, bytemuck::cast_slice(&packed));
        }
        if let Some(plane) = self.plane {
            u.flags[2] = 1;
            u.wall = pack(
                plane.normal,
                plane.height - old.dot(Vec3::from(plane.normal)),
            );
            u.wall_v = pack(plane.velocity, 0.);
        }
        if let (Some(a), Some(b)) = (&self.surface, surface) {
            u.flags[0] = a.width as u32;
            u.flags[1] = a.height as u32;
            u.surface = [a.min_x, a.min_z, 1. / a.pitch, 8.];
            self.queue.write_buffer(
                &self.field,
                self.field.size() / 2,
                bytemuck::cast_slice(&b.field),
            );
        }
        let mut uniforms = vec![0u8; (self.stride * o.substeps) as usize];
        for k in 0..o.substeps {
            u.ramp = [
                k as f32 / o.substeps as f32,
                (k + 1) as f32 / o.substeps as f32,
                o.fps,
                0.,
            ];
            u.info[3] = k;
            let base = (k * self.stride) as usize;
            uniforms[base..base + size_of::<Step>()].copy_from_slice(bytemuck::bytes_of(&u));
        }
        self.queue.write_buffer(&self.uniform, 0, &uniforms);
        let prepared = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rod solve"),
            });
        for k in 0..o.substeps {
            if coupled {
                encoder.clear_buffer(&self.grid, 0, None);
            }
            let timer = self
                .timing
                .as_ref()
                .filter(|_| k == 0 || k + 1 == o.substeps)
                .map(|(q, _)| wgpu::ComputePassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: (k == 0).then_some(0),
                    end_of_pass_write_index: (k + 1 == o.substeps).then_some(1),
                });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rod substep"),
                timestamp_writes: timer,
            });
            pass.set_bind_group(0, &self.bindings, &[self.stride * k]);
            if coupled {
                pass.set_pipeline(&self.scatter);
                pass.dispatch_workgroups(scat_gx, scat_gy, 1);
            }
            pass.set_pipeline(&self.solve);
            pass.dispatch_workgroups(rod_gx, rod_gy, 1);
        }
        if let Some(history) = &self.field_history {
            let len = history.size();
            encoder.copy_buffer_to_buffer(&self.field, len, history, 0, len);
            encoder.copy_buffer_to_buffer(history, 0, &self.field, 0, len);
        }
        let bytes = self.output.size();
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.staging, 0, bytes);
        if let Some((q, buf)) = &self.timing {
            encoder.resolve_query_set(q, 0..2, buf, 0);
            encoder.copy_buffer_to_buffer(buf, 0, &self.staging, bytes, 16);
        }
        self.failed = true;
        let submitted = self.queue.submit([encoder.finish()]);
        let dispatched = Instant::now();
        let (tx, rx) = mpsc::channel();
        let slice = self.staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submitted),
                timeout: Some(Duration::from_secs(30)),
            })
            .map_err(|e| Error::Gpu(e.to_string()))?;
        rx.recv_timeout(Duration::from_secs(5))
            .map_err(|e| Error::Gpu(e.to_string()))?
            .map_err(|e| Error::Gpu(e.to_string()))?;
        let mapped = Instant::now();
        let buf = slice
            .get_mapped_range()
            .map_err(|e| Error::Gpu(e.to_string()))?;
        let samples: &[V] = bytemuck::cast_slice(&buf[..bytes as usize]);
        let mut d = Diagnostics {
            iterations: o.iterations,
            substeps: o.substeps,
            ..Diagnostics::default()
        };
        // Only positions and two reduced records per rod cross the bus.
        // Read a mapped word once. Reject any invalid coordinate before
        // committing either host history or the material carrier.
        let (mut vertices, mut relative, mut reactions) = if let Some(mut old) = recycle {
            old.vertices.clear();
            old.relative.clear();
            old.reactions.clear();
            (old.vertices, old.relative, old.reactions)
        } else {
            (
                Vec::with_capacity(self.phase.len()),
                Vec::with_capacity(self.phase.len()),
                Vec::with_capacity(self.anchors.len()),
            )
        };
        let mut finite = true;
        for row in samples.chunks_exact(self.n + 3) {
            for &[x, y, z, _] in &row[..=self.n] {
                finite &= x.is_finite() & y.is_finite() & z.is_finite();
                relative.push([x, y, z]);
                let phase = self.phase[vertices.len()];
                vertices.push([p.origin[0] + x, p.origin[1] + y, p.origin[2] + z, phase]);
            }
            let [a, b, c, v] = row[self.n + 1];
            let [x, y, z, _] = row[self.n + 2];
            finite &= [x, y, z, a, b, c, v, row[0][3]]
                .iter()
                .all(|v| v.is_finite());
            reactions.push([x, y, z]);
            d.peak_strain = d.peak_strain.max(a);
            d.peak_residual = d.peak_residual.max(b);
            d.penetration = d.penetration.max(c);
            d.max_speed = d.max_speed.max(v);
            d.contacts += row[0][3] as u32;
            d.projections += u64::from(o.substeps) * u64::from(o.iterations);
        }
        if !finite {
            return Err(Error::Gpu("non-finite dynamics or diagnostics".into()));
        }
        let gpu_ms = self.timing.as_ref().map(|_| {
            let ticks: &[u64] = bytemuck::cast_slice(&buf[bytes as usize..]);
            ticks[1].wrapping_sub(ticks[0]) as f64 * self.queue.get_timestamp_period() as f64 * 1e-6
        });
        drop(buf);
        self.staging.unmap();
        d.prepare_ms = (prepared - entered).as_secs_f64() * 1000.;
        d.submit_ms = (dispatched - prepared).as_secs_f64() * 1000.;
        d.wait_ms = (mapped - dispatched).as_secs_f64() * 1000.;
        d.decode_ms = mapped.elapsed().as_secs_f64() * 1000.;
        self.last = p.clone();

        self.failed = false;
        Ok(Frame {
            vertices,
            relative,
            reactions,
            diagnostics: d,
            gpu_ms,
            segments: self.n,
        })
    }
}
fn validate_surface(s: &Surface) -> Result<(), Error> {
    if s.width.checked_mul(s.height) != Some(s.field.len())
        || s.field.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(Error::Invalid("invalid surface samples"));
    }
    Ok(())
}
