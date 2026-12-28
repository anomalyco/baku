//! `wgpu` GPU solver for variable-length CSR XPBD-Cosserat hair & fur grooms
//! and fast one-shot static equilibrium settling.

use crate::Error;
use crate::groom::{
    CLUMP_BINS, CONTACT_ITERS, DIAG_WORDS, GpuParams, GpuParticle, GpuRoot, GpuStrand, Groom,
    GroomDiagnostics, GroomFrame, GroomSettings, RigidFrame, RootBinding, SettleParams,
    SettleReport, SkinMesh, StepInput, compile_groom, eval_roots, pack_prims,
};
use crate::solver::dispatch_2d;
use glam::{Quat, Vec3};
use std::cell::RefCell;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};
use wgpu::{BufferUsages as Usage, util::DeviceExt};

pub const GROOM_WGSL: &str = include_str!("../shaders/groom.wgsl");

struct GroomPipelines {
    bgl: wgpu::BindGroupLayout,
    scatter_pipe: wgpu::ComputePipeline,
    solve_pipe: wgpu::ComputePipeline,
    solve_wg_pipe: wgpu::ComputePipeline,
    settle_fused_pipe: wgpu::ComputePipeline,
    settle_wg_pipe: wgpu::ComputePipeline,
    seg_hash_pipe: wgpu::ComputePipeline,
    seg_solve_pipe: wgpu::ComputePipeline,
    seg_apply_pipe: wgpu::ComputePipeline,
    seg_ftl_pipe: wgpu::ComputePipeline,
    seg_align_pipe: wgpu::ComputePipeline,
    settle_check_pipe: wgpu::ComputePipeline,
    zero_vel_pipe: wgpu::ComputePipeline,
}

/// Compile the WGSL module and all compute pipelines once per device/thread and
/// reuse them across every solver instance. Raw per-call / per-frame entry points
/// build a fresh `GroomSolver`; caching avoids recompiling the module and
/// rebuilding every pipeline on each call. Thread-local so separate wgpu
/// instances (whose resource ids may collide) never share pipelines.
fn groom_pipelines(device: &wgpu::Device) -> Arc<GroomPipelines> {
    thread_local! {
        static CACHE: RefCell<HashMap<wgpu::Device, Arc<GroomPipelines>>> =
            RefCell::new(HashMap::new());
    }
    CACHE.with(|cache| {
        let mut guard = cache.borrow_mut();
        if let Some(pipes) = guard.get(device) {
            return pipes.clone();
        }
        let layout_entries: [_; 9] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if i == 0 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage {
                        read_only: matches!(i, 1 | 2 | 4 | 5 | 6),
                    }
                },
                has_dynamic_offset: i == 0,
                min_binding_size: None,
            },
            count: None,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("groom bgl"),
            entries: &layout_entries,
        });
        let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("groom layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("groom.wgsl"),
            source: wgpu::ShaderSource::Wgsl(GROOM_WGSL.into()),
        });
        let mk = |entry: &'static str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipe_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipes = Arc::new(GroomPipelines {
            bgl,
            scatter_pipe: mk("scatter"),
            solve_pipe: mk("solve"),
            solve_wg_pipe: mk("solve_wg"),
            settle_fused_pipe: mk("settle_fused"),
            settle_wg_pipe: mk("settle_wg"),
            seg_hash_pipe: mk("seg_hash_build"),
            seg_solve_pipe: mk("seg_contact_solve"),
            seg_apply_pipe: mk("seg_contact_apply"),
            seg_ftl_pipe: mk("seg_contact_ftl"),
            seg_align_pipe: mk("seg_contact_align"),
            settle_check_pipe: mk("settle_check"),
            zero_vel_pipe: mk("zero_vel"),
        });
        guard.insert(device.clone(), pipes.clone());
        pipes
    })
}

struct UploadedFrame {
    next_roots: Vec<(Vec3, Quat)>,
    offsets: [u32; 4],
    has_mesh: bool,
    max_depth: f32,
    wind: [f32; 3],
}

#[derive(Clone, Copy)]
struct GridLayout {
    buckets: u32,
    clump_off: u32,
    seg_head_off: u32,
    seg_next_off: u32,
    seg_acc_off: u32,
    diag_off: u32,
    bytes: u64,
}

/// GPU-accelerated coupled Cosserat hair & fur solver (uses 8 storage buffers,
/// fitting inside default `wgpu::Limits` with zero arbitrary strand or collider caps).
pub struct GroomSolver {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bgl: wgpu::BindGroupLayout,
    scatter_pipe: wgpu::ComputePipeline,
    solve_pipe: wgpu::ComputePipeline,
    solve_wg_pipe: wgpu::ComputePipeline,
    settle_fused_pipe: wgpu::ComputePipeline,
    settle_wg_pipe: wgpu::ComputePipeline,
    seg_hash_pipe: wgpu::ComputePipeline,
    seg_solve_pipe: wgpu::ComputePipeline,
    seg_apply_pipe: wgpu::ComputePipeline,
    seg_ftl_pipe: wgpu::ComputePipeline,
    seg_align_pipe: wgpu::ComputePipeline,
    settle_check_pipe: wgpu::ComputePipeline,
    zero_vel_pipe: wgpu::ComputePipeline,
    uniform: wgpu::Buffer,
    uniform_stride: u32,
    uniform_cap_substeps: u32,
    strands_buf: wgpu::Buffer,
    rest_buf: wgpu::Buffer,
    state_buf: wgpu::Buffer,
    roots_buf: wgpu::Buffer,
    prims_buf: wgpu::Buffer,
    mesh_buf: wgpu::Buffer,
    grid_buf: wgpu::Buffer,
    scratch_buf: wgpu::Buffer,
    state_staging: wgpu::Buffer,
    diag_staging: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    bindings: Vec<RootBinding>,
    strands: Vec<GpuStrand>,
    point_masses: Vec<f64>,
    point_count: usize,
    max_strand_len: usize,
    max_edge_len: f32,
    max_radius: f32,
    prev_roots: Vec<(Vec3, Quat)>,
    settings: GroomSettings,
    gl: GridLayout,
    clump_count: u32,
    center: Vec3,
    time: f32,
}

// Very short grooms settle bit-deterministically on the one-invocation-per-strand path;
// longer strands up to the shared-memory limit keep the workgroup path for throughput.
fn wg_path_short(max_strand_len: usize) -> bool {
    max_strand_len > 8 && max_strand_len <= 64
}

fn make_buf(device: &wgpu::Device, label: &'static str, size: u64, usage: Usage) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

fn make_init(device: &wgpu::Device, label: &'static str, data: &[u8], usage: Usage) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: data,
        usage,
    })
}

impl GroomSolver {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        groom: &Groom,
        settings: GroomSettings,
        initial_rigid: RigidFrame,
        initial_skin: Option<&SkinMesh>,
    ) -> Result<Self, Error> {
        let (compiled, roots) = compile_groom(groom, &settings, initial_rigid, initial_skin)?;
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 8
            || limits.max_compute_invocations_per_workgroup < 128
            || limits.max_compute_workgroup_size_x < 128
        {
            return Err(Error::Invalid("GPU adapter lacks required compute limits"));
        }

        let point_count = compiled.particles.len();
        let strand_count = compiled.strands.len();
        let max_strand_len = groom.max_strand_len();
        let gl = grid_layout(&settings, point_count, compiled.clump_count)?;

        let state_bytes = (point_count as u64)
            .checked_mul(size_of::<GpuParticle>() as u64)
            .ok_or(Error::Invalid("state buffer size overflow"))?;
        let scratch_bytes = if wg_path_short(max_strand_len) {
            64
        } else {
            (point_count as u64)
                .checked_mul(6 * 16)
                .ok_or(Error::Invalid("scratch buffer size overflow"))?
        };
        let max_bind = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if state_bytes > max_bind || gl.bytes > max_bind || scratch_bytes > max_bind {
            return Err(Error::Invalid(
                "groom exceeds GPU adapter max storage buffer size",
            ));
        }

        let align = limits.min_uniform_buffer_offset_alignment.max(1);
        let uniform_stride = (size_of::<GpuParams>() as u32).div_ceil(align) * align;
        let uniform_cap_substeps = settings.substeps.max(8);
        let uniform = make_buf(
            device,
            "groom params",
            u64::from(uniform_stride) * u64::from(uniform_cap_substeps),
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let strands_buf = make_init(
            device,
            "groom strands",
            bytemuck::cast_slice(&compiled.strands),
            Usage::STORAGE,
        );
        let rest_buf = make_init(
            device,
            "groom rest",
            bytemuck::cast_slice(&compiled.rest),
            Usage::STORAGE,
        );
        let state_buf = make_init(
            device,
            "groom state",
            bytemuck::cast_slice(&compiled.particles),
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        );
        let roots_buf = make_buf(
            device,
            "groom roots",
            (strand_count * size_of::<GpuRoot>()) as u64,
            Usage::STORAGE | Usage::COPY_DST,
        );
        let prims_buf = make_buf(device, "groom prims", 64, Usage::STORAGE | Usage::COPY_DST);
        let mesh_buf = make_buf(device, "groom mesh", 64, Usage::STORAGE | Usage::COPY_DST);
        let grid_buf = make_buf(
            device,
            "groom grid",
            gl.bytes,
            Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        );
        let scratch_buf = make_buf(device, "groom aba scratch", scratch_bytes, Usage::STORAGE);
        let state_staging = make_buf(
            device,
            "groom state staging",
            state_bytes,
            Usage::MAP_READ | Usage::COPY_DST,
        );
        let diag_staging = make_buf(
            device,
            "groom diag staging",
            (DIAG_WORDS * 4) as u64,
            Usage::MAP_READ | Usage::COPY_DST,
        );

        let pipes = groom_pipelines(device);
        let bind_group = create_bind_group(
            device,
            &pipes.bgl,
            &uniform,
            &strands_buf,
            &rest_buf,
            &state_buf,
            &roots_buf,
            &prims_buf,
            &mesh_buf,
            &grid_buf,
            &scratch_buf,
        );

        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            bgl: pipes.bgl.clone(),
            scatter_pipe: pipes.scatter_pipe.clone(),
            solve_pipe: pipes.solve_pipe.clone(),
            solve_wg_pipe: pipes.solve_wg_pipe.clone(),
            settle_fused_pipe: pipes.settle_fused_pipe.clone(),
            settle_wg_pipe: pipes.settle_wg_pipe.clone(),
            seg_hash_pipe: pipes.seg_hash_pipe.clone(),
            seg_solve_pipe: pipes.seg_solve_pipe.clone(),
            seg_apply_pipe: pipes.seg_apply_pipe.clone(),
            seg_ftl_pipe: pipes.seg_ftl_pipe.clone(),
            seg_align_pipe: pipes.seg_align_pipe.clone(),
            settle_check_pipe: pipes.settle_check_pipe.clone(),
            zero_vel_pipe: pipes.zero_vel_pipe.clone(),
            uniform,
            uniform_stride,
            uniform_cap_substeps,
            strands_buf,
            rest_buf,
            state_buf,
            roots_buf,
            prims_buf,
            mesh_buf,
            grid_buf,
            scratch_buf,
            state_staging,
            diag_staging,
            bind_group,
            bindings: groom.bindings.clone(),
            strands: compiled.strands,
            point_masses: compiled.point_masses,
            point_count,
            max_strand_len,
            max_edge_len: compiled.max_edge_len,
            max_radius: compiled.max_radius,
            prev_roots: roots,
            settings,
            gl,
            clump_count: compiled.clump_count,
            center: compiled.center,
            time: 0.0,
        })
    }

    fn rebuild_bind_group(&mut self) {
        self.bind_group = create_bind_group(
            &self.device,
            &self.bgl,
            &self.uniform,
            &self.strands_buf,
            &self.rest_buf,
            &self.state_buf,
            &self.roots_buf,
            &self.prims_buf,
            &self.mesh_buf,
            &self.grid_buf,
            &self.scratch_buf,
        );
    }

    fn ensure_dynamic_buffers(
        &mut self,
        substeps: u32,
        prims_bytes: u64,
        mesh_bytes: u64,
    ) -> Result<(), Error> {
        let limits = self.device.limits();
        let max_bind = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if prims_bytes > max_bind || mesh_bytes > max_bind {
            return Err(Error::Invalid(
                "colliders exceed GPU adapter max storage buffer size",
            ));
        }
        let mut dirty = false;
        if substeps > self.uniform_cap_substeps {
            self.uniform_cap_substeps = substeps;
            self.uniform = make_buf(
                &self.device,
                "groom params",
                u64::from(self.uniform_stride) * u64::from(substeps),
                Usage::UNIFORM | Usage::COPY_DST,
            );
            dirty = true;
        }
        if prims_bytes > self.prims_buf.size() {
            self.prims_buf = make_buf(
                &self.device,
                "groom prims",
                prims_bytes.next_power_of_two().min(max_bind),
                Usage::STORAGE | Usage::COPY_DST,
            );
            dirty = true;
        }
        if mesh_bytes > self.mesh_buf.size() {
            self.mesh_buf = make_buf(
                &self.device,
                "groom mesh",
                mesh_bytes.next_power_of_two().min(max_bind),
                Usage::STORAGE | Usage::COPY_DST,
            );
            dirty = true;
        }
        let gl = grid_layout(&self.settings, self.point_count, self.clump_count)?;
        if gl.bytes > self.grid_buf.size()
            || gl.buckets != self.gl.buckets
            || gl.diag_off != self.gl.diag_off
        {
            if gl.bytes > max_bind {
                return Err(Error::Invalid(
                    "interaction grid exceeds GPU adapter max storage buffer size",
                ));
            }
            self.grid_buf = make_buf(
                &self.device,
                "groom grid",
                gl.bytes,
                Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
            );
            self.gl = gl;
            dirty = true;
        }
        if dirty {
            self.rebuild_bind_group();
        }
        Ok(())
    }

    /// Overwrite current particle positions on the GPU and zero velocities.
    pub fn set_positions(&mut self, points: &[[f32; 3]]) -> Result<(), Error> {
        self.set_state(points, None)
    }

    /// Overwrite current particle positions and optional world-space velocities on the GPU.
    pub fn set_state(
        &mut self,
        points: &[[f32; 3]],
        velocities: Option<&[[f32; 3]]>,
    ) -> Result<(), Error> {
        self.set_state_with_orientations(points, velocities, None)
    }

    /// Overwrite current particle positions, optional world-space velocities, and
    /// optional per-edge material-frame orientations (`[qx, qy, qz, qw]`, length
    /// `edge_count`) on the GPU so axial twist is preserved drift-free across
    /// restarts and frame-by-frame raw calls.
    pub fn set_state_with_orientations(
        &mut self,
        points: &[[f32; 3]],
        velocities: Option<&[[f32; 3]]>,
        orientations: Option<&[[f32; 4]]>,
    ) -> Result<(), Error> {
        if points.len() != self.point_count || points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("invalid solver position override"));
        }
        if let Some(vels) = velocities
            && (vels.len() != self.point_count || vels.iter().flatten().any(|v| !v.is_finite()))
        {
            return Err(Error::Invalid("invalid solver velocity override"));
        }
        let edge_count = self.point_count.saturating_sub(self.strands.len());
        if let Some(qs) = orientations
            && (qs.len() != edge_count
                || qs.iter().any(|&q| {
                    let v = Quat::from_array(q);
                    !v.is_finite() || v.length_squared() <= 1e-12
                }))
        {
            return Err(Error::Invalid("invalid solver orientation override"));
        }
        let mut particles = vec![bytemuck::Zeroable::zeroed(); self.point_count];
        let mut e_cursor = 0usize;
        for (s, st) in self.strands.iter().enumerate() {
            let start = st.offset as usize;
            let len = st.len as usize;
            let mut prev_q = self.prev_roots[s].1;
            for i in 0..len {
                let idx = start + i;
                let xyz = points[idx];
                let pos = [xyz[0], xyz[1], xyz[2], f32::from_bits(s as u32)];
                let vel = match velocities {
                    Some(vs) => [vs[idx][0], vs[idx][1], vs[idx][2], 0.0],
                    None => [0.0; 4],
                };
                let q = if i + 1 < len {
                    let nq = if let Some(qs) = orientations {
                        let raw = Quat::from_array(qs[e_cursor + i]);
                        if (raw.length_squared() - 1.0).abs() > 1e-6 {
                            raw.normalize()
                        } else {
                            raw
                        }
                    } else {
                        let a = Vec3::from(xyz);
                        let b = Vec3::from(points[idx + 1]);
                        let t = crate::collider::safe_unit(b - a, prev_q * Vec3::Z);
                        crate::transport(prev_q, t)
                    };
                    prev_q = nq;
                    nq
                } else {
                    prev_q
                };
                let qa = q.to_array();
                particles[idx] = GpuParticle {
                    pos,
                    prev_pos: pos,
                    vel,
                    quat: qa,
                    prev_quat: qa,
                    ang_vel: [0.0; 4],
                };
            }
            e_cursor += len - 1;
        }
        self.queue
            .write_buffer(&self.state_buf, 0, bytemuck::cast_slice(&particles));
        Ok(())
    }

    fn contact_cell_size(&self) -> f32 {
        let max_r = self.max_radius.max(self.settings.interaction.contact_radius);
        self.settings
            .interaction
            .cell_size
            .max(self.max_edge_len + 2.0 * max_r + 1e-4)
    }

    fn upload_frame_inputs(
        &mut self,
        input: &StepInput<'_>,
        substeps: u32,
    ) -> Result<UploadedFrame, Error> {
        input.colliders.validate()?;
        for f in input.force_fields {
            f.validate()?;
        }
        if let Some(skin) = input.skin {
            skin.validate()?;
        }
        let wind = input.wind.unwrap_or(self.settings.wind);
        if wind.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("non-finite wind"));
        }
        let (roots, next_roots) = eval_roots(
            &self.bindings,
            input.rigid,
            input.skin,
            input.root_frames,
            &self.prev_roots,
        )?;
        let (prims, cap_off, field_off) = pack_prims(input.colliders, input.force_fields);
        let (mesh_data, tri_off, vert_off, has_mesh, max_depth) = match &input.colliders.mesh {
            Some(m) if !m.is_empty() => {
                let (d, to, vo) = m.pack_gpu();
                (d, to, vo, true, m.max_penetration_depth)
            }
            _ => (vec![[0.0; 4]], 0, 0, false, 0.025),
        };
        let prims_bytes = (prims.len() * 16) as u64;
        let mesh_bytes = (mesh_data.len() * 16) as u64;
        self.ensure_dynamic_buffers(substeps, prims_bytes, mesh_bytes)?;
        self.queue
            .write_buffer(&self.roots_buf, 0, bytemuck::cast_slice(&roots));
        self.queue
            .write_buffer(&self.prims_buf, 0, bytemuck::cast_slice(&prims));
        if has_mesh {
            self.queue
                .write_buffer(&self.mesh_buf, 0, bytemuck::cast_slice(&mesh_data));
        }
        Ok(UploadedFrame {
            next_roots,
            offsets: [cap_off, field_off, tri_off, vert_off],
            has_mesh,
            max_depth,
            wind,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn write_substep_uniforms(
        &self,
        input: &StepInput<'_>,
        offsets: [u32; 4],
        has_mesh: bool,
        max_depth: f32,
        wind: [f32; 3],
        vel_reset: bool,
    ) -> (u32, u32, u32, u32) {
        self.write_substep_uniforms_ex(input, offsets, has_mesh, max_depth, wind, vel_reset, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_substep_uniforms_ex(
        &self,
        input: &StepInput<'_>,
        offsets: [u32; 4],
        has_mesh: bool,
        max_depth: f32,
        wind: [f32; 3],
        vel_reset: bool,
        settle: Option<(f32, u32)>,
    ) -> (u32, u32, u32, u32) {
        let s = self.settings;
        let h = 1.0 / (s.fps * s.substeps as f32);
        let drag_base = s.air_density / (s.density * PI);
        let eulerian = s.interaction.has_eulerian();
        let self_contact = s.interaction.self_contact;
        let contact_cell = self.contact_cell_size();
        let max_dim = self.device.limits().max_compute_workgroups_per_dimension;
        let use_wg = self.use_wg_path();
        let solve_groups = if use_wg {
            self.strands.len() as u32
        } else {
            (self.strands.len() as u32).div_ceil(64)
        };
        let (solve_gx, solve_gy) = dispatch_2d(solve_groups, max_dim);
        let (scat_gx, scat_gy) = dispatch_2d((self.point_count as u32).div_ceil(128), max_dim);
        let (ftl_gx, _) = dispatch_2d((self.strands.len() as u32).div_ceil(64), max_dim);

        let mut buf = vec![0u8; (self.uniform_stride * s.substeps) as usize];
        for k in 0..s.substeps {
            let mut flags = 0u32;
            if eulerian {
                flags |= 1;
            }
            if vel_reset && k == 0 {
                flags |= 2;
            }
            if has_mesh {
                flags |= 4;
            }
            if settle.is_some() {
                flags |= 8;
            }
            if self_contact {
                flags |= 16;
            }
            let p = GpuParams {
                gravity_h: [s.gravity[0], s.gravity[1], s.gravity[2], h],
                wind_t: [wind[0], wind[1], wind[2], self.time + k as f32 * h],
                turb: [s.wind_turbulence, s.wind_frequency, s.wind_speed, s.fps],
                cosserat: [
                    s.bend_compliance,
                    s.twist_compliance,
                    s.root_stiffness,
                    s.stiffness_taper,
                ],
                drag: [
                    (-h * s.damping).exp(),
                    (-h * s.angular_damping).exp(),
                    drag_base * s.normal_drag,
                    drag_base * s.tangent_drag,
                ],
                contact: [s.margin, s.static_friction, s.kinetic_friction, max_depth],
                interact0: [
                    s.interaction.cell_size,
                    s.interaction.repulsion,
                    s.interaction.target_density,
                    1.0 - (-s.interaction.friction * h).exp(),
                ],
                interact1: [
                    s.interaction.clump,
                    s.interaction.cohesion,
                    k as f32 / s.substeps as f32,
                    (k + 1) as f32 / s.substeps as f32,
                ],
                center_ftl: [
                    self.center.x,
                    self.center.y,
                    self.center.z,
                    settle.map_or(0.0, |(tol, _)| tol),
                ],
                counts: [
                    self.strands.len() as u32,
                    self.point_count as u32,
                    s.iterations,
                    flags,
                ],
                prim_counts: [
                    input.colliders.spheres.len() as u32,
                    input.colliders.capsules.len() as u32,
                    input.force_fields.len() as u32,
                    self.gl.buckets,
                ],
                offsets,
                layout: [
                    self.clump_count,
                    self.gl.clump_off,
                    self.gl.diag_off,
                    solve_gx,
                ],
                dispatch: [
                    scat_gx,
                    k,
                    s.substeps,
                    settle.map_or(0, |(_, max_steps)| max_steps),
                ],
                self_col: [contact_cell, s.interaction.contact_radius, 0.0, 0.0],
                self_layout: [
                    self.gl.seg_head_off,
                    self.gl.seg_next_off,
                    self.gl.seg_acc_off,
                    ftl_gx,
                ],
            };
            let base = (k * self.uniform_stride) as usize;
            buf[base..base + size_of::<GpuParams>()].copy_from_slice(bytemuck::bytes_of(&p));
        }
        self.queue.write_buffer(&self.uniform, 0, &buf);
        (solve_gx, solve_gy, scat_gx, scat_gy)
    }

    fn use_wg_path(&self) -> bool {
        wg_path_short(self.max_strand_len)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_coupled_substep(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        spipe: &wgpu::ComputePipeline,
        k: u32,
        solve_gx: u32,
        solve_gy: u32,
        scat_gx: u32,
        scat_gy: u32,
    ) {
        let dyn_off = [k * self.uniform_stride];
        let eulerian = self.settings.interaction.has_eulerian();
        let self_contact = self.settings.interaction.self_contact;
        if eulerian {
            let euler_bytes = u64::from(self.gl.seg_head_off) * 4;
            if euler_bytes > 0 {
                encoder.clear_buffer(&self.grid_buf, 0, Some(euler_bytes));
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("groom substep"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bind_group, &dyn_off);
            if eulerian {
                pass.set_pipeline(&self.scatter_pipe);
                pass.dispatch_workgroups(scat_gx, scat_gy, 1);
            }
            pass.set_pipeline(spipe);
            pass.dispatch_workgroups(solve_gx, solve_gy, 1);
        }
        if self_contact {
            let seg_off = u64::from(self.gl.seg_head_off) * 4;
            let seg_bytes = u64::from(self.gl.diag_off - self.gl.seg_head_off) * 4;
            let max_dim = self.device.limits().max_compute_workgroups_per_dimension;
            let (ftl_gx, ftl_gy) = dispatch_2d((self.strands.len() as u32).div_ceil(64), max_dim);
            for ci in 0..CONTACT_ITERS {
                encoder.clear_buffer(&self.grid_buf, seg_off, Some(seg_bytes));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("groom self-contact"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &self.bind_group, &dyn_off);
                pass.set_pipeline(&self.seg_hash_pipe);
                pass.dispatch_workgroups(scat_gx, scat_gy, 1);
                pass.set_pipeline(&self.seg_solve_pipe);
                pass.dispatch_workgroups(scat_gx, scat_gy, 1);
                pass.set_pipeline(&self.seg_apply_pipe);
                pass.dispatch_workgroups(scat_gx, scat_gy, 1);
                if ci + 1 < CONTACT_ITERS {
                    pass.set_pipeline(&self.seg_ftl_pipe);
                    pass.dispatch_workgroups(ftl_gx, ftl_gy, 1);
                }
            }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("groom self-contact align"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bind_group, &dyn_off);
            pass.set_pipeline(&self.seg_align_pipe);
            pass.dispatch_workgroups(scat_gx, scat_gy, 1);
        }
    }

    fn encode_step(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        solve_gx: u32,
        solve_gy: u32,
        scat_gx: u32,
        scat_gy: u32,
    ) {
        let interact = self.settings.interaction.is_active();
        let diag_byte_off = u64::from(self.gl.diag_off) * 4;
        encoder.clear_buffer(&self.grid_buf, diag_byte_off, Some((DIAG_WORDS * 4) as u64));
        let spipe = if self.use_wg_path() {
            &self.solve_wg_pipe
        } else {
            &self.solve_pipe
        };
        if !interact {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("groom substeps"),
                timestamp_writes: None,
            });
            pass.set_pipeline(spipe);
            for k in 0..self.settings.substeps {
                pass.set_bind_group(0, &self.bind_group, &[k * self.uniform_stride]);
                pass.dispatch_workgroups(solve_gx, solve_gy, 1);
            }
        } else {
            for k in 0..self.settings.substeps {
                self.encode_coupled_substep(encoder, spipe, k, solve_gx, solve_gy, scat_gx, scat_gy);
            }
        }
    }

    /// Advance the GPU simulation by one frame (`1 / settings.fps`) and read back positions.
    pub fn step(&mut self, input: &StepInput<'_>) -> Result<GroomFrame, Error> {
        let t_start = Instant::now();
        let UploadedFrame {
            next_roots,
            offsets,
            has_mesh,
            max_depth,
            wind,
        } = self.upload_frame_inputs(input, self.settings.substeps)?;
        let (sgx, sgy, cgx, cgy) =
            self.write_substep_uniforms(input, offsets, has_mesh, max_depth, wind, false);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("groom step"),
            });
        self.encode_step(&mut encoder, sgx, sgy, cgx, cgy);
        let diag_byte_off = u64::from(self.gl.diag_off) * 4;
        encoder.copy_buffer_to_buffer(
            &self.grid_buf,
            diag_byte_off,
            &self.diag_staging,
            0,
            (DIAG_WORDS * 4) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.state_buf,
            0,
            &self.state_staging,
            0,
            self.state_buf.size(),
        );
        let sub = self.queue.submit([encoder.finish()]);

        // Map both staging buffers before polling once.
        let (tx_d, rx_d) = mpsc::channel();
        self.diag_staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx_d.send(r);
            });
        let (tx_s, rx_s) = mpsc::channel();
        self.state_staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx_s.send(r);
            });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub),
                timeout: Some(Duration::from_secs(60)),
            })
            .map_err(|e| Error::Gpu(e.to_string()))?;
        rx_d.recv_timeout(Duration::from_secs(10))
            .map_err(|e| Error::Gpu(e.to_string()))?
            .map_err(|e| Error::Gpu(e.to_string()))?;
        rx_s.recv_timeout(Duration::from_secs(10))
            .map_err(|e| Error::Gpu(e.to_string()))?
            .map_err(|e| Error::Gpu(e.to_string()))?;

        let dview = self
            .diag_staging
            .slice(..)
            .get_mapped_range()
            .map_err(|e| Error::Gpu(e.to_string()))?;
        let words: &[i32] = bytemuck::cast_slice(&dview);
        let bad = words[5] != 0;
        let mut diag = GroomDiagnostics {
            peak_strain: f32::from_bits(words[0] as u32),
            max_penetration: f32::from_bits(words[1] as u32),
            max_disp: f32::from_bits(words[2] as u32),
            max_speed: f32::from_bits(words[3] as u32),
            contacts: words[4].max(0) as u32,
            elapsed_ms: 0.0,
        };
        drop(dview);
        self.diag_staging.unmap();

        let sview = self
            .state_staging
            .slice(..)
            .get_mapped_range()
            .map_err(|e| Error::Gpu(e.to_string()))?;
        let particles: &[GpuParticle] = bytemuck::cast_slice(&sview);
        let mut points = Vec::with_capacity(self.point_count);
        let mut velocities = Vec::with_capacity(self.point_count);
        let mut sum = Vec3::ZERO;
        let mut finite = !bad;
        for p in particles {
            finite &= p.pos[0].is_finite() & p.pos[1].is_finite() & p.pos[2].is_finite();
            points.push([p.pos[0], p.pos[1], p.pos[2]]);
            velocities.push([p.vel[0], p.vel[1], p.vel[2]]);
            sum += Vec3::new(p.pos[0], p.pos[1], p.pos[2]);
        }
        let mut orientations =
            Vec::with_capacity(self.point_count.saturating_sub(self.strands.len()));
        for st in &self.strands {
            let start = st.offset as usize;
            let len = st.len as usize;
            for e in 0..len - 1 {
                orientations.push(particles[start + e].quat);
            }
        }
        drop(sview);
        self.state_staging.unmap();

        if !finite {
            return Err(Error::Gpu("non-finite GPU groom state".into()));
        }
        if self.settings.interaction.clump > 0.0 && self.point_count > 0 {
            self.center = sum / self.point_count as f32;
        }
        self.prev_roots = next_roots;
        self.time += 1.0 / self.settings.fps;
        diag.elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        Ok(GroomFrame {
            points,
            velocities,
            orientations,
            diagnostics: diag,
        })
    }

    /// Fast, 100% GPU-resident, single-submission one-shot equilibrium settler.
    /// Zero CPU↔GPU round-trips inside the settle loop:
    /// - Uncoupled grooms execute a single fused `settle_fused` dispatch with
    ///   per-strand early exit once settled for 3 consecutive steps.
    /// - Coupled (Eulerian grid) grooms execute all steps + GPU-side `settle_check`
    ///   in a single command-buffer submission, skipping remaining steps on-device
    ///   once converged.
    pub fn settle(
        &mut self,
        input: &StepInput<'_>,
        params: SettleParams,
    ) -> Result<SettleReport, Error> {
        params.validate()?;
        let t_start = Instant::now();
        let saved = self.settings;
        let mut cfg = saved;
        cfg.fps = 1.0 / params.dt;
        cfg.substeps = params.substeps;
        cfg.iterations = params.iterations;
        cfg.damping = params.damping;
        cfg.angular_damping = params.damping.max(200.0);
        cfg.wind_turbulence = 0.0;
        let eff_wind = input.wind.unwrap_or(saved.wind);
        if eff_wind == [0.0; 3] {
            cfg.air_density = 0.0;
        }
        self.settings = cfg;

        let res = (|| -> Result<SettleReport, Error> {
            let UploadedFrame {
                next_roots,
                offsets,
                has_mesh,
                max_depth,
                wind,
            } = self.upload_frame_inputs(input, cfg.substeps)?;
            let interact = cfg.interaction.is_active();
            let (sgx, sgy, cgx, cgy) = self.write_substep_uniforms_ex(
                input,
                offsets,
                has_mesh,
                max_depth,
                wind,
                params.velocity_reset,
                Some((params.tolerance, params.max_steps)),
            );
            let diag_byte_off = u64::from(self.gl.diag_off) * 4;
            let diag_bytes = (DIAG_WORDS * 4) as u64;

            let mut encoder =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("groom settle single-submit"),
                    });
            encoder.clear_buffer(&self.grid_buf, diag_byte_off, Some(diag_bytes));

            if !interact {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("groom settle_fused"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &self.bind_group, &[0]);
                pass.set_pipeline(if self.use_wg_path() {
                    &self.settle_wg_pipe
                } else {
                    &self.settle_fused_pipe
                });
                pass.dispatch_workgroups(sgx, sgy, 1);
            } else {
                let spipe = if self.use_wg_path() {
                    &self.solve_wg_pipe
                } else {
                    &self.solve_pipe
                };
                // Submit coupled settle in bounded batches so arbitrarily large
                // `max_steps` never bloat a single command buffer and stop as soon
                // as `settle_check` sets the on-device converged flag.
                const BATCH_STEPS: u32 = 8;
                let mut done_steps = 0u32;
                while done_steps < params.max_steps {
                    let take = (params.max_steps - done_steps).min(BATCH_STEPS);
                    for _ in 0..take {
                        for k in 0..cfg.substeps {
                            self.encode_coupled_substep(&mut encoder, spipe, k, sgx, sgy, cgx, cgy);
                        }
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("groom settle_check"),
                            timestamp_writes: None,
                        });
                        pass.set_bind_group(0, &self.bind_group, &[0]);
                        pass.set_pipeline(&self.settle_check_pipe);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    done_steps += take;
                    if done_steps < params.max_steps {
                        encoder.copy_buffer_to_buffer(
                            &self.grid_buf,
                            diag_byte_off,
                            &self.diag_staging,
                            0,
                            diag_bytes,
                        );
                        let sub = self.queue.submit([encoder.finish()]);
                        let (tx, rx) = mpsc::channel();
                        self.diag_staging
                            .slice(..)
                            .map_async(wgpu::MapMode::Read, move |r| {
                                let _ = tx.send(r);
                            });
                        self.device
                            .poll(wgpu::PollType::Wait {
                                submission_index: Some(sub),
                                timeout: Some(Duration::from_secs(60)),
                            })
                            .map_err(|e| Error::Gpu(e.to_string()))?;
                        rx.recv_timeout(Duration::from_secs(10))
                            .map_err(|e| Error::Gpu(e.to_string()))?
                            .map_err(|e| Error::Gpu(e.to_string()))?;
                        let dview = self
                            .diag_staging
                            .slice(..)
                            .get_mapped_range()
                            .map_err(|e| Error::Gpu(e.to_string()))?;
                        let words: &[i32] = bytemuck::cast_slice(&dview);
                        let stop = words[6] != 0 || words[5] != 0;
                        drop(dview);
                        self.diag_staging.unmap();
                        encoder = self.device.create_command_encoder(
                            &wgpu::CommandEncoderDescriptor {
                                label: Some("groom settle batch"),
                            },
                        );
                        if stop {
                            break;
                        }
                    }
                }
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("groom zero_vel"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &self.bind_group, &[0]);
                pass.set_pipeline(&self.zero_vel_pipe);
                pass.dispatch_workgroups(cgx, cgy, 1);
            }

            encoder.copy_buffer_to_buffer(
                &self.grid_buf,
                diag_byte_off,
                &self.diag_staging,
                0,
                diag_bytes,
            );
            encoder.copy_buffer_to_buffer(
                &self.state_buf,
                0,
                &self.state_staging,
                0,
                self.state_buf.size(),
            );
            let sub = self.queue.submit([encoder.finish()]);

            let (tx_d, rx_d) = mpsc::channel();
            self.diag_staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx_d.send(r);
                });
            let (tx_s, rx_s) = mpsc::channel();
            self.state_staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx_s.send(r);
                });
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(sub),
                    timeout: Some(Duration::from_secs(60)),
                })
                .map_err(|e| Error::Gpu(e.to_string()))?;
            rx_d.recv_timeout(Duration::from_secs(10))
                .map_err(|e| Error::Gpu(e.to_string()))?
                .map_err(|e| Error::Gpu(e.to_string()))?;
            rx_s.recv_timeout(Duration::from_secs(10))
                .map_err(|e| Error::Gpu(e.to_string()))?
                .map_err(|e| Error::Gpu(e.to_string()))?;

            let dview = self
                .diag_staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| Error::Gpu(e.to_string()))?;
            let words: &[i32] = bytemuck::cast_slice(&dview);
            let bad = words[5] != 0;
            let converged = if !interact {
                words[8] == 0
            } else {
                words[6] != 0
            };
            let steps = words[7].max(0) as u32;
            let peak_strain = f32::from_bits(words[9] as u32);
            let max_penetration = f32::from_bits(words[10] as u32);
            let max_disp = f32::from_bits(words[11] as u32);
            drop(dview);
            self.diag_staging.unmap();

            let sview = self
                .state_staging
                .slice(..)
                .get_mapped_range()
                .map_err(|e| Error::Gpu(e.to_string()))?;
            let particles: &[GpuParticle] = bytemuck::cast_slice(&sview);
            let mut points = Vec::with_capacity(self.point_count);
            let mut finite = !bad
                && peak_strain.is_finite()
                && max_penetration.is_finite()
                && max_disp.is_finite();
            for p in particles {
                finite &= p.pos[0].is_finite() & p.pos[1].is_finite() & p.pos[2].is_finite();
                points.push([p.pos[0], p.pos[1], p.pos[2]]);
            }
            let mut orientations =
                Vec::with_capacity(self.point_count.saturating_sub(self.strands.len()));
            for st in &self.strands {
                let start = st.offset as usize;
                let len = st.len as usize;
                for e in 0..len - 1 {
                    orientations.push(particles[start + e].quat);
                }
            }
            drop(sview);
            self.state_staging.unmap();
            if !finite {
                return Err(Error::Gpu("non-finite GPU groom settle state".into()));
            }
            self.prev_roots = next_roots;

            let g = saved.gravity;
            let (gx, gy, gz) = (f64::from(g[0]), f64::from(g[1]), f64::from(g[2]));
            let final_e: f64 = points
                .iter()
                .zip(&self.point_masses)
                .map(|(p, &m)| {
                    -m * (gx * f64::from(p[0]) + gy * f64::from(p[1]) + gz * f64::from(p[2]))
                })
                .sum();

            Ok(SettleReport {
                points,
                orientations,
                steps,
                converged,
                max_disp,
                peak_strain,
                max_penetration,
                energy_history: vec![final_e],
                elapsed_ms: t_start.elapsed().as_secs_f64() * 1000.0,
            })
        })();

        self.settings = saved;
        res
    }
}

fn grid_layout(
    settings: &GroomSettings,
    point_count: usize,
    clump_count: u32,
) -> Result<GridLayout, Error> {
    let buckets = if settings.interaction.is_active() {
        settings.interaction.resolved_buckets(point_count)
    } else {
        64
    };
    let clump_off = buckets
        .checked_mul(8)
        .ok_or(Error::Invalid("grid size overflow"))?;
    let clump_words = if settings.interaction.clump > 0.0 {
        clump_count
            .checked_mul(CLUMP_BINS as u32 * 4)
            .ok_or(Error::Invalid("clump buffer overflow"))?
    } else {
        4
    };
    let seg_head_off = clump_off
        .checked_add(clump_words)
        .ok_or(Error::Invalid("grid size overflow"))?;
    let (seg_next_off, seg_acc_off, diag_off) = if settings.interaction.self_contact {
        let np = u32::try_from(point_count).map_err(|_| Error::Invalid("grid size overflow"))?;
        let next_off = seg_head_off
            .checked_add(buckets)
            .ok_or(Error::Invalid("grid size overflow"))?;
        let acc_off = next_off
            .checked_add(np)
            .ok_or(Error::Invalid("grid size overflow"))?;
        let acc_words = np
            .checked_mul(4)
            .ok_or(Error::Invalid("grid size overflow"))?;
        let doff = acc_off
            .checked_add(acc_words)
            .ok_or(Error::Invalid("grid size overflow"))?;
        (next_off, acc_off, doff)
    } else {
        (seg_head_off, seg_head_off, seg_head_off)
    };
    let total_words = u64::from(diag_off) + DIAG_WORDS as u64;
    Ok(GridLayout {
        buckets,
        clump_off,
        seg_head_off,
        seg_next_off,
        seg_acc_off,
        diag_off,
        bytes: total_words * 4,
    })
}

#[allow(clippy::too_many_arguments)]
fn create_bind_group(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    strands: &wgpu::Buffer,
    rest: &wgpu::Buffer,
    state: &wgpu::Buffer,
    roots: &wgpu::Buffer,
    prims: &wgpu::Buffer,
    mesh: &wgpu::Buffer,
    grid: &wgpu::Buffer,
    scratch: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let bufs = [
        uniform, strands, rest, state, roots, prims, mesh, grid, scratch,
    ];
    let entries: [_; 9] = std::array::from_fn(|i| wgpu::BindGroupEntry {
        binding: i as u32,
        resource: if i == 0 {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: uniform,
                offset: 0,
                size: wgpu::BufferSize::new(size_of::<GpuParams>() as u64),
            })
        } else {
            bufs[i].as_entire_binding()
        },
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("groom bg"),
        layout: bgl,
        entries: &entries,
    })
}

/// Convenience one-shot GPU equilibrium settler.
pub fn settle_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    groom: &Groom,
    settings: GroomSettings,
    input: &StepInput<'_>,
    params: SettleParams,
) -> Result<SettleReport, Error> {
    let mut solver = GroomSolver::new(device, queue, groom, settings, input.rigid, input.skin)?;
    solver.settle(input, params)
}