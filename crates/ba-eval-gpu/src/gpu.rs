use super::{Mode, Plan};
use anyhow::{Result, ensure};
use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock, mpsc},
    time::Duration,
};
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline, Device, Queue, util::DeviceExt};

// One row per frame. Large meshes tile into z without exceeding 65535
// workgroups in any dimension. Only three storage bindings per dispatch.
const COMMON: &str = r#"
@group(0) @binding(0) var<storage,read> src:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read_write> dst:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> data:array<u32>;
@group(0) @binding(3) var<uniform> dims:vec4<u32>;
fn point(base:u32,i:u32)->vec3<f32> { return src[base+i].xyz; }
fn f(k:u32)->f32 { return bitcast<f32>(data[k]); }

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    let i = id.x + id.z*dims.z;
    if (i < dims.y) {
        dst[id.y*dims.y+i] = vec4<f32>(evaluate(i,id.y+dims.w,id.y*dims.x), 1.0);
    }
}
"#;

const OVERLAP_SHADER: &str = r#"
@group(0) @binding(0) var<storage,read> keys: array<vec4<u32>>;
@group(0) @binding(1) var<storage,read_write> bits: array<u32>;
@group(0) @binding(2) var<uniform> dims: vec4<u32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = dims.x;
    let words = dims.y;
    let idx = id.x;
    if (idx >= n * words) {
        return;
    }
    let i = idx / words;
    let word_index = idx % words;
    let a_min = keys[2u * i];
    let a_max = keys[2u * i + 1u];
    var mask: u32 = 0u;
    let first = word_index * 32u;
    for (var k: u32 = 0u; k < 32u; k = k + 1u) {
        let j = first + k;
        if (j > i && j < n) {
            let b_min = keys[2u * j];
            let b_max = keys[2u * j + 1u];
            if (a_min.x <= b_max.x && b_min.x <= a_max.x &&
                a_min.y <= b_max.y && b_min.y <= a_max.y &&
                a_min.z <= b_max.z && b_min.z <= a_max.z) {
                mask = mask | (1u << k);
            }
        }
    }
    bits[idx] = mask;
}
"#;

struct Context {
    // Keep the shared device lease alive with these cached pipelines.
    _context: Option<std::sync::Arc<ba_fluid_gpu::gpu_context::GpuContext>>,
    device: Device,
    queue: Queue,
    name: String,
    pipelines: HashMap<&'static str, ComputePipeline>,
}

impl Context {
    fn new() -> Result<Self> {
        let context = ba_fluid_gpu::gpu_context::GpuContext::acquire()?;
        let info = &context.summary;
        ensure!(info.device_type != "Cpu", "software adapter: {}", info.name);
        let device = context.device.clone();
        let queue = context.queue.clone();
        Ok(Self {
            device,
            queue,
            name: format!("{} ({})", info.name, info.backend),
            _context: Some(context),
            pipelines: HashMap::new(),
        })
    }

    fn pipeline(&mut self, shader: &'static str) -> Result<ComputePipeline> {
        self.compile_pipeline(shader, format!("{COMMON}\n{shader}"))
    }

    fn raw_pipeline(&mut self, key: &'static str, source: &'static str) -> Result<ComputePipeline> {
        self.compile_pipeline(key, source.to_string())
    }

    fn compile_pipeline(&mut self, key: &'static str, source: String) -> Result<ComputePipeline> {
        if let Some(p) = self.pipelines.get(key) {
            return Ok(p.clone());
        }
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("mesh.evaluate"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let p = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("mesh.evaluate"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        if let Some(e) = pollster::block_on(scope.pop()) {
            anyhow::bail!("{e}");
        }
        self.pipelines.insert(key, p.clone());
        Ok(p)
    }
}

fn upload<T: bytemuck::Pod>(device: &Device, values: &[T], usage: Usage) -> Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(values),
        usage,
    })
}

struct Dispatch {
    dims: Buffer,
    pipeline: ComputePipeline,
    bindings: wgpu::BindGroup,
    groups: [u32; 3],
}

pub(super) struct Batch {
    device: Device,
    queue: Queue,
    pub adapter: String,
    steps: Vec<Dispatch>,
    output: [Buffer; 2],
    output_bytes: u64,
    frames: u32,
    offset: u32,
    staging: Option<Buffer>,
    tables: Vec<Buffer>,
    pub ambiguity: Option<Buffer>,
    pub total: u64,
}

type Points = Vec<[f32; 3]>;
static GPU: OnceLock<Mutex<Option<Context>>> = OnceLock::new();

/// Existing batches own their pipelines and handles until submission ends.
pub fn release_idle() {
    if let Some(mut cache) = GPU.get().and_then(|gpu| gpu.try_lock().ok()) {
        *cache = None;
    }
}

fn ordered_key(x: f32) -> u32 {
    let bits = x.to_bits();
    if bits & 0x8000_0000 == 0 {
        bits ^ 0x8000_0000
    } else {
        !bits
    }
}

/// Computes a row-major lower-triangle adjacency bitset: bit `j` of row `i`'s
/// word is set for overlapping `i < j`. Bounds must already be widened for
/// conservative GPU comparisons.
pub(super) fn overlap_bitset(bounds: &[[[f32; 3]; 2]]) -> Result<Vec<u32>> {
    let n = bounds.len();
    let words = n.div_ceil(32);
    let mut keys = Vec::with_capacity(2 * n);
    for [min, max] in bounds {
        keys.push([
            ordered_key(min[0]),
            ordered_key(min[1]),
            ordered_key(min[2]),
            0,
        ]);
        keys.push([
            ordered_key(max[0]),
            ordered_key(max[1]),
            ordered_key(max[2]),
            0,
        ]);
    }
    let mut gpu = GPU
        .get_or_init(Default::default)
        .lock()
        .map_err(|_| anyhow::anyhow!("GPU unavailable"))?;
    if gpu.is_none() {
        *gpu = Some(Context::new()?);
    }
    let ctx = gpu.as_mut().unwrap();
    let limits = ctx.device.limits();
    let binding = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    let bits_bytes = (n * words * 4) as u64;
    let keys_bytes = (keys.len() * 16) as u64;
    let groups = (n * words).div_ceil(128) as u32;
    ensure!(
        bits_bytes <= binding
            && keys_bytes <= binding
            && limits.max_storage_buffers_per_shader_stage >= 2
            && limits.max_compute_workgroup_size_x >= 128
            && limits.max_compute_invocations_per_workgroup >= 128
            && limits.max_uniform_buffers_per_shader_stage >= 1
            && limits.max_uniform_buffer_binding_size >= 16
            && groups <= limits.max_compute_workgroups_per_dimension,
        "overlap dispatch exceeds adapter limits"
    );
    let pipeline = ctx.raw_pipeline("overlap_pairs", OVERLAP_SHADER)?;
    let d = &ctx.device;
    let validation = d.push_error_scope(wgpu::ErrorFilter::Validation);
    let oom = d.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let keys_buf = upload(d, &keys, Usage::STORAGE);
    let bits_buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("overlap.bitset"),
        size: bits_bytes,
        usage: Usage::STORAGE | Usage::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("overlap.readback"),
        size: bits_bytes,
        usage: Usage::COPY_DST | Usage::MAP_READ,
        mapped_at_creation: false,
    });
    let dims = upload(
        d,
        &[n as u32, words as u32, 0, 0],
        Usage::UNIFORM | Usage::COPY_DST,
    );
    let bindings = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("overlap.bitset"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: keys_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: bits_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: dims.as_entire_binding(),
            },
        ],
    });
    let mut encoder = d.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&bits_buf, 0, &staging, 0, bits_bytes);
    let submitted = ctx.queue.submit([encoder.finish()]);
    let errors = [
        pollster::block_on(oom.pop()),
        pollster::block_on(validation.pop()),
    ];
    if let Some(e) = errors.into_iter().flatten().next() {
        anyhow::bail!("{e}");
    }
    let slice = staging.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let bits = (|| -> Result<Vec<u32>> {
        d.poll(wgpu::PollType::Wait {
            submission_index: Some(submitted),
            timeout: Some(Duration::from_secs(30)),
        })?;
        rx.recv_timeout(Duration::from_secs(5))??;
        let mapped = slice.get_mapped_range()?;
        let bytes: &[u8] = &mapped;
        Ok(bytemuck::cast_slice(bytes).to_vec())
    })();
    staging.unmap();
    bits
}

impl Batch {
    pub fn new(positions: &[[f32; 3]], plan: &Plan, budget: u64) -> Result<Self> {
        let mut gpu = GPU
            .get_or_init(Default::default)
            .lock()
            .map_err(|_| anyhow::anyhow!("GPU unavailable"))?;
        if gpu.is_none() {
            *gpu = Some(Context::new()?);
        }
        Self::prepare(gpu.as_mut().unwrap(), positions, plan, budget)
    }

    pub fn resident(
        device: &Device,
        queue: &Queue,
        positions: &[[f32; 3]],
        plan: &Plan,
        budget: u64,
    ) -> Result<Self> {
        let mut ctx = Context {
            _context: None,
            device: device.clone(),
            queue: queue.clone(),
            name: String::new(),
            pipelines: HashMap::new(),
        };
        Self::prepare(&mut ctx, positions, plan, budget)
    }

    fn prepare(
        ctx: &mut Context,
        positions: &[[f32; 3]],
        plan: &Plan,
        budget: u64,
    ) -> Result<Self> {
        let passes = &plan.passes;
        let frames = plan.mode.frames();
        let resident = plan.mode == Mode::Resident;
        let limits = ctx.device.limits();
        let binding = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let n = positions.len();
        let count = passes.last().map_or(n, |p| p.count);
        let bytes = (16 * count * frames) as u64;
        let max_count = passes.iter().map(|p| p.count).max().unwrap_or(n).max(n);
        let scratch = (16 * max_count * frames) as u64;
        let copies = if passes.len() == 1 { frames } else { 1 };
        let work_count = if resident {
            passes.iter().map(|p| p.repeats).sum::<usize>().min(2)
        } else {
            2
        };
        let readback = if resident { 0 } else { 2 * bytes };
        let mut total = (16 * n * copies) as u64 + work_count as u64 * scratch + readback;
        let max_groups = limits.max_compute_workgroups_per_dimension;
        ensure!(
            scratch <= binding && readback <= limits.max_buffer_size,
            "batch exceeds adapter limits"
        );
        ensure!(
            passes.is_empty()
                || (limits.max_compute_workgroup_size_x >= 128
                    && limits.max_compute_invocations_per_workgroup >= 128
                    && limits.max_storage_buffers_per_shader_stage >= 3
                    && limits.max_uniform_buffers_per_shader_stage >= 1
                    && limits.max_uniform_buffer_binding_size >= 16
                    && frames as u32 <= max_groups
                    && (max_count as u32).div_ceil(128).div_ceil(max_groups) <= max_groups),
            "mesh dispatch exceeds adapter limits"
        );
        for p in passes {
            let size = 4 * p.data.len() as u64;
            ensure!(
                size > 0 && size <= binding && p.count > 0 && p.repeats > 0,
                "invalid kernel or oversized storage binding"
            );
            total += size + 16 * p.repeats as u64;
        }
        let guarded = passes.iter().any(|p| p.shader == crate::shrink::STREAM);
        if guarded {
            ensure!(
                limits.max_storage_buffers_per_shader_stage >= 4,
                "Shrinkwrap needs four storage bindings"
            );
            total += 8; // one shared status word and its staging copy
        }
        ensure!(total <= budget, "VRAM budget exceeded: {total} > {budget}");
        let pipelines = passes
            .iter()
            .map(|p| ctx.pipeline(p.shader))
            .collect::<Result<Vec<_>>>()?;
        let d = &ctx.device;
        let validation = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom = d.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = |size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let initial: Vec<[f32; 4]> = positions
            .iter()
            .cycle()
            .take(n * copies)
            .map(|&[x, y, z]| [x, y, z, 1.])
            .collect();
        let mut src = upload(d, &initial, Usage::STORAGE | Usage::COPY_SRC);
        let work: Vec<_> = (0..work_count)
            .map(|_| buffer(scratch, Usage::STORAGE | Usage::COPY_SRC))
            .collect();
        let staging = (!resident).then(|| buffer(readback, Usage::COPY_DST | Usage::MAP_READ));
        let ambiguity =
            guarded.then(|| buffer(4, Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST));
        let mut tables = Vec::new();
        let mut steps = Vec::new();
        let mut stride = if copies == frames { n } else { 0 };
        let mut previous = src.clone();
        for (pass, pipeline) in passes.iter().zip(pipelines) {
            let usage = if resident {
                Usage::STORAGE | Usage::COPY_DST
            } else {
                Usage::STORAGE
            };
            let table = upload(d, &pass.data, usage);
            let groups = (pass.count as u32).div_ceil(128);
            let x = groups.min(limits.max_compute_workgroups_per_dimension);
            for _ in 0..pass.repeats {
                let dst = &work[steps.len() % 2];
                let dims = upload(
                    d,
                    &[stride as u32, pass.count as u32, 128 * x, 0],
                    Usage::UNIFORM | Usage::COPY_DST,
                );
                let status = ambiguity
                    .as_ref()
                    .filter(|_| pass.shader == crate::shrink::STREAM);
                let entries = [&src, dst, &table, &dims]
                    .into_iter()
                    .chain(status)
                    .enumerate()
                    .map(|(i, b)| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: b.as_entire_binding(),
                    })
                    .collect::<Vec<_>>();
                let bindings = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                });
                steps.push(Dispatch {
                    dims,
                    pipeline: pipeline.clone(),
                    bindings,
                    groups: [x, frames as u32, groups.div_ceil(x)],
                });
                previous = src;
                src = dst.clone();
                stride = pass.count;
            }
            if resident {
                tables.push(table);
            }
        }
        let errors = [
            pollster::block_on(oom.pop()),
            pollster::block_on(validation.pop()),
        ];
        if let Some(e) = errors.into_iter().flatten().next() {
            anyhow::bail!("{e}");
        }
        Ok(Self {
            device: d.clone(),
            queue: ctx.queue.clone(),
            adapter: ctx.name.clone(),
            steps,
            output: [previous, src],
            output_bytes: bytes,
            frames: frames as u32,
            offset: 0,
            staging,
            tables,
            ambiguity,
            total,
        })
    }

    pub fn positions(&self) -> &Buffer {
        &self.output[1]
    }

    pub fn write(&self, table: usize, offset: u64, bytes: &[u8]) {
        self.queue.write_buffer(&self.tables[table], offset, bytes);
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, single: bool) {
        if self.steps.is_empty() {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for step in &self.steps {
            pass.set_pipeline(&step.pipeline);
            pass.set_bind_group(0, &step.bindings, &[]);
            let [x, y, z] = step.groups;
            pass.dispatch_workgroups(x, if single { 1 } else { y }, z);
        }
    }

    pub fn run(&mut self, frame: Option<u32>) -> Result<(Points, Points)> {
        let first = frame.unwrap_or(0);
        ensure!(first < self.frames, "frame outside pose batch");
        if first != self.offset {
            for step in &self.steps {
                self.queue
                    .write_buffer(&step.dims, 12, bytemuck::bytes_of(&first));
            }
            self.offset = first;
        }
        let bytes = if frame.is_some() {
            self.output_bytes / u64::from(self.frames)
        } else {
            self.output_bytes
        };
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode(&mut encoder, frame.is_some());
        let staging = self.staging.as_ref().expect("batch readback");
        for (i, buf) in self.output.iter().enumerate() {
            encoder.copy_buffer_to_buffer(buf, 0, staging, bytes * i as u64, bytes);
        }
        let submitted = self.queue.submit([encoder.finish()]);
        let slice = staging.slice(..2 * bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let read = || -> Result<(Points, Points)> {
            self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(submitted),
                timeout: Some(Duration::from_secs(120)),
            })?;
            rx.recv_timeout(Duration::from_secs(5))??;
            let mapped = slice.get_mapped_range()?;
            let (a, b) = mapped.split_at(bytes as usize);
            let unpack = |bytes: &[u8]| -> Result<Points> {
                let points: &[[f32; 4]] = bytemuck::cast_slice(bytes);
                ensure!(
                    points.as_flattened().iter().all(|x| x.is_finite()),
                    "non-finite GPU result"
                );
                Ok(points.iter().map(|&[x, y, z, _]| [x, y, z]).collect())
            };
            Ok((unpack(a)?, unpack(b)?))
        };
        let result = read();
        staging.unmap();
        result
    }
}

#[test]
#[ignore = "requires a hardware compute adapter"]
fn resident_matches_target_space_snap_across_submissions() -> Result<()> {
    use crate::{DEFAULT_BUDGET, Mesh, Modifier, Pose, Resident, evaluate};
    use glam::{Mat4, Vec3, Vec4};

    let Context { device, queue, .. } = Context::new()?;
    // Near an edge, exactly on the face, and away from the moving target.
    let mesh = Mesh {
        positions: vec![[50.001, 0.25, 0.001], [50., 0.25, -0.25], [3., 4., 0.]],
        faces: vec![vec![0, 1, 2]],
        edges: vec![[0, 1], [1, 2], [2, 0]],
    };
    let fixed = Resident::new(&device, &queue, &mesh, &[], 48)?;
    assert_eq!(fixed.bytes(), 48);
    let stack = |motion: Mat4, bone, space| {
        [
            Modifier::Shrinkwrap {
                triangles: vec![
                    [Vec3::ZERO, Vec3::X * 16., Vec3::Y * 16.]
                        .map(|p| motion.transform_point3(p).to_array()),
                ],
                offset: 0.1,
            },
            Modifier::Armature {
                weights: vec![vec![(0, 1.)]; 3],
                poses: vec![vec![bone]],
                rig_to_mesh: vec![space],
                preserve_volume: true,
            },
        ]
    };
    let id = Mat4::IDENTITY;
    let initial = stack(id, id, id);
    let mut resident = Resident::new(&device, &queue, &mesh, &initial, DEFAULT_BUDGET)?;
    assert!(Resident::new(&device, &queue, &mesh, &initial, resident.bytes() - 1).is_err());
    let motion = Mat4::from_cols(-Vec4::Z, Vec4::Y, Vec4::X, Vec4::new(50., 0., 0., 1.));
    let output = resident.positions().clone();
    for (target, bone, space) in [
        (id, id, id),
        (
            motion,
            Mat4::from_translation(Vec3::X),
            Mat4::from_scale(Vec3::splat(2.)),
        ),
        (Mat4::from_rotation_z(0.2), id, id),
        (id, Mat4::from_rotation_y(0.2), id),
    ] {
        let pose = Pose {
            armatures: vec![(vec![bone], space)],
            targets: vec![target.into()],
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        resident.encode(&mut encoder, &pose)?;
        queue.submit([encoder.finish()]);
        // Only the test consumer downloads the stable buffer for comparison.
        let (tx, rx) = mpsc::channel();
        wgpu::util::DownloadBuffer::read_buffer(&device, &queue, &output.slice(..), move |r| {
            tx.send(r).unwrap();
        });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let bytes = rx.recv()??;
        let points: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
        // Blender blends the offset near contact *before* leaving target
        // space. Baking the translation into the triangle changes epsilon.
        let mut local = mesh.clone();
        let map = |mesh: &mut Mesh, m: Mat4| {
            for p in &mut mesh.positions {
                *p = m.transform_point3((*p).into()).to_array();
            }
        };
        map(&mut local, target.inverse());
        local.positions = evaluate(&local, &initial[..1], 1, DEFAULT_BUDGET)?.positions;
        map(&mut local, target);
        let expected = evaluate(&local, &stack(id, bone, space)[1..], 1, DEFAULT_BUDGET)?;
        assert_eq!(points.len(), resident.len());
        for (&got, want) in points.iter().zip(expected.positions) {
            assert!(
                Vec4::from_array(got).abs_diff_eq(Vec3::from_array(want).extend(1.), 1e-5),
                "{got:?} != {want:?}"
            );
        }
    }
    Ok(())
}
