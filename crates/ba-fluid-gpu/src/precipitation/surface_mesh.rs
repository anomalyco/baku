//! Indexed optical bead geometry. The host plans disjoint spans and builds
//! static triangle connectivity; all surface evaluation happens in WGSL.
use super::{Bead, SurfaceDrops, mapping::Mapping};
use crate::{
    FluidError, FluidResult,
    capillary::{dispatch_sheet, entry, storage},
    gpu_context::GpuContext,
};
use std::sync::Arc;
use wgpu::{BufferUsages as Usage, util::DeviceExt as _};

const MAX_VERTICES: u32 = 6_000_000;

/// World-space mesh. `materials` is per triangle (water, contact, trail,
/// mist); `clear` is the point-domain fraction of condensation swept away.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DropMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<i32>,
    pub materials: Vec<i32>,
    pub clear: Vec<f32>,
    /// Physical optical thickness on the lens front only, in metres.
    pub path_m: Vec<f32>,
}

impl DropMesh {
    fn triangle(&mut self, a: u32, b: u32, c: u32, material: i32) {
        self.indices.extend([a as i32, b as i32, c as i32]);
        self.materials.push(material);
    }

    fn pane(&mut self, start: u32, cols: u32, rows: u32) {
        for y in 0..rows - 1 {
            for x in 0..cols - 1 {
                let a = start + y * cols + x;
                self.triangle(a, a + 1, a + cols + 1, 3);
                self.triangle(a, a + cols + 1, a + cols, 3);
            }
        }
    }
}

// One vec4<u32> per slot. Empty heads can still own wet trails.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Patch {
    first: u32,
    sides: u32,
    spans: u32,
    cols: u32,
}

impl Patch {
    fn new(first: u32, bead: &Bead, detail: u32, dense: bool) -> Self {
        let sides = if bead.body[2] == 0. {
            0
        } else if dense && detail <= 24 && bead.body[3] < 0.00065 {
            (detail / 2).max(6)
        } else if dense && detail <= 24 && bead.body[3] < 0.0015 {
            (detail * 2 / 3).max(8)
        } else {
            detail
        };
        let spans = if bead.trail[2] > 0. && bead.trail[3] > 0. && bead.trail[..2] != bead.body[..2]
        {
            // At most nine five-point cross sections and two end points
            // (inside the receiver validator's 48-vertex trail allowance).
            detail.div_ceil(2).clamp(6, 10)
        } else {
            0
        };
        Self {
            first,
            sides,
            spans,
            cols: if detail >= 32 { 5 } else { 3 },
        }
    }

    fn cap_vertices(self) -> u32 {
        if self.sides == 0 {
            return 0;
        }
        // Front pole and rings; coincident contact rim with its own normals
        // and a separate back centre for the reverse-facing fan.
        2 + self.sides * (self.sides.div_ceil(4) + 1)
    }

    fn vertices(self) -> u32 {
        self.cap_vertices()
            + if self.spans > 0 {
                2 + (self.spans - 1) * self.cols
            } else {
                0
            }
    }

    fn triangles(self) -> u32 {
        let cap = 2 * self.sides * self.sides.div_ceil(4);
        cap + 2 * self.spans.saturating_sub(1) * (self.cols - 1)
    }

    fn connect(self, mesh: &mut DropMesh) {
        let Self {
            first,
            sides,
            spans,
            cols,
        } = self;
        let trail = first + self.cap_vertices();
        for i in 0..sides {
            let j = (i + 1) % sides;
            let mut a = first + 1 + i;
            let mut b = first + 1 + j;
            mesh.triangle(first, a, b, 0);
            for _ in 1..sides.div_ceil(4) {
                mesh.triangle(a, a + sides, b + sides, 0);
                mesh.triangle(a, b + sides, b, 0);
                a += sides;
                b += sides;
            }
            mesh.triangle(trail - 1, b + sides, a + sides, 1);
        }
        if spans > 0 {
            let end = first + self.vertices() - 1;
            for j in 0..cols - 1 {
                mesh.triangle(trail, trail + 1 + j, trail + 2 + j, 2);
                mesh.triangle(end - cols + j, end, end - cols + j + 1, 2);
            }
            // First axis follows the stroke, second goes across it.
            for row in 0..spans - 2 {
                for j in 0..cols - 1 {
                    let a = trail + 1 + row * cols + j;
                    mesh.triangle(a, a + cols, a + cols + 1, 2);
                    mesh.triangle(a, a + cols + 1, a + 1, 2);
                }
            }
        }
    }
}

/// A reusable pair of pipelines and static chart bindings for one receiver.
pub struct DropletMesher {
    ctx: Arc<GpuContext>,
    mapping: Mapping,
    layout: wgpu::BindGroupLayout,
    drops: wgpu::ComputePipeline,
    mist: wgpu::ComputePipeline,
    capacity: u32,
    detail: u32,
    pane: [u32; 2],
}

fn pane_size(cfg: &SurfaceDrops) -> [u32; 2] {
    if cfg.mist == 0. {
        return [0, 0];
    }
    // Split each sampled triangle uniformly so no mist triangles bridge a
    // crease in the receiver. Bound even the largest pane at 512² vertices.
    if let Some(chart) = &cfg.chart {
        let [x, y] = chart.resolution.map(|n| n - 1);
        let splits = 511 / x.max(y);
        return [1 + splits * x, 1 + splits * y];
    }
    [cfg.width_m, cfg.height_m].map(|m| (m * 1800.).ceil().clamp(128., 512.) as u32)
}

impl DropletMesher {
    pub fn new(ctx: Arc<GpuContext>, cfg: &SurfaceDrops) -> FluidResult<Self> {
        cfg.validate()?;
        let label = Some("surface mesh");
        let device = &ctx.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mapping = Mapping::new(&ctx, cfg);
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            ..storage(binding, true)
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[
                uniform(0),
                storage(1, true),
                uniform(2),
                storage(3, true),
                storage(4, true),
                storage(5, false),
                storage(6, false),
                storage(7, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = ctx.create_shader("surface_mesh", crate::shaders::SURFACE_MESH);
        let [drops, mist] = ["mesh_drops", "mesh_mist"].map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(FluidError::GpuExecution(format!("surface mesh: {err}")));
        }
        Ok(Self {
            ctx,
            mapping,
            layout,
            drops,
            mist,
            capacity: cfg.count,
            detail: cfg.subdivisions,
            pane: pane_size(cfg),
        })
    }

    /// Build even a partial snapshot, without requiring live solver state.
    pub fn mesh(&self, beads: &[Bead]) -> FluidResult<DropMesh> {
        self.build_mesh(beads, |_| {})
    }

    /// Keep the condensation clearing mask on-device. Ordinary mesh output
    /// stays available for stock export and CPU fallback.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn mesh_with_atlas(
        &self,
        beads: &[Bead],
    ) -> FluidResult<(DropMesh, Option<crate::interop::Atlas>)> {
        let mut atlas = None;
        let mesh = self.build_mesh(beads, |positions| {
            atlas = crate::interop::Atlas::mask(&self.ctx, positions, self.pane);
        })?;
        Ok((mesh, atlas))
    }

    fn build_mesh(
        &self,
        beads: &[Bead],
        publish: impl FnOnce(&wgpu::Buffer),
    ) -> FluidResult<DropMesh> {
        if beads.len() > self.capacity as usize {
            return Err(FluidError::InvalidGeometry(
                "too many surface bead records".into(),
            ));
        }
        let [nx, ny] = self.pane;
        let pane_vertices = nx * ny;
        let mut vertices = pane_vertices;
        let mut patches = Vec::with_capacity(beads.len());
        let mut triangles = 2 * nx.saturating_sub(1) * ny.saturating_sub(1);
        let patch = |first, b| Patch::new(first, b, self.detail, self.capacity >= 2048);
        // Preflight all actual emitting slots before allocating any frame
        // data. This includes detached trails and both sides of every rim.
        for bead in beads {
            if !bytemuck::cast_slice::<Bead, f32>(std::slice::from_ref(bead))
                .iter()
                .all(|x| x.is_finite())
                || bead.body[2] < 0.
                || (bead.body[2] > 0. && bead.body[3] <= 0.)
                || bead.trail[2] < 0.
            {
                return Err(FluidError::InvalidGeometry(
                    "invalid surface bead record".into(),
                ));
            }
            let p = patch(vertices - pane_vertices, bead);
            vertices += p.vertices();
            triangles += p.triangles();
            patches.push(p);
        }
        if vertices > MAX_VERTICES {
            return Err(FluidError::BufferOverflow {
                kind: "surface mesh vertices",
                needed: vertices.into(),
                capacity: MAX_VERTICES.into(),
            });
        }
        if vertices == 0 {
            return Ok(DropMesh::default());
        }
        // Separate vec4 streams stay below 96 MB each at full capacity.
        let bytes = u64::from(vertices) * 16;
        let limit = self
            .ctx
            .summary
            .max_storage_buffer_binding_size
            .min(self.ctx.summary.max_buffer_size);
        let required = bytes.max(std::mem::size_of_val(beads) as u64);
        if required > limit {
            return Err(FluidError::BufferOverflow {
                kind: "surface mesh binding",
                needed: required,
                capacity: limit,
            });
        }

        let offset = vertices - pane_vertices;
        let device = &self.ctx.device;
        let upload = |name, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                contents: if contents.is_empty() {
                    &[0; 64]
                } else {
                    contents
                },
                usage,
            })
        };
        let params = upload(
            "mesh spans",
            bytemuck::bytes_of(&[beads.len() as u32, offset, nx, ny]),
            Usage::UNIFORM,
        );
        let records = upload("mesh beads", bytemuck::cast_slice(beads), Usage::STORAGE);
        let jobs = upload(
            "mesh patches",
            bytemuck::cast_slice(&patches),
            Usage::STORAGE,
        );
        let output = |name, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size,
                usage: Usage::STORAGE | usage,
                mapped_at_creation: false,
            })
        };
        let positions = output("mesh positions + clearing", bytes, Usage::COPY_SRC);
        let normals = output("mesh normals", bytes, Usage::COPY_SRC);
        let mask = output(
            "condensation mask",
            u64::from(pane_vertices.max(1)) * 4,
            Usage::COPY_DST,
        );
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("surface mesh"),
            layout: &self.layout,
            entries: &[
                entry(0, &self.mapping.params),
                entry(1, &self.mapping.points),
                entry(2, &params),
                entry(3, &records),
                entry(4, &jobs),
                entry(5, &positions),
                entry(6, &normals),
                entry(7, &mask),
            ],
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.clear_buffer(&mask, 0, None);
        for (kernel, groups) in [
            (&self.drops, beads.len() as u32),
            (&self.mist, pane_vertices.div_ceil(64)),
        ] {
            if groups != 0 {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(kernel);
                pass.set_bind_group(0, &group, &[]);
                dispatch_sheet(&mut pass, groups);
            }
        }
        self.ctx.queue.submit(Some(enc.finish()));

        if pane_vertices != 0 {
            publish(&positions);
        }

        // Build indices concurrently with tessellation. Each lens has a
        // single ring seam, never per-triangle copies of its vertices.
        let mut mesh = DropMesh {
            positions: Vec::with_capacity(vertices as usize),
            normals: Vec::with_capacity(vertices as usize),
            clear: Vec::with_capacity(vertices as usize),
            path_m: Vec::with_capacity(vertices as usize),
            indices: Vec::with_capacity(triangles as usize * 3),
            materials: Vec::with_capacity(triangles as usize),
        };
        for p in patches {
            p.connect(&mut mesh);
        }
        if pane_vertices != 0 {
            mesh.pane(offset, nx, ny);
        }
        debug_assert_eq!(mesh.indices.len(), 3 * triangles as usize);
        self.ctx.with_buffer_bytes(&positions, bytes, |data| {
            for row in data.as_chunks::<16>().0 {
                let [x, y, z, clear] = bytemuck::pod_read_unaligned::<[f32; 4]>(row);
                mesh.positions.push([x, y, z]);
                mesh.clear.push(clear);
            }
            Ok(())
        })?;
        self.ctx.with_buffer_bytes(&normals, bytes, |data| {
            for row in data.as_chunks::<16>().0 {
                let [x, y, z, h] = bytemuck::pod_read_unaligned::<[f32; 4]>(row);
                mesh.normals.push([x, y, z]);
                mesh.path_m.push(h);
            }
            Ok(())
        })?;
        Ok(mesh)
    }
}
