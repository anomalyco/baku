//! Surface extraction from the frame's binned particles.
use bytemuck::{Pod, Zeroable};
use wgpu::BufferUsages as Usage;

use crate::{
    SnowMesh, SnowResult, SnowSolver,
    solver::{At, Slot},
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PackedVertex {
    position: [f32; 3],
    normal: u32,
    surface: u32,
    velocity: [u32; 2],
    spare: u32,
}

#[derive(Default)]
pub(crate) struct MeshCapacity {
    bricks: u32,
    vertices: u32,
    quads: u32,
}

fn octahedral(bits: u32) -> [f32; 3] {
    let axis = |v: u16| f32::from(v as i16).max(-32767.0) / 32767.0;
    let (mut x, mut y) = (axis(bits as u16), axis((bits >> 16) as u16));
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        (x, y) = ((1.0 - y.abs()).copysign(x), (1.0 - x.abs()).copysign(y));
    }
    let l = (x * x + y * y + z * z).sqrt();
    [x / l, y / l, z / l]
}

pub(crate) fn half(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from(bits >> 10) & 31;
    let fraction = u32::from(bits) & 1023;
    match exponent {
        0 => f32::from_bits(sign | (fraction as f32 * 2f32.powi(-24)).to_bits()),
        31 => f32::from_bits(sign | 0x7f80_0000 | (fraction << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (fraction << 13)),
    }
}

/// One pass over the packed vertices, split over the machine's cores.
fn unpack(packed: &[PackedVertex], indices: &[u8], with_stain: bool) -> SnowMesh {
    let n = packed.len();
    let mut mesh = SnowMesh {
        positions: vec![[0.0; 3]; n],
        normals: vec![[0.0; 3]; n],
        surface: vec![[0.0; 4]; n],
        velocities: vec![[0.0; 3]; n],
        indices: vec![0; indices.len() / 4],
        stain: if with_stain {
            vec![[0.0; 4]; n]
        } else {
            Vec::new()
        },
        glaze: if with_stain {
            vec![0.0; n]
        } else {
            Vec::new()
        },
    };
    let workers = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(12);
    let chunk = n.div_ceil(workers).max(1 << 15);
    let SnowMesh {
        positions,
        normals,
        surface,
        velocities,
        indices: out,
        stain,
        glaze,
    } = &mut mesh;
    std::thread::scope(|scope| {
        scope.spawn(|| bytemuck::cast_slice_mut::<u32, u8>(out).copy_from_slice(indices));
        if with_stain {
            let parts = packed
                .chunks(chunk)
                .zip(positions.chunks_mut(chunk))
                .zip(normals.chunks_mut(chunk))
                .zip(surface.chunks_mut(chunk))
                .zip(velocities.chunks_mut(chunk))
                .zip(stain.chunks_mut(chunk))
                .zip(glaze.chunks_mut(chunk));
            for ((((((v, p), n), s), u), st), gl) in parts {
                scope.spawn(move || {
                    for (i, v) in v.iter().enumerate() {
                        p[i] = v.position;
                        n[i] = octahedral(v.normal);
                        s[i] = v.surface.to_le_bytes().map(|b| f32::from(b) / 255.0);
                        u[i] = [
                            half(v.velocity[0] as u16),
                            half((v.velocity[0] >> 16) as u16),
                            half(v.velocity[1] as u16),
                        ];
                        st[i] = v.spare.to_le_bytes().map(|b| f32::from(b) / 255.0);
                        let g = half((v.velocity[1] >> 16) as u16);
                        gl[i] = if g.is_finite() { g.clamp(0.0, 1.0) } else { 0.0 };
                    }
                });
            }
        } else {
            let parts = packed
                .chunks(chunk)
                .zip(positions.chunks_mut(chunk))
                .zip(normals.chunks_mut(chunk))
                .zip(surface.chunks_mut(chunk))
                .zip(velocities.chunks_mut(chunk));
            for ((((v, p), n), s), u) in parts {
                scope.spawn(move || {
                    for (i, v) in v.iter().enumerate() {
                        p[i] = v.position;
                        n[i] = octahedral(v.normal);
                        s[i] = v.surface.to_le_bytes().map(|b| f32::from(b) / 255.0);
                        u[i] = [
                            half(v.velocity[0] as u16),
                            half((v.velocity[0] >> 16) as u16),
                            half(v.velocity[1] as u16),
                        ];
                    }
                });
            }
        }
    });
    mesh
}

impl SnowSolver {
    fn grow_mesh(&mut self, bricks: u32, vertices: u32, quads: u32) -> SnowResult<()> {
        let c = &mut self.mesh_capacity;
        let (had_bricks, had_vertices, had_quads) = (c.bricks, c.vertices, c.quads);
        c.bricks = c.bricks.max(bricks);
        c.vertices = c.vertices.max(vertices);
        c.quads = c.quads.max(quads);
        let (b, v, q) = (
            u64::from(c.bricks),
            u64::from(c.vertices),
            u64::from(c.quads),
        );
        if b > u64::from(had_bricks) {
            self.put(Slot::BrickKeys, "snow bricks", (b + 1) * 4, Usage::empty())?;
            self.put(Slot::Field, "snow field", b * 2048, Usage::empty())?;
            self.put(
                Slot::RoughField,
                "snow rough field",
                b * 4096,
                Usage::empty(),
            )?;
            self.put(Slot::BrickInfo, "snow brick info", b * 72, Usage::empty())?;
            self.put(
                Slot::BrickChunks,
                "snow brick chunks",
                (b / 256 + 2) * 8,
                Usage::empty(),
            )?;
            let pages = self.page_count()? * 4;
            self.put(Slot::Bricks, "snow brick pages", pages, Usage::empty())?;
        }
        if v > u64::from(had_vertices) {
            self.put(Slot::Vertices, "snow vertices", v * 32, Usage::empty())?;
        }
        if q > u64::from(had_quads) {
            self.put(Slot::Triangles, "snow triangles", q * 24, Usage::empty())?;
        }
        if !self.buffers.contains_key(&Slot::Totals) {
            self.put(Slot::Totals, "snow mesh totals", 16, Usage::empty())?;
            self.put(Slot::MeshArgs, "snow mesh args", 64, Usage::INDIRECT)?;
        }
        Ok(())
    }

    /// Extracts the snow surface of the current frame.
    pub fn mesh(&mut self) -> SnowResult<SnowMesh> {
        if self.particles == 0 {
            return Ok(SnowMesh::default());
        }
        if !self.sorted {
            self.sort_all()?;
        }
        let blocks = self.stats.blocks;
        if self.mesh_capacity.bricks == 0 {
            self.grow_mesh(blocks * 5 + 512, blocks * 90 + 4096, blocks * 90 + 4096)?;
        }
        loop {
            if let Some(clock) = &self.clock {
                clock.begin();
            }
            let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
            let forget = [
                self.mesh_capacity.bricks.div_ceil(64),
                1,
                1,
                0,
                blocks.div_ceil(64),
                1,
                1,
                0,
            ];
            use At::*;
            self.record(
                &mut encoder,
                "bricks",
                &[
                    ("mesh.forget", Groups(forget[0])),
                    ("mesh.begin", Once),
                    ("mesh.claim", Groups(forget[4])),
                    ("mesh.plan", Once),
                    ("mesh.number", Mesh(1)),
                ],
                0,
            );
            self.record(
                &mut encoder,
                "splat",
                &[("mesh.splat", Mesh(0)), ("mesh.relax", Mesh(0))],
                0,
            );
            if self.coupling.is_some() {
                self.record(
                    &mut encoder,
                    "surface",
                    &[
                        ("mesh.classify", Mesh(0)),
                        ("mesh.scan_chunk", Mesh(2)),
                        ("mesh.scan_top", Once),
                        ("mesh.scan_finish", Mesh(1)),
                    ],
                    0,
                );
                self.encode_emit_vertices_coupled(&mut encoder);
                self.record(
                    &mut encoder,
                    "surface",
                    &[("mesh.emit_triangles", Mesh(0))],
                    0,
                );
            } else {
                self.record(
                    &mut encoder,
                    "surface",
                    &[
                        ("mesh.classify", Mesh(0)),
                        ("mesh.scan_chunk", Mesh(2)),
                        ("mesh.scan_top", Once),
                        ("mesh.scan_finish", Mesh(1)),
                        ("mesh.emit_vertices", Mesh(0)),
                        ("mesh.emit_triangles", Mesh(0)),
                    ],
                    0,
                );
            }
            if let Some(clock) = &self.clock {
                clock.resolve(&mut encoder);
            }
            self.ctx.queue.submit([encoder.finish()]);
            let t = self
                .ctx
                .read_buffer_typed::<u32>(&self.buffers[&Slot::Totals], 4)?;
            if t[0] > self.mesh_capacity.bricks
                || t[1] > self.mesh_capacity.vertices
                || t[2] > self.mesh_capacity.quads
            {
                let more = |n: u32| n.saturating_add(n / 3);
                self.grow_mesh(more(t[0]), more(t[1]), more(t[2]))?;
                continue;
            }
            if let Some(clock) = &self.clock {
                self.stats
                    .timings
                    .retain(|(l, _)| !matches!(*l, "bricks" | "splat" | "surface"));
                self.stats.timings.extend(clock.read(&self.ctx)?);
            }
            let (v, i) = (u64::from(t[1]) * 32, u64::from(t[2]) * 24);
            let sources = [
                (&self.buffers[&Slot::Vertices], v),
                (&self.buffers[&Slot::Triangles], i),
            ];
            let with_stain = self.coupling.is_some();
            return self.staging.read(&self.ctx, &sources, |bytes| {
                let (vertices, indices) = bytes.split_at(v as usize);
                unpack(bytemuck::cast_slice(vertices), indices, with_stain)
            });
        }
    }
}
