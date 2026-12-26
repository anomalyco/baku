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
    flip_degenerate_quad_diagonals(&mesh.positions, &mut mesh.indices);
    mesh
}

/// `emit_triangles` writes every Surface Nets quad as `[q0, q1, q2, q0, q2, q3]`
/// with its 4 vertices clamped strictly inside the 4 disjoint open cubes around
/// the crossed grid edge. No line can cross all 4 open quadrants in the plane
/// perpendicular to that edge, so if the `(q0, q2)` diagonal produces a
/// collinear zero-area triangle, flipping to `(q1, q3)` yields two strictly
/// positive-area triangles while preserving the exact watertight quad topology.
fn flip_degenerate_quad_diagonals(positions: &[[f32; 3]], indices: &mut [u32]) {
    for quad in indices.as_chunks_mut::<6>().0 {
        let [q0, q1, q2, r0, r2, q3] = *quad;
        if r0 != q0 || r2 != q2 {
            continue;
        }
        let min_ac = tri_area_sq(positions, q0, q1, q2).min(tri_area_sq(positions, q0, q2, q3));
        if min_ac > 0.0 {
            continue;
        }
        let min_bd = tri_area_sq(positions, q1, q2, q3).min(tri_area_sq(positions, q1, q3, q0));
        if min_bd > 0.0 {
            quad.copy_from_slice(&[q1, q2, q3, q1, q3, q0]);
        }
    }
}

fn tri_area_sq(positions: &[[f32; 3]], i0: u32, i1: u32, i2: u32) -> f64 {
    if i0 == i1 || i1 == i2 || i2 == i0 {
        return 0.0;
    }
    let (Some(&a), Some(&b), Some(&c)) = (
        positions.get(i0 as usize),
        positions.get(i1 as usize),
        positions.get(i2 as usize),
    ) else {
        return 0.0;
    };
    let ab = [
        f64::from(b[0]) - f64::from(a[0]),
        f64::from(b[1]) - f64::from(a[1]),
        f64::from(b[2]) - f64::from(a[2]),
    ];
    let ac = [
        f64::from(c[0]) - f64::from(a[0]),
        f64::from(c[1]) - f64::from(a[1]),
        f64::from(c[2]) - f64::from(a[2]),
    ];
    let cx = ab[1] * ac[2] - ab[2] * ac[1];
    let cy = ab[2] * ac[0] - ab[0] * ac[2];
    let cz = ab[0] * ac[1] - ab[1] * ac[0];
    let len_sq = cx * cx + cy * cy + cz * cz;
    if len_sq.is_finite() { len_sq } else { 0.0 }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpack_flips_collinear_quad_diagonal_and_stays_watertight() {
        let mk = |position: [f32; 3]| PackedVertex {
            position,
            normal: 0,
            surface: 0,
            velocity: [0; 2],
            spare: 0,
        };
        // Closed 8-vertex box whose top face (4, 5, 6, 7) has 4, 5, 6 strictly
        // inside quadrants Q1, Q2, Q3 and collinear along y = x + 0.5, while 7
        // is in Q4. The (4, 6) diagonal makes (4, 5, 6) zero-area; flipping to
        // (5, 7) keeps all 12 triangles watertight and strictly non-degenerate.
        let verts = [
            mk([0.5, 0.5, 0.0]),
            mk([-0.5, 0.5, 0.0]),
            mk([-0.5, -0.5, 0.0]),
            mk([0.5, -0.5, 0.0]),
            mk([0.25, 0.75, 1.0]),   // Q1: y = x + 0.5
            mk([-0.25, 0.25, 1.0]),  // Q2: y = x + 0.5 (midpoint of 4 and 6)
            mk([-0.75, -0.25, 1.0]), // Q3: y = x + 0.5
            mk([0.5, -0.5, 1.0]),    // Q4
        ];
        let quads: [[u32; 4]; 6] = [
            [0, 3, 2, 1], // bottom
            [4, 5, 6, 7], // top (4, 5, 6 collinear!)
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ];
        let mut raw_indices = Vec::with_capacity(36);
        for [q0, q1, q2, q3] in quads {
            raw_indices.extend_from_slice(&[q0, q1, q2, q0, q2, q3]);
        }
        let mesh = unpack(&verts, bytemuck::cast_slice(&raw_indices), false);
        assert_eq!(mesh.indices.len(), 36, "no triangles may be dropped");
        assert_eq!(&mesh.indices[6..12], &[5, 6, 7, 5, 7, 4]);

        let mut half_edges = std::collections::HashSet::new();
        for &[a, b, c] in mesh.indices.as_chunks::<3>().0 {
            assert!(
                tri_area_sq(&mesh.positions, a, b, c) > 0.0,
                "triangle ({a}, {b}, {c}) must be non-degenerate"
            );
            for e in [(a, b), (b, c), (c, a)] {
                assert!(half_edges.insert(e), "duplicate directed half-edge {e:?}");
            }
        }
        for &(u, v) in &half_edges {
            assert!(
                half_edges.contains(&(v, u)),
                "unpaired boundary half-edge ({u}, {v})"
            );
        }
    }
}
