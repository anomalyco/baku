//! In-plane tension, compression and shear: the threads of the cloth.
use super::assembly::Assembly;
use super::coarse::{corners, gradients, Flat, Tension};
use super::gpu::ComputePass;
use super::gpu::{self, Access};
use super::patches::{Mesh, Room};
use super::sim::{Core, Stage, Tick, V};
use super::{Frame, Material};
use crate::Result;
use bytemuck::{Pod, Zeroable};
use std::mem::offset_of;
use wgpu::{Buffer, BufferUsages as Usage};

pub(crate) const ROOM: Room = Room {
    triangles: 160,
    vertices: 112,
};
/// Threads of a workgroup, and base sweeps over a patch each time it is loaded.
const WIDTH: usize = 32;
const SWEEPS: usize = 2;
/// Extra sweeps allowed for a patch whose triangles still exceed
/// `HOT_FACTOR * max_stretch`, keeping calm patches cheap and stressed corners tight.
const MAX_SWEEPS: usize = 16;
const HOT_FACTOR: f32 = 1.5;
/// Solves per substep, taking turns between two layouts of patches.
const PASSES: usize = 3;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Patch {
    vertices: u32,
    vertex_count: u32,
    rounds: u32,
    round_count: u32,
    triangles: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Triangle {
    /// Corners within the patch, 8 bits each.
    corners: u32,
    material: u32,
    /// Global id.
    id: u32,
    pad: u32,
    /// Shape gradients of the second and third corner, 1/m.
    gradients: V,
    /// `Tension::turns`.
    turns: [f32; 3],
    pad_turns: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Fabric {
    /// Inverse stiffness: warp, weft, coupling, shear, m/N.
    pub compliance: V,
    /// Largest warp and weft strain, damping time.
    limits: V,
}

impl From<&Material> for Fabric {
    fn from(m: &Material) -> Self {
        let [warp, weft] = m.stretch;
        let free = 1. / (1. - m.poisson * m.poisson);
        Self {
            compliance: [
                free / warp,
                free / weft,
                -free * m.poisson / (warp * weft).sqrt(),
                1. / m.shear,
            ],
            limits: [m.max_stretch[0], m.max_stretch[1], m.damping[0], 0.],
        }
    }
}

/// A vertex of a patch, the part of its mass that the patch gets, and up to
/// two direct indices into the other layout's copy array (`u32::MAX` = unused /
/// fall back to `copy_starts` when 3+ copies exist).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Copied {
    id: u32,
    share: f32,
    prev_a: u32,
    prev_b: u32,
}

/// One layout of patches on the GPU.
struct Layout {
    patches: Buffer,
    count: u32,
    ids: Buffer,
    rounds: Buffer,
    triangles: Buffer,
    /// Copies of each vertex, and the way each of them took.
    copy_starts: Buffer,
    copies: Buffer,
    ways: Buffer,
    settle_sums: Buffer,
    /// Triangles touching a shared vertex, grouped into vertex-disjoint colors.
    border_items: Buffer,
    border_ranges: Vec<std::ops::Range<u32>>,
}

struct Pass {
    groups: u32,
    bind: wgpu::BindGroup,
}

/// All passes of a substep, and how to end after them.
struct Order {
    passes: Vec<Pass>,
    /// Last pass variant with `stage.y = 1` (emits per-copy settle sums).
    last_direct: Pass,
    merge: wgpu::BindGroup,
    border: Vec<Pass>,
    settle_direct: wgpu::BindGroup,
}

pub(crate) struct Membrane {
    wave_rate: f32,
    solve: wgpu::ComputePipeline,
    merge: wgpu::ComputePipeline,
    border: wgpu::ComputePipeline,
    orders: Vec<Order>,
    settle: wgpu::ComputePipeline,
    settle_direct: wgpu::ComputePipeline,
    settle_bind: wgpu::BindGroup,
    vertices: usize,
    pub slopes: Vec<Slopes>,
}

fn uniform_u4(ctx: &ba_fluid_gpu::gpu_context::GpuContext, label: &str, value: [u32; 4]) -> Buffer {
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: 16,
        usage: Usage::UNIFORM | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue
        .write_buffer(&buffer, 0, bytemuck::cast_slice(&value));
    buffer
}

/// Every place that keeps the shape gradients of the triangles, for seams that
/// ease one edge into another as they close.
pub(crate) struct Slopes {
    pub buffer: Buffer,
    /// Byte offset by triangle.
    pub at: Vec<u64>,
}

// A sheet can ring under prescribed shear even when its boundary barely
// moves. Resolve a shear wave travelling between adjacent nodes of the
// finest coarse level. Its speed is sqrt(shear modulus / areal density).
fn wave_rate(cloth: &Assembly) -> f32 {
    let mut rates = Vec::with_capacity(cloth.corners.len());
    for (i, &[a, b, c]) in cloth.corners.iter().enumerate() {
        if cloth.thread_tri[i] {
            continue;
        }
        let m = &cloth.materials[cloth.triangle_material[i] as usize];
        let speed = (m.shear / m.kg_m2).sqrt();
        let edge = (b - a).perp_dot(c - a).abs().sqrt();
        rates.push(speed / (super::coarse::SPACING * edge));
    }
    // Use the same tail fraction as the travel criterion, so a few tiny
    // seam triangles cannot set the rate for the entire garment.
    if rates.is_empty() {
        return 0.;
    }
    let index = rates.len() - 1 - rates.len() / 10;
    *rates.select_nth_unstable_by(index, f32::total_cmp).1
}

impl Membrane {
    pub fn new(core: &Core, cloth: &Assembly, tension: &Tension) -> Result<Self> {
        let ctx = &core.ctx;
        let source = [
            &format!(
                "const ROOM = {}u;const ROOM_VERTICES = {}u;",
                ROOM.triangles, ROOM.vertices
            ),
            &format!(
                "const WIDTH = {WIDTH}u;const SWEEPS = {SWEEPS}u;const MAX_SWEEPS = {MAX_SWEEPS}u;const HOT_FACTOR: f32 = {HOT_FACTOR:.4};\n"
            ),
            include_str!("strain.wgsl"),
            include_str!("membrane.wgsl"),
        ]
        .concat();
        let module = gpu::shader(ctx, "cloth membrane", &source);
        let layout = gpu::layout(
            ctx,
            "cloth membrane",
            &[
                &[Access::Uniform][..],
                &[Access::Read; 9],
                &[Access::Write; 5],
            ]
            .concat(),
            false,
        );
        let flat = corners(cloth);
        let surface = Mesh::new(&cloth.positions, &cloth.triangles);
        let first = surface.patches(ROOM);
        let second = surface.between(&first, ROOM);
        let fabrics: Vec<Fabric> = cloth.materials.iter().map(Fabric::from).collect();
        let fabrics = gpu::upload(ctx, "cloth fabrics", &fabrics)?;
        let totals = &tension.pulls;
        let cached_val =
            gpu::storage::<V>(ctx, "cloth origin strains", core.triangles, Usage::empty())?;
        let cached_frame =
            gpu::storage::<[V; 2]>(ctx, "cloth origin frames", core.triangles, Usage::empty())?;
        let merged_ways =
            gpu::storage::<V>(ctx, "cloth merged ways", core.vertices, Usage::empty())?;
        let mut layouts = vec![];
        let place = |stride: usize, offset: usize, k: usize| (k * stride + offset) as u64;
        let mut slopes = vec![Slopes {
            buffer: tension.fans[2].clone(),
            at: (0..core.triangles)
                .map(|t| place(size_of::<Flat>(), offset_of!(Flat, gradients), t))
                .collect(),
        }];
        let build_copies = |mesh: &super::patches::Patches| {
            let mut starts = vec![0u32; core.vertices + 1];
            for &i in &mesh.vertices {
                starts[i as usize + 1] += 1;
            }
            let counts = starts[1..].to_vec();
            for i in 0..core.vertices {
                starts[i + 1] += starts[i];
            }
            let mut copies = vec![0u32; mesh.vertices.len()];
            let mut next = starts.clone();
            for (k, &i) in (0..).zip(&mesh.vertices) {
                copies[next[i as usize] as usize] = k;
                next[i as usize] += 1;
            }
            (starts, copies, counts)
        };
        let copy_maps = [build_copies(&first), build_copies(&second)];
        for (li, mesh) in [&first, &second].into_iter().enumerate() {
            let patches: Vec<Patch> = mesh
                .patches
                .iter()
                .map(|p| Patch {
                    vertices: p.vertices.start,
                    vertex_count: p.vertices.len() as u32,
                    rounds: p.rounds.start,
                    round_count: p.rounds.len() as u32,
                    triangles: p.triangles.start,
                })
                .collect();
            let triangles: Vec<Triangle> = mesh
                .triangles
                .iter()
                .zip(&mesh.corners)
                .map(|(&t, [i, j, k])| {
                    let t = t as usize;
                    let sliver = cloth.thread_tri.get(t).copied().unwrap_or(false);
                    let mat = cloth.triangle_material[t];
                    Triangle {
                        corners: i | j << 8 | k << 16 | mat.min(255) << 24,
                        material: mat,
                        id: t as u32,
                        pad: sliver as u32,
                        gradients: if sliver { [0.; 4] } else { gradients(&flat[t]) },
                        turns: if sliver { [0.; 3] } else { tension.turns[t] },
                        pad_turns: 0.,
                    }
                })
                .collect();
            let (copy_starts, copies, counts) = &copy_maps[li];
            let (other_starts, other_copies, _) = &copy_maps[1 - li];
            let ids: Vec<Copied> = mesh
                .vertices
                .iter()
                .map(|&id| {
                    let s = other_starts[id as usize] as usize;
                    let e = other_starts[id as usize + 1] as usize;
                    let (prev_a, prev_b) = match e - s {
                        1 => (other_copies[s], u32::MAX),
                        2 => (other_copies[s], other_copies[s + 1]),
                        _ => (u32::MAX, u32::MAX),
                    };
                    Copied {
                        id,
                        share: 1. / counts[id as usize] as f32,
                        prev_a,
                        prev_b,
                    }
                })
                .collect();
            let mut at = vec![0; core.triangles];
            for (k, t) in triangles.iter().enumerate() {
                at[t.id as usize] =
                    place(size_of::<Triangle>(), offset_of!(Triangle, gradients), k);
            }
            let triangles = gpu::upload(ctx, "cloth triangles", &triangles)?;
            slopes.push(Slopes {
                buffer: triangles.clone(),
                at,
            });
            let (border_tris, border_ranges) = surface.border_rounds(mesh);
            let border_items: Vec<[u32; 2]> = border_tris
                .into_iter()
                .map(|t| [t, cloth.triangle_material[t as usize]])
                .collect();
            layouts.push(Layout {
                count: patches.len() as u32,
                patches: gpu::upload(ctx, "cloth patches", &patches)?,
                ids: gpu::upload(ctx, "cloth patch vertices", &ids)?,
                rounds: gpu::upload(ctx, "cloth patch rounds", &mesh.rounds)?,
                triangles,
                copy_starts: gpu::upload(ctx, "cloth copy rows", copy_starts)?,
                copies: gpu::upload(ctx, "cloth copies", copies)?,
                ways: gpu::storage::<V>(ctx, "cloth ways", ids.len(), Usage::empty())?,
                settle_sums: gpu::storage::<[V; 2]>(
                    ctx,
                    "cloth settle sums",
                    ids.len(),
                    Usage::empty(),
                )?,
                border_items: gpu::upload(ctx, "cloth border triangles", &border_items)?,
                border_ranges,
            });
        }
        let merge_layout = gpu::layout(
            ctx,
            "cloth membrane merge",
            &[Access::Read, Access::Read, Access::Read, Access::Write],
            false,
        );
        let border_layout = gpu::layout(
            ctx,
            "cloth membrane border",
            &[
                &[Access::Uniform][..],
                &[Access::Read; 4],
                &[Access::Write; 2],
            ]
            .concat(),
            false,
        );
        let settle_layout = gpu::layout(
            ctx,
            "cloth settle",
            &[&[Access::Read; 6][..], &[Access::Write], &[Access::Read]].concat(),
            false,
        );
        let settle_direct_layout = gpu::layout(
            ctx,
            "cloth settle direct",
            &[
                Access::Read,
                Access::Read,
                Access::Read,
                Access::Read,
                Access::Write,
            ],
            false,
        );
        let [starts, fans, flats] = &tension.fans;
        let stage_first = uniform_u4(ctx, "cloth membrane pass 0", [0, 0, 0, 0]);
        let stage_again = uniform_u4(ctx, "cloth membrane pass n", [1, 0, 0, 0]);
        let stage_first_last = uniform_u4(ctx, "cloth membrane pass 0 last", [0, 1, 0, 0]);
        let stage_again_last = uniform_u4(ctx, "cloth membrane pass n last", [1, 1, 0, 0]);
        // Which layout runs last takes turns, so that no edge is always on the
        // final border.
        let mut orders = vec![];
        for first in [0, 1] {
            let mut passes = vec![];
            for k in 0..PASSES {
                let (own, before) = (&layouts[(k + first) % 2], &layouts[(k + first + 1) % 2]);
                let stage = if k == 0 { &stage_first } else { &stage_again };
                let buffers = [
                    stage,
                    &own.patches,
                    &own.ids,
                    &own.rounds,
                    &own.triangles,
                    &fabrics,
                    &tension.loads,
                    &before.copy_starts,
                    &before.copies,
                    &before.ways,
                    &own.ways,
                    totals,
                    &cached_val,
                    &cached_frame,
                    &own.settle_sums,
                ];
                passes.push(Pass {
                    groups: own.count,
                    bind: gpu::bind(ctx, &layout, &buffers),
                });
            }
            let last_k = PASSES - 1;
            let (last, prev_last) = (
                &layouts[(last_k + first) % 2],
                &layouts[(last_k + first + 1) % 2],
            );
            let last_stage = if last_k == 0 {
                &stage_first_last
            } else {
                &stage_again_last
            };
            let last_direct = Pass {
                groups: last.count,
                bind: gpu::bind(
                    ctx,
                    &layout,
                    &[
                        last_stage,
                        &last.patches,
                        &last.ids,
                        &last.rounds,
                        &last.triangles,
                        &fabrics,
                        &tension.loads,
                        &prev_last.copy_starts,
                        &prev_last.copies,
                        &prev_last.ways,
                        &last.ways,
                        totals,
                        &cached_val,
                        &cached_frame,
                        &last.settle_sums,
                    ],
                ),
            };
            let merge = gpu::bind(
                ctx,
                &merge_layout,
                &[&last.copy_starts, &last.copies, &last.ways, &merged_ways],
            );
            let border = last
                .border_ranges
                .iter()
                .map(|r| {
                    let count = r.end - r.start;
                    let range = uniform_u4(ctx, "cloth border range", [r.start, count, 0, 0]);
                    Pass {
                        groups: count.div_ceil(64),
                        bind: gpu::bind(
                            ctx,
                            &border_layout,
                            &[
                                &range,
                                &last.border_items,
                                flats,
                                &fabrics,
                                &cached_val,
                                &merged_ways,
                                totals,
                            ],
                        ),
                    }
                })
                .collect();
            let settle_direct = gpu::bind(
                ctx,
                &settle_direct_layout,
                &[
                    &last.copy_starts,
                    &last.copies,
                    &last.ways,
                    &last.settle_sums,
                    &core.pulled,
                ],
            );
            orders.push(Order {
                passes,
                last_direct,
                merge,
                border,
                settle_direct,
            });
        }
        let settle_bind = gpu::bind(
            ctx,
            &settle_layout,
            &[
                starts,
                fans,
                flats,
                totals,
                &cached_val,
                &cached_frame,
                &core.pulled,
                &merged_ways,
            ],
        );
        Ok(Self {
            wave_rate: wave_rate(cloth),
            solve: gpu::kernel(ctx, &module, "solve", &core.layout, Some(&layout)),
            merge: gpu::kernel(ctx, &module, "merge", &core.layout, Some(&merge_layout)),
            border: gpu::kernel(ctx, &module, "border", &core.layout, Some(&border_layout)),
            orders,
            settle: gpu::kernel(ctx, &module, "settle", &core.layout, Some(&settle_layout)),
            settle_direct: gpu::kernel(
                ctx,
                &module,
                "settle_direct",
                &core.layout,
                Some(&settle_direct_layout),
            ),
            settle_bind,
            vertices: core.vertices,
            slopes,
        })
    }
}

impl Stage for Membrane {
    fn substeps(&self, seconds: f32) -> u32 {
        (self.wave_rate * seconds).ceil() as u32
    }

    fn begin_frame(&mut self, _: &Core, _: &Frame, _: f32, _: f32) -> Result<()> {
        Ok(())
    }

    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, tick: Tick) {
        let order = &self.orders[tick.index as usize % 2];
        // Relax shared-vertex border triangles with full mass on the final
        // substep so no border is left averaged; earlier substeps alternate
        // layouts and use the fused merge+settle path.
        let run_border = !order.border.is_empty() && tick.index + 1 == tick.count;
        pass.set_pipeline(&self.solve);
        let n = order.passes.len();
        for (k, step) in order.passes.iter().enumerate() {
            let step = if !run_border && k + 1 == n {
                &order.last_direct
            } else {
                step
            };
            pass.set_bind_group(1, &step.bind, &[]);
            pass.dispatch_workgroups(step.groups, 1, 1);
        }
        if run_border {
            pass.set_pipeline(&self.merge);
            pass.set_bind_group(1, &order.merge, &[]);
            core.dispatch(pass, self.vertices, 64);
            pass.set_pipeline(&self.border);
            for color in &order.border {
                pass.set_bind_group(1, &color.bind, &[]);
                pass.dispatch_workgroups(color.groups, 1, 1);
            }
            pass.set_pipeline(&self.settle);
            pass.set_bind_group(1, &self.settle_bind, &[]);
            core.dispatch(pass, self.vertices, 64);
        } else {
            pass.set_pipeline(&self.settle_direct);
            pass.set_bind_group(1, &order.settle_direct, &[]);
            core.dispatch(pass, self.vertices, 64);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{cotton, sheet};
    use super::super::{Config, Frame, Garment, Simulation};
    use super::*;
    use crate::Point;
    use glam::{Mat2, Vec3};

    /// Warp and weft strain of every triangle.
    fn strains(cloth: &Assembly, points: &[Point]) -> Vec<[f32; 2]> {
        cloth
            .triangles
            .iter()
            .zip(&cloth.corners)
            .map(|(face, corners)| {
                let [a, b, c] = face.map(|i| Vec3::from(points[i as usize]));
                let inverse = Mat2::from_cols(corners[1] - corners[0], corners[2] - corners[0])
                    .inverse()
                    .transpose();
                let along = |x: f32, y: f32| ((b - a) * x + (c - a) * y).length() - 1.;
                [
                    along(inverse.x_axis.y, inverse.y_axis.y),
                    along(inverse.x_axis.x, inverse.y_axis.x),
                ]
            })
            .collect()
    }

    fn percentile(mut values: Vec<f32>, share: f32) -> f32 {
        values.sort_by(f32::total_cmp);
        values[((values.len() - 1) as f32 * share) as usize]
    }

    fn standing(n: usize, size: f32) -> Garment {
        let (mut points, faces) = sheet(n, n, [size, size], 0.);
        for p in &mut points {
            *p = [p[0], 0., p[1]];
        }
        Garment::new("sheet", points, faces, cotton())
    }

    fn gpu() -> bool {
        ba_fluid_gpu::gpu_context::gpu_available()
    }

    #[test]
    fn shear_rate_tracks_spacing_and_areal_mass() {
        let mut g = standing(8, 0.04);
        g.materials[0] = Material::nylon();
        let rate = |g: &Garment| wave_rate(&Assembly::new(std::slice::from_ref(g)).unwrap());
        let fine = rate(&g);
        assert!(fine > 960.);
        g.materials[0].stretch = [6000., 5000.];
        assert_eq!(rate(&g), fine);
        g.materials[0].kg_m2 *= 4.;
        assert!((rate(&g) / fine - 0.5).abs() < 1e-5);
        let mut coarse = standing(4, 0.04);
        coarse.materials[0] = Material::nylon();
        assert!((rate(&coarse) / fine - 0.5).abs() < 1e-5);
    }

    #[test]
    fn a_hanging_sheet_keeps_its_length() {
        if !gpu() {
            return;
        }
        let n = 24;
        let mut g = standing(n, 0.3);
        g.pins = vec![0.; g.positions.len()];
        for pin in &mut g.pins[n * (n + 1)..] {
            *pin = 1.;
        }
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let mut sim = Simulation::new(Config::default(), &[g], &[]).unwrap();
        let mut points = vec![];
        for _ in 0..24 {
            points = sim.advance(&Frame::default()).unwrap();
        }
        let worst = strains(&cloth, &points)
            .into_iter()
            .flatten()
            .map(f32::abs)
            .collect();
        let p99 = percentile(worst, 0.99);
        assert!(p99 < 0.002, "{p99}");
    }

    #[test]
    fn a_squeezed_sheet_folds_instead_of_shrinking() {
        if !gpu() {
            return;
        }
        let n = 24;
        let mut g = standing(n, 0.3);
        g.pins = vec![0.; g.positions.len()];
        for (i, p) in g.positions.iter_mut().enumerate() {
            let (col, row) = (i % (n + 1), i / (n + 1));
            p[1] = 1e-4 * ((i * 7919) % 101) as f32 / 101.;
            if row == n && (col == 0 || col == n) {
                g.pins[i] = 1.;
            }
        }
        let mut targets = g.positions.clone();
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let mut sim = Simulation::new(Config::default(), &[g], &[]).unwrap();
        let mut points = vec![];
        for k in 0..48 {
            let half = 0.15 - 0.05 * ((k + 1) as f32 / 24.).min(1.);
            targets[n * (n + 1)][0] = -half;
            targets[n * (n + 1) + n][0] = half;
            points = sim
                .advance(&Frame {
                    targets: &targets,
                    ..Default::default()
                })
                .unwrap();
        }
        let all: Vec<f32> = strains(&cloth, &points).into_iter().flatten().collect();
        let (low, high) = (percentile(all.clone(), 0.01), percentile(all, 0.99));
        assert!(low > -0.02 && high < 0.02, "{low} {high}");
    }

    #[test]
    fn a_free_spinning_sheet_keeps_its_momentum() {
        if !gpu() {
            return;
        }
        let n = 16;
        let mut g = standing(n, 0.3);
        for p in &mut g.positions {
            // A gentle wave, so that the sheet is not a plane that nothing can disturb.
            p[1] = 0.01 * (p[0] * 20.).sin();
        }
        g.rest = super::super::Rest::Shape {
            positions: g.positions.clone(),
            warp: [0., 0., 1.],
        };
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let config = Config {
            gravity: [0.; 3],
            air_density: 0.,
            ..Default::default()
        };
        let spin = Vec3::new(2., 7., 3.);
        let drift = Vec3::new(0.3, 0., 0.1);
        let mut sim = Simulation::new(config, std::slice::from_ref(&g), &[]).unwrap();
        let start: Vec<V> = g
            .positions
            .iter()
            .map(|p| (spin.cross(Vec3::from(*p)) + drift).extend(0.).to_array())
            .collect();
        sim.set_velocity(&start);
        let momentum = |sim: &Simulation, points: &[Point]| {
            let v = sim.velocity().unwrap();
            let mut linear = Vec3::ZERO;
            let mut angular = Vec3::ZERO;
            for ((p, v), w) in points.iter().zip(v).zip(&cloth.inverse_mass) {
                let v = Vec3::new(v[0], v[1], v[2]) / *w;
                linear += v;
                angular += Vec3::from(*p).cross(v);
            }
            (linear, angular)
        };
        let (linear, angular) = momentum(&sim, &g.positions);
        let mut points = vec![];
        for _ in 0..48 {
            points = sim.advance(&Frame::default()).unwrap();
        }
        let (l, a) = momentum(&sim, &points);
        assert!(
            (l - linear).length() < 1e-3 * linear.length(),
            "{linear} {l}"
        );
        assert!(
            (a - angular).length() < 0.01 * angular.length(),
            "{angular} {a}"
        );
    }

    /// Energy of motion and height of a sheet, J.
    fn energy(sim: &Simulation, points: &[Point], cloth: &Assembly) -> f32 {
        let v = sim.velocity().unwrap();
        let all = points
            .iter()
            .zip(v)
            .zip(&cloth.inverse_mass)
            .zip(&cloth.pins);
        all.filter(|(_, pin)| **pin < 1.)
            .map(|(((p, v), w), _)| {
                (0.5 * Vec3::new(v[0], v[1], v[2]).length_squared() + 9.81 * p[2]) / w
            })
            .sum()
    }

    #[test]
    fn a_swinging_sheet_keeps_its_energy() {
        if !gpu() {
            return;
        }
        let n = 16;
        let mut g = standing(n, 0.3);
        g.materials[0].damping = [0., 0.];
        g.pins = vec![0.; g.positions.len()];
        for pin in &mut g.pins[n * (n + 1)..] {
            *pin = 1.;
        }
        // Swung out by 20 degrees around the held edge.
        let (sin, cos) = 20f32.to_radians().sin_cos();
        for p in &mut g.positions {
            let down = 0.15 - p[2];
            *p = [p[0], down * sin, 0.15 - down * cos];
        }
        g.folds = super::super::RestFold::Flat;
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let config = Config {
            air_density: 0.,
            ..Default::default()
        };
        let mut sim = Simulation::new(config, std::slice::from_ref(&g), &[]).unwrap();
        let start = energy(&sim, &g.positions, &cloth);
        let still = standing(n, 0.3).positions;
        let lowest = still.iter().zip(&cloth.inverse_mass).zip(&cloth.pins);
        let lowest: f32 = lowest
            .filter(|(_, pin)| **pin < 1.)
            .map(|((p, w), _)| 9.81 * p[2] / w)
            .sum();
        let mut last = start;
        for _ in 0..48 {
            let points = sim.advance(&Frame::default()).unwrap();
            last = energy(&sim, &points, &cloth);
            assert!(
                last - start < 0.01 * (start - lowest),
                "gained {}",
                last - start
            );
        }
        let lost = (start - last) / (start - lowest);
        println!("LOST {lost}");
        assert!(lost < 0.05, "{lost}");
    }
}
