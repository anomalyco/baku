//! Generic body-triangle attachments and cross-garment vertex/edge ties.
use super::assembly::Assembly;
use super::gpu::{self, Access, ComputePass};
use super::sim::{Core, Stage, Tick, V};
use super::{Body, Config, Frame};
use crate::{Point, Result};
use bytemuck::{Pod, Zeroable};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttachVertex {
    vertex: u32,
    first: u32,
    count: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Anchor {
    tri: [u32; 3],
    offset: f32,
    bary: [f32; 3],
    k_n: f32,
    k_t: f32,
    pad: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TieItem {
    a: u32,
    b0: u32,
    b1: u32,
    t: f32,
    rest: f32,
    compliance: f32,
    pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    first: u32,
    count: u32,
    mode: u32,
    pad: u32,
}

struct PoseState {
    points: Vec<Point>,
    prev: Vec<Point>,
    copy_end: bool,
}

struct Shared {
    body_start: Buffer,
    body_end: Buffer,
    pose: Mutex<PoseState>,
    solve_attach: ComputePipeline,
    solve_ties: ComputePipeline,
    bind: wgpu::BindGroup,
    stride: u32,
    attach_count: usize,
    has_iso: bool,
    has_aniso: bool,
    /// `(offset_index, count)` for each independent tie color.
    tie_colors: Vec<(u32, usize)>,
}

fn to_v(points: &[Point]) -> Vec<V> {
    if points.is_empty() {
        return vec![[0.; 4]];
    }
    points.iter().map(|p| [p[0], p[1], p[2], 0.]).collect()
}

/// Resolves `Config::ties` into assembled vertex indices.
pub(crate) fn resolved_ties(config: &Config, cloth: &Assembly) -> Vec<([u32; 3], f32, f32, f32)> {
    let mut out = Vec::with_capacity(config.ties.len());
    for tie in &config.ties {
        if !(tie.stiffness > 0.) {
            continue;
        }
        let a = cloth.vertex_of[cloth.given_starts[tie.garment_a as usize] + tie.vertex_a as usize];
        let base_b = cloth.given_starts[tie.garment_b as usize];
        let b0 = cloth.vertex_of[base_b + tie.vertex_b[0] as usize];
        let b1 = cloth.vertex_of[base_b + tie.vertex_b[1] as usize];
        let (b0, b1, t) = if b0 == b1 || tie.t == 0. {
            (b0, b0, 0.)
        } else if tie.t == 1. {
            (b1, b1, 0.)
        } else {
            (b0, b1, tie.t)
        };
        if a == b0 && (b0 == b1 || t == 0.) {
            continue;
        }
        if a == b0 || a == b1 {
            continue;
        }
        let compliance = if tie.stiffness.is_infinite() {
            0.
        } else {
            1. / tie.stiffness
        };
        out.push(([a, b0, b1], t, tie.rest_length, compliance));
    }
    out
}

/// Builds the optional pre-tension (isotropic attachment) and post-seam
/// (anisotropic attachment + cross-garment tie) stages.
pub(crate) fn build(
    core: &Core,
    config: &Config,
    cloth: &Assembly,
    bodies: &[Body],
) -> Result<(Option<AttachmentsPre>, Option<Attachments>)> {
    let raw_ties = resolved_ties(config, cloth);
    if cloth.attachments.is_empty() && raw_ties.is_empty() {
        return Ok((None, None));
    }
    let mut body_base = Vec::with_capacity(bodies.len());
    let mut points = Vec::new();
    for b in bodies {
        body_base.push(points.len() as u32);
        points.extend_from_slice(&b.positions);
    }
    let mut grouped: BTreeMap<u32, Vec<Anchor>> = BTreeMap::new();
    let (mut has_iso, mut has_aniso) = (false, false);
    for a in &cloth.attachments {
        if a.normal_stiffness == 0. && a.tangent_stiffness == 0. {
            continue;
        }
        let k_iso = a.normal_stiffness.min(a.tangent_stiffness);
        has_iso |= k_iso > 0.;
        has_aniso |= a.normal_stiffness > k_iso || a.tangent_stiffness > k_iso;
        let base = body_base[a.body as usize];
        let tri = bodies[a.body as usize].triangles[a.triangle as usize].map(|v| base + v);
        grouped.entry(a.vertex).or_default().push(Anchor {
            tri,
            offset: a.offset,
            bary: a.barycentric,
            k_n: a.normal_stiffness,
            k_t: a.tangent_stiffness,
            pad: [0.; 3],
        });
    }
    let mut verts = Vec::with_capacity(grouped.len());
    let mut anchors = Vec::new();
    for (vertex, list) in grouped {
        let first = anchors.len() as u32;
        let count = list.len() as u32;
        anchors.extend(list);
        verts.push(AttachVertex {
            vertex,
            first,
            count,
            pad: 0,
        });
    }

    // Deterministic greedy graph coloring over tie endpoints.
    let mut colors: Vec<Vec<TieItem>> = Vec::new();
    let mut used: Vec<std::collections::HashSet<u32>> = Vec::new();
    for ([a, b0, b1], t, rest, compliance) in raw_ties {
        let item = TieItem {
            a,
            b0,
            b1,
            t,
            rest,
            compliance,
            pad: [0.; 2],
        };
        let slot = used
            .iter()
            .position(|set| !set.contains(&a) && !set.contains(&b0) && !set.contains(&b1));
        let c = match slot {
            Some(c) => c,
            None => {
                colors.push(Vec::new());
                used.push(std::collections::HashSet::new());
                colors.len() - 1
            }
        };
        used[c].insert(a);
        used[c].insert(b0);
        used[c].insert(b1);
        colors[c].push(item);
    }
    let mut ties = Vec::new();
    let mut params_list = vec![
        Params {
            first: 0,
            count: verts.len() as u32,
            mode: 0,
            pad: 0,
        },
        Params {
            first: 0,
            count: verts.len() as u32,
            mode: 1,
            pad: 0,
        },
    ];
    let mut tie_colors = Vec::with_capacity(colors.len());
    for group in colors {
        let first = ties.len() as u32;
        let count = group.len();
        let idx = params_list.len() as u32;
        params_list.push(Params {
            first,
            count: count as u32,
            mode: 0,
            pad: 0,
        });
        tie_colors.push((idx, count));
        ties.extend(group);
    }
    if !has_iso && !has_aniso && tie_colors.is_empty() {
        return Ok((None, None));
    }

    let ctx = &core.ctx;
    let stride = size_of::<Params>()
        .next_multiple_of(ctx.device.limits().min_uniform_buffer_offset_alignment as usize);
    let mut raw_params = vec![0u8; stride * params_list.len()];
    for (p, slot) in params_list.iter().zip(raw_params.chunks_exact_mut(stride)) {
        slot[..size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(p));
    }
    let uniform = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cloth attach params"),
        size: raw_params.len() as u64,
        usage: Usage::UNIFORM | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue.write_buffer(&uniform, 0, &raw_params);

    let still = to_v(&points);
    let body_start = gpu::upload(ctx, "attach body start", &still)?;
    let body_end = gpu::upload(ctx, "attach body end", &still)?;
    let empty_vert = [AttachVertex::zeroed()];
    let empty_anchor = [Anchor::zeroed()];
    let empty_tie = [TieItem::zeroed()];
    let verts_buf = gpu::upload(
        ctx,
        "attach vertices",
        if verts.is_empty() {
            &empty_vert
        } else {
            &verts
        },
    )?;
    let anchors_buf = gpu::upload(
        ctx,
        "attach anchors",
        if anchors.is_empty() {
            &empty_anchor
        } else {
            &anchors
        },
    )?;
    let ties_buf = gpu::upload(
        ctx,
        "cloth ties",
        if ties.is_empty() { &empty_tie } else { &ties },
    )?;
    let layout = gpu::layout(
        ctx,
        "cloth attachments",
        &[
            Access::Uniform,
            Access::Read,
            Access::Read,
            Access::Read,
            Access::Read,
            Access::Read,
        ],
        true,
    );
    let mut entries = vec![wgpu::BindGroupEntry {
        binding: 0,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &uniform,
            offset: 0,
            size: wgpu::BufferSize::new(size_of::<Params>() as u64),
        }),
    }];
    for (binding, buf) in (1..).zip([&verts_buf, &anchors_buf, &body_start, &body_end, &ties_buf]) {
        entries.push(wgpu::BindGroupEntry {
            binding,
            resource: buf.as_entire_binding(),
        });
    }
    let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cloth attachments"),
        layout: &layout,
        entries: &entries,
    });
    let module = gpu::shader(ctx, "cloth attachments", include_str!("attach.wgsl"));
    let solve_attach = gpu::kernel(ctx, &module, "solve_attach", &core.layout, Some(&layout));
    let solve_ties = gpu::kernel(ctx, &module, "solve_ties", &core.layout, Some(&layout));
    let shared = Arc::new(Shared {
        body_start,
        body_end,
        pose: Mutex::new(PoseState {
            prev: points.clone(),
            points,
            copy_end: false,
        }),
        solve_attach,
        solve_ties,
        bind,
        stride: stride as u32,
        attach_count: verts.len(),
        has_iso,
        has_aniso,
        tie_colors,
    });
    let pre = has_iso.then(|| AttachmentsPre {
        shared: shared.clone(),
    });
    let post = (has_aniso || !shared.tie_colors.is_empty()).then(|| Attachments {
        owns_pose: !has_iso && has_aniso,
        shared,
    });
    Ok((pre, post))
}

impl Shared {
    fn begin_pose(&self, core: &Core, frame: &Frame) {
        if self.attach_count == 0 {
            return;
        }
        let mut guard = self.pose.lock().unwrap();
        let pose = &mut *guard;
        pose.prev.copy_from_slice(&pose.points);
        if !frame.bodies.is_empty() {
            let start = to_v(&pose.points);
            core.ctx
                .queue
                .write_buffer(&self.body_start, 0, bytemuck::cast_slice(&start));
            pose.points.copy_from_slice(frame.bodies);
            let end = to_v(&pose.points);
            core.ctx
                .queue
                .write_buffer(&self.body_end, 0, bytemuck::cast_slice(&end));
            pose.copy_end = false;
        } else {
            pose.copy_end = true;
        }
    }

    fn prepare_pose(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.attach_count == 0 {
            return;
        }
        if self.pose.lock().unwrap().copy_end {
            encoder.copy_buffer_to_buffer(
                &self.body_end,
                0,
                &self.body_start,
                0,
                self.body_end.size(),
            );
        }
    }

    fn rollback_pose(&self, core: &Core) {
        if self.attach_count == 0 {
            return;
        }
        let mut pose = self.pose.lock().unwrap();
        let prev = pose.prev.clone();
        pose.points.copy_from_slice(&prev);
        let end = to_v(&prev);
        core.ctx
            .queue
            .write_buffer(&self.body_end, 0, bytemuck::cast_slice(&end));
    }
}

pub(crate) struct AttachmentsPre {
    shared: Arc<Shared>,
}

impl Stage for AttachmentsPre {
    fn begin_frame(&mut self, core: &Core, frame: &Frame, _: f32, _: f32) -> Result<()> {
        self.shared.begin_pose(core, frame);
        Ok(())
    }

    fn prepare(&self, encoder: &mut wgpu::CommandEncoder) {
        self.shared.prepare_pose(encoder);
    }

    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, _: Tick) {
        if !self.shared.has_iso {
            return;
        }
        pass.set_pipeline(&self.shared.solve_attach);
        pass.set_bind_group(1, &self.shared.bind, &[0]);
        core.dispatch(pass, self.shared.attach_count, 64);
    }

    fn rollback(&mut self, core: &Core) {
        self.shared.rollback_pose(core);
    }
}

pub(crate) struct Attachments {
    shared: Arc<Shared>,
    owns_pose: bool,
}

impl Stage for Attachments {
    fn begin_frame(&mut self, core: &Core, frame: &Frame, _: f32, _: f32) -> Result<()> {
        if self.owns_pose {
            self.shared.begin_pose(core, frame);
        }
        Ok(())
    }

    fn prepare(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.owns_pose {
            self.shared.prepare_pose(encoder);
        }
    }

    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, _: Tick) {
        if self.shared.has_aniso {
            pass.set_pipeline(&self.shared.solve_attach);
            pass.set_bind_group(1, &self.shared.bind, &[self.shared.stride]);
            core.dispatch(pass, self.shared.attach_count, 64);
        }
        if !self.shared.tie_colors.is_empty() {
            pass.set_pipeline(&self.shared.solve_ties);
            for &(idx, count) in &self.shared.tie_colors {
                pass.set_bind_group(1, &self.shared.bind, &[idx * self.shared.stride]);
                core.dispatch(pass, count, 64);
            }
        }
    }

    fn rollback(&mut self, core: &Core) {
        if self.owns_pose {
            self.shared.rollback_pose(core);
        }
    }
}
