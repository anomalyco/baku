//! GPU-resident deterministic snow mesh refinement and per-block dirty hashing.

use ba_fluid_gpu::gpu_context::GpuContext;
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use wgpu::{Buffer, BufferUsages as Usage};

use crate::{
    SnowMesh, SnowResult,
    gpu::{Access, Clock, Kernel, Staging, poll_wait, shader, storage},
    mesher::half,
};

const ROW: u32 = 65535;
const WG: u32 = 256;
pub(crate) const NORMAL_ITERS: usize = 10;
pub(crate) const VERTEX_ITERS: usize = 6;
pub(crate) const WET_ITERS: usize = 6;
pub(crate) const STAIN_ITERS: usize = 10;
pub(crate) const DILATE_ITERS: usize = 2;

/// Compact 48-byte GPU-refined vertex: exact `f32` position and normal,
/// `unorm16` surface/stain/glaze (`<= 7.6e-6` quantization error), and `f16`
/// velocity.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(crate) struct RefinedVertex {
    pub pos: [f32; 3],
    pub vel_xy: u32,
    pub nrm: [f32; 3],
    pub vel_z_glaze: u32,
    pub surf: [u32; 2],
    pub stain: [u32; 2],
}

/// Order-independent 128-bit digest of one occupied `4^3`-cell block's
/// mesh-visible particle state.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(crate) struct BlockHash {
    pub key: u32,
    /// Bit 0: every one of the 64 cells holds `>= 8` particles.
    pub flags: u32,
    pub h: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RefineParams {
    verts: u32,
    quads: u32,
    tris: u32,
    with_stain: u32,
    cell: f32,
    inv_2s2: f32,
    inv_sh2: f32,
    max_step: f32,
    max_total: f32,
    scan_chunks: u32,
    scan_tops: u32,
    blocks: u32,
}

#[inline]
fn rows(groups: u32) -> (u32, u32) {
    let g = groups.max(1);
    (g.min(ROW), g.div_ceil(ROW))
}

#[inline]
pub(crate) fn unpack_u16x4(words: [u32; 2]) -> [f32; 4] {
    const INV: f32 = 1.0 / 65535.0;
    [
        f32::from(words[0] as u16) * INV,
        f32::from((words[0] >> 16) as u16) * INV,
        f32::from(words[1] as u16) * INV,
        f32::from((words[1] >> 16) as u16) * INV,
    ]
}

#[inline]
pub(crate) fn unpack_vel(v: &RefinedVertex) -> [f32; 3] {
    [
        half(v.vel_xy as u16),
        half((v.vel_xy >> 16) as u16),
        half(v.vel_z_glaze as u16),
    ]
}

#[inline]
pub(crate) fn unpack_glaze(v: &RefinedVertex) -> f32 {
    f32::from((v.vel_z_glaze >> 16) as u16) * (1.0 / 65535.0)
}

/// Unpacks GPU-refined vertices and indices into a [`SnowMesh`] in parallel
/// using the existing rayon pool (no per-frame OS thread spawning).
pub(crate) fn unpack_refined(
    packed: &[RefinedVertex],
    indices: &[u8],
    with_stain: bool,
) -> SnowMesh {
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
        glaze: if with_stain { vec![0.0; n] } else { Vec::new() },
    };
    let SnowMesh {
        positions,
        normals,
        surface,
        velocities,
        indices: out_idx,
        stain,
        glaze,
    } = &mut mesh;

    const CHUNK: usize = 16_384;
    rayon::join(
        || {
            bytemuck::cast_slice_mut::<u32, u8>(out_idx).copy_from_slice(indices);
        },
        || {
            if with_stain {
                packed
                    .par_chunks(CHUNK)
                    .zip(positions.par_chunks_mut(CHUNK))
                    .zip(normals.par_chunks_mut(CHUNK))
                    .zip(surface.par_chunks_mut(CHUNK))
                    .zip(velocities.par_chunks_mut(CHUNK))
                    .zip(stain.par_chunks_mut(CHUNK))
                    .zip(glaze.par_chunks_mut(CHUNK))
                    .for_each(|((((((vs, ps), ns), ss), us), sts), gls)| {
                        for (i, v) in vs.iter().enumerate() {
                            ps[i] = v.pos;
                            ns[i] = v.nrm;
                            ss[i] = unpack_u16x4(v.surf);
                            us[i] = unpack_vel(v);
                            sts[i] = unpack_u16x4(v.stain);
                            gls[i] = unpack_glaze(v);
                        }
                    });
            } else {
                packed
                    .par_chunks(CHUNK)
                    .zip(positions.par_chunks_mut(CHUNK))
                    .zip(normals.par_chunks_mut(CHUNK))
                    .zip(surface.par_chunks_mut(CHUNK))
                    .zip(velocities.par_chunks_mut(CHUNK))
                    .for_each(|((((vs, ps), ns), ss), us)| {
                        for (i, v) in vs.iter().enumerate() {
                            ps[i] = v.pos;
                            ns[i] = v.nrm;
                            ss[i] = unpack_u16x4(v.surf);
                            us[i] = unpack_vel(v);
                        }
                    });
            }
        },
    );
    mesh
}

#[derive(Default)]
struct Scratch {
    vert_cap: u32,
    tri_cap: u32,
    stain_cap: u32,
    hash_cap: u32,
    params: Option<Buffer>,
    flags: Option<Buffer>,
    ind_args: Option<Buffer>,
    v_off: Option<Buffer>,
    v_cur: Option<Buffer>,
    scan_mid: Option<Buffer>,
    scan_top: Option<Buffer>,
    v2t: Option<Buffer>,
    adj_nb: Option<Buffer>,
    adj_w: Option<Buffer>,
    w_total: Option<Buffer>,
    pos_a: Option<Buffer>,
    pos_b: Option<Buffer>,
    nrm_a: Option<Buffer>,
    nrm_b: Option<Buffer>,
    surf_out: Option<Buffer>,
    stain_a: Option<Buffer>,
    stain_b: Option<Buffer>,
    wg_a: Option<Buffer>,
    wg_b: Option<Buffer>,
    refined: Option<Buffer>,
    hashes: Option<Buffer>,
}

fn take_destroy(slot: &mut Option<Buffer>) -> u64 {
    if let Some(b) = slot.take() {
        let sz = b.size();
        b.destroy();
        sz
    } else {
        0
    }
}

impl Scratch {
    fn bytes(&self) -> u64 {
        let all = [
            &self.params,
            &self.flags,
            &self.ind_args,
            &self.v_off,
            &self.v_cur,
            &self.scan_mid,
            &self.scan_top,
            &self.v2t,
            &self.adj_nb,
            &self.adj_w,
            &self.w_total,
            &self.pos_a,
            &self.pos_b,
            &self.nrm_a,
            &self.nrm_b,
            &self.surf_out,
            &self.stain_a,
            &self.stain_b,
            &self.wg_a,
            &self.wg_b,
            &self.refined,
            &self.hashes,
        ];
        all.iter().filter_map(|b| b.as_ref()).map(Buffer::size).sum()
    }

    fn release(&mut self) {
        take_destroy(&mut self.params);
        take_destroy(&mut self.flags);
        take_destroy(&mut self.ind_args);
        take_destroy(&mut self.v_off);
        take_destroy(&mut self.v_cur);
        take_destroy(&mut self.scan_mid);
        take_destroy(&mut self.scan_top);
        take_destroy(&mut self.v2t);
        take_destroy(&mut self.adj_nb);
        take_destroy(&mut self.adj_w);
        take_destroy(&mut self.w_total);
        take_destroy(&mut self.pos_a);
        take_destroy(&mut self.pos_b);
        take_destroy(&mut self.nrm_a);
        take_destroy(&mut self.nrm_b);
        take_destroy(&mut self.surf_out);
        take_destroy(&mut self.stain_a);
        take_destroy(&mut self.stain_b);
        take_destroy(&mut self.wg_a);
        take_destroy(&mut self.wg_b);
        take_destroy(&mut self.refined);
        take_destroy(&mut self.hashes);
        self.vert_cap = 0;
        self.tri_cap = 0;
        self.stain_cap = 0;
        self.hash_cap = 0;
    }
}

pub(crate) struct HashInputs<'a> {
    pub full_keys: &'a Buffer,
    pub full_pages: &'a Buffer,
    pub cells: &'a Buffer,
    pub place: &'a Buffer,
    pub strain_a: &'a Buffer,
    pub strain_b: &'a Buffer,
    pub motion: &'a Buffer,
    pub wet_stain: Option<&'a Buffer>,
}

pub(crate) struct RefineGpu {
    init_verts: Kernel,
    init_verts_stain: Kernel,
    plan_stain: Kernel,
    flip_quads: Kernel,
    count_v2t: Kernel,
    scan_v2t_chunk: Kernel,
    scan_v2t_mid: Kernel,
    scan_v2t_top: Kernel,
    scan_v2t_finish: Kernel,
    fill_v2t: Kernel,
    build_adj_and_normals: Kernel,
    filter_normals: Kernel,
    project_verts: Kernel,
    finalize_normals: Kernel,
    compute_cot_weights: Kernel,
    diffuse_state: Kernel,
    diffuse_stain_wet: Kernel,
    diffuse_stain_only: Kernel,
    unpremultiply_stain: Kernel,
    dilate_stain_rgb: Kernel,
    pack_refined: Kernel,
    pack_refined_stain: Kernel,
    block_hash: Kernel,
    block_hash_coupled: Kernel,
    scratch: Scratch,
}

impl Drop for RefineGpu {
    fn drop(&mut self) {
        self.scratch.release();
    }
}

impl RefineGpu {
    pub(crate) fn new(ctx: &GpuContext) -> Self {
        use Access::{Read as R, Uniform as U, Write as W};
        let module = shader(
            ctx,
            "snow mesh refine",
            include_str!("../shaders/mesh_refine.wgsl"),
        );
        let k = |entry: &str, bindings: &[(u32, Access)]| {
            Kernel::new(ctx, &module, entry, bindings, None)
        };
        Self {
            init_verts: k("init_verts", &[(0, U), (1, R), (19, W)]),
            init_verts_stain: k(
                "init_verts_stain",
                &[(0, U), (1, R), (19, W), (25, W), (27, W), (28, W)],
            ),
            plan_stain: k("plan_stain", &[(0, U), (28, W), (29, W)]),
            flip_quads: k("flip_quads", &[(0, U), (2, W), (18, R)]),
            count_v2t: k("count_v2t", &[(0, U), (3, R), (4, W)]),
            scan_v2t_chunk: k("scan_v2t_chunk", &[(0, U), (4, W), (8, W)]),
            scan_v2t_mid: k("scan_v2t_mid", &[(0, U), (8, W), (9, W)]),
            scan_v2t_top: k("scan_v2t_top", &[(0, U), (4, W), (9, W)]),
            scan_v2t_finish: k(
                "scan_v2t_finish",
                &[(0, U), (4, W), (6, W), (8, W), (9, W)],
            ),
            fill_v2t: k("fill_v2t", &[(0, U), (3, R), (6, W), (10, W)]),
            build_adj_and_normals: k(
                "build_adj_and_normals",
                &[
                    (0, U),
                    (1, R),
                    (3, R),
                    (5, R),
                    (6, W),
                    (10, W),
                    (12, W),
                    (18, R),
                    (21, W),
                ],
            ),
            filter_normals: k(
                "filter_normals",
                &[
                    (0, U),
                    (1, R),
                    (5, R),
                    (7, R),
                    (13, R),
                    (18, R),
                    (20, R),
                    (21, W),
                ],
            ),
            project_verts: k(
                "project_verts",
                &[
                    (0, U),
                    (1, R),
                    (5, R),
                    (7, R),
                    (13, R),
                    (18, R),
                    (19, W),
                    (20, R),
                ],
            ),
            finalize_normals: k("finalize_normals", &[(0, U), (1, R), (20, R), (21, W)]),
            compute_cot_weights: k(
                "compute_cot_weights",
                &[
                    (0, U),
                    (3, R),
                    (5, R),
                    (7, R),
                    (11, R),
                    (13, R),
                    (14, W),
                    (16, W),
                    (18, R),
                    (20, R),
                ],
            ),
            diffuse_state: k(
                "diffuse_state",
                &[
                    (0, U),
                    (1, R),
                    (5, R),
                    (7, R),
                    (13, R),
                    (15, R),
                    (17, R),
                    (22, W),
                ],
            ),
            diffuse_stain_wet: k(
                "diffuse_stain_wet",
                &[
                    (0, U),
                    (5, R),
                    (7, R),
                    (13, R),
                    (15, R),
                    (17, R),
                    (24, R),
                    (25, W),
                    (26, R),
                    (27, W),
                ],
            ),
            diffuse_stain_only: k(
                "diffuse_stain_only",
                &[
                    (0, U),
                    (5, R),
                    (7, R),
                    (13, R),
                    (15, R),
                    (17, R),
                    (24, R),
                    (25, W),
                ],
            ),
            unpremultiply_stain: k("unpremultiply_stain", &[(0, U), (25, W), (27, W)]),
            dilate_stain_rgb: k(
                "dilate_stain_rgb",
                &[(0, U), (5, R), (7, R), (13, R), (24, R), (25, W)],
            ),
            pack_refined: k(
                "pack_refined",
                &[(0, U), (1, R), (18, R), (20, R), (23, R), (30, W)],
            ),
            pack_refined_stain: k(
                "pack_refined_stain",
                &[
                    (0, U),
                    (1, R),
                    (18, R),
                    (20, R),
                    (23, R),
                    (24, R),
                    (26, R),
                    (30, W),
                ],
            ),
            block_hash: k(
                "block_hash",
                &[
                    (0, U),
                    (31, R),
                    (32, R),
                    (33, R),
                    (34, R),
                    (35, R),
                    (36, R),
                    (37, R),
                    (39, W),
                ],
            ),
            block_hash_coupled: k(
                "block_hash_coupled",
                &[
                    (0, U),
                    (31, R),
                    (32, R),
                    (33, R),
                    (34, R),
                    (35, R),
                    (36, R),
                    (37, R),
                    (38, R),
                    (39, W),
                ],
            ),
            scratch: Scratch::default(),
        }
    }

    pub(crate) fn vram_bytes(&self) -> u64 {
        self.scratch.bytes()
    }

    pub(crate) fn release_scratch(&mut self) {
        self.scratch.release();
    }

    pub(crate) fn refined_buffer(&self) -> &Buffer {
        self.scratch
            .refined
            .as_ref()
            .expect("refine scratch allocated")
    }

    fn ensure_small(&mut self, ctx: &GpuContext) -> SnowResult<()> {
        if self.scratch.params.is_none() {
            self.scratch.params = Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("snow refine params"),
                size: size_of::<RefineParams>() as u64,
                usage: Usage::UNIFORM | Usage::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if self.scratch.flags.is_none() {
            self.scratch.flags = Some(storage(ctx, "snow refine flags", 16, Usage::empty())?);
        }
        if self.scratch.ind_args.is_none() {
            self.scratch.ind_args = Some(storage(ctx, "snow refine args", 32, Usage::INDIRECT)?);
        }
        Ok(())
    }

    pub(crate) fn compute_block_hashes(
        &mut self,
        ctx: &GpuContext,
        staging: &mut Staging,
        blocks: u32,
        inputs: &HashInputs<'_>,
    ) -> SnowResult<Vec<BlockHash>> {
        if blocks == 0 {
            return Ok(Vec::new());
        }
        self.ensure_small(ctx)?;
        if blocks > self.scratch.hash_cap {
            let target = blocks.saturating_add(blocks / 8).saturating_add(64);
            take_destroy(&mut self.scratch.hashes);
            self.scratch.hashes = Some(storage(
                ctx,
                "snow block hashes",
                u64::from(target) * size_of::<BlockHash>() as u64,
                Usage::empty(),
            )?);
            self.scratch.hash_cap = target;
        }
        let params_buf = self.scratch.params.as_ref().expect("params");
        let out_buf = self.scratch.hashes.as_ref().expect("hashes");
        let p = RefineParams {
            blocks,
            ..Default::default()
        };
        ctx.queue
            .write_buffer(params_buf, 0, bytemuck::bytes_of(&p));

        let (kernel, bind) = if let Some(ws) = inputs.wet_stain {
            let b = self.block_hash_coupled.bind(
                ctx,
                &[
                    (0, params_buf),
                    (31, inputs.full_keys),
                    (32, inputs.full_pages),
                    (33, inputs.cells),
                    (34, inputs.place),
                    (35, inputs.strain_a),
                    (36, inputs.strain_b),
                    (37, inputs.motion),
                    (38, ws),
                    (39, out_buf),
                ],
            );
            (&self.block_hash_coupled, b)
        } else {
            let b = self.block_hash.bind(
                ctx,
                &[
                    (0, params_buf),
                    (31, inputs.full_keys),
                    (32, inputs.full_pages),
                    (33, inputs.cells),
                    (34, inputs.place),
                    (35, inputs.strain_a),
                    (36, inputs.strain_b),
                    (37, inputs.motion),
                    (39, out_buf),
                ],
            );
            (&self.block_hash, b)
        };

        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("snow block hash"),
                timestamp_writes: None,
            });
            let (gx, gy) = rows(blocks);
            pass.set_pipeline(&kernel.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        ctx.queue.submit([encoder.finish()]);

        let bytes = u64::from(blocks) * size_of::<BlockHash>() as u64;
        staging.read(ctx, &[(out_buf, bytes)], |raw| {
            bytemuck::cast_slice::<u8, BlockHash>(raw).to_vec()
        })
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        ctx: &GpuContext,
        verts: u32,
        tris: u32,
        with_stain: bool,
    ) -> SnowResult<()> {
        self.ensure_small(ctx)?;
        let mut freed = 0u64;
        let grow_v = verts > self.scratch.vert_cap;
        let grow_t = tris > self.scratch.tri_cap;
        let grow_s = with_stain && verts > self.scratch.stain_cap;
        if grow_v {
            freed += take_destroy(&mut self.scratch.v_off);
            freed += take_destroy(&mut self.scratch.v_cur);
            freed += take_destroy(&mut self.scratch.scan_mid);
            freed += take_destroy(&mut self.scratch.scan_top);
            freed += take_destroy(&mut self.scratch.w_total);
            freed += take_destroy(&mut self.scratch.pos_a);
            freed += take_destroy(&mut self.scratch.pos_b);
            freed += take_destroy(&mut self.scratch.nrm_a);
            freed += take_destroy(&mut self.scratch.nrm_b);
            freed += take_destroy(&mut self.scratch.surf_out);
            freed += take_destroy(&mut self.scratch.refined);
            self.scratch.vert_cap = 0;
        }
        if grow_t {
            freed += take_destroy(&mut self.scratch.v2t);
            freed += take_destroy(&mut self.scratch.adj_nb);
            freed += take_destroy(&mut self.scratch.adj_w);
            self.scratch.tri_cap = 0;
        }
        if grow_s {
            freed += take_destroy(&mut self.scratch.stain_a);
            freed += take_destroy(&mut self.scratch.stain_b);
            freed += take_destroy(&mut self.scratch.wg_a);
            freed += take_destroy(&mut self.scratch.wg_b);
            self.scratch.stain_cap = 0;
        }
        if freed >= 64 * 1024 * 1024 {
            poll_wait(ctx);
        }
        if grow_v {
            let target = verts.saturating_add(verts / 8).saturating_add(64);
            let v = u64::from(target);
            let chunks = v.div_ceil(256).max(1);
            let tops = chunks.div_ceil(256).max(1);
            self.scratch.v_off = Some(storage(ctx, "snow refine v_off", (v + 1) * 4, Usage::empty())?);
            self.scratch.v_cur = Some(storage(ctx, "snow refine v_cur", v * 4, Usage::empty())?);
            self.scratch.scan_mid =
                Some(storage(ctx, "snow refine scan_mid", chunks * 4, Usage::empty())?);
            self.scratch.scan_top =
                Some(storage(ctx, "snow refine scan_top", tops * 4, Usage::empty())?);
            self.scratch.w_total =
                Some(storage(ctx, "snow refine w_total", v * 4, Usage::empty())?);
            self.scratch.pos_a = Some(storage(ctx, "snow refine pos_a", v * 16, Usage::empty())?);
            self.scratch.pos_b = Some(storage(ctx, "snow refine pos_b", v * 16, Usage::empty())?);
            self.scratch.nrm_a = Some(storage(ctx, "snow refine nrm_a", v * 16, Usage::empty())?);
            self.scratch.nrm_b = Some(storage(ctx, "snow refine nrm_b", v * 16, Usage::empty())?);
            self.scratch.surf_out =
                Some(storage(ctx, "snow refine surf", v * 16, Usage::empty())?);
            self.scratch.refined = Some(storage(
                ctx,
                "snow refined vertices",
                v * size_of::<RefinedVertex>() as u64,
                Usage::empty(),
            )?);
            self.scratch.vert_cap = target;
        }
        if grow_t {
            let target = tris.saturating_add(tris / 8).saturating_add(128);
            let t = u64::from(target);
            self.scratch.v2t = Some(storage(ctx, "snow refine v2t", t * 3 * 4, Usage::empty())?);
            self.scratch.adj_nb =
                Some(storage(ctx, "snow refine adj_nb", t * 6 * 4, Usage::empty())?);
            self.scratch.adj_w =
                Some(storage(ctx, "snow refine adj_w", t * 6 * 4, Usage::empty())?);
            self.scratch.tri_cap = target;
        }
        if grow_s {
            let target = verts.saturating_add(verts / 8).saturating_add(64);
            let v = u64::from(target);
            self.scratch.stain_a =
                Some(storage(ctx, "snow refine stain_a", v * 16, Usage::empty())?);
            self.scratch.stain_b =
                Some(storage(ctx, "snow refine stain_b", v * 16, Usage::empty())?);
            self.scratch.wg_a = Some(storage(ctx, "snow refine wg_a", v * 8, Usage::empty())?);
            self.scratch.wg_b = Some(storage(ctx, "snow refine wg_b", v * 8, Usage::empty())?);
            self.scratch.stain_cap = target;
        }
        Ok(())
    }

    /// Encodes the full deterministic GPU refinement pipeline over `raw_verts`
    /// (`verts` entries) and `tris_buf` (`tris` triangles, `quads` leading
    /// Surface Nets quads = `tris / 2`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        ctx: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        clock: Option<&Clock>,
        raw_verts: &Buffer,
        tris_buf: &Buffer,
        verts: u32,
        quads: u32,
        cell: f32,
        with_stain: bool,
    ) -> SnowResult<()> {
        let tris = quads.checked_mul(2).ok_or(crate::SnowError::Overflow {
            kind: "snow refine triangles",
            needed: u64::from(quads) * 2,
            capacity: u64::from(u32::MAX),
        })?;
        if verts == 0 || tris == 0 {
            return Ok(());
        }
        self.ensure_capacity(ctx, verts, tris, with_stain)?;

        let scan_chunks = verts.div_ceil(WG).max(1);
        let scan_tops = scan_chunks.div_ceil(WG).max(1);
        let params = RefineParams {
            verts,
            quads,
            tris,
            with_stain: u32::from(with_stain),
            cell,
            inv_2s2: 1.0 / (2.0 * (0.85 * cell) * (0.85 * cell)),
            inv_sh2: 1.0 / ((0.06 * cell) * (0.06 * cell)),
            max_step: 0.04 * cell,
            max_total: 0.10 * cell,
            scan_chunks,
            scan_tops,
            blocks: 0,
        };

        let s = &self.scratch;
        let p_buf = s.params.as_ref().expect("params");
        let flags = s.flags.as_ref().expect("flags");
        let ind_args = s.ind_args.as_ref().expect("ind_args");
        let v_off = s.v_off.as_ref().expect("v_off");
        let v_cur = s.v_cur.as_ref().expect("v_cur");
        let scan_mid = s.scan_mid.as_ref().expect("scan_mid");
        let scan_top = s.scan_top.as_ref().expect("scan_top");
        let v2t = s.v2t.as_ref().expect("v2t");
        let adj_nb = s.adj_nb.as_ref().expect("adj_nb");
        let adj_w = s.adj_w.as_ref().expect("adj_w");
        let w_total = s.w_total.as_ref().expect("w_total");
        let pos_a = s.pos_a.as_ref().expect("pos_a");
        let pos_b = s.pos_b.as_ref().expect("pos_b");
        let nrm_a = s.nrm_a.as_ref().expect("nrm_a");
        let nrm_b = s.nrm_b.as_ref().expect("nrm_b");
        let surf_out = s.surf_out.as_ref().expect("surf_out");
        let refined = s.refined.as_ref().expect("refined");

        ctx.queue
            .write_buffer(p_buf, 0, bytemuck::bytes_of(&params));
        encoder.clear_buffer(v_off, 0, Some((u64::from(verts) + 1) * 4));
        if with_stain {
            encoder.clear_buffer(flags, 0, Some(16));
        }

        let (vgx, vgy) = rows(verts.div_ceil(WG));
        let (qgx, qgy) = rows(quads.div_ceil(WG));
        let (tgx, tgy) = rows(tris.div_ceil(WG));
        let (cgx, cgy) = rows(scan_chunks);
        let (mgx, mgy) = rows(scan_tops);

        let bg_init = if with_stain {
            let stain_a = s.stain_a.as_ref().expect("stain_a");
            let wg_a = s.wg_a.as_ref().expect("wg_a");
            self.init_verts_stain.bind(
                ctx,
                &[
                    (0, p_buf),
                    (1, raw_verts),
                    (19, pos_a),
                    (25, stain_a),
                    (27, wg_a),
                    (28, flags),
                ],
            )
        } else {
            self.init_verts
                .bind(ctx, &[(0, p_buf), (1, raw_verts), (19, pos_a)])
        };
        let bg_flip = self
            .flip_quads
            .bind(ctx, &[(0, p_buf), (2, tris_buf), (18, pos_a)]);
        let bg_count = self
            .count_v2t
            .bind(ctx, &[(0, p_buf), (3, tris_buf), (4, v_off)]);
        let bg_sc = self
            .scan_v2t_chunk
            .bind(ctx, &[(0, p_buf), (4, v_off), (8, scan_mid)]);
        let bg_sm = self
            .scan_v2t_mid
            .bind(ctx, &[(0, p_buf), (8, scan_mid), (9, scan_top)]);
        let bg_st = self
            .scan_v2t_top
            .bind(ctx, &[(0, p_buf), (4, v_off), (9, scan_top)]);
        let bg_sf = self.scan_v2t_finish.bind(
            ctx,
            &[
                (0, p_buf),
                (4, v_off),
                (6, v_cur),
                (8, scan_mid),
                (9, scan_top),
            ],
        );
        let bg_fill = self
            .fill_v2t
            .bind(ctx, &[(0, p_buf), (3, tris_buf), (6, v_cur), (10, v2t)]);
        let bg_build = self.build_adj_and_normals.bind(
            ctx,
            &[
                (0, p_buf),
                (1, raw_verts),
                (3, tris_buf),
                (5, v_off),
                (6, v_cur),
                (10, v2t),
                (12, adj_nb),
                (18, pos_a),
                (21, nrm_a),
            ],
        );
        let bg_fn_ab = self.filter_normals.bind(
            ctx,
            &[
                (0, p_buf),
                (1, raw_verts),
                (5, v_off),
                (7, v_cur),
                (13, adj_nb),
                (18, pos_a),
                (20, nrm_a),
                (21, nrm_b),
            ],
        );
        let bg_fn_ba = self.filter_normals.bind(
            ctx,
            &[
                (0, p_buf),
                (1, raw_verts),
                (5, v_off),
                (7, v_cur),
                (13, adj_nb),
                (18, pos_a),
                (20, nrm_b),
                (21, nrm_a),
            ],
        );
        let bg_pv_ab = self.project_verts.bind(
            ctx,
            &[
                (0, p_buf),
                (1, raw_verts),
                (5, v_off),
                (7, v_cur),
                (13, adj_nb),
                (18, pos_a),
                (19, pos_b),
                (20, nrm_a),
            ],
        );
        let bg_pv_ba = self.project_verts.bind(
            ctx,
            &[
                (0, p_buf),
                (1, raw_verts),
                (5, v_off),
                (7, v_cur),
                (13, adj_nb),
                (18, pos_b),
                (19, pos_a),
                (20, nrm_a),
            ],
        );
        let bg_fin_n = self.finalize_normals.bind(
            ctx,
            &[(0, p_buf), (1, raw_verts), (20, nrm_a), (21, nrm_b)],
        );
        let bg_cot = self.compute_cot_weights.bind(
            ctx,
            &[
                (0, p_buf),
                (3, tris_buf),
                (5, v_off),
                (7, v_cur),
                (11, v2t),
                (13, adj_nb),
                (14, adj_w),
                (16, w_total),
                (18, pos_a),
                (20, nrm_b),
            ],
        );
        let bg_state = self.diffuse_state.bind(
            ctx,
            &[
                (0, p_buf),
                (1, raw_verts),
                (5, v_off),
                (7, v_cur),
                (13, adj_nb),
                (15, adj_w),
                (17, w_total),
                (22, surf_out),
            ],
        );
        let bg_plan = with_stain.then(|| {
            self.plan_stain
                .bind(ctx, &[(0, p_buf), (28, flags), (29, ind_args)])
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refine"),
                timestamp_writes: clock.and_then(|c| c.writes("refine")),
            });
            pass.set_pipeline(if with_stain {
                &self.init_verts_stain.pipeline
            } else {
                &self.init_verts.pipeline
            });
            pass.set_bind_group(0, &bg_init, &[]);
            pass.dispatch_workgroups(vgx, vgy, 1);

            if let Some(bp) = &bg_plan {
                pass.set_pipeline(&self.plan_stain.pipeline);
                pass.set_bind_group(0, bp, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }

            pass.set_pipeline(&self.flip_quads.pipeline);
            pass.set_bind_group(0, &bg_flip, &[]);
            pass.dispatch_workgroups(qgx, qgy, 1);

            pass.set_pipeline(&self.count_v2t.pipeline);
            pass.set_bind_group(0, &bg_count, &[]);
            pass.dispatch_workgroups(tgx, tgy, 1);

            pass.set_pipeline(&self.scan_v2t_chunk.pipeline);
            pass.set_bind_group(0, &bg_sc, &[]);
            pass.dispatch_workgroups(cgx, cgy, 1);

            pass.set_pipeline(&self.scan_v2t_mid.pipeline);
            pass.set_bind_group(0, &bg_sm, &[]);
            pass.dispatch_workgroups(mgx, mgy, 1);

            pass.set_pipeline(&self.scan_v2t_top.pipeline);
            pass.set_bind_group(0, &bg_st, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.scan_v2t_finish.pipeline);
            pass.set_bind_group(0, &bg_sf, &[]);
            pass.dispatch_workgroups(cgx, cgy, 1);

            pass.set_pipeline(&self.fill_v2t.pipeline);
            pass.set_bind_group(0, &bg_fill, &[]);
            pass.dispatch_workgroups(tgx, tgy, 1);

            pass.set_pipeline(&self.build_adj_and_normals.pipeline);
            pass.set_bind_group(0, &bg_build, &[]);
            pass.dispatch_workgroups(vgx, vgy, 1);

            const { assert!(NORMAL_ITERS.is_multiple_of(2)) };
            pass.set_pipeline(&self.filter_normals.pipeline);
            for iter in 0..NORMAL_ITERS {
                pass.set_bind_group(0, if iter % 2 == 0 { &bg_fn_ab } else { &bg_fn_ba }, &[]);
                pass.dispatch_workgroups(vgx, vgy, 1);
            }

            const { assert!(VERTEX_ITERS.is_multiple_of(2)) };
            pass.set_pipeline(&self.project_verts.pipeline);
            for iter in 0..VERTEX_ITERS {
                pass.set_bind_group(0, if iter % 2 == 0 { &bg_pv_ab } else { &bg_pv_ba }, &[]);
                pass.dispatch_workgroups(vgx, vgy, 1);
            }

            pass.set_pipeline(&self.finalize_normals.pipeline);
            pass.set_bind_group(0, &bg_fin_n, &[]);
            pass.dispatch_workgroups(vgx, vgy, 1);

            pass.set_pipeline(&self.compute_cot_weights.pipeline);
            pass.set_bind_group(0, &bg_cot, &[]);
            pass.dispatch_workgroups(vgx, vgy, 1);

            pass.set_pipeline(&self.diffuse_state.pipeline);
            pass.set_bind_group(0, &bg_state, &[]);
            pass.dispatch_workgroups(vgx, vgy, 1);

            if !with_stain {
                pass.set_pipeline(&self.flip_quads.pipeline);
                pass.set_bind_group(0, &bg_flip, &[]);
                pass.dispatch_workgroups(qgx, qgy, 1);
            }
        }

        if with_stain {
            let stain_a = s.stain_a.as_ref().expect("stain_a");
            let stain_b = s.stain_b.as_ref().expect("stain_b");
            let wg_a = s.wg_a.as_ref().expect("wg_a");
            let wg_b = s.wg_b.as_ref().expect("wg_b");

            let bg_sw_ab = self.diffuse_stain_wet.bind(
                ctx,
                &[
                    (0, p_buf),
                    (5, v_off),
                    (7, v_cur),
                    (13, adj_nb),
                    (15, adj_w),
                    (17, w_total),
                    (24, stain_a),
                    (25, stain_b),
                    (26, wg_a),
                    (27, wg_b),
                ],
            );
            let bg_sw_ba = self.diffuse_stain_wet.bind(
                ctx,
                &[
                    (0, p_buf),
                    (5, v_off),
                    (7, v_cur),
                    (13, adj_nb),
                    (15, adj_w),
                    (17, w_total),
                    (24, stain_b),
                    (25, stain_a),
                    (26, wg_b),
                    (27, wg_a),
                ],
            );
            let bg_so_ab = self.diffuse_stain_only.bind(
                ctx,
                &[
                    (0, p_buf),
                    (5, v_off),
                    (7, v_cur),
                    (13, adj_nb),
                    (15, adj_w),
                    (17, w_total),
                    (24, stain_a),
                    (25, stain_b),
                ],
            );
            let bg_so_ba = self.diffuse_stain_only.bind(
                ctx,
                &[
                    (0, p_buf),
                    (5, v_off),
                    (7, v_cur),
                    (13, adj_nb),
                    (15, adj_w),
                    (17, w_total),
                    (24, stain_b),
                    (25, stain_a),
                ],
            );
            let bg_unpre = self
                .unpremultiply_stain
                .bind(ctx, &[(0, p_buf), (25, stain_a), (27, wg_a)]);
            let bg_dil_ab = self.dilate_stain_rgb.bind(
                ctx,
                &[
                    (0, p_buf),
                    (5, v_off),
                    (7, v_cur),
                    (13, adj_nb),
                    (24, stain_a),
                    (25, stain_b),
                ],
            );
            let bg_dil_ba = self.dilate_stain_rgb.bind(
                ctx,
                &[
                    (0, p_buf),
                    (5, v_off),
                    (7, v_cur),
                    (13, adj_nb),
                    (24, stain_b),
                    (25, stain_a),
                ],
            );
            let bg_pack = self.pack_refined_stain.bind(
                ctx,
                &[
                    (0, p_buf),
                    (1, raw_verts),
                    (18, pos_a),
                    (20, nrm_b),
                    (23, surf_out),
                    (24, stain_a),
                    (26, wg_a),
                    (30, refined),
                ],
            );

            // Separate compute pass after `plan_stain` so `ind_args` cleanly
            // transitions from storage write to indirect dispatch on all backends.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refine"),
                timestamp_writes: clock.and_then(|c| c.writes("refine")),
            });
            const { assert!(WET_ITERS.is_multiple_of(2)) };
            pass.set_pipeline(&self.diffuse_stain_wet.pipeline);
            for iter in 0..WET_ITERS {
                pass.set_bind_group(0, if iter % 2 == 0 { &bg_sw_ab } else { &bg_sw_ba }, &[]);
                pass.dispatch_workgroups_indirect(ind_args, 0);
            }
            const { assert!((STAIN_ITERS - WET_ITERS).is_multiple_of(2)) };
            pass.set_pipeline(&self.diffuse_stain_only.pipeline);
            for iter in 0..(STAIN_ITERS - WET_ITERS) {
                pass.set_bind_group(0, if iter % 2 == 0 { &bg_so_ab } else { &bg_so_ba }, &[]);
                pass.dispatch_workgroups_indirect(ind_args, 16);
            }
            pass.set_pipeline(&self.unpremultiply_stain.pipeline);
            pass.set_bind_group(0, &bg_unpre, &[]);
            pass.dispatch_workgroups_indirect(ind_args, 0);

            const { assert!(DILATE_ITERS.is_multiple_of(2)) };
            pass.set_pipeline(&self.dilate_stain_rgb.pipeline);
            for iter in 0..DILATE_ITERS {
                pass.set_bind_group(0, if iter % 2 == 0 { &bg_dil_ab } else { &bg_dil_ba }, &[]);
                pass.dispatch_workgroups_indirect(ind_args, 16);
            }

            pass.set_pipeline(&self.flip_quads.pipeline);
            pass.set_bind_group(0, &bg_flip, &[]);
            pass.dispatch_workgroups(qgx, qgy, 1);

            pass.set_pipeline(&self.pack_refined_stain.pipeline);
            pass.set_bind_group(0, &bg_pack, &[]);
            pass.dispatch_workgroups(vgx, vgy, 1);
        } else {
            let bg_pack = self.pack_refined.bind(
                ctx,
                &[
                    (0, p_buf),
                    (1, raw_verts),
                    (18, pos_a),
                    (20, nrm_b),
                    (23, surf_out),
                    (30, refined),
                ],
            );
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refine"),
                timestamp_writes: clock.and_then(|c| c.writes("refine")),
            });
            pass.set_pipeline(&self.pack_refined.pipeline);
            pass.set_bind_group(0, &bg_pack, &[]);
            pass.dispatch_workgroups(vgx, vgy, 1);
        }
        Ok(())
    }
}