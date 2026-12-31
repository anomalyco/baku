//! Shape-key, multires, metaball, curve, font, strand and particle-hair
//! readers over the pure-Blood `ba_data` hook.

pub mod shape {
    use super::super::mesh::decode_error;
    use super::super::{Error, Value};
    use crate::wire::{R, W};

    const OP_SHAPE_KEYS: u32 = 0x01A8;

    /// Shape-key data attached to a mesh (`Key` with its `KeyBlock` list).
    #[derive(Debug, Clone, Default, PartialEq)]
    pub struct ShapeKeys {
        /// Address of the `Key` ID block.
        pub old: u64,
        /// ID name without the `KE` prefix.
        pub name: String,
        /// True for relative shape keys (`Key.type == KEY_RELATIVE`).
        pub relative: bool,
        /// Absolute shape-key time (`Key.ctime`).
        pub time: f32,
        /// Index of the reference/basis block in blocks, or 0 when unset.
        pub basis: usize,
        /// Key blocks in linked-list order.
        pub blocks: Vec<KeyBlock>,
    }

    /// One shape-key block with its positions and UI/evaluation metadata.
    #[derive(Debug, Clone, Default, PartialEq)]
    pub struct KeyBlock {
        /// User-assigned block name.
        pub name: String,
        /// Float3 positions for this block, decoded with the file byte order.
        pub positions: Vec<[f32; 3]>,
        /// Index of the reference block in blocks.
        pub relative: usize,
        /// Current influence (`curval`).
        pub value: f32,
        /// UI slider lower bound (`slidermin`).
        pub slider_min: f32,
        /// UI slider upper bound (`slidermax`).
        pub slider_max: f32,
        /// Absolute shape-key position (`pos`).
        pub position: f32,
        /// Interpolation type for absolute shape keys.
        pub interpolation: i32,
        /// True when the block is muted (`KEYBLOCK_MUTE`).
        pub muted: bool,
        /// Optional vertex group mask name (`vgroup`).
        pub vertex_group: String,
    }

    fn read_key_block(r: &mut R<'_>) -> std::result::Result<KeyBlock, String> {
        let name = r.str()?;
        let positions = r.f32_3s()?;
        let relative = usize::try_from(r.u64()?).unwrap_or(usize::MAX);
        let value = r.f32()?;
        let slider_min = r.f32()?;
        let slider_max = r.f32()?;
        let position = r.f32()?;
        let interpolation = r.i32()?;
        let muted = r.bool()?;
        let vertex_group = r.str()?;
        Ok(KeyBlock {
            name,
            positions,
            relative,
            value,
            slider_min,
            slider_max,
            position,
            interpolation,
            muted,
            vertex_group,
        })
    }

    fn read_shape_keys(r: &mut R<'_>) -> std::result::Result<ShapeKeys, String> {
        let old = r.u64()?;
        let name = r.str()?;
        let relative = r.bool()?;
        let time = r.f32()?;
        let basis = usize::try_from(r.u64()?).unwrap_or(usize::MAX);
        let n = r.count(8)?;
        let mut blocks = Vec::with_capacity(n);
        for _ in 0..n {
            blocks.push(read_key_block(r)?);
        }
        Ok(ShapeKeys {
            old,
            name,
            relative,
            time,
            basis,
            blocks,
        })
    }

    /// Read the shape keys attached to a mesh, if it has a `Mesh.key` pointer.
    pub fn shape_keys(mesh: Value<'_>) -> std::result::Result<Option<ShapeKeys>, Error> {
        let file = mesh.file();
        let mut w = W::new();
        w.u64(file.handle());
        mesh.write_ref(&mut w);
        let (rc, out) = file.call(OP_SHAPE_KEYS, &w.buf);
        if rc != 0 {
            return Err(decode_error(rc, &out));
        }
        let mut r = R::new(&out);
        if r.bool().map_err(Error::Invalid)? {
            Ok(Some(read_shape_keys(&mut r).map_err(Error::Invalid)?))
        } else {
            Ok(None)
        }
    }
}

pub mod multires {
    use super::super::mesh::{Mesh, decode_error, write_mesh_shape};
    use super::super::{Blend, Error, Value};
    use crate::wire::{R, W};

    const OP_MR_SETTINGS_READ: u32 = 0x01B0;
    const OP_MR_DISPLACEMENTS: u32 = 0x01B1;

    /// Decoded `MultiresModifierData` fields needed for evaluation.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct MultiresSettings {
        /// Viewport display level.
        pub level: u32,
        /// Sculpt level.
        pub sculpt_level: u32,
        /// Render level.
        pub render_level: u32,
        /// Highest stored displacement level.
        pub total_level: u32,
        /// Adaptive subdivision isolation quality.
        pub quality: u32,
        /// `MultiresModifierFlag` bits.
        pub flags: u32,
        /// Boundary smoothing mode (`SUBSURF_BOUNDARY_SMOOTH_ALL` is 0).
        pub boundary_smooth: i32,
        /// UV smoothing mode.
        pub uv_smooth: i32,
        /// Deprecated simple-subdivision flag.
        pub simple: bool,
    }

    fn read_settings(r: &mut R<'_>) -> std::result::Result<MultiresSettings, String> {
        Ok(MultiresSettings {
            level: r.u32()?,
            sculpt_level: r.u32()?,
            render_level: r.u32()?,
            total_level: r.u32()?,
            quality: r.u32()?,
            flags: r.u32()?,
            boundary_smooth: r.i32()?,
            uv_smooth: r.i32()?,
            simple: r.bool()?,
        })
    }

    impl MultiresSettings {
        /// Decode a `MultiresModifierData` block.
        pub fn read(v: Value<'_>) -> Option<Self> {
            let file = v.file();
            let mut w = W::new();
            w.u64(file.handle());
            v.write_ref(&mut w);
            let (rc, out) = file.call(OP_MR_SETTINGS_READ, &w.buf);
            if rc != 0 {
                return None;
            }
            let mut r = R::new(&out);
            if r.bool().ok()? {
                read_settings(&mut r).ok()
            } else {
                None
            }
        }

        /// Level used for render or viewport evaluation, clamped to the stored
        /// total level.
        pub fn active_level(&self, render: bool) -> u32 {
            let level = if render {
                self.render_level
            } else {
                self.level
            };
            level.min(self.total_level)
        }

        pub fn use_creases(&self) -> bool {
            self.flags & (1 << 2) != 0
        }

        pub fn control_edges(&self) -> bool {
            self.flags & 1 != 0
        }
    }

    /// Real `CD_MDISPS` displacement data extracted from a mesh.
    #[derive(Debug, Clone, PartialEq)]
    pub struct DisplacementGrids {
        /// Side length of the stored grids (`sqrt(totdisp)`).
        pub grid_size: usize,
        /// One entry per source mesh corner (or face-split corner).
        pub grids: Vec<Option<Vec<[f32; 3]>>>,
    }

    impl DisplacementGrids {
        /// Grid side length for a multires level (1 => 2, 2 => 3, 3 => 5, 4 => 9).
        pub fn side_for_level(level: u32) -> Option<usize> {
            if !(1..=13).contains(&level) {
                return None;
            }
            Some((1usize << (level - 1)) + 1)
        }

        pub fn len(&self) -> usize {
            self.grids.len()
        }

        pub fn is_empty(&self) -> bool {
            self.grids.is_empty()
        }

        /// Sample one tangent-space vector.
        pub fn sample(&self, corner: usize, x: usize, y: usize) -> [f32; 3] {
            let Some(Some(grid)) = self.grids.get(corner) else {
                return [0.; 3];
            };
            if self.grid_size == 0 || x >= self.grid_size || y >= self.grid_size {
                return [0.; 3];
            }
            y.checked_mul(self.grid_size)
                .and_then(|i| i.checked_add(x))
                .and_then(|i| grid.get(i))
                .copied()
                .unwrap_or([0.; 3])
        }
    }

    fn read_displacements(r: &mut R<'_>) -> std::result::Result<DisplacementGrids, String> {
        let grid_size = usize::try_from(r.u64()?).unwrap_or(usize::MAX);
        let n = r.count(1)?;
        let mut grids = Vec::with_capacity(n);
        for _ in 0..n {
            if r.bool()? {
                grids.push(Some(r.f32_3s()?));
            } else {
                grids.push(None);
            }
        }
        Ok(DisplacementGrids { grid_size, grids })
    }

    impl Blend<'_> {
        /// Decode owner-scoped corner grids, including the old packed per-face form.
        pub fn multires_displacements(
            &self,
            mesh: &Mesh,
        ) -> std::result::Result<Option<DisplacementGrids>, Error> {
            let mut w = W::new();
            w.u64(self.handle());
            write_mesh_shape(&mut w, mesh);
            let (rc, out) = self.call(OP_MR_DISPLACEMENTS, &w.buf);
            if rc != 0 {
                return Err(decode_error(rc, &out));
            }
            let mut r = R::new(&out);
            if r.bool().map_err(Error::Invalid)? {
                Ok(Some(read_displacements(&mut r).map_err(Error::Invalid)?))
            } else {
                Ok(None)
            }
        }
    }
}

pub mod metaballs {
    use super::super::Blend;
    use super::super::mesh::{Mesh, read_mesh_opt};
    use crate::wire::{R, W};

    const OP_METABALLS_TESSELLATE: u32 = 0x01B2;

    /// Tessellate a standalone metaball datablock into a polygon mesh.
    pub fn tessellate(file: &Blend<'_>, old: u64) -> Option<Mesh> {
        let mut w = W::new();
        w.u64(file.handle());
        w.u64(old);
        let (rc, out) = file.call(OP_METABALLS_TESSELLATE, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        read_mesh_opt(&mut r).ok().flatten()
    }
}

pub mod curves {
    use super::super::Blend;
    use super::super::mesh::{Mesh, SlotHandle, read_mesh_opt};
    use crate::wire::{R, W};
    use std::sync::Arc;

    const OP_CURVES_TESSELLATE: u32 = 0x01B3;
    const OP_CURVES_DEFORM_READ: u32 = 0x01B4;
    const OP_CURVES_DEFORM_LENGTH: u32 = 0x01B5;
    const OP_CURVES_DEFORM_SAMPLE: u32 = 0x01B6;
    const OP_CURVES_DEFORM_RELEASE: u32 = 0x01B7;

    /// Tessellate the native Curves (`CV`) ID at `old`.
    pub fn tessellate(file: &Blend<'_>, old: u64) -> Option<Mesh> {
        let mut w = W::new();
        w.u64(file.handle());
        w.u64(old);
        let (rc, out) = file.call(OP_CURVES_TESSELLATE, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        read_mesh_opt(&mut r).ok().flatten()
    }

    /// Arc-length table for Array fit and Curve deformation.
    #[derive(Clone)]
    pub struct DeformPath {
        pub stretch: bool,
        pub bounds_off: bool,
        inner: Arc<SlotHandle>,
    }

    impl DeformPath {
        pub fn read(file: &Blend<'_>, object: u64) -> Option<Self> {
            let mut w = W::new();
            w.u64(file.handle());
            w.u64(object);
            let (rc, out) = file.call(OP_CURVES_DEFORM_READ, &w.buf);
            if rc != 0 {
                return None;
            }
            let mut r = R::new(&out);
            if !r.bool().ok()? {
                return None;
            }
            let handle = r.u64().ok()?;
            let stretch = r.bool().ok()?;
            let bounds_off = r.bool().ok()?;
            Some(Self {
                stretch,
                bounds_off,
                inner: Arc::new(SlotHandle {
                    handle,
                    release_op: OP_CURVES_DEFORM_RELEASE,
                }),
            })
        }

        pub fn length(&self) -> f32 {
            let mut w = W::new();
            w.u64(self.inner.handle);
            let (rc, out) = crate::hook::call(OP_CURVES_DEFORM_LENGTH, &w.buf, &[], &[]);
            if rc != 0 {
                return 0.0;
            }
            let mut r = R::new(&out);
            r.f32().unwrap_or(0.0)
        }

        pub fn sample(&self, t: f32) -> Option<([f32; 3], [f32; 4], f32)> {
            let mut w = W::new();
            w.u64(self.inner.handle);
            w.f32(t);
            let (rc, out) = crate::hook::call(OP_CURVES_DEFORM_SAMPLE, &w.buf, &[], &[]);
            if rc != 0 {
                return None;
            }
            let mut r = R::new(&out);
            if !r.bool().ok()? {
                return None;
            }
            let point = r.f32_3().ok()?;
            let quat = r.f32_4().ok()?;
            let radius = r.f32().ok()?;
            Some((point, quat, radius))
        }
    }
}

pub mod font {
    use super::super::Blend;
    use super::super::mesh::{Mesh, read_mesh_opt};
    use crate::wire::{R, W};

    const OP_FONT_TESSELLATE: u32 = 0x01B8;

    /// Tessellate a text object's packed TrueType font into a mesh.
    pub fn tessellate(file: &Blend<'_>, old: u64) -> Option<Mesh> {
        let mut w = W::new();
        w.u64(file.handle());
        w.u64(old);
        let (rc, out) = file.call(OP_FONT_TESSELLATE, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        read_mesh_opt(&mut r).ok().flatten()
    }
}

pub mod strands {
    use super::super::mesh::{Mesh, decode_error, read_mesh, read_mesh_opt, write_mesh};
    use super::super::{Blend, Error, Value};
    use crate::wire::{R, W};

    const OP_STRANDS_POINTCLOUD: u32 = 0x01C0;
    const OP_STRANDS_TRY_RENDER_PROXY: u32 = 0x01C1;
    const OP_STRANDS_TRY_ATTRIBUTES: u32 = 0x01C2;
    const OP_STRANDS_TESSELLATE: u32 = 0x01C3;
    const OP_STRANDS_TESSELLATE_LIMIT: u32 = 0x01C4;
    const OP_STRANDS_PARTICLE_PATHS: u32 = 0x01C5;

    /// Per-point values of one native `PointCloud` attribute.
    #[derive(Clone, Debug, PartialEq)]
    pub enum PointAttrValues {
        Float(Vec<f32>),
        Float3(Vec<[f32; 3]>),
        Float4(Vec<[f32; 4]>),
        Int(Vec<i32>),
    }

    /// Zero-tessellation view of a native `PointCloud` datablock.
    #[derive(Clone, Debug, PartialEq)]
    pub struct PointCloudData {
        pub count: usize,
        pub positions: Vec<[f32; 3]>,
        pub radii: Vec<f32>,
        pub attrs: Vec<(String, PointAttrValues)>,
    }

    /// One named attribute of a Curves ID, widened to floats.
    #[derive(Clone, Debug, PartialEq)]
    pub struct StrandAttribute {
        pub name: String,
        /// One tuple per strand when set, otherwise one per control point.
        pub per_strand: bool,
        pub width: u8,
        pub values: Vec<f32>,
    }

    fn read_pointcloud(r: &mut R<'_>) -> std::result::Result<PointCloudData, String> {
        let count = usize::try_from(r.u64()?).unwrap_or(usize::MAX);
        let positions = r.f32_3s()?;
        let radii = r.f32s()?;
        let n = r.count(1)?;
        let mut attrs = Vec::with_capacity(n);
        for _ in 0..n {
            let name = r.str()?;
            let values = match r.u8()? {
                0 => PointAttrValues::Float(r.f32s()?),
                1 => PointAttrValues::Float3(r.f32_3s()?),
                2 => PointAttrValues::Float4(r.f32_4s()?),
                3 => PointAttrValues::Int(r.i32s()?),
                _ => return Err("invalid point attribute tag".to_owned()),
            };
            attrs.push((name, values));
        }
        Ok(PointCloudData {
            count,
            positions,
            radii,
            attrs,
        })
    }

    fn read_strand_attr(r: &mut R<'_>) -> std::result::Result<StrandAttribute, String> {
        Ok(StrandAttribute {
            name: r.str()?,
            per_strand: r.bool()?,
            width: r.u8()?,
            values: r.f32s()?,
        })
    }

    fn read_strand_attrs(r: &mut R<'_>) -> std::result::Result<Vec<StrandAttribute>, String> {
        let n = r.count(1)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(read_strand_attr(r)?);
        }
        Ok(out)
    }

    /// Read a native PointCloud datablock's positions, radii and attributes.
    pub fn read_pointcloud_data(blend: &Blend<'_>, old: u64) -> Option<PointCloudData> {
        let mut w = W::new();
        w.u64(blend.handle());
        w.u64(old);
        let (rc, out) = blend.call(OP_STRANDS_POINTCLOUD, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if r.bool().ok()? {
            read_pointcloud(&mut r).ok()
        } else {
            None
        }
    }

    /// Compact triangle proxy for the native Curves (`CV`) ID at `old`.
    pub fn try_render_proxy(
        file: &Blend<'_>,
        old: u64,
    ) -> std::result::Result<Option<Mesh>, Error> {
        let mut w = W::new();
        w.u64(file.handle());
        w.u64(old);
        let (rc, out) = file.call(OP_STRANDS_TRY_RENDER_PROXY, &w.buf);
        if rc != 0 {
            return Err(decode_error(rc, &out));
        }
        let mut r = R::new(&out);
        read_mesh_opt(&mut r).map_err(Error::Invalid)
    }

    /// Compact triangle proxy for the native Curves (`CV`) ID at `old`.
    pub fn render_proxy(file: &Blend<'_>, old: u64) -> Option<Mesh> {
        try_render_proxy(file, old).ok().flatten()
    }

    /// Control point and strand counts with every numeric attribute of a Curves ID.
    pub fn try_attributes(
        id: Value<'_>,
    ) -> std::result::Result<Option<(usize, usize, Vec<StrandAttribute>)>, Error> {
        let file = id.file();
        let mut w = W::new();
        w.u64(file.handle());
        id.write_ref(&mut w);
        let (rc, out) = file.call(OP_STRANDS_TRY_ATTRIBUTES, &w.buf);
        if rc != 0 {
            return Err(decode_error(rc, &out));
        }
        let mut r = R::new(&out);
        if !r.bool().map_err(Error::Invalid)? {
            return Ok(None);
        }
        let points = usize::try_from(r.u64().map_err(Error::Invalid)?).unwrap_or(usize::MAX);
        let strands = usize::try_from(r.u64().map_err(Error::Invalid)?).unwrap_or(usize::MAX);
        let attrs = read_strand_attrs(&mut r).map_err(Error::Invalid)?;
        Ok(Some((points, strands, attrs)))
    }

    /// Control point and strand counts with every numeric attribute of a Curves ID.
    pub fn attributes(id: Value<'_>) -> Option<(usize, usize, Vec<StrandAttribute>)> {
        try_attributes(id).ok().flatten()
    }

    /// Tessellate the native Curves (`CV`) or PointCloud (`PT`) ID at `old`.
    pub fn tessellate(file: &Blend<'_>, old: u64) -> Option<Mesh> {
        let mut w = W::new();
        w.u64(file.handle());
        w.u64(old);
        let (rc, out) = file.call(OP_STRANDS_TESSELLATE, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        read_mesh_opt(&mut r).ok().flatten()
    }

    /// Tessellate the native Curves (`CV`) or PointCloud (`PT`) ID at `old`.
    pub fn tessellate_with_limit(file: &Blend<'_>, old: u64, max_work: usize) -> Option<Mesh> {
        let mut w = W::new();
        w.u64(file.handle());
        w.u64(old);
        w.u64(max_work as u64);
        let (rc, out) = file.call(OP_STRANDS_TESSELLATE_LIMIT, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        read_mesh_opt(&mut r).ok().flatten()
    }

    /// Tessellate stored parent paths of a single unmodified emitter.
    pub fn particle_paths(modifier: Value<'_>, mesh: &Mesh, budget: &mut usize) -> Option<Mesh> {
        let file = modifier.file();
        let mut w = W::new();
        w.u64(file.handle());
        modifier.write_ref(&mut w);
        write_mesh(&mut w, mesh);
        w.u64(*budget as u64);
        let (rc, out) = file.call(OP_STRANDS_PARTICLE_PATHS, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        let rem = r.u64().ok()?;
        *budget = usize::try_from(rem).unwrap_or(usize::MAX);
        if r.bool().ok()? {
            read_mesh(&mut r).ok()
        } else {
            None
        }
    }
}

pub mod hair {
    use super::super::Value;
    use super::super::mesh::{Mesh, write_mesh};
    use crate::wire::{R, W};

    const OP_HAIR_STRANDS_WITH_OPTIONS: u32 = 0x01D0;
    const OP_HAIR_INIT_MV_JIT: u32 = 0x01D1;
    const OP_HAIR_INFO: u32 = 0x01D2;
    const OP_HAIR_SAMPLE_PARENT_PATH: u32 = 0x01D3;
    const OP_HAIR_SHAPE_RADIUS: u32 = 0x01D4;
    const OP_HAIR_PLACE_CHILD: u32 = 0x01D5;
    const OP_HAIR_MEAN_VALUE_WEIGHTS: u32 = 0x01D6;
    const OP_HAIR_BLI_TURBULENCE: u32 = 0x01D7;

    const IDENTITY_ROT: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    /// Duplication metadata per emitted curve for instancing hair systems.
    #[derive(Clone, Copy, Debug)]
    pub struct DupliStrand {
        pub particle_index: usize,
        pub parent_index: usize,
        pub parent_face: usize,
        pub parent_fuv: [f32; 4],
        pub size: f32,
    }

    /// Tessellated render keys and radii for one particle PATH hair system.
    pub struct StrandSet {
        pub positions: Vec<[f32; 3]>,
        pub radii: Vec<f32>,
        pub offsets: Vec<u32>,
        pub material_slot: usize,
        /// Emitter polygon index and interpolation weights for each output curve.
        pub emission: Vec<(usize, [f32; 4])>,
        /// Absolute corner indices into `mesh.corner_verts` for each output curve.
        pub emission_corners: Vec<[u32; 4]>,
        /// Per-curve duplication metadata when evaluated for instancing.
        pub dupli: Vec<DupliStrand>,
    }

    /// Sampler returning `(exist, length)` particle texture multipliers for `(face, fuv)`.
    pub type HairTexSampler<'a> = &'a (dyn Fn(usize, &[f32; 4]) -> (f32, f32) + Sync);

    /// Optional evaluation parameters for `particle_strands_with_options`.
    #[derive(Clone, Copy)]
    pub struct HairEvalOptions<'a> {
        pub simplify_child: f32,
        pub use_simplify: bool,
        pub use_render_params: bool,
        pub obmat_rot: &'a [[f32; 3]; 3],
        /// Column-major inverse of the emitter's world matrix.
        pub obmat_inv: Option<&'a [[f32; 4]; 4]>,
        pub frame: Option<f32>,
        pub tex_sampler: Option<HairTexSampler<'a>>,
        pub for_dupli: bool,
    }

    struct HairSamplerCtx<'a> {
        sampler: HairTexSampler<'a>,
    }

    unsafe extern "C" fn hair_sampler_trampoline(
        ctx: u64,
        face: u64,
        u0: f32,
        u1: f32,
        u2: f32,
        u3: f32,
    ) -> u64 {
        if ctx == 0 {
            return 0x3f80_0000_3f80_0000u64;
        }
        // SAFETY: `ctx` points to a live `HairSamplerCtx` for this synchronous call.
        let holder = unsafe { &*(ctx as usize as *const HairSamplerCtx<'_>) };
        let fuv = [u0, u1, u2, u3];
        let face = usize::try_from(face).unwrap_or(usize::MAX);
        let (exist, length) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (holder.sampler)(face, &fuv)
        }))
        .unwrap_or((1.0, 1.0));
        (exist.to_bits() as u64) | ((length.to_bits() as u64) << 32)
    }

    fn write_hair_opts(w: &mut W, o: &HairEvalOptions<'_>) {
        w.f32(o.simplify_child);
        w.bool(o.use_simplify);
        w.bool(o.use_render_params);
        w.mat3(o.obmat_rot);
        match o.obmat_inv {
            Some(m) => {
                w.bool(true);
                w.mat4(m);
            }
            None => w.bool(false),
        }
        w.opt_f32(o.frame);
        w.bool(o.for_dupli);
    }

    fn read_dupli(r: &mut R<'_>) -> std::result::Result<DupliStrand, String> {
        Ok(DupliStrand {
            particle_index: usize::try_from(r.u64()?).unwrap_or(usize::MAX),
            parent_index: usize::try_from(r.u64()?).unwrap_or(usize::MAX),
            parent_face: usize::try_from(r.u64()?).unwrap_or(usize::MAX),
            parent_fuv: r.f32_4()?,
            size: r.f32()?,
        })
    }

    fn read_strand_set(r: &mut R<'_>) -> std::result::Result<StrandSet, String> {
        let positions = r.f32_3s()?;
        let radii = r.f32s()?;
        let offsets = r.u32s()?;
        let material_slot = usize::try_from(r.u64()?).unwrap_or(usize::MAX);
        let ne = r.count(1)?;
        let mut emission = Vec::with_capacity(ne);
        for _ in 0..ne {
            let poly = usize::try_from(r.u64()?).unwrap_or(usize::MAX);
            let fuv = r.f32_4()?;
            emission.push((poly, fuv));
        }
        let nc = r.count(1)?;
        let mut emission_corners = Vec::with_capacity(nc);
        for _ in 0..nc {
            let a = r.u32()?;
            let b = r.u32()?;
            let c = r.u32()?;
            let d = r.u32()?;
            emission_corners.push([a, b, c, d]);
        }
        let nd = r.count(1)?;
        let mut dupli = Vec::with_capacity(nd);
        for _ in 0..nd {
            dupli.push(read_dupli(r)?);
        }
        Ok(StrandSet {
            positions,
            radii,
            offsets,
            material_slot,
            emission,
            emission_corners,
            dupli,
        })
    }

    /// Evaluate particle PATH hair strands with explicit options.
    pub fn particle_strands_with_options(
        modifier: Value<'_>,
        mesh: &Mesh,
        rest_mesh: &Mesh,
        deformed_only: bool,
        opts: HairEvalOptions<'_>,
    ) -> Option<StrandSet> {
        let file = modifier.file();
        let mut w = W::new();
        w.u64(file.handle());
        modifier.write_ref(&mut w);
        write_mesh(&mut w, mesh);
        write_mesh(&mut w, rest_mesh);
        w.bool(deformed_only);
        write_hair_opts(&mut w, &opts);
        let holder = opts.tex_sampler.map(|sampler| HairSamplerCtx { sampler });
        let (has_sampler, fp, ctx) = match holder.as_ref() {
            Some(h) => (
                true,
                hair_sampler_trampoline_addr(),
                (h as *const HairSamplerCtx<'_>) as usize as u64,
            ),
            None => (false, 0, 0),
        };
        w.bool(has_sampler);
        w.u64(fp);
        w.u64(ctx);
        let (rc, out) = file.call(OP_HAIR_STRANDS_WITH_OPTIONS, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if r.bool().ok()? {
            read_strand_set(&mut r).ok()
        } else {
            None
        }
    }

    fn hair_sampler_trampoline_addr() -> u64 {
        hair_sampler_trampoline as *const () as usize as u64
    }

    pub fn particle_strands(
        modifier: Value<'_>,
        mesh: &Mesh,
        simplify_child: f32,
        use_simplify: bool,
    ) -> Option<StrandSet> {
        particle_strands_with_rest(modifier, mesh, mesh, true, simplify_child, use_simplify)
    }

    pub fn particle_strands_with_rest(
        modifier: Value<'_>,
        mesh: &Mesh,
        rest_mesh: &Mesh,
        deformed_only: bool,
        simplify_child: f32,
        use_simplify: bool,
    ) -> Option<StrandSet> {
        particle_strands_with_sampler(
            modifier,
            mesh,
            rest_mesh,
            deformed_only,
            simplify_child,
            use_simplify,
            &IDENTITY_ROT,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn particle_strands_with_sampler(
        modifier: Value<'_>,
        mesh: &Mesh,
        rest_mesh: &Mesh,
        deformed_only: bool,
        simplify_child: f32,
        use_simplify: bool,
        obmat_rot: &[[f32; 3]; 3],
        tex_sampler: Option<HairTexSampler<'_>>,
    ) -> Option<StrandSet> {
        particle_strands_with_options(
            modifier,
            mesh,
            rest_mesh,
            deformed_only,
            HairEvalOptions {
                simplify_child,
                use_simplify,
                use_render_params: true,
                obmat_rot,
                obmat_inv: None,
                frame: None,
                tex_sampler,
                for_dupli: false,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn particle_dupli_strands(
        modifier: Value<'_>,
        mesh: &Mesh,
        rest_mesh: &Mesh,
        deformed_only: bool,
        simplify_child: f32,
        use_simplify: bool,
        obmat_rot: &[[f32; 3]; 3],
        tex_sampler: Option<HairTexSampler<'_>>,
    ) -> Option<StrandSet> {
        particle_strands_with_options(
            modifier,
            mesh,
            rest_mesh,
            deformed_only,
            HairEvalOptions {
                simplify_child,
                use_simplify,
                use_render_params: true,
                obmat_rot,
                obmat_inv: None,
                frame: None,
                tex_sampler,
                for_dupli: true,
            },
        )
    }

    /// Blender's `init_mv_jit` jittered emission distribution.
    pub fn init_mv_jit(num: usize, seed2: u32, amount: f32) -> Vec<[f32; 2]> {
        let mut w = W::new();
        w.u64(num as u64);
        w.u32(seed2);
        w.f32(amount);
        let (rc, out) = crate::hook::call(OP_HAIR_INIT_MV_JIT, &w.buf, &[], &[]);
        if rc != 0 {
            return Vec::new();
        }
        let mut r = R::new(&out);
        r.f32_2s().unwrap_or_default()
    }

    /// Normalized per-key intercept and per-curve length attributes.
    pub fn hair_info(positions: &[[f32; 3]], offsets: &[u32]) -> (Vec<f32>, Vec<f32>) {
        let mut w = W::new();
        w.f32_3s(positions);
        w.u32s(offsets);
        let (rc, out) = crate::hook::call(OP_HAIR_INFO, &w.buf, &[], &[]);
        if rc != 0 {
            return (Vec::new(), Vec::new());
        }
        let mut r = R::new(&out);
        let intercept = r.f32s().unwrap_or_default();
        let length = r.f32s().unwrap_or_default();
        (intercept, length)
    }

    /// Sample the render-step positions of one saved parent hair path.
    pub fn sample_parent_path(
        keys: &[([f32; 3], f32)],
        axes: &[[f32; 3]; 3],
        origin: [f32; 3],
        bspline: bool,
        segments: usize,
    ) -> Option<Vec<[f32; 3]>> {
        let mut w = W::new();
        w.u64(keys.len() as u64);
        for (p, t) in keys {
            w.f32_3(*p);
            w.f32(*t);
        }
        w.mat3(axes);
        w.f32_3(origin);
        w.bool(bspline);
        w.u64(segments as u64);
        let (rc, out) = crate::hook::call(OP_HAIR_SAMPLE_PARENT_PATH, &w.buf, &[], &[]);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if r.bool().ok()? {
            r.f32_3s().ok()
        } else {
            None
        }
    }

    /// Radius of a hair key at normalized time for Blender's shaperadius rule.
    pub fn shape_radius(shape: f32, root: f32, tip: f32, time: f32) -> f32 {
        let mut w = W::new();
        w.f32(shape);
        w.f32(root);
        w.f32(tip);
        w.f32(time);
        let (rc, out) = crate::hook::call(OP_HAIR_SHAPE_RADIUS, &w.buf, &[], &[]);
        if rc != 0 {
            return 0.0;
        }
        let mut r = R::new(&out);
        r.f32().unwrap_or(0.0)
    }

    /// Offset a simple child key from its parent by a unit-sphere sample.
    pub fn place_child(
        fuv: &[f32; 4],
        parent: [f32; 3],
        rotation: [f32; 4],
        flat: f32,
        radius: f32,
    ) -> [f32; 3] {
        let mut w = W::new();
        w.f32_4(*fuv);
        w.f32_3(parent);
        w.f32_4(rotation);
        w.f32(flat);
        w.f32(radius);
        let (rc, out) = crate::hook::call(OP_HAIR_PLACE_CHILD, &w.buf, &[], &[]);
        if rc != 0 {
            return [0.0; 3];
        }
        let mut r = R::new(&out);
        r.f32_3().unwrap_or([0.0; 3])
    }

    /// Barycentric/mean-value weights for a square or triangle emission face.
    pub fn mean_value_weights(u: f32, v: f32, quad: bool) -> [f32; 4] {
        let mut w = W::new();
        w.f32(u);
        w.f32(v);
        w.bool(quad);
        let (rc, out) = crate::hook::call(OP_HAIR_MEAN_VALUE_WEIGHTS, &w.buf, &[], &[]);
        if rc != 0 {
            return [0.0; 4];
        }
        let mut r = R::new(&out);
        r.f32_4().unwrap_or([0.0; 4])
    }

    /// Blender legacy turbulence over the cached pure-Blood noise tables.
    pub fn bli_turbulence(size: f32, x: f32, y: f32, z: f32, oct: i32) -> f32 {
        let mut w = W::new();
        w.f32(size);
        w.f32(x);
        w.f32(y);
        w.f32(z);
        w.i32(oct);
        let (rc, out) = crate::hook::call(OP_HAIR_BLI_TURBULENCE, &w.buf, &[], &[]);
        if rc != 0 {
            return 0.0;
        }
        let mut r = R::new(&out);
        r.f32().unwrap_or(0.0)
    }
}
