//! Blender 4.3-5.3 Grease Pencil v3 (`ID_GP` / `GreasePencil`) SDNA reader.

use std::ops::Range;

use super::material::{ColorRamp, read_color_ramp};
use super::{Blend, Error, Result};
use crate::wire::{R, W};

const OP_GP_GREASE_PENCIL: u32 = 0x0230;
const OP_GP_GREASE_PENCILS: u32 = 0x0231;
const OP_GP_DECODE_DRAWING: u32 = 0x0232;
const OP_GP_MATERIAL_STYLE: u32 = 0x0233;
const OP_GP_MODIFIERS: u32 = 0x0234;

// `GreasePencil.flag`
pub const GREASE_PENCIL_ANIM_CHANNEL_EXPANDED: u32 = 1 << 0;
pub const GREASE_PENCIL_AUTOLOCK_LAYERS: u32 = 1 << 1;
pub const GREASE_PENCIL_STROKE_ORDER_3D: u32 = 1 << 2;

// `GreasePencilLayerTreeNode.flag`
pub const GP_LAYER_TREE_NODE_HIDE: u32 = 1 << 0;
pub const GP_LAYER_TREE_NODE_LOCKED: u32 = 1 << 1;
pub const GP_LAYER_TREE_NODE_SELECT: u32 = 1 << 2;
pub const GP_LAYER_TREE_NODE_MUTE: u32 = 1 << 3;
pub const GP_LAYER_TREE_NODE_USE_LIGHTS: u32 = 1 << 4;
pub const GP_LAYER_TREE_NODE_HIDE_ONION_SKINNING: u32 = 1 << 5;
pub const GP_LAYER_TREE_NODE_EXPANDED: u32 = 1 << 6;
pub const GP_LAYER_TREE_NODE_HIDE_MASKS: u32 = 1 << 7;
pub const GP_LAYER_TREE_NODE_DISABLE_MASKS_IN_VIEWLAYER: u32 = 1 << 8;
pub const GP_LAYER_TREE_NODE_IGNORE_LOCKED_MATERIALS: u32 = 1 << 9;

// `GreasePencilFrame.flag`
pub const GP_FRAME_SELECTED: u32 = 1 << 0;
pub const GP_FRAME_IMPLICIT_HOLD: u32 = 1 << 1;

// `GreasePencilLayerMask.flag`
pub const GP_LAYER_MASK_HIDE: u16 = 1 << 0;
pub const GP_LAYER_MASK_INVERT: u16 = 1 << 1;

// `Object.dtx`
pub const OB_USE_GPENCIL_LIGHTS: i64 = 1 << 10;

// `MaterialGPencilStyle.flag`
pub const GP_MATERIAL_HIDE: i32 = 1 << 1;
pub const GP_MATERIAL_TEX_CLAMP: i32 = 1 << 4;
pub const GP_MATERIAL_FILL_TEX_MIX: i32 = 1 << 5;
pub const GP_MATERIAL_STROKE_SHOW: i32 = 1 << 8;
pub const GP_MATERIAL_FILL_SHOW: i32 = 1 << 9;
pub const GP_MATERIAL_STROKE_TEX_MIX: i32 = 1 << 11;
pub const GP_MATERIAL_DISABLE_STENCIL: i32 = 1 << 12;
pub const GP_MATERIAL_IS_STROKE_HOLDOUT: i32 = 1 << 13;
pub const GP_MATERIAL_IS_FILL_HOLDOUT: i32 = 1 << 14;

// `GreasePencilModifierInfluenceFlag`
pub const GP_INFLUENCE_INVERT_LAYER_FILTER: i32 = 1 << 0;
pub const GP_INFLUENCE_USE_LAYER_PASS_FILTER: i32 = 1 << 1;
pub const GP_INFLUENCE_INVERT_LAYER_PASS_FILTER: i32 = 1 << 2;
pub const GP_INFLUENCE_INVERT_MATERIAL_FILTER: i32 = 1 << 3;
pub const GP_INFLUENCE_USE_MATERIAL_PASS_FILTER: i32 = 1 << 4;
pub const GP_INFLUENCE_INVERT_MATERIAL_PASS_FILTER: i32 = 1 << 5;
pub const GP_INFLUENCE_INVERT_VERTEX_GROUP: i32 = 1 << 6;
pub const GP_INFLUENCE_USE_CUSTOM_CURVE: i32 = 1 << 7;
pub const GP_INFLUENCE_USE_LAYER_GROUP_FILTER: i32 = 1 << 8;

// `CurveType`
pub const CURVE_TYPE_CATMULL_ROM: i8 = 0;
pub const CURVE_TYPE_POLY: i8 = 1;
pub const CURVE_TYPE_BEZIER: i8 = 2;
pub const CURVE_TYPE_NURBS: i8 = 3;

// Blender 5.1.24 migrated `show_stroke` / `show_fill` from `MaterialGPencilStyle`
// onto per-curve `hide_stroke` and `fill_id` attributes.
pub const STROKE_FILL_ATTR_VERSION: (u32, i64) = (501, 24);
pub const STROKE_FILL_ATTR_VERSION_MAJOR: u32 = 501;
pub const STROKE_FILL_ATTR_VERSION_MINOR: i64 = 24;

fn decode<T>(
    out: &[u8],
    f: impl FnOnce(&mut R<'_>) -> std::result::Result<T, String>,
) -> Result<T> {
    let mut r = R::new(out);
    f(&mut r).map_err(Error::Invalid)
}

/// Stroke end-cap style (`GreasePencilStrokeCapType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GpCapType {
    #[default]
    Round = 0,
    Flat = 1,
}

impl GpCapType {
    pub fn from_i8(v: i8) -> Self {
        match v {
            1 => Self::Flat,
            _ => Self::Round,
        }
    }
}

/// Layer blend mode (`GreasePencilLayerBlendMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GpBlendMode {
    #[default]
    Regular = 0,
    HardLight = 1,
    Add = 2,
    Subtract = 3,
    Multiply = 4,
    Divide = 5,
}

impl GpBlendMode {
    pub fn from_i64(v: i64) -> Self {
        match v {
            1 => Self::HardLight,
            2 => Self::Add,
            3 => Self::Subtract,
            4 => Self::Multiply,
            5 => Self::Divide,
            _ => Self::Regular,
        }
    }
}

/// A single keyframe entry in a `GreasePencilLayer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpFrame {
    /// Index into `GreasePencil::drawing_ptrs`, or `-1` for an explicit end frame.
    pub drawing_index: i32,
    pub flag: u32,
    pub implicit_hold: bool,
    pub key_type: i8,
}

impl GpFrame {
    /// True when this entry terminates the preceding keyframe without a drawing.
    pub fn is_end(&self) -> bool {
        self.drawing_index < 0
    }
}

/// A mask reference stored on a `GreasePencilLayer`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GpLayerMask {
    pub layer_name: String,
    pub hide: bool,
    pub invert: bool,
}

/// A layer group node in the `GreasePencil` layer tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpLayerGroup {
    pub old: u64,
    pub name: String,
    pub parent: Option<usize>,
    pub flag: u32,
    pub hidden: bool,
    /// Effective visibility after inheriting all ancestor groups.
    pub visible: bool,
    pub color_tag: i8,
}

/// A leaf layer in a `GreasePencil` data-block, ordered bottom-to-top.
#[derive(Debug, Clone, PartialEq)]
pub struct GpLayer {
    pub old: u64,
    pub index: usize,
    pub name: String,
    pub parent_group: Option<usize>,
    pub flag: u32,
    pub hidden: bool,
    /// Effective visibility after inheriting all ancestor groups.
    pub visible: bool,
    pub use_lights: bool,
    pub use_masks: bool,
    pub opacity: f32,
    pub blend_mode: GpBlendMode,
    pub masks: Vec<GpLayerMask>,
    pub parent: u64,
    pub parent_bone: String,
    pub parent_inv: [[f32; 4]; 4],
    pub translation: [f32; 3],
    pub rotation: [f32; 3],
    pub scale: [f32; 3],
    pub view_layer_name: String,
    pub pass_index: i32,
    pub radius_offset: f32,
    pub tint_color: [f32; 4],
    /// Sorted ascending by frame number.
    pub frames: Vec<(i32, GpFrame)>,
}

impl GpLayer {
    /// Look up the active `(start_frame, frame)` at `frame_number`.
    pub fn frame_at(&self, frame_number: i32) -> Option<(i32, &GpFrame)> {
        let idx = self.frames.partition_point(|&(k, _)| k <= frame_number);
        if idx == 0 {
            return None;
        }
        let (key, ref frame) = self.frames[idx - 1];
        if frame.is_end() {
            return None;
        }
        Some((key, frame))
    }

    /// Return the active drawing index at `frame_number`, if any.
    pub fn drawing_index_at(&self, frame_number: i32) -> Option<usize> {
        let (_, frame) = self.frame_at(frame_number)?;
        usize::try_from(frame.drawing_index).ok()
    }
}

/// Header and layer-tree view of a `GreasePencil` (`ID_GP`) data-block.
#[derive(Debug, Clone, PartialEq)]
pub struct GreasePencil {
    pub old: u64,
    pub name: String,
    pub flag: u32,
    pub stroke_order_3d: bool,
    /// Leaf layers in bottom-to-top draw order.
    pub layers: Vec<GpLayer>,
    /// Layer groups in pre-order (excluding the synthetic root group).
    pub groups: Vec<GpLayerGroup>,
    /// Pointers to `GreasePencilDrawingBase` blocks inside this ID.
    pub drawing_ptrs: Vec<u64>,
    /// Material ID pointers from `material_array`.
    pub materials: Vec<u64>,
    /// Vertex group names from `vertex_group_names`.
    pub vertex_group_names: Vec<String>,
    /// `(version, subversion)` of the owning `.blend` file.
    pub file_version: (u32, i64),
}

impl GreasePencil {
    /// True when the file uses Blender 5.1.24+ per-curve `hide_stroke` and
    /// `fill_id` attributes instead of deprecated material `show_stroke` / `show_fill`.
    pub fn uses_attribute_stroke_fill(&self) -> bool {
        self.file_version >= STROKE_FILL_ATTR_VERSION
    }

    /// True if `layer` belongs (directly or transitively) to a group named `group_name`.
    pub fn layer_in_group(&self, layer: &GpLayer, group_name: &str) -> bool {
        let mut cur = layer.parent_group;
        while let Some(idx) = cur {
            let Some(group) = self.groups.get(idx) else {
                break;
            };
            if group.name == group_name {
                return true;
            }
            cur = group.parent;
        }
        false
    }

    /// Decode drawing `index` from `blend`. Returns `None` if out of range or corrupt.
    pub fn decode_drawing(&self, blend: &Blend<'_>, index: usize) -> Option<GpDrawing> {
        let mut w = W::new();
        w.u64(blend.handle());
        w.u64(self.old);
        w.u64(index as u64);
        let (rc, out) = blend.call(OP_GP_DECODE_DRAWING, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if !r.bool().ok()? {
            return None;
        }
        read_drawing(&mut r).ok()
    }
}

/// Decoded `GreasePencilDrawing` backed by `CurvesGeometry`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GpDrawing {
    pub old: u64,
    /// Length `curve_num + 1` (or empty when `curve_num == 0`).
    pub curve_offsets: Vec<usize>,
    pub positions: Vec<[f32; 3]>,
    pub radii: Vec<f32>,
    pub opacities: Vec<f32>,
    pub vertex_colors: Vec<[f32; 4]>,
    pub rotations: Vec<f32>,
    pub miter_angles: Vec<f32>,
    pub weights: Vec<Vec<(u32, f32)>>,
    pub handle_left: Option<Vec<[f32; 3]>>,
    pub handle_right: Option<Vec<[f32; 3]>>,
    pub curve_types: Vec<i8>,
    pub resolutions: Vec<i32>,
    pub cyclic: Vec<bool>,
    pub material_indices: Vec<i32>,
    pub fill_colors: Vec<[f32; 4]>,
    pub fill_opacities: Vec<f32>,
    pub fill_ids: Vec<i32>,
    pub has_fill_id_attr: bool,
    pub hide_stroke: Vec<bool>,
    pub has_hide_stroke_attr: bool,
    pub is_fill_guide: Vec<bool>,
    pub init_times: Vec<f32>,
    pub start_caps: Vec<GpCapType>,
    pub end_caps: Vec<GpCapType>,
    pub aspect_ratios: Vec<f32>,
    pub softness: Vec<f32>,
    pub u_scales: Vec<f32>,
    pub u_translations: Vec<f32>,
    pub uv_rotations: Vec<f32>,
    pub uv_translations: Vec<[f32; 2]>,
    pub uv_scales: Vec<[f32; 2]>,
}

impl GpDrawing {
    pub fn point_count(&self) -> usize {
        self.positions.len()
    }

    pub fn curve_count(&self) -> usize {
        self.curve_offsets.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.curve_count() == 0 || self.positions.is_empty()
    }

    pub fn curve_range(&self, curve: usize) -> Range<usize> {
        self.curve_offsets[curve]..self.curve_offsets[curve + 1]
    }
}

/// Stroke style (`eMaterialGPencilStyle_StrokeStyle`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GpStrokeStyle {
    #[default]
    Solid = 0,
    Texture = 1,
}

/// Fill style (`eMaterialGPencilStyle_FillStyle`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GpFillStyle {
    #[default]
    Solid = 0,
    Gradient = 1,
    Checker = 2,
    Texture = 3,
}

/// Fill gradient type (`eMaterialGPencilStyle_GradientType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GpGradientType {
    #[default]
    Linear = 0,
    Radial = 1,
}

/// Stroke drawing mode (`eMaterialGPencilStyle_Mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GpMaterialMode {
    #[default]
    Line = 0,
    Dot = 1,
    Square = 2,
}

/// Parsed `MaterialGPencilStyle` (`Material.gp_style`).
#[derive(Debug, Clone, PartialEq)]
pub struct GpMaterialStyle {
    pub stroke_image: u64,
    pub fill_image: u64,
    pub stroke_rgba: [f32; 4],
    pub fill_rgba: [f32; 4],
    pub mix_rgba: [f32; 4],
    pub flag: i32,
    pub hide: bool,
    pub show_stroke: bool,
    pub show_fill: bool,
    pub tex_clamp: bool,
    pub disable_stencil: bool,
    pub stroke_holdout: bool,
    pub fill_holdout: bool,
    pub pass_index: i16,
    pub stroke_style: GpStrokeStyle,
    pub fill_style: GpFillStyle,
    pub gradient_type: GpGradientType,
    pub gradient: Option<ColorRamp>,
    pub mode: GpMaterialMode,
    pub mix_factor: f32,
    pub mix_stroke_factor: f32,
    pub texture_angle: f32,
    pub texture_scale: [f32; 2],
    pub texture_offset: [f32; 2],
    pub texture_pixsize: f32,
    pub alignment_mode: i16,
    pub alignment_rotation: f32,
}

impl Default for GpMaterialStyle {
    fn default() -> Self {
        Self {
            stroke_image: 0,
            fill_image: 0,
            stroke_rgba: [0.0, 0.0, 0.0, 1.0],
            fill_rgba: [0.0, 0.0, 0.0, 0.0],
            mix_rgba: [0.0, 0.0, 0.0, 0.0],
            flag: GP_MATERIAL_STROKE_SHOW,
            hide: false,
            show_stroke: true,
            show_fill: false,
            tex_clamp: false,
            disable_stencil: false,
            stroke_holdout: false,
            fill_holdout: false,
            pass_index: 0,
            stroke_style: GpStrokeStyle::Solid,
            fill_style: GpFillStyle::Solid,
            gradient_type: GpGradientType::Linear,
            gradient: None,
            mode: GpMaterialMode::Line,
            mix_factor: 0.0,
            mix_stroke_factor: 0.0,
            texture_angle: 0.0,
            texture_scale: [1.0, 1.0],
            texture_offset: [0.0, 0.0],
            texture_pixsize: 100.0,
            alignment_mode: 0,
            alignment_rotation: 0.0,
        }
    }
}

/// Common influence filter for GPv3 modifiers (`GreasePencilModifierInfluenceData`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GpInfluence {
    pub flag: i32,
    pub layer_name: String,
    pub material: u64,
    pub layer_pass: i32,
    pub material_pass: i32,
    pub vertex_group_name: String,
}

impl GpInfluence {
    pub fn invert_layer(&self) -> bool {
        self.flag & GP_INFLUENCE_INVERT_LAYER_FILTER != 0
    }
    pub fn use_layer_group(&self) -> bool {
        self.flag & GP_INFLUENCE_USE_LAYER_GROUP_FILTER != 0
    }
    pub fn use_layer_pass(&self) -> bool {
        self.flag & GP_INFLUENCE_USE_LAYER_PASS_FILTER != 0
    }
    pub fn invert_layer_pass(&self) -> bool {
        self.flag & GP_INFLUENCE_INVERT_LAYER_PASS_FILTER != 0
    }
    pub fn invert_material(&self) -> bool {
        self.flag & GP_INFLUENCE_INVERT_MATERIAL_FILTER != 0
    }
    pub fn use_material_pass(&self) -> bool {
        self.flag & GP_INFLUENCE_USE_MATERIAL_PASS_FILTER != 0
    }
    pub fn invert_material_pass(&self) -> bool {
        self.flag & GP_INFLUENCE_INVERT_MATERIAL_PASS_FILTER != 0
    }
    pub fn invert_vertex_group(&self) -> bool {
        self.flag & GP_INFLUENCE_INVERT_VERTEX_GROUP != 0
    }
}

/// `GreasePencilModifierColorMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpColorMode {
    Stroke = 0,
    Fill = 1,
    Both = 2,
    Hardness = 3,
}

impl GpColorMode {
    pub fn from_i64(v: i64) -> Self {
        match v {
            0 => Self::Stroke,
            1 => Self::Fill,
            3 => Self::Hardness,
            _ => Self::Both,
        }
    }
}

/// `GreasePencilTimeModifierSegment`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpTimeSegment {
    pub start: i32,
    pub end: i32,
    /// 0 = normal, 1 = reverse, 2 = pingpong.
    pub mode: i32,
    pub repeat: i32,
}

/// Core Blender 5.3 GPv3 modifier payload.
#[derive(Debug, Clone, PartialEq)]
pub enum GpModifierKind {
    Opacity {
        use_weight_as_factor: bool,
        use_uniform_opacity: bool,
        color_mode: GpColorMode,
        color_factor: f32,
        hardness_factor: f32,
    },
    Thickness {
        normalize: bool,
        weight_factor: bool,
        thickness_fac: f32,
        thickness: f32,
    },
    Offset {
        uniform_random_scale: bool,
        offset_mode: i32,
        loc: [f32; 3],
        rot: [f32; 3],
        scale: [f32; 3],
        stroke_loc: [f32; 3],
        stroke_rot: [f32; 3],
        stroke_scale: [f32; 3],
        seed: i32,
        stroke_step: i32,
        stroke_start_offset: i32,
    },
    Noise {
        use_random: bool,
        full_stroke: bool,
        factor: f32,
        factor_strength: f32,
        factor_thickness: f32,
        factor_uvs: f32,
        noise_scale: f32,
        noise_offset: f32,
        noise_mode: i16,
        step: i32,
        seed: i32,
    },
    Subdiv {
        simple: bool,
        level: i32,
    },
    Smooth {
        mod_location: bool,
        mod_strength: bool,
        mod_thickness: bool,
        mod_uv: bool,
        keep_shape: bool,
        smooth_ends: bool,
        factor: f32,
        step: i32,
    },
    Array {
        object: u64,
        count: i32,
        use_offset: bool,
        use_relative: bool,
        use_ob_offset: bool,
        uniform_random_scale: bool,
        offset: [f32; 3],
        shift: [f32; 3],
        rnd_offset: [f32; 3],
        rnd_rot: [f32; 3],
        rnd_scale: [f32; 3],
        seed: i32,
        mat_rpl: i32,
    },
    Mirror {
        object: u64,
        axes: [bool; 3],
    },
    Armature {
        object: u64,
        deformflag: i16,
    },
    Lattice {
        object: u64,
        strength: f32,
    },
    Tint {
        use_weight_as_factor: bool,
        color_mode: GpColorMode,
        gradient_mode: bool,
        factor: f32,
        radius: f32,
        color: [f32; 3],
        object: u64,
        color_ramp: Option<ColorRamp>,
    },
    Time {
        keep_loop: bool,
        custom_range: bool,
        offset: i32,
        frame_scale: f32,
        mode: i32,
        sfra: i32,
        efra: i32,
        segments: Vec<GpTimeSegment>,
    },
}

/// A parsed GPv3 modifier entry.
#[derive(Debug, Clone, PartialEq)]
pub struct GpModifier {
    pub old: u64,
    pub name: String,
    pub show_render: bool,
    pub show_viewport: bool,
    pub influence: GpInfluence,
    pub kind: GpModifierKind,
}

fn read_opt_usize(r: &mut R<'_>) -> std::result::Result<Option<usize>, String> {
    match r.opt_u64()? {
        Some(v) => Ok(Some(
            usize::try_from(v).map_err(|_| "value exceeds usize".to_owned())?,
        )),
        None => Ok(None),
    }
}

fn read_usize_vec(r: &mut R<'_>) -> std::result::Result<Vec<usize>, String> {
    let xs = r.u64s()?;
    let mut out = Vec::with_capacity(xs.len());
    for x in xs {
        out.push(usize::try_from(x).map_err(|_| "value exceeds usize".to_owned())?);
    }
    Ok(out)
}

fn read_i8s(r: &mut R<'_>) -> std::result::Result<Vec<i8>, String> {
    let n = r.count(1)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(r.i8()?);
    }
    Ok(out)
}

fn read_frame(r: &mut R<'_>) -> std::result::Result<GpFrame, String> {
    Ok(GpFrame {
        drawing_index: r.i32()?,
        flag: r.u32()?,
        implicit_hold: r.bool()?,
        key_type: r.i8()?,
    })
}

fn read_layer_mask(r: &mut R<'_>) -> std::result::Result<GpLayerMask, String> {
    Ok(GpLayerMask {
        layer_name: r.str()?,
        hide: r.bool()?,
        invert: r.bool()?,
    })
}

fn read_layer(r: &mut R<'_>) -> std::result::Result<GpLayer, String> {
    let old = r.u64()?;
    let index = usize::try_from(r.u64()?).map_err(|_| "layer index exceeds usize".to_owned())?;
    let name = r.str()?;
    let parent_group = read_opt_usize(r)?;
    let flag = r.u32()?;
    let hidden = r.bool()?;
    let visible = r.bool()?;
    let use_lights = r.bool()?;
    let use_masks = r.bool()?;
    let opacity = r.f32()?;
    let blend_mode = GpBlendMode::from_i64(i64::from(r.u8()?));
    let nm = r.count(1)?;
    let mut masks = Vec::with_capacity(nm);
    for _ in 0..nm {
        masks.push(read_layer_mask(r)?);
    }
    let parent = r.u64()?;
    let parent_bone = r.str()?;
    let parent_inv = r.mat4()?;
    let translation = r.f32_3()?;
    let rotation = r.f32_3()?;
    let scale = r.f32_3()?;
    let view_layer_name = r.str()?;
    let pass_index = r.i32()?;
    let radius_offset = r.f32()?;
    let tint_color = r.f32_4()?;
    let nf = r.count(10)?;
    let mut frames = Vec::with_capacity(nf);
    for _ in 0..nf {
        let key = r.i32()?;
        let frame = read_frame(r)?;
        frames.push((key, frame));
    }
    Ok(GpLayer {
        old,
        index,
        name,
        parent_group,
        flag,
        hidden,
        visible,
        use_lights,
        use_masks,
        opacity,
        blend_mode,
        masks,
        parent,
        parent_bone,
        parent_inv,
        translation,
        rotation,
        scale,
        view_layer_name,
        pass_index,
        radius_offset,
        tint_color,
        frames,
    })
}

fn read_layer_group(r: &mut R<'_>) -> std::result::Result<GpLayerGroup, String> {
    Ok(GpLayerGroup {
        old: r.u64()?,
        name: r.str()?,
        parent: read_opt_usize(r)?,
        flag: r.u32()?,
        hidden: r.bool()?,
        visible: r.bool()?,
        color_tag: r.i8()?,
    })
}

fn read_grease_pencil_wire(r: &mut R<'_>) -> std::result::Result<GreasePencil, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let flag = r.u32()?;
    let stroke_order_3d = r.bool()?;
    let nl = r.count(1)?;
    let mut layers = Vec::with_capacity(nl);
    for _ in 0..nl {
        layers.push(read_layer(r)?);
    }
    let ng = r.count(1)?;
    let mut groups = Vec::with_capacity(ng);
    for _ in 0..ng {
        groups.push(read_layer_group(r)?);
    }
    let drawing_ptrs = r.u64s()?;
    let materials = r.u64s()?;
    let vertex_group_names = r.strs()?;
    let ver = r.u32()?;
    let sub = r.i64()?;
    Ok(GreasePencil {
        old,
        name,
        flag,
        stroke_order_3d,
        layers,
        groups,
        drawing_ptrs,
        materials,
        vertex_group_names,
        file_version: (ver, sub),
    })
}

fn read_caps(r: &mut R<'_>) -> std::result::Result<Vec<GpCapType>, String> {
    let n = r.count(1)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(GpCapType::from_i8(r.u8()? as i8));
    }
    Ok(out)
}

fn read_opt_f32_3s(
    r: &mut R<'_>,
) -> std::result::Result<Option<Vec<[f32; 3]>>, String> {
    if r.bool()? {
        Ok(Some(r.f32_3s()?))
    } else {
        Ok(None)
    }
}

fn read_drawing(r: &mut R<'_>) -> std::result::Result<GpDrawing, String> {
    let old = r.u64()?;
    let curve_offsets = read_usize_vec(r)?;
    let positions = r.f32_3s()?;
    let radii = r.f32s()?;
    let opacities = r.f32s()?;
    let vertex_colors = r.f32_4s()?;
    let rotations = r.f32s()?;
    let miter_angles = r.f32s()?;
    let nw = r.count(1)?;
    let mut weights = Vec::with_capacity(nw);
    for _ in 0..nw {
        let np = r.count(8)?;
        let mut pairs = Vec::with_capacity(np);
        for _ in 0..np {
            let idx = r.u32()?;
            let w = r.f32()?;
            pairs.push((idx, w));
        }
        weights.push(pairs);
    }
    let handle_left = read_opt_f32_3s(r)?;
    let handle_right = read_opt_f32_3s(r)?;
    let curve_types = read_i8s(r)?;
    let resolutions = r.i32s()?;
    let cyclic = r.bools()?;
    let material_indices = r.i32s()?;
    let fill_colors = r.f32_4s()?;
    let fill_opacities = r.f32s()?;
    let fill_ids = r.i32s()?;
    let has_fill_id_attr = r.bool()?;
    let hide_stroke = r.bools()?;
    let has_hide_stroke_attr = r.bool()?;
    let is_fill_guide = r.bools()?;
    let init_times = r.f32s()?;
    let start_caps = read_caps(r)?;
    let end_caps = read_caps(r)?;
    let aspect_ratios = r.f32s()?;
    let softness = r.f32s()?;
    let u_scales = r.f32s()?;
    let u_translations = r.f32s()?;
    let uv_rotations = r.f32s()?;
    let uv_translations = r.f32_2s()?;
    let uv_scales = r.f32_2s()?;
    Ok(GpDrawing {
        old,
        curve_offsets,
        positions,
        radii,
        opacities,
        vertex_colors,
        rotations,
        miter_angles,
        weights,
        handle_left,
        handle_right,
        curve_types,
        resolutions,
        cyclic,
        material_indices,
        fill_colors,
        fill_opacities,
        fill_ids,
        has_fill_id_attr,
        hide_stroke,
        has_hide_stroke_attr,
        is_fill_guide,
        init_times,
        start_caps,
        end_caps,
        aspect_ratios,
        softness,
        u_scales,
        u_translations,
        uv_rotations,
        uv_translations,
        uv_scales,
    })
}

fn read_gp_style(r: &mut R<'_>) -> std::result::Result<GpMaterialStyle, String> {
    let stroke_image = r.u64()?;
    let fill_image = r.u64()?;
    let stroke_rgba = r.f32_4()?;
    let fill_rgba = r.f32_4()?;
    let mix_rgba = r.f32_4()?;
    let flag = r.i32()?;
    let hide = r.bool()?;
    let show_stroke = r.bool()?;
    let show_fill = r.bool()?;
    let tex_clamp = r.bool()?;
    let disable_stencil = r.bool()?;
    let stroke_holdout = r.bool()?;
    let fill_holdout = r.bool()?;
    let pass_index = r.i16()?;
    let stroke_style = match r.u8()? {
        1 => GpStrokeStyle::Texture,
        _ => GpStrokeStyle::Solid,
    };
    let fill_style = match r.u8()? {
        1 => GpFillStyle::Gradient,
        2 => GpFillStyle::Checker,
        3 => GpFillStyle::Texture,
        _ => GpFillStyle::Solid,
    };
    let gradient_type = match r.u8()? {
        1 => GpGradientType::Radial,
        _ => GpGradientType::Linear,
    };
    let gradient = if r.bool()? {
        Some(read_color_ramp(r)?)
    } else {
        None
    };
    let mode = match r.u8()? {
        1 => GpMaterialMode::Dot,
        2 => GpMaterialMode::Square,
        _ => GpMaterialMode::Line,
    };
    let mix_factor = r.f32()?;
    let mix_stroke_factor = r.f32()?;
    let texture_angle = r.f32()?;
    let texture_scale = r.f32_2()?;
    let texture_offset = r.f32_2()?;
    let texture_pixsize = r.f32()?;
    let alignment_mode = r.i16()?;
    let alignment_rotation = r.f32()?;
    Ok(GpMaterialStyle {
        stroke_image,
        fill_image,
        stroke_rgba,
        fill_rgba,
        mix_rgba,
        flag,
        hide,
        show_stroke,
        show_fill,
        tex_clamp,
        disable_stencil,
        stroke_holdout,
        fill_holdout,
        pass_index,
        stroke_style,
        fill_style,
        gradient_type,
        gradient,
        mode,
        mix_factor,
        mix_stroke_factor,
        texture_angle,
        texture_scale,
        texture_offset,
        texture_pixsize,
        alignment_mode,
        alignment_rotation,
    })
}

fn read_influence(r: &mut R<'_>) -> std::result::Result<GpInfluence, String> {
    Ok(GpInfluence {
        flag: r.i32()?,
        layer_name: r.str()?,
        material: r.u64()?,
        layer_pass: r.i32()?,
        material_pass: r.i32()?,
        vertex_group_name: r.str()?,
    })
}

fn read_color_mode(r: &mut R<'_>) -> std::result::Result<GpColorMode, String> {
    Ok(match r.u8()? {
        0 => GpColorMode::Stroke,
        1 => GpColorMode::Fill,
        3 => GpColorMode::Hardness,
        _ => GpColorMode::Both,
    })
}

fn read_time_segment(r: &mut R<'_>) -> std::result::Result<GpTimeSegment, String> {
    Ok(GpTimeSegment {
        start: r.i32()?,
        end: r.i32()?,
        mode: r.i32()?,
        repeat: r.i32()?,
    })
}

fn read_modifier_kind(r: &mut R<'_>) -> std::result::Result<GpModifierKind, String> {
    match r.u8()? {
        0 => Ok(GpModifierKind::Opacity {
            use_weight_as_factor: r.bool()?,
            use_uniform_opacity: r.bool()?,
            color_mode: read_color_mode(r)?,
            color_factor: r.f32()?,
            hardness_factor: r.f32()?,
        }),
        1 => Ok(GpModifierKind::Thickness {
            normalize: r.bool()?,
            weight_factor: r.bool()?,
            thickness_fac: r.f32()?,
            thickness: r.f32()?,
        }),
        2 => Ok(GpModifierKind::Offset {
            uniform_random_scale: r.bool()?,
            offset_mode: r.i32()?,
            loc: r.f32_3()?,
            rot: r.f32_3()?,
            scale: r.f32_3()?,
            stroke_loc: r.f32_3()?,
            stroke_rot: r.f32_3()?,
            stroke_scale: r.f32_3()?,
            seed: r.i32()?,
            stroke_step: r.i32()?,
            stroke_start_offset: r.i32()?,
        }),
        3 => Ok(GpModifierKind::Noise {
            use_random: r.bool()?,
            full_stroke: r.bool()?,
            factor: r.f32()?,
            factor_strength: r.f32()?,
            factor_thickness: r.f32()?,
            factor_uvs: r.f32()?,
            noise_scale: r.f32()?,
            noise_offset: r.f32()?,
            noise_mode: r.i16()?,
            step: r.i32()?,
            seed: r.i32()?,
        }),
        4 => Ok(GpModifierKind::Subdiv {
            simple: r.bool()?,
            level: r.i32()?,
        }),
        5 => Ok(GpModifierKind::Smooth {
            mod_location: r.bool()?,
            mod_strength: r.bool()?,
            mod_thickness: r.bool()?,
            mod_uv: r.bool()?,
            keep_shape: r.bool()?,
            smooth_ends: r.bool()?,
            factor: r.f32()?,
            step: r.i32()?,
        }),
        6 => Ok(GpModifierKind::Array {
            object: r.u64()?,
            count: r.i32()?,
            use_offset: r.bool()?,
            use_relative: r.bool()?,
            use_ob_offset: r.bool()?,
            uniform_random_scale: r.bool()?,
            offset: r.f32_3()?,
            shift: r.f32_3()?,
            rnd_offset: r.f32_3()?,
            rnd_rot: r.f32_3()?,
            rnd_scale: r.f32_3()?,
            seed: r.i32()?,
            mat_rpl: r.i32()?,
        }),
        7 => Ok(GpModifierKind::Mirror {
            object: r.u64()?,
            axes: [r.bool()?, r.bool()?, r.bool()?],
        }),
        8 => Ok(GpModifierKind::Armature {
            object: r.u64()?,
            deformflag: r.i16()?,
        }),
        9 => Ok(GpModifierKind::Lattice {
            object: r.u64()?,
            strength: r.f32()?,
        }),
        10 => {
            let use_weight_as_factor = r.bool()?;
            let color_mode = read_color_mode(r)?;
            let gradient_mode = r.bool()?;
            let factor = r.f32()?;
            let radius = r.f32()?;
            let color = r.f32_3()?;
            let object = r.u64()?;
            let color_ramp = if r.bool()? {
                Some(read_color_ramp(r)?)
            } else {
                None
            };
            Ok(GpModifierKind::Tint {
                use_weight_as_factor,
                color_mode,
                gradient_mode,
                factor,
                radius,
                color,
                object,
                color_ramp,
            })
        }
        11 => {
            let keep_loop = r.bool()?;
            let custom_range = r.bool()?;
            let offset = r.i32()?;
            let frame_scale = r.f32()?;
            let mode = r.i32()?;
            let sfra = r.i32()?;
            let efra = r.i32()?;
            let ns = r.count(16)?;
            let mut segments = Vec::with_capacity(ns);
            for _ in 0..ns {
                segments.push(read_time_segment(r)?);
            }
            Ok(GpModifierKind::Time {
                keep_loop,
                custom_range,
                offset,
                frame_scale,
                mode,
                sfra,
                efra,
                segments,
            })
        }
        _ => Err("invalid GP modifier tag".to_owned()),
    }
}

fn read_modifier(r: &mut R<'_>) -> std::result::Result<GpModifier, String> {
    Ok(GpModifier {
        old: r.u64()?,
        name: r.str()?,
        show_render: r.bool()?,
        show_viewport: r.bool()?,
        influence: read_influence(r)?,
        kind: read_modifier_kind(r)?,
    })
}

impl Blend<'_> {
    /// Read a `GreasePencil` (`ID_GP`) data-block by address.
    pub fn grease_pencil(&self, old: u64) -> Option<GreasePencil> {
        read_grease_pencil(self, old)
    }

    /// Iterate over all `GreasePencil` (`ID_GP`) data-blocks in the file.
    pub fn grease_pencils(&self) -> impl Iterator<Item = GreasePencil> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        let (rc, out) = self.call(OP_GP_GREASE_PENCILS, &w.buf);
        let items = if rc == 0 {
            decode(&out, |r| {
                let n = r.count(1)?;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(read_grease_pencil_wire(r)?);
                }
                Ok(out)
            })
            .unwrap_or_default()
        } else {
            Vec::new()
        };
        items.into_iter()
    }
}

/// Read a `GreasePencil` (`ID_GP`) data-block by address.
pub fn read_grease_pencil(blend: &Blend<'_>, old: u64) -> Option<GreasePencil> {
    let mut w = W::new();
    w.u64(blend.handle());
    w.u64(old);
    let (rc, out) = blend.call(OP_GP_GREASE_PENCIL, &w.buf);
    if rc != 0 {
        return None;
    }
    let mut r = R::new(&out);
    if !r.bool().ok()? {
        return None;
    }
    read_grease_pencil_wire(&mut r).ok()
}

/// Read a material's `MaterialGPencilStyle` (`mat->gp_style`).
pub fn read_material_gp_style(blend: &Blend<'_>, mat_old: u64) -> Option<GpMaterialStyle> {
    let mut w = W::new();
    w.u64(blend.handle());
    w.u64(mat_old);
    let (rc, out) = blend.call(OP_GP_MATERIAL_STYLE, &w.buf);
    if rc != 0 {
        return None;
    }
    let mut r = R::new(&out);
    if !r.bool().ok()? {
        return None;
    }
    read_gp_style(&mut r).ok()
}

/// Read GPv3 modifiers attached to an object.
pub fn read_gp_modifiers(blend: &Blend<'_>, ob_old: u64) -> Vec<GpModifier> {
    let mut w = W::new();
    w.u64(blend.handle());
    w.u64(ob_old);
    let (rc, out) = blend.call(OP_GP_MODIFIERS, &w.buf);
    if rc != 0 {
        return Vec::new();
    }
    decode(&out, |r| {
        let n = r.count(1)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(read_modifier(r)?);
        }
        Ok(out)
    })
    .unwrap_or_default()
}