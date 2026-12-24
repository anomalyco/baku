//! Blender 4.3-5.3 Grease Pencil v3 (`ID_GP` / `GreasePencil`) SDNA reader.
//!
//! Reads the layer tree (groups and leaf layers in bottom-to-top draw order),
//! per-layer keyframe maps (`GreasePencilLayerFramesMapStorage`), lazy
//! `GreasePencilDrawing` -> `CurvesGeometry` stroke/fill attributes (from
//! Blender 5.0+ `AttributeStorage` with `CustomData` fallback for 4.3-4.5),
//! `MaterialGPencilStyle` (`mat->gp_style`), and core GPv3 modifier records.
//!
//! All reads are bounds-checked and cycle-guarded; malformed counts or
//! pointers never panic or allocate unbounded memory.

use crate::material::{ColorRamp, RampStop};
use crate::{Blend, Endian, Value};
use std::collections::HashSet;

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

// `AttrType` (Blender 5.0+ `AttributeStorage`)
const DT_BOOL: i16 = 0;
const DT_INT8: i16 = 1;
const DT_INT32: i16 = 3;
const DT_FLOAT: i16 = 5;
const DT_FLOAT2: i16 = 6;
const DT_FLOAT3: i16 = 7;
const DT_COLOR_BYTE: i16 = 9;
const DT_COLOR_FLOAT: i16 = 10;
const DT_FLOAT4: i16 = 13;

// `AttrDomain`
const DOMAIN_POINT: i8 = 0;
const DOMAIN_CURVE: i8 = 4;
const DOMAIN_LAYER: i8 = 6;

// `CustomData` layer types (4.3-4.5 fallback and `MDeformVert`)
const CD_MDEFORMVERT: i64 = 2;
const CD_PROP_FLOAT: i64 = 10;
const CD_PROP_INT32: i64 = 11;
const CD_PROP_BYTE_COLOR: i64 = 17;
const CD_PROP_FLOAT4: i64 = 24;
const CD_PROP_INT8: i64 = 45;
const CD_PROP_COLOR: i64 = 47;
const CD_PROP_FLOAT3: i64 = 48;
const CD_PROP_FLOAT2: i64 = 49;
const CD_PROP_BOOL: i64 = 50;

// Blender 5.1.24 migrated `show_stroke` / `show_fill` from `MaterialGPencilStyle`
// onto per-curve `hide_stroke` and `fill_id` attributes.
pub const STROKE_FILL_ATTR_VERSION: (u32, i64) = (501, 24);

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
    /// Look up the active `(start_frame, frame)` at `frame_number`, matching
    /// Blender's `bke::greasepencil::Layer::frame_at`.
    ///
    /// Returns `None` before the first keyframe, when there are no keyframes,
    /// or when the active entry is an end frame (`drawing_index < 0`).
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
///
/// Drawings are kept as block pointers so callers can decode and cache only
/// the drawings referenced by the evaluated frame.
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
        let &ptr = self.drawing_ptrs.get(index)?;
        if ptr == 0 {
            return Some(GpDrawing::default());
        }
        let owner = blend.get(self.old)?;
        let mut visited = HashSet::new();
        visited.insert(self.old);
        read_drawing_from_owner(blend, owner, ptr, &mut visited)
    }
}

/// Decoded `GreasePencilDrawing` backed by `CurvesGeometry`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GpDrawing {
    pub old: u64,
    /// Length `curve_num + 1` (or empty when `curve_num == 0`).
    pub curve_offsets: Vec<usize>,
    // Point-domain attributes (length `point_num`).
    pub positions: Vec<[f32; 3]>,
    pub radii: Vec<f32>,
    pub opacities: Vec<f32>,
    pub vertex_colors: Vec<[f32; 4]>,
    pub rotations: Vec<f32>,
    pub miter_angles: Vec<f32>,
    pub weights: Vec<Vec<(u32, f32)>>,
    pub handle_left: Option<Vec<[f32; 3]>>,
    pub handle_right: Option<Vec<[f32; 3]>>,
    // Curve-domain attributes (length `curve_num`).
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

    pub fn curve_range(&self, curve: usize) -> std::ops::Range<usize> {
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
    fn from_i64(v: i64) -> Self {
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
        /// 0 = random, 1 = layer, 2 = material, 3 = stroke.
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
        /// 0 = step, 1 = keyframe.
        noise_mode: i16,
        step: i32,
        seed: i32,
    },
    Subdiv {
        /// 0 = Catmull-Clark, 1 = Simple.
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
        /// 0 = uniform, 1 = gradient.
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
        /// 0 = normal, 1 = reverse, 2 = fix, 3 = pingpong, 4 = chain.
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

impl<'a> Blend<'a> {
    /// Read a `GreasePencil` (`ID_GP`) data-block by address.
    pub fn grease_pencil(&self, old: u64) -> Option<GreasePencil> {
        read_grease_pencil(self, old)
    }

    /// Iterate over all `GreasePencil` (`ID_GP`) data-blocks in the file.
    pub fn grease_pencils(&self) -> impl Iterator<Item = GreasePencil> + '_ {
        self.ids("GP")
            .filter_map(|v| read_grease_pencil_value(self, v))
    }
}

/// Read a `GreasePencil` (`ID_GP`) data-block by address.
pub fn read_grease_pencil(blend: &Blend<'_>, old: u64) -> Option<GreasePencil> {
    let value = blend.get(old)?;
    if value.ty() != "GreasePencil" {
        return None;
    }
    read_grease_pencil_value(blend, value)
}

fn read_grease_pencil_value(blend: &Blend<'_>, value: Value<'_>) -> Option<GreasePencil> {
    if value.ty() != "GreasePencil" {
        return None;
    }
    let flag = value.int("flag") as u32;
    let stroke_order_3d = (flag & GREASE_PENCIL_STROKE_ORDER_3D) != 0;

    let drawing_num =
        usize::try_from(int_any(value, &["drawing_array_num", "drawing_array_size"]).max(0))
            .unwrap_or(0);
    let drawing_ptrs: Vec<u64> = if drawing_num > 0 {
        value.pointers("drawing_array").take(drawing_num).collect()
    } else {
        Vec::new()
    };

    let mat_num =
        usize::try_from(int_any(value, &["material_array_num", "material_array_size"]).max(0))
            .unwrap_or(0);
    let materials: Vec<u64> = if mat_num > 0 {
        value.pointers("material_array").take(mat_num).collect()
    } else {
        Vec::new()
    };

    let vertex_group_names: Vec<String> = value
        .list("vertex_group_names")
        .map(|g| g.string("name").to_string())
        .collect();

    let mut layers = Vec::new();
    let mut groups = Vec::new();
    let mut visited = HashSet::new();
    if let Some(root) = value.follow("root_group_ptr") {
        visited.insert(root.old());
        walk_layer_group(
            blend,
            root,
            None,
            true,
            &mut groups,
            &mut layers,
            &mut visited,
        );
    }

    // Apply layer-domain attributes (`pass_index`, `radius_offset`, `tint_color`).
    if !layers.is_empty()
        && let Some(storage) = value.field("attribute_storage")
    {
        let attrs = read_storage_attrs(blend, storage);
        let endian = blend.header().endian;
        let n = layers.len();
        if let Some(a) = find_attr(&attrs, "pass_index", DOMAIN_LAYER)
            && let Some(vals) = decode_i32(a, n, endian)
        {
            for (layer, v) in layers.iter_mut().zip(vals) {
                layer.pass_index = v;
            }
        }
        if let Some(a) = find_attr(&attrs, "radius_offset", DOMAIN_LAYER)
            && let Some(vals) = decode_f32(a, n, endian)
        {
            for (layer, v) in layers.iter_mut().zip(vals) {
                layer.radius_offset = v;
            }
        }
        if let Some(a) = find_attr(&attrs, "tint_color", DOMAIN_LAYER)
            && let Some(vals) = decode_color4(a, n, endian)
        {
            for (layer, v) in layers.iter_mut().zip(vals) {
                layer.tint_color = v;
            }
        }
    }

    let subversion = blend.ids("GLOB").next().map_or(0, |v| v.int("subversion"));
    let file_version = (u32::from(blend.header().version), subversion);

    Some(GreasePencil {
        old: value.old(),
        name: value.id_name().to_string(),
        flag,
        stroke_order_3d,
        layers,
        groups,
        drawing_ptrs,
        materials,
        vertex_group_names,
        file_version,
    })
}

fn walk_layer_group(
    blend: &Blend<'_>,
    group: Value<'_>,
    parent_group: Option<usize>,
    parent_visible: bool,
    groups: &mut Vec<GpLayerGroup>,
    layers: &mut Vec<GpLayer>,
    visited: &mut HashSet<u64>,
) {
    for child in group.list("children") {
        if !visited.insert(child.old()) {
            continue;
        }
        let is_group = child.ty() == "GreasePencilLayerTreeGroup"
            || (child.ty() != "GreasePencilLayer" && child.int("base.type") == 1);
        if is_group {
            let flag = child.int("base.flag") as u32;
            let hidden = (flag & GP_LAYER_TREE_NODE_HIDE) != 0;
            let visible = parent_visible && !hidden;
            let idx = groups.len();
            groups.push(GpLayerGroup {
                old: child.old(),
                name: child.string("base.name").to_string(),
                parent: parent_group,
                flag,
                hidden,
                visible,
                color_tag: child.int("color_tag") as i8,
            });
            walk_layer_group(blend, child, Some(idx), visible, groups, layers, visited);
        } else if child.ty() == "GreasePencilLayer" {
            let index = layers.len();
            layers.push(read_layer(
                blend,
                child,
                index,
                parent_group,
                parent_visible,
            ));
        }
    }
}

fn read_layer(
    blend: &Blend<'_>,
    value: Value<'_>,
    index: usize,
    parent_group: Option<usize>,
    parent_visible: bool,
) -> GpLayer {
    let flag = value.int("base.flag") as u32;
    let hidden = (flag & GP_LAYER_TREE_NODE_HIDE) != 0;
    let visible = parent_visible && !hidden;
    let use_lights = (flag & GP_LAYER_TREE_NODE_USE_LIGHTS) != 0;
    let use_masks = (flag & GP_LAYER_TREE_NODE_HIDE_MASKS) == 0;
    let opacity_raw = value.float("opacity");
    let opacity = if opacity_raw.is_finite() {
        opacity_raw.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let blend_mode = GpBlendMode::from_i64(value.int("blend_mode"));

    let masks = value
        .list("masks")
        .map(|m| {
            let mflag = m.int("flag") as u16;
            GpLayerMask {
                layer_name: m.string("layer_name").to_string(),
                hide: (mflag & GP_LAYER_MASK_HIDE) != 0,
                invert: (mflag & GP_LAYER_MASK_INVERT) != 0,
            }
        })
        .collect();

    let parent = value.ptr("parent");
    let parent_bone = value.string("parsubstr").to_string();
    let pinv_flat = value.floats::<16>("parentinv");
    let parent_inv = if pinv_flat.iter().all(|v| v.is_finite()) && pinv_flat != [0.0; 16] {
        [
            [pinv_flat[0], pinv_flat[1], pinv_flat[2], pinv_flat[3]],
            [pinv_flat[4], pinv_flat[5], pinv_flat[6], pinv_flat[7]],
            [pinv_flat[8], pinv_flat[9], pinv_flat[10], pinv_flat[11]],
            [pinv_flat[12], pinv_flat[13], pinv_flat[14], pinv_flat[15]],
        ]
    } else {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    };

    let translation = sanitize_vec3(value.floats::<3>("translation"), [0.0; 3]);
    let rotation = sanitize_vec3(value.floats::<3>("rotation"), [0.0; 3]);
    let scale = if value.field("scale").is_some() {
        sanitize_vec3(value.floats::<3>("scale"), [1.0; 3])
    } else {
        [1.0; 3]
    };

    let frames = read_layer_frames(blend, value);

    GpLayer {
        old: value.old(),
        index,
        name: value.string("base.name").to_string(),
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
        view_layer_name: value.string("viewlayername").to_string(),
        pass_index: 0,
        radius_offset: 0.0,
        tint_color: [0.0; 4],
        frames,
    }
}

fn read_layer_frames(blend: &Blend<'_>, layer: Value<'_>) -> Vec<(i32, GpFrame)> {
    let Some(storage) = layer.field("frames_storage") else {
        return Vec::new();
    };
    let num = usize::try_from(int_any(storage, &["num", "size"]).max(0)).unwrap_or(0);
    if num == 0 {
        return Vec::new();
    }
    let Some(keys_bytes) = storage.data("keys") else {
        return Vec::new();
    };
    let endian = blend.header().endian;
    let key_chunks = keys_bytes.as_chunks::<4>().0;
    let count = num.min(key_chunks.len());
    let mut frames = Vec::with_capacity(count);

    let values_iter: Vec<Value<'_>> = storage.array("values").take(count).collect();
    if values_iter.len() == count {
        for (chunk, fv) in key_chunks.iter().take(count).zip(values_iter) {
            let key = endian.u32(*chunk) as i32;
            let drawing_index = fv.int("drawing_index") as i32;
            let flag = fv.int("flag") as u32;
            let key_type = fv.int("type") as i8;
            frames.push((
                key,
                GpFrame {
                    drawing_index,
                    flag,
                    implicit_hold: (flag & GP_FRAME_IMPLICIT_HOLD) != 0,
                    key_type,
                },
            ));
        }
    } else if let Some(val_bytes) = storage.data("values") {
        // Fallback if the values block was written without an SDNA index:
        // `GreasePencilFrame` is `{ int drawing_index; uint32 flag; int8 type; char _pad[3]; }` (12 bytes).
        let stride = blend
            .dna()
            .find("GreasePencilFrame")
            .and_then(|id| blend.dna().structure(id))
            .map_or(12, |s| s.size);
        if stride >= 9 {
            let avail = count.min(val_bytes.len() / stride);
            for (i, chunk) in key_chunks.iter().take(avail).enumerate() {
                let raw = &val_bytes[i * stride..(i + 1) * stride];
                let key = endian.u32(*chunk) as i32;
                let drawing_index = endian.u32(raw[0..4].try_into().unwrap()) as i32;
                let flag = endian.u32(raw[4..8].try_into().unwrap());
                let key_type = raw[8] as i8;
                frames.push((
                    key,
                    GpFrame {
                        drawing_index,
                        flag,
                        implicit_hold: (flag & GP_FRAME_IMPLICIT_HOLD) != 0,
                        key_type,
                    },
                ));
            }
        }
    }

    frames.sort_by_key(|&(k, _)| k);
    frames
}

fn read_drawing_from_owner(
    blend: &Blend<'_>,
    owner: Value<'_>,
    ptr: u64,
    visited_ids: &mut HashSet<u64>,
) -> Option<GpDrawing> {
    let val = owner.get(ptr)?;
    let is_ref = val.ty() == "GreasePencilDrawingReference"
        || (val.ty() != "GreasePencilDrawing" && val.int("base.type") == 1);
    if is_ref {
        let ref_id = val.ptr("id_reference");
        if ref_id == 0 || !visited_ids.insert(ref_id) {
            return Some(GpDrawing::default());
        }
        let ref_gp = blend.get(ref_id)?;
        if ref_gp.ty() != "GreasePencil" {
            return Some(GpDrawing::default());
        }
        let first_ptr = ref_gp.pointers("drawing_array").next().unwrap_or(0);
        if first_ptr == 0 {
            return Some(GpDrawing::default());
        }
        return read_drawing_from_owner(blend, ref_gp, first_ptr, visited_ids);
    }
    if val.ty() != "GreasePencilDrawing" {
        return None;
    }
    let geom = val.field("geometry")?;
    read_curves_geometry(blend, val.old(), geom)
}

fn read_curves_geometry(blend: &Blend<'_>, old: u64, geom: Value<'_>) -> Option<GpDrawing> {
    let point_num = usize::try_from(int_any(geom, &["point_num", "point_size"])).ok()?;
    let curve_num = usize::try_from(int_any(geom, &["curve_num", "curve_size"])).ok()?;
    if curve_num == 0 || point_num == 0 {
        return Some(GpDrawing {
            old,
            ..GpDrawing::default()
        });
    }

    let endian = blend.header().endian;
    let offsets_bytes = geom.data("curve_offsets")?;
    let needed = curve_num.checked_add(1)?;
    if offsets_bytes.len() < needed.checked_mul(4)? {
        return None;
    }
    let mut curve_offsets = Vec::with_capacity(needed);
    let mut prev = 0usize;
    for (i, chunk) in offsets_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .take(needed)
        .enumerate()
    {
        let raw = endian.u32(*chunk) as i32;
        let off = usize::try_from(raw).ok()?;
        if (i == 0 && off != 0) || off < prev || off > point_num {
            return None;
        }
        prev = off;
        curve_offsets.push(off);
    }
    if *curve_offsets.last()? != point_num {
        return None;
    }

    let mut attrs = geom
        .field("attribute_storage")
        .map(|s| read_storage_attrs(blend, s))
        .unwrap_or_default();
    if let Some(pd) = geom.field("point_data") {
        append_custom_data_attrs(pd, DOMAIN_POINT, point_num, &mut attrs);
    }
    if let Some(cd) = geom
        .field("curve_data_legacy")
        .or_else(|| geom.field("curve_data"))
    {
        append_custom_data_attrs(cd, DOMAIN_CURVE, curve_num, &mut attrs);
    }

    let positions = find_attr(&attrs, "position", DOMAIN_POINT)
        .and_then(|a| decode_f32x3(a, point_num, endian))?;
    let radii = find_attr(&attrs, "radius", DOMAIN_POINT)
        .and_then(|a| decode_f32(a, point_num, endian))
        .unwrap_or_else(|| vec![0.01; point_num]);
    let opacities = find_attr(&attrs, "opacity", DOMAIN_POINT)
        .and_then(|a| decode_f32(a, point_num, endian))
        .unwrap_or_else(|| vec![1.0; point_num]);
    let vertex_colors = find_attr(&attrs, "vertex_color", DOMAIN_POINT)
        .and_then(|a| decode_color4(a, point_num, endian))
        .unwrap_or_else(|| vec![[0.0; 4]; point_num]);
    let rotations = find_attr(&attrs, "rotation", DOMAIN_POINT)
        .and_then(|a| decode_f32(a, point_num, endian))
        .unwrap_or_else(|| vec![0.0; point_num]);
    let miter_angles = find_attr(&attrs, "miter_angle", DOMAIN_POINT)
        .and_then(|a| decode_f32(a, point_num, endian))
        .unwrap_or_else(|| vec![0.0; point_num]);
    let handle_left = find_attr(&attrs, "handle_left", DOMAIN_POINT)
        .and_then(|a| decode_f32x3(a, point_num, endian));
    let handle_right = find_attr(&attrs, "handle_right", DOMAIN_POINT)
        .and_then(|a| decode_f32x3(a, point_num, endian));

    let weights = geom
        .field("point_data")
        .and_then(|pd| read_deform_verts(pd, point_num))
        .unwrap_or_default();

    let curve_types = find_attr(&attrs, "curve_type", DOMAIN_CURVE)
        .and_then(|a| decode_i8(a, curve_num))
        .unwrap_or_else(|| vec![CURVE_TYPE_CATMULL_ROM; curve_num]);
    let resolutions = find_attr(&attrs, "resolution", DOMAIN_CURVE)
        .and_then(|a| decode_i32(a, curve_num, endian))
        .unwrap_or_else(|| vec![12; curve_num]);
    let cyclic = find_attr(&attrs, "cyclic", DOMAIN_CURVE)
        .and_then(|a| decode_bool(a, curve_num))
        .unwrap_or_else(|| vec![false; curve_num]);
    let material_indices = find_attr(&attrs, "material_index", DOMAIN_CURVE)
        .and_then(|a| decode_i32(a, curve_num, endian))
        .unwrap_or_else(|| vec![0; curve_num]);
    let fill_colors = find_attr(&attrs, "fill_color", DOMAIN_CURVE)
        .and_then(|a| decode_color4(a, curve_num, endian))
        .unwrap_or_else(|| vec![[0.0; 4]; curve_num]);
    let fill_opacities = find_attr(&attrs, "fill_opacity", DOMAIN_CURVE)
        .and_then(|a| decode_f32(a, curve_num, endian))
        .unwrap_or_else(|| vec![1.0; curve_num]);

    let fill_id_opt =
        find_attr(&attrs, "fill_id", DOMAIN_CURVE).and_then(|a| decode_i32(a, curve_num, endian));
    let has_fill_id_attr = fill_id_opt.is_some();
    let fill_ids = fill_id_opt.unwrap_or_else(|| vec![0; curve_num]);

    let hide_stroke_opt =
        find_attr(&attrs, "hide_stroke", DOMAIN_CURVE).and_then(|a| decode_bool(a, curve_num));
    let has_hide_stroke_attr = hide_stroke_opt.is_some();
    let hide_stroke = hide_stroke_opt.unwrap_or_else(|| vec![false; curve_num]);

    let is_fill_guide = find_attr(&attrs, ".is_fill_guide", DOMAIN_CURVE)
        .and_then(|a| decode_bool(a, curve_num))
        .unwrap_or_else(|| vec![false; curve_num]);
    let init_times = find_attr(&attrs, "init_time", DOMAIN_CURVE)
        .and_then(|a| decode_f32(a, curve_num, endian))
        .unwrap_or_else(|| vec![0.0; curve_num]);
    let start_caps = find_attr(&attrs, "start_cap", DOMAIN_CURVE)
        .and_then(|a| decode_i8(a, curve_num))
        .map(|v| v.into_iter().map(GpCapType::from_i8).collect())
        .unwrap_or_else(|| vec![GpCapType::Round; curve_num]);
    let end_caps = find_attr(&attrs, "end_cap", DOMAIN_CURVE)
        .and_then(|a| decode_i8(a, curve_num))
        .map(|v| v.into_iter().map(GpCapType::from_i8).collect())
        .unwrap_or_else(|| vec![GpCapType::Round; curve_num]);
    let aspect_ratios = find_attr(&attrs, "aspect_ratio", DOMAIN_CURVE)
        .and_then(|a| decode_f32(a, curve_num, endian))
        .unwrap_or_else(|| vec![1.0; curve_num]);
    let softness = find_attr(&attrs, "softness", DOMAIN_CURVE)
        .and_then(|a| decode_f32(a, curve_num, endian))
        .unwrap_or_else(|| vec![0.0; curve_num]);
    let u_scales = find_attr(&attrs, "u_scale", DOMAIN_CURVE)
        .and_then(|a| decode_f32(a, curve_num, endian))
        .unwrap_or_else(|| vec![1.0; curve_num]);
    let u_translations = find_attr(&attrs, "u_translation", DOMAIN_CURVE)
        .and_then(|a| decode_f32(a, curve_num, endian))
        .unwrap_or_else(|| vec![0.0; curve_num]);
    let uv_rotations = find_attr(&attrs, "uv_rotation", DOMAIN_CURVE)
        .and_then(|a| decode_f32(a, curve_num, endian))
        .unwrap_or_else(|| vec![0.0; curve_num]);
    let uv_translations = find_attr(&attrs, "uv_translation", DOMAIN_CURVE)
        .and_then(|a| decode_f32x2(a, curve_num, endian))
        .unwrap_or_else(|| vec![[0.0; 2]; curve_num]);
    let uv_scales = find_attr(&attrs, "uv_scale", DOMAIN_CURVE)
        .and_then(|a| decode_f32x2(a, curve_num, endian))
        .unwrap_or_else(|| vec![[1.0, 1.0]; curve_num]);

    Some(GpDrawing {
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

/// Read `MaterialGPencilStyle` from a `Material` ID block address.
pub fn read_material_gp_style(blend: &Blend<'_>, mat_old: u64) -> Option<GpMaterialStyle> {
    if mat_old == 0 {
        return None;
    }
    let mat = blend.get(mat_old)?;
    if mat.ty() != "Material" {
        return None;
    }
    let style = mat.follow("gp_style")?;
    if style.ty() != "MaterialGPencilStyle" {
        return None;
    }
    let flag = style.int("flag") as i32;
    let stroke_style = match style.int("stroke_style") {
        1 => GpStrokeStyle::Texture,
        _ => GpStrokeStyle::Solid,
    };
    let fill_style = match style.int("fill_style") {
        1 => GpFillStyle::Gradient,
        2 => GpFillStyle::Checker,
        3 => GpFillStyle::Texture,
        _ => GpFillStyle::Solid,
    };
    let gradient_type = match style.int("gradient_type") {
        1 => GpGradientType::Radial,
        _ => GpGradientType::Linear,
    };
    let mode = match style.int("mode") {
        1 => GpMaterialMode::Dot,
        2 => GpMaterialMode::Square,
        _ => GpMaterialMode::Line,
    };
    let gradient = style
        .follow("gradient")
        .filter(|v| v.ty() == "ColorBand")
        .map(|cb| read_color_band(cb, style.old()));
    let tex_scale_raw = style.floats::<2>("texture_scale");
    let texture_scale = [
        if tex_scale_raw[0].is_finite() && tex_scale_raw[0] != 0.0 {
            tex_scale_raw[0]
        } else {
            1.0
        },
        if tex_scale_raw[1].is_finite() && tex_scale_raw[1] != 0.0 {
            tex_scale_raw[1]
        } else {
            1.0
        },
    ];
    let pix = style.float("texture_pixsize");
    let texture_pixsize = if pix.is_finite() && pix > 0.0 {
        pix
    } else {
        100.0
    };
    Some(GpMaterialStyle {
        stroke_image: style.ptr("sima"),
        fill_image: style.ptr("ima"),
        stroke_rgba: sanitize_vec4(style.floats::<4>("stroke_rgba"), [0.0, 0.0, 0.0, 1.0]),
        fill_rgba: sanitize_vec4(style.floats::<4>("fill_rgba"), [0.0; 4]),
        mix_rgba: sanitize_vec4(style.floats::<4>("mix_rgba"), [0.0; 4]),
        flag,
        hide: (flag & GP_MATERIAL_HIDE) != 0,
        show_stroke: (flag & GP_MATERIAL_STROKE_SHOW) != 0,
        show_fill: (flag & GP_MATERIAL_FILL_SHOW) != 0,
        tex_clamp: (flag & GP_MATERIAL_TEX_CLAMP) != 0,
        disable_stencil: (flag & GP_MATERIAL_DISABLE_STENCIL) != 0,
        stroke_holdout: (flag & GP_MATERIAL_IS_STROKE_HOLDOUT) != 0,
        fill_holdout: (flag & GP_MATERIAL_IS_FILL_HOLDOUT) != 0,
        pass_index: style.int("index") as i16,
        stroke_style,
        fill_style,
        gradient_type,
        gradient,
        mode,
        mix_factor: sanitize_f32(style.float("mix_factor"), 0.0).clamp(0.0, 1.0),
        mix_stroke_factor: sanitize_f32(style.float("mix_stroke_factor"), 0.0).clamp(0.0, 1.0),
        texture_angle: sanitize_f32(style.float("texture_angle"), 0.0),
        texture_scale,
        texture_offset: sanitize_vec2(style.floats::<2>("texture_offset"), [0.0; 2]),
        texture_pixsize,
        alignment_mode: style.int("alignment_mode") as i16,
        alignment_rotation: sanitize_f32(style.float("alignment_rotation"), 0.0),
    })
}

fn read_color_band(cb: Value<'_>, owner_old: u64) -> ColorRamp {
    let total = cb.int("tot").clamp(0, 32) as usize;
    let active = cb.int("cur").clamp(0, 31) as usize;
    let mut stops = Vec::with_capacity(total);
    if let Some(data) = cb.field("data") {
        for index in 0..total {
            let Some(stop) = data.at(index) else {
                break;
            };
            let position = sanitize_f32(stop.float("pos"), 0.0);
            stops.push(RampStop {
                position,
                pos: position,
                color: [
                    sanitize_f32(stop.float("r"), 0.0),
                    sanitize_f32(stop.float("g"), 0.0),
                    sanitize_f32(stop.float("b"), 0.0),
                    sanitize_f32(stop.float("a"), 1.0),
                ],
            });
        }
    }
    ColorRamp {
        old: owner_old,
        name: String::new(),
        storage_old: cb.old(),
        interpolation: cb.int("ipotype").clamp(0, 255) as u8,
        hue_interpolation: cb.int("ipotype_hue").clamp(0, 255) as u8,
        color_mode: cb.int("color_mode").clamp(0, 255) as u8,
        active,
        stops,
    }
}

/// Read all supported GPv3 modifiers on `ob_old` in stack order.
pub fn read_gp_modifiers(blend: &Blend<'_>, ob_old: u64) -> Vec<GpModifier> {
    let Some(ob) = blend.get(ob_old) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for m in ob.list("modifiers") {
        if let Some(parsed) = parse_gp_modifier(m) {
            out.push(parsed);
        }
    }
    out
}

fn read_influence(m: Value<'_>) -> GpInfluence {
    let Some(inf) = m.field("influence") else {
        return GpInfluence::default();
    };
    GpInfluence {
        flag: inf.int("flag") as i32,
        layer_name: inf.string("layer_name").to_string(),
        material: inf.ptr("material"),
        layer_pass: inf.int("layer_pass") as i32,
        material_pass: inf.int("material_pass") as i32,
        vertex_group_name: inf.string("vertex_group_name").to_string(),
    }
}

fn parse_gp_modifier(m: Value<'_>) -> Option<GpModifier> {
    let type_id = m.int("modifier.type");
    let mode = m.int("modifier.mode") as u32;
    let show_viewport = (mode & (1 << 0)) != 0;
    let show_render = (mode & (1 << 1)) != 0;
    let name = m.string("modifier.name").to_string();
    let influence = read_influence(m);

    let kind = match type_id {
        61 => {
            let flag = m.int("flag");
            GpModifierKind::Opacity {
                use_weight_as_factor: (flag & (1 << 0)) != 0,
                use_uniform_opacity: (flag & (1 << 1)) != 0,
                color_mode: GpColorMode::from_i64(m.int("color_mode")),
                color_factor: sanitize_f32(m.float("color_factor"), 1.0),
                hardness_factor: sanitize_f32(m.float("hardness_factor"), 1.0),
            }
        }
        62 => GpModifierKind::Subdiv {
            simple: m.int("type") == 1,
            level: m.int("level") as i32,
        },
        64 => {
            let flag = m.int("flag");
            let color_ramp = m
                .follow("color_ramp")
                .filter(|v| v.ty() == "ColorBand")
                .map(|cb| read_color_band(cb, m.old()));
            GpModifierKind::Tint {
                use_weight_as_factor: (flag & (1 << 0)) != 0,
                color_mode: GpColorMode::from_i64(m.int("color_mode")),
                gradient_mode: m.int("tint_mode") == 1,
                factor: sanitize_f32(m.float("factor"), 0.5),
                radius: sanitize_f32(m.float("radius"), 1.0),
                color: sanitize_vec3(m.floats::<3>("color"), [1.0; 3]),
                object: m.ptr("object"),
                color_ramp,
            }
        }
        65 => {
            let flag = m.int("flag");
            GpModifierKind::Smooth {
                mod_location: (flag & (1 << 0)) != 0,
                mod_strength: (flag & (1 << 1)) != 0,
                mod_thickness: (flag & (1 << 2)) != 0,
                mod_uv: (flag & (1 << 3)) != 0,
                keep_shape: (flag & (1 << 4)) != 0,
                smooth_ends: (flag & (1 << 5)) != 0,
                factor: sanitize_f32(m.float("factor"), 1.0),
                step: m.int("step") as i32,
            }
        }
        66 => {
            let flag = m.int("flag");
            GpModifierKind::Offset {
                uniform_random_scale: (flag & (1 << 0)) != 0,
                offset_mode: m.int("offset_mode") as i32,
                loc: sanitize_vec3(m.floats::<3>("loc"), [0.0; 3]),
                rot: sanitize_vec3(m.floats::<3>("rot"), [0.0; 3]),
                scale: sanitize_vec3(m.floats::<3>("scale"), [0.0; 3]),
                stroke_loc: sanitize_vec3(m.floats::<3>("stroke_loc"), [0.0; 3]),
                stroke_rot: sanitize_vec3(m.floats::<3>("stroke_rot"), [0.0; 3]),
                stroke_scale: sanitize_vec3(m.floats::<3>("stroke_scale"), [0.0; 3]),
                seed: m.int("seed") as i32,
                stroke_step: (m.int("stroke_step") as i32).max(1),
                stroke_start_offset: m.int("stroke_start_offset") as i32,
            }
        }
        67 => {
            let flag = m.int("flag");
            GpModifierKind::Noise {
                use_random: (flag & (1 << 0)) != 0,
                full_stroke: (flag & (1 << 4)) != 0,
                factor: sanitize_f32(m.float("factor"), 0.0),
                factor_strength: sanitize_f32(m.float("factor_strength"), 0.0),
                factor_thickness: sanitize_f32(m.float("factor_thickness"), 0.0),
                factor_uvs: sanitize_f32(m.float("factor_uvs"), 0.0),
                noise_scale: sanitize_f32(m.float("noise_scale"), 0.0),
                noise_offset: sanitize_f32(m.float("noise_offset"), 0.0),
                noise_mode: m.int("noise_mode") as i16,
                step: (m.int("step") as i32).max(1),
                seed: m.int("seed") as i32,
            }
        }
        68 => {
            let flag = m.int("flag");
            GpModifierKind::Mirror {
                object: m.ptr("object"),
                axes: [
                    (flag & (1 << 0)) != 0,
                    (flag & (1 << 1)) != 0,
                    (flag & (1 << 2)) != 0,
                ],
            }
        }
        69 => {
            let flag = m.int("flag");
            GpModifierKind::Thickness {
                normalize: (flag & (1 << 0)) != 0,
                weight_factor: (flag & (1 << 1)) != 0,
                thickness_fac: sanitize_f32(m.float("thickness_fac"), 1.0),
                thickness: sanitize_f32(m.float("thickness"), 0.02),
            }
        }
        70 => GpModifierKind::Lattice {
            object: m.ptr("object"),
            strength: sanitize_f32(m.float("strength"), 1.0),
        },
        75 => {
            let flag = m.int("flag");
            GpModifierKind::Array {
                object: m.ptr("object"),
                count: m.int("count") as i32,
                use_offset: (flag & (1 << 7)) != 0,
                use_relative: (flag & (1 << 8)) != 0,
                use_ob_offset: (flag & (1 << 9)) != 0,
                uniform_random_scale: (flag & (1 << 10)) != 0,
                offset: sanitize_vec3(m.floats::<3>("offset"), [0.0; 3]),
                shift: sanitize_vec3(m.floats::<3>("shift"), [1.0, 0.0, 0.0]),
                rnd_offset: sanitize_vec3(m.floats::<3>("rnd_offset"), [0.0; 3]),
                rnd_rot: sanitize_vec3(m.floats::<3>("rnd_rot"), [0.0; 3]),
                rnd_scale: sanitize_vec3(m.floats::<3>("rnd_scale"), [0.0; 3]),
                seed: m.int("seed") as i32,
                mat_rpl: m.int("mat_rpl") as i32,
            }
        }
        79 => GpModifierKind::Armature {
            object: m.ptr("object"),
            deformflag: m.int("deformflag") as i16,
        },
        80 => {
            let flag = m.int("flag");
            let seg_num = usize::try_from(m.int("segments_num").max(0)).unwrap_or(0);
            let segments = if seg_num > 0 {
                m.array("segments_array")
                    .take(seg_num)
                    .map(|s| GpTimeSegment {
                        start: s.int("segment_start") as i32,
                        end: s.int("segment_end") as i32,
                        mode: s.int("segment_mode") as i32,
                        repeat: (s.int("segment_repeat") as i32).max(1),
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let fs = sanitize_f32(m.float("frame_scale"), 1.0);
            GpModifierKind::Time {
                keep_loop: (flag & (1 << 0)) != 0,
                custom_range: (flag & (1 << 1)) != 0,
                offset: m.int("offset") as i32,
                frame_scale: if fs.abs() < 1e-6 { 1.0 } else { fs },
                mode: m.int("mode") as i32,
                sfra: m.int("sfra") as i32,
                efra: m.int("efra") as i32,
                segments,
            }
        }
        _ => return None,
    };

    Some(GpModifier {
        old: m.old(),
        name,
        show_render,
        show_viewport,
        influence,
        kind,
    })
}

// --- Attribute decoding helpers ---

struct NamedAttr<'a> {
    name: String,
    domain: i8,
    dtype: i16,
    bytes: &'a [u8],
    count: usize,
    single: bool,
}

fn member_offset(dna: &crate::Dna, structure: &str, member: &str) -> Option<usize> {
    let id = dna.find(structure)?;
    dna.field(id, member).map(|field| field.offset)
}

fn read_ptr_raw(bytes: &[u8], at: usize, width: usize, endian: Endian) -> Option<u64> {
    let slice = bytes.get(at..at.checked_add(width)?)?;
    match width {
        4 => Some(u64::from(endian.u32(slice.try_into().ok()?))),
        8 => Some(endian.u64(slice.try_into().ok()?)),
        _ => None,
    }
}

fn read_i64_raw(bytes: &[u8], at: usize, endian: Endian) -> Option<i64> {
    Some(endian.u64(bytes.get(at..at.checked_add(8)?)?.try_into().ok()?) as i64)
}

fn read_storage_attrs<'a>(blend: &'a Blend<'a>, storage: Value<'a>) -> Vec<NamedAttr<'a>> {
    let Ok(count) = usize::try_from(storage.int("dna_attributes_num")) else {
        return Vec::new();
    };
    if count == 0 || storage.ptr("dna_attributes") == 0 {
        return Vec::new();
    }
    let endian = blend.header().endian;
    let pointer_size = blend.header().pointer_size;
    let mut out = Vec::with_capacity(count.min(64));
    for attr in storage.array("dna_attributes").take(count) {
        let (Ok(dtype), Ok(domain), Ok(storage_type)) = (
            i16::try_from(attr.int("data_type")),
            i8::try_from(attr.int("domain")),
            i8::try_from(attr.int("storage_type")),
        ) else {
            continue;
        };
        let name = attr.string("name");
        let data_ptr = attr.ptr("data");
        if name.is_empty() || data_ptr == 0 {
            continue;
        }
        let resolved = match storage_type {
            0 => {
                let Some(array_block) = attr.block(data_ptr) else {
                    continue;
                };
                if let Some(array) = attr.get(data_ptr) {
                    let Ok(size) = usize::try_from(array.int("size")) else {
                        continue;
                    };
                    let single = array.int("is_single") != 0;
                    if size == 0 {
                        Some((&[][..], 0, false))
                    } else {
                        array.data("data").map(|b| (b, size, single))
                    }
                } else {
                    let raw = blend.payload(array_block);
                    let Some(inner_ptr) = read_ptr_raw(raw, 0, pointer_size, endian) else {
                        continue;
                    };
                    let Some(size_off) = member_offset(blend.dna(), "AttributeArray", "size")
                    else {
                        continue;
                    };
                    let Some(size) =
                        read_i64_raw(raw, size_off, endian).and_then(|v| usize::try_from(v).ok())
                    else {
                        continue;
                    };
                    let single = member_offset(blend.dna(), "AttributeArray", "is_single")
                        .and_then(|off| raw.get(off))
                        .is_some_and(|&b| b != 0);
                    if size == 0 {
                        Some((&[][..], 0, false))
                    } else if inner_ptr == 0 {
                        None
                    } else {
                        attr.block(inner_ptr)
                            .map(|b| (blend.payload(b), size, single))
                    }
                }
            }
            1 => {
                let Some(single_block) = attr.block(data_ptr) else {
                    continue;
                };
                if let Some(single) = attr.get(data_ptr) {
                    single.data("data").map(|b| (b, 1, true))
                } else {
                    let raw = blend.payload(single_block);
                    read_ptr_raw(raw, 0, pointer_size, endian)
                        .filter(|&p| p != 0)
                        .and_then(|p| attr.block(p))
                        .map(|b| (blend.payload(b), 1, true))
                }
            }
            _ => None,
        };
        if let Some((bytes, elem_count, single)) = resolved {
            out.push(NamedAttr {
                name: name.to_string(),
                domain,
                dtype,
                bytes,
                count: elem_count,
                single,
            });
        }
    }
    out
}

fn append_custom_data_attrs<'a>(
    cd: Value<'a>,
    domain: i8,
    elem_count: usize,
    out: &mut Vec<NamedAttr<'a>>,
) {
    let Ok(totlayer) = usize::try_from(cd.int("totlayer")) else {
        return;
    };
    if totlayer == 0 || cd.ptr("layers") == 0 {
        return;
    }
    for layer in cd.array("layers").take(totlayer) {
        let dtype = match layer.int("type") {
            CD_PROP_BOOL => DT_BOOL,
            CD_PROP_INT8 => DT_INT8,
            CD_PROP_INT32 => DT_INT32,
            CD_PROP_FLOAT => DT_FLOAT,
            CD_PROP_FLOAT2 => DT_FLOAT2,
            CD_PROP_FLOAT3 => DT_FLOAT3,
            CD_PROP_BYTE_COLOR => DT_COLOR_BYTE,
            CD_PROP_COLOR => DT_COLOR_FLOAT,
            CD_PROP_FLOAT4 => DT_FLOAT4,
            _ => continue,
        };
        let name = layer.string("name");
        if name.is_empty() || out.iter().any(|a| a.domain == domain && a.name == name) {
            continue;
        }
        let Some(bytes) = layer.data("data") else {
            continue;
        };
        out.push(NamedAttr {
            name: name.to_string(),
            domain,
            dtype,
            bytes,
            count: elem_count,
            single: false,
        });
    }
}

fn read_deform_verts(cd: Value<'_>, point_num: usize) -> Option<Vec<Vec<(u32, f32)>>> {
    let totlayer = usize::try_from(cd.int("totlayer")).ok()?;
    if totlayer == 0 || cd.ptr("layers") == 0 {
        return None;
    }
    let layer = cd
        .array("layers")
        .take(totlayer)
        .find(|l| l.int("type") == CD_MDEFORMVERT && l.ptr("data") != 0)?;
    let mut out = Vec::with_capacity(point_num);
    for dv in layer.array("data").take(point_num) {
        if dv.ty() != "MDeformVert" {
            return None;
        }
        let totweight = usize::try_from(dv.int("totweight").max(0)).ok()?;
        let mut weights = Vec::with_capacity(totweight.min(16));
        if totweight > 0 && dv.ptr("dw") != 0 {
            for dw in dv.array("dw").take(totweight) {
                let def_nr = u32::try_from(dw.int("def_nr")).unwrap_or(u32::MAX);
                let w = dw.float("weight");
                if def_nr != u32::MAX && w.is_finite() {
                    weights.push((def_nr, w));
                }
            }
        }
        out.push(weights);
    }
    (out.len() == point_num).then_some(out)
}

fn find_attr<'a, 'b>(
    attrs: &'b [NamedAttr<'a>],
    name: &str,
    domain: i8,
) -> Option<&'b NamedAttr<'a>> {
    attrs
        .iter()
        .find(|a| a.name == name && (a.domain == domain || a.domain < 0))
}

fn decode_bool(attr: &NamedAttr<'_>, expected: usize) -> Option<Vec<bool>> {
    if attr.dtype != DT_BOOL && attr.dtype != DT_INT8 {
        return None;
    }
    if attr.bytes.is_empty() {
        return None;
    }
    if attr.single {
        return Some(vec![attr.bytes[0] != 0; expected]);
    }
    if attr.count < expected || attr.bytes.len() < expected {
        return None;
    }
    Some(attr.bytes.iter().take(expected).map(|&b| b != 0).collect())
}

fn decode_i8(attr: &NamedAttr<'_>, expected: usize) -> Option<Vec<i8>> {
    if attr.dtype != DT_INT8 && attr.dtype != DT_BOOL {
        return None;
    }
    if attr.bytes.is_empty() {
        return None;
    }
    if attr.single {
        return Some(vec![attr.bytes[0] as i8; expected]);
    }
    if attr.count < expected || attr.bytes.len() < expected {
        return None;
    }
    Some(attr.bytes.iter().take(expected).map(|&b| b as i8).collect())
}

fn decode_i32(attr: &NamedAttr<'_>, expected: usize, endian: Endian) -> Option<Vec<i32>> {
    if attr.dtype != DT_INT32 {
        return None;
    }
    if attr.bytes.len() < 4 {
        return None;
    }
    if attr.single {
        let v = endian.u32(attr.bytes[..4].try_into().ok()?) as i32;
        return Some(vec![v; expected]);
    }
    if attr.count < expected || attr.bytes.len() < expected.checked_mul(4)? {
        return None;
    }
    Some(
        attr.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .take(expected)
            .map(|&c| endian.u32(c) as i32)
            .collect(),
    )
}

fn decode_f32(attr: &NamedAttr<'_>, expected: usize, endian: Endian) -> Option<Vec<f32>> {
    if attr.dtype != DT_FLOAT {
        return None;
    }
    if attr.bytes.len() < 4 {
        return None;
    }
    if attr.single {
        let v = endian.f32(attr.bytes[..4].try_into().ok()?);
        return v.is_finite().then(|| vec![v; expected]);
    }
    if attr.count < expected || attr.bytes.len() < expected.checked_mul(4)? {
        return None;
    }
    let mut out = Vec::with_capacity(expected);
    for &c in attr.bytes.as_chunks::<4>().0.iter().take(expected) {
        let v = endian.f32(c);
        out.push(if v.is_finite() { v } else { 0.0 });
    }
    Some(out)
}

fn decode_f32x2(attr: &NamedAttr<'_>, expected: usize, endian: Endian) -> Option<Vec<[f32; 2]>> {
    if attr.dtype != DT_FLOAT2 {
        return None;
    }
    if attr.bytes.len() < 8 {
        return None;
    }
    let read = |c: &[u8]| {
        [
            sanitize_f32(endian.f32(c[0..4].try_into().unwrap()), 0.0),
            sanitize_f32(endian.f32(c[4..8].try_into().unwrap()), 0.0),
        ]
    };
    if attr.single {
        return Some(vec![read(&attr.bytes[..8]); expected]);
    }
    if attr.count < expected || attr.bytes.len() < expected.checked_mul(8)? {
        return None;
    }
    Some(
        attr.bytes
            .as_chunks::<8>()
            .0
            .iter()
            .take(expected)
            .map(|c| read(c))
            .collect(),
    )
}

fn decode_f32x3(attr: &NamedAttr<'_>, expected: usize, endian: Endian) -> Option<Vec<[f32; 3]>> {
    if attr.dtype != DT_FLOAT3 {
        return None;
    }
    if attr.bytes.len() < 12 {
        return None;
    }
    let read = |c: &[u8]| {
        let v = [
            endian.f32(c[0..4].try_into().unwrap()),
            endian.f32(c[4..8].try_into().unwrap()),
            endian.f32(c[8..12].try_into().unwrap()),
        ];
        v.iter().all(|x| x.is_finite()).then_some(v)
    };
    if attr.single {
        return read(&attr.bytes[..12]).map(|v| vec![v; expected]);
    }
    if attr.count < expected || attr.bytes.len() < expected.checked_mul(12)? {
        return None;
    }
    let mut out = Vec::with_capacity(expected);
    for c in attr.bytes.as_chunks::<12>().0.iter().take(expected) {
        out.push(read(c)?);
    }
    Some(out)
}

fn srgb_u8_to_linear(b: u8) -> f32 {
    let c = f32::from(b) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn decode_color4(attr: &NamedAttr<'_>, expected: usize, endian: Endian) -> Option<Vec<[f32; 4]>> {
    match attr.dtype {
        DT_COLOR_FLOAT | DT_FLOAT4 => {
            if attr.bytes.len() < 16 {
                return None;
            }
            let read = |c: &[u8]| {
                [
                    sanitize_f32(endian.f32(c[0..4].try_into().unwrap()), 0.0),
                    sanitize_f32(endian.f32(c[4..8].try_into().unwrap()), 0.0),
                    sanitize_f32(endian.f32(c[8..12].try_into().unwrap()), 0.0),
                    sanitize_f32(endian.f32(c[12..16].try_into().unwrap()), 0.0),
                ]
            };
            if attr.single {
                return Some(vec![read(&attr.bytes[..16]); expected]);
            }
            if attr.count < expected || attr.bytes.len() < expected.checked_mul(16)? {
                return None;
            }
            Some(
                attr.bytes
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .take(expected)
                    .map(|c| read(c))
                    .collect(),
            )
        }
        DT_COLOR_BYTE => {
            if attr.bytes.len() < 4 {
                return None;
            }
            let read = |c: &[u8]| {
                [
                    srgb_u8_to_linear(c[0]),
                    srgb_u8_to_linear(c[1]),
                    srgb_u8_to_linear(c[2]),
                    f32::from(c[3]) / 255.0,
                ]
            };
            if attr.single {
                return Some(vec![read(&attr.bytes[..4]); expected]);
            }
            if attr.count < expected || attr.bytes.len() < expected.checked_mul(4)? {
                return None;
            }
            Some(
                attr.bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .take(expected)
                    .map(|c| read(c))
                    .collect(),
            )
        }
        _ => None,
    }
}

/// Read an integer field using the first matching SDNA name (handles
/// `dna_rename_defs.h` aliases such as `drawing_array_size` / `drawing_array_num`).
fn int_any(v: Value<'_>, names: &[&str]) -> i64 {
    for &name in names {
        if v.field(name).is_some() {
            return v.int(name);
        }
    }
    0
}

fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

fn sanitize_vec2(v: [f32; 2], fallback: [f32; 2]) -> [f32; 2] {
    if v.iter().all(|x| x.is_finite()) {
        v
    } else {
        fallback
    }
}

fn sanitize_vec3(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    if v.iter().all(|x| x.is_finite()) {
        v
    } else {
        fallback
    }
}

fn sanitize_vec4(v: [f32; 4], fallback: [f32; 4]) -> [f32; 4] {
    if v.iter().all(|x| x.is_finite()) {
        v
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_layer(frames: &[(i32, i32, bool)]) -> GpLayer {
        GpLayer {
            old: 1,
            index: 0,
            name: "Lines".into(),
            parent_group: None,
            flag: 0,
            hidden: false,
            visible: true,
            use_lights: false,
            use_masks: true,
            opacity: 1.0,
            blend_mode: GpBlendMode::Regular,
            masks: Vec::new(),
            parent: 0,
            parent_bone: String::new(),
            parent_inv: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            translation: [0.0; 3],
            rotation: [0.0; 3],
            scale: [1.0; 3],
            view_layer_name: String::new(),
            pass_index: 0,
            radius_offset: 0.0,
            tint_color: [0.0; 4],
            frames: frames
                .iter()
                .map(|&(k, d, hold)| {
                    (
                        k,
                        GpFrame {
                            drawing_index: d,
                            flag: if hold { GP_FRAME_IMPLICIT_HOLD } else { 0 },
                            implicit_hold: hold,
                            key_type: 0,
                        },
                    )
                })
                .collect(),
        }
    }

    #[test]
    fn frame_lookup_holds_and_end_frames() {
        // {1: 0, 5: 1, 10: -1 (end), 12: 2}
        let layer = make_layer(&[(1, 0, true), (5, 1, false), (10, -1, false), (12, 2, true)]);
        assert_eq!(layer.drawing_index_at(0), None);
        assert_eq!(layer.drawing_index_at(1), Some(0));
        assert_eq!(layer.drawing_index_at(4), Some(0));
        assert_eq!(layer.drawing_index_at(5), Some(1));
        assert_eq!(layer.drawing_index_at(9), Some(1));
        assert_eq!(layer.drawing_index_at(10), None);
        assert_eq!(layer.drawing_index_at(11), None);
        assert_eq!(layer.drawing_index_at(12), Some(2));
        assert_eq!(layer.drawing_index_at(100), Some(2));
    }
}
