//! DNA, Nature, and IntegrationType constants matching Blender 5.3.0 headers 1:1.

#![allow(dead_code)]

// FreestyleLineSet::flags (DNA_freestyle_types.h)
pub const FREESTYLE_LINESET_FE_NOT: i32 = 1 << 2;
pub const FREESTYLE_LINESET_FE_AND: i32 = 1 << 3;
pub const FREESTYLE_LINESET_GR_NOT: i32 = 1 << 4;
pub const FREESTYLE_LINESET_FM_NOT: i32 = 1 << 5;
pub const FREESTYLE_LINESET_FM_BOTH: i32 = 1 << 6;

// FreestyleLineSet::selection
pub const FREESTYLE_SEL_VISIBILITY: i32 = 1 << 0;
pub const FREESTYLE_SEL_EDGE_TYPES: i32 = 1 << 1;
pub const FREESTYLE_SEL_GROUP: i32 = 1 << 2;
pub const FREESTYLE_SEL_IMAGE_BORDER: i32 = 1 << 3;
pub const FREESTYLE_SEL_FACE_MARK: i32 = 1 << 4;

// FreestyleLineSet::edge_types / exclude_edge_types
pub const FREESTYLE_FE_SILHOUETTE: i32 = 1 << 0;
pub const FREESTYLE_FE_BORDER: i32 = 1 << 1;
pub const FREESTYLE_FE_CREASE: i32 = 1 << 2;
pub const FREESTYLE_FE_RIDGE_VALLEY: i32 = 1 << 3;
pub const FREESTYLE_FE_SUGGESTIVE_CONTOUR: i32 = 1 << 5;
pub const FREESTYLE_FE_MATERIAL_BOUNDARY: i32 = 1 << 6;
pub const FREESTYLE_FE_CONTOUR: i32 = 1 << 7;
pub const FREESTYLE_FE_EXTERNAL_CONTOUR: i32 = 1 << 8;
pub const FREESTYLE_FE_EDGE_MARK: i32 = 1 << 9;

// FreestyleLineSet::qi
pub const FREESTYLE_QI_VISIBLE: i32 = 1;
pub const FREESTYLE_QI_HIDDEN: i32 = 2;
pub const FREESTYLE_QI_RANGE: i32 = 3;

// FreestyleLineStyle::flag (DNA_linestyle_types.h)
pub const LS_SAME_OBJECT: i32 = 1 << 1;
pub const LS_DASHED_LINE: i32 = 1 << 2;
pub const LS_MATERIAL_BOUNDARY: i32 = 1 << 3;
pub const LS_MIN_2D_LENGTH: i32 = 1 << 4;
pub const LS_MAX_2D_LENGTH: i32 = 1 << 5;
pub const LS_NO_CHAINING: i32 = 1 << 6;
pub const LS_MIN_2D_ANGLE: i32 = 1 << 7;
pub const LS_MAX_2D_ANGLE: i32 = 1 << 8;
pub const LS_SPLIT_LENGTH: i32 = 1 << 9;
pub const LS_SPLIT_PATTERN: i32 = 1 << 10;
pub const LS_NO_SORTING: i32 = 1 << 11;
pub const LS_REVERSE_ORDER: i32 = 1 << 12;
pub const LS_CHAIN_COUNT: i32 = 1 << 14;

// FreestyleLineStyle::chaining
pub const LS_CHAINING_PLAIN: i32 = 1;
pub const LS_CHAINING_SKETCHY: i32 = 2;

// FreestyleLineStyle::caps
pub const LS_CAPS_BUTT: i32 = 1;
pub const LS_CAPS_ROUND: i32 = 2;
pub const LS_CAPS_SQUARE: i32 = 3;

// FreestyleLineStyle::thickness_position
pub const LS_THICKNESS_CENTER: i32 = 1;
pub const LS_THICKNESS_INSIDE: i32 = 2;
pub const LS_THICKNESS_OUTSIDE: i32 = 3;
pub const LS_THICKNESS_RELATIVE: i32 = 4;

// FreestyleLineStyle::sort_key
pub const LS_SORT_KEY_DISTANCE_FROM_CAMERA: i32 = 1;
pub const LS_SORT_KEY_2D_LENGTH: i32 = 2;
pub const LS_SORT_KEY_PROJECTED_X: i32 = 3;
pub const LS_SORT_KEY_PROJECTED_Y: i32 = 4;

// FreestyleLineStyle::integration_type (DNA 1-based -> C++ IntegrationType 0-based)
pub const LS_INTEGRATION_MEAN: i32 = 1;
pub const LS_INTEGRATION_MIN: i32 = 2;
pub const LS_INTEGRATION_MAX: i32 = 3;
pub const LS_INTEGRATION_FIRST: i32 = 4;
pub const LS_INTEGRATION_LAST: i32 = 5;

pub fn dna_integration_to_cpp(dna: i32) -> i32 {
    match dna {
        LS_INTEGRATION_MEAN => 0,
        LS_INTEGRATION_MIN => 1,
        LS_INTEGRATION_MAX => 2,
        LS_INTEGRATION_FIRST => 3,
        LS_INTEGRATION_LAST => 4,
        _ => 0,
    }
}

// eLineStyleModifier_Type
pub const LS_MODIFIER_ALONG_STROKE: i32 = 1;
pub const LS_MODIFIER_DISTANCE_FROM_CAMERA: i32 = 2;
pub const LS_MODIFIER_DISTANCE_FROM_OBJECT: i32 = 3;
pub const LS_MODIFIER_MATERIAL: i32 = 4;
pub const LS_MODIFIER_SAMPLING: i32 = 5;
pub const LS_MODIFIER_BEZIER_CURVE: i32 = 6;
pub const LS_MODIFIER_SINUS_DISPLACEMENT: i32 = 7;
pub const LS_MODIFIER_SPATIAL_NOISE: i32 = 8;
pub const LS_MODIFIER_PERLIN_NOISE_1D: i32 = 9;
pub const LS_MODIFIER_PERLIN_NOISE_2D: i32 = 10;
pub const LS_MODIFIER_BACKBONE_STRETCHER: i32 = 11;
pub const LS_MODIFIER_TIP_REMOVER: i32 = 12;
pub const LS_MODIFIER_CALLIGRAPHY: i32 = 13;
pub const LS_MODIFIER_POLYGONIZATION: i32 = 14;
pub const LS_MODIFIER_GUIDING_LINES: i32 = 15;
pub const LS_MODIFIER_BLUEPRINT: i32 = 16;
pub const LS_MODIFIER_2D_OFFSET: i32 = 17;
pub const LS_MODIFIER_2D_TRANSFORM: i32 = 18;
pub const LS_MODIFIER_TANGENT: i32 = 19;
pub const LS_MODIFIER_NOISE: i32 = 20;
pub const LS_MODIFIER_CREASE_ANGLE: i32 = 21;
pub const LS_MODIFIER_SIMPLIFICATION: i32 = 22;
pub const LS_MODIFIER_CURVATURE_3D: i32 = 23;

// Modifier flags
pub const LS_MODIFIER_USE_RAMP: i32 = 1;
pub const LS_MODIFIER_USE_CURVE: i32 = 1;
pub const LS_MODIFIER_INVERT: i32 = 2;
pub const LS_THICKNESS_ASYMMETRIC: i32 = 1;
pub const LS_MODIFIER_SPATIAL_NOISE_SMOOTH: i32 = 1;
pub const LS_MODIFIER_SPATIAL_NOISE_PURERANDOM: i32 = 2;
pub const LS_MODIFIER_BLUEPRINT_CIRCLES: i32 = 1;
pub const LS_MODIFIER_BLUEPRINT_ELLIPSES: i32 = 2;
pub const LS_MODIFIER_BLUEPRINT_SQUARES: i32 = 4;

// 2DTransform pivot
pub const LS_PIVOT_CENTER: i32 = 1;
pub const LS_PIVOT_START: i32 = 2;
pub const LS_PIVOT_END: i32 = 3;
pub const LS_PIVOT_PARAM: i32 = 4;
pub const LS_PIVOT_ABSOLUTE: i32 = 5;

// Scalar blend modes (eLineStyleBlend)
pub const LS_VALUE_BLEND: i32 = 0;
pub const LS_VALUE_ADD: i32 = 1;
pub const LS_VALUE_MULT: i32 = 2;
pub const LS_VALUE_SUB: i32 = 3;
pub const LS_VALUE_DIV: i32 = 4;
pub const LS_VALUE_DIFF: i32 = 5;
pub const LS_VALUE_MIN: i32 = 6;
pub const LS_VALUE_MAX: i32 = 7;

// Material attribute enum (eLineStyleMaterialAttr)
pub const LS_MAT_DIFF: i32 = 1;
pub const LS_MAT_DIFF_R: i32 = 2;
pub const LS_MAT_DIFF_G: i32 = 3;
pub const LS_MAT_DIFF_B: i32 = 4;
pub const LS_MAT_SPEC: i32 = 5;
pub const LS_MAT_SPEC_R: i32 = 6;
pub const LS_MAT_SPEC_G: i32 = 7;
pub const LS_MAT_SPEC_B: i32 = 8;
pub const LS_MAT_SPEC_HARD: i32 = 9;
pub const LS_MAT_ALPHA: i32 = 10;
pub const LS_MAT_LINE: i32 = 11;
pub const LS_MAT_LINE_R: i32 = 12;
pub const LS_MAT_LINE_G: i32 = 13;
pub const LS_MAT_LINE_B: i32 = 14;
pub const LS_MAT_LINE_A: i32 = 15;

// Freestyle::Nature::EdgeNature & VertexNature (Nature.h)
pub const NATURE_SILHOUETTE: u32 = 1 << 0;
pub const NATURE_BORDER: u32 = 1 << 1;
pub const NATURE_CREASE: u32 = 1 << 2;
pub const NATURE_RIDGE: u32 = 1 << 3;
pub const NATURE_VALLEY: u32 = 1 << 4;
pub const NATURE_SUGGESTIVE_CONTOUR: u32 = 1 << 5;
pub const NATURE_MATERIAL_BOUNDARY: u32 = 1 << 6;
pub const NATURE_EDGE_MARK: u32 = 1 << 7;

pub const VERTEX_NATURE_T_VERTEX: u32 = 1 << 3;
pub const VERTEX_NATURE_CUSP: u32 = 1 << 4;

// Priority order used by pySketchyChainSilhouetteIterator (freestyle/chainingiterators.py:51-60)
pub const SILHOUETTE_NATURES: [u32; 8] = [
    NATURE_SILHOUETTE,
    NATURE_BORDER,
    NATURE_CREASE,
    NATURE_MATERIAL_BOUNDARY,
    NATURE_EDGE_MARK,
    NATURE_SUGGESTIVE_CONTOUR,
    NATURE_VALLEY,
    NATURE_RIDGE,
];
