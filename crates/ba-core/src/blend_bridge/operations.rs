//! Value and color operations: mix, math, map range, channel splits and combines.

use super::surface::Definition;
use ba_blend::{
    Blend,
    material::{Node, SOCK_FLOAT, SOCK_RGBA, SOCK_VECTOR},
};
use ba_scene_graph::shader::Value;

// Blender's eCustomDataType value stored in NodeMapRange::data_type.
const CD_PROP_FLOAT3: i64 = 48;

fn blend_type(value: i32) -> Option<&'static str> {
    Some(match value {
        0 => "mix",
        1 => "add",
        2 => "multiply",
        3 => "subtract",
        4 => "screen",
        5 => "divide",
        6 => "difference",
        7 => "darken",
        8 => "lighten",
        9 => "overlay",
        10 => "dodge",
        11 => "burn",
        12 => "hue",
        13 => "saturation",
        14 => "value",
        15 => "color",
        16 => "soft_light",
        17 => "linear_light",
        18 => "exclusion",
        _ => return None,
    })
}

fn math_type(value: i32) -> Option<&'static str> {
    Some(match value {
        0 => "add",
        1 => "subtract",
        2 => "multiply",
        3 => "divide",
        4 => "sine",
        5 => "cosine",
        6 => "tangent",
        7 => "arcsine",
        8 => "arccosine",
        9 => "arctangent",
        10 => "power",
        11 => "logarithm",
        12 => "minimum",
        13 => "maximum",
        14 => "round",
        15 => "less_than",
        16 => "greater_than",
        17 => "modulo",
        18 => "absolute",
        19 => "arctan2",
        20 => "floor",
        21 => "ceil",
        22 => "fraction",
        23 => "sqrt",
        24 => "inversesqrt",
        25 => "sign",
        26 => "exponent",
        27 => "radians",
        28 => "degrees",
        29 => "sinh",
        30 => "cosh",
        31 => "tanh",
        32 => "trunc",
        33 => "snap",
        34 => "wrap",
        35 => "compare",
        36 => "multiply_add",
        37 => "pingpong",
        38 => "smoothmin",
        39 => "smoothmax",
        40 => "floored_modulo",
        _ => return None,
    })
}

fn vector_math_type(value: i32) -> Option<&'static str> {
    Some(match value {
        0 => "add",
        1 => "subtract",
        2 => "multiply",
        3 => "divide",
        4 => "cross_product",
        5 => "project",
        6 => "reflect",
        7 => "dot_product",
        8 => "distance",
        9 => "length",
        10 => "scale",
        11 => "normalize",
        12 => "snap",
        13 => "floor",
        14 => "ceil",
        15 => "modulo",
        16 => "fraction",
        17 => "absolute",
        18 => "minimum",
        19 => "maximum",
        20 => "wrap",
        21 => "sine",
        22 => "cosine",
        23 => "tangent",
        24 => "refract",
        25 => "faceforward",
        26 => "multiply_add",
        27 => "power",
        28 => "sign",
        29 => "round",
        _ => return None,
    })
}

fn range_type(value: i64) -> Option<&'static str> {
    Some(match value {
        0 => "linear",
        1 => "stepped",
        2 => "smoothstep",
        3 => "smootherstep",
        _ => return None,
    })
}

fn color_type(value: i64) -> Option<&'static str> {
    Some(match value {
        0 => "rgb",
        1 => "hsv",
        2 => "hsl",
        _ => return None,
    })
}

fn mix(n: &Node) -> Option<Definition> {
    let data = n.mix()?;
    if n.idname == "ShaderNodeMixRGB" {
        let mix_type = blend_type(data.blend_type)?;
        return Some(
            Definition::new("mix")
                .at(0, "fac")
                .at(1, "color1")
                .at(2, "color2")
                .param("mix_type", Value::Enum(mix_type.to_owned()))
                .param("use_clamp", Value::Bool(data.clamp_result))
                .output_at(0, "color"),
        );
    }
    match data.data_type {
        SOCK_FLOAT => Some(
            Definition::new("mix_float")
                .at(0, "fac")
                .at(2, "a")
                .at(3, "b")
                .param("use_clamp", Value::Bool(data.clamp_factor))
                .output_at(0, "result"),
        ),
        SOCK_VECTOR if data.factor_mode == 0 => Some(
            Definition::new("mix_vector")
                .at(0, "fac")
                .at(4, "a")
                .at(5, "b")
                .param("use_clamp", Value::Bool(data.clamp_factor))
                .output_at(1, "result"),
        ),
        SOCK_VECTOR => Some(
            Definition::new("mix_vector_non_uniform")
                .at(1, "fac")
                .at(4, "a")
                .at(5, "b")
                .param("use_clamp", Value::Bool(data.clamp_factor))
                .output_at(1, "result"),
        ),
        SOCK_RGBA => {
            let blend = blend_type(data.blend_type)?;
            Some(
                Definition::new("mix_color")
                    .at(0, "fac")
                    .at(6, "a")
                    .at(7, "b")
                    .param("blend_type", Value::Enum(blend.to_owned()))
                    .param("use_clamp", Value::Bool(data.clamp_factor))
                    .param("use_clamp_result", Value::Bool(data.clamp_result))
                    .output_at(2, "result"),
            )
        }
        _ => None,
    }
}

fn math(n: &Node) -> Option<Definition> {
    let operation = math_type(i32::from(n.custom1))?;
    Some(
        Definition::new("math")
            .at(0, "value1")
            .at(1, "value2")
            .at(2, "value3")
            .param("math_type", Value::Enum(operation.to_owned()))
            .param("use_clamp", Value::Bool(n.custom2 != 0))
            .output_at(0, "value"),
    )
}

fn vector_math(n: &Node) -> Option<Definition> {
    let operation = vector_math_type(i32::from(n.custom1))?;
    Some(
        Definition::new("vector_math")
            .at(0, "vector1")
            .at(1, "vector2")
            .at(2, "vector3")
            .at(3, "scale")
            .param("math_type", Value::Enum(operation.to_owned()))
            .output_at(0, "vector")
            .output_at(1, "value"),
    )
}

fn map_range(file: &Blend<'_>, n: &Node) -> Option<Definition> {
    let storage = file.get(n.old).and_then(|value| value.follow("storage"));
    let field = |name: &str, default: i64| match storage {
        Some(value) => value.field(name).map_or(default, |field| field.int("")),
        None => default,
    };
    let range = range_type(field("interpolation_type", 0))?;
    // NodeMapRange::init defaults clamp to true; Cycles defaults its socket to
    // false, so supply the Blender default when storage is absent.
    let clamp = field("clamp", 1) != 0;
    if field("data_type", 0) == CD_PROP_FLOAT3 {
        Some(
            Definition::new("vector_map_range")
                .at(6, "vector")
                .at(7, "from_min")
                .at(8, "from_max")
                .at(9, "to_min")
                .at(10, "to_max")
                .at(11, "steps")
                .param("range_type", Value::Enum(range.to_owned()))
                .param("use_clamp", Value::Bool(clamp))
                .output_at(1, "vector"),
        )
    } else {
        Some(
            Definition::new("map_range")
                .at(0, "value")
                .at(1, "from_min")
                .at(2, "from_max")
                .at(3, "to_min")
                .at(4, "to_max")
                .at(5, "steps")
                .param("range_type", Value::Enum(range.to_owned()))
                .param("clamp", Value::Bool(clamp))
                .output_at(0, "result"),
        )
    }
}

fn combine_color(file: &Blend<'_>, n: &Node) -> Option<Definition> {
    let storage = file.get(n.old).and_then(|value| value.follow("storage"));
    let mode = storage.map_or(0, |value| value.int("mode"));
    let color_type = color_type(mode)?;
    Some(
        Definition::new("combine_color")
            .at(0, "r")
            .at(1, "g")
            .at(2, "b")
            .param("color_type", Value::Enum(color_type.to_owned()))
            .output_at(0, "color"),
    )
}

fn separate_color(file: &Blend<'_>, n: &Node) -> Option<Definition> {
    let storage = file.get(n.old).and_then(|value| value.follow("storage"));
    let mode = storage.map_or(0, |value| value.int("mode"));
    let color_type = color_type(mode)?;
    Some(
        Definition::new("separate_color")
            .at(0, "color")
            .param("color_type", Value::Enum(color_type.to_owned()))
            .output_at(0, "r")
            .output_at(1, "g")
            .output_at(2, "b"),
    )
}

fn canonical_idname(idname: &str) -> &str {
    match idname {
        "ShaderNodeCombineRGB" => "ShaderNodeCombineColor",
        "ShaderNodeSeparateRGB" => "ShaderNodeSeparateColor",
        other => other,
    }
}

pub(super) fn describe(file: &Blend<'_>, n: &Node) -> Option<Definition> {
    match canonical_idname(n.idname.as_str()) {
        "ShaderNodeMix" | "ShaderNodeMixRGB" => mix(n),
        "ShaderNodeMath" => math(n),
        "ShaderNodeVectorMath" => vector_math(n),
        "ShaderNodeMapRange" => map_range(file, n),
        "ShaderNodeCombineXYZ" => Some(
            Definition::new("combine_xyz")
                .at(0, "x")
                .at(1, "y")
                .at(2, "z")
                .output_at(0, "vector"),
        ),
        "ShaderNodeSeparateXYZ" => Some(
            Definition::new("separate_xyz")
                .at(0, "vector")
                .output_at(0, "x")
                .output_at(1, "y")
                .output_at(2, "z"),
        ),
        "ShaderNodeLightFalloff" => Some(
            Definition::new("light_falloff")
                .at(0, "strength")
                .at(1, "smooth")
                .output_at(0, "quadratic")
                .output_at(1, "linear")
                .output_at(2, "constant"),
        ),
        "ShaderNodeBrightContrast" => Some(
            Definition::new("brightness_contrast")
                .at(0, "color")
                .at(1, "bright")
                .at(2, "contrast")
                .output_at(0, "color"),
        ),
        "ShaderNodeHueSaturation" => Some(
            Definition::new("hsv")
                .at(0, "hue")
                .at(1, "saturation")
                .at(2, "value")
                .at(3, "fac")
                .at(4, "color")
                .output_at(0, "color"),
        ),
        "ShaderNodeCombineColor" => combine_color(file, n),
        "ShaderNodeSeparateColor" => separate_color(file, n),
        "ShaderNodeGamma" => Some(
            Definition::new("gamma")
                .at(0, "color")
                .at(1, "gamma")
                .output_at(0, "color"),
        ),
        // Invert is mix(color, white, fac) with the legacy difference blend.
        "ShaderNodeInvert" => Some(
            Definition::new("mix")
                .at(0, "fac")
                .at(1, "color1")
                .param("color2", Value::F3([1.; 3]))
                .param("mix_type", Value::Enum("difference".into()))
                .param("use_clamp", Value::Bool(false))
                .output_at(0, "color"),
        ),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_rgb_and_color_nodes_share_definitions() {
        assert_eq!(
            canonical_idname("ShaderNodeCombineRGB"),
            "ShaderNodeCombineColor"
        );
        assert_eq!(
            canonical_idname("ShaderNodeSeparateRGB"),
            "ShaderNodeSeparateColor"
        );
        assert_eq!(canonical_idname("ShaderNodeGamma"), "ShaderNodeGamma");
        assert_eq!(range_type(0), Some("linear"));
        assert_eq!(range_type(3), Some("smootherstep"));
        assert_eq!(color_type(0), Some("rgb"));
        assert_eq!(blend_type(6), Some("difference"));
    }
}
