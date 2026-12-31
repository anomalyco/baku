//! Cycles closure nodes: BSDFs, emission, background and shader mixing.

use super::surface::Definition;
use ba_data_abi::blend::{Blend, material::Node};
use ba_data_abi::scene_graph::shader::Value;

// Blender 5.3 DNA_node_types.h enum values.
const GLOSSY_BECKMANN: i16 = 0;
const GLOSSY_GGX: i16 = 2;
const GLOSSY_ASHIKHMIN_SHIRLEY: i16 = 3;
const GLOSSY_MULTI_GGX: i16 = 4;

const SUBSURFACE_BURLEY: i16 = 3;
const SUBSURFACE_RANDOM_WALK_LEGACY: i16 = 4;
const SUBSURFACE_RANDOM_WALK_SKIN: i16 = 5;
const SUBSURFACE_RANDOM_WALK: i16 = 6;

fn principled_distribution(code: i16) -> Option<&'static str> {
    match code {
        GLOSSY_GGX => Some("ggx"),
        GLOSSY_MULTI_GGX => Some("multi_ggx"),
        _ => None,
    }
}

fn glossy_distribution(code: i16) -> Option<&'static str> {
    match code {
        GLOSSY_ASHIKHMIN_SHIRLEY => Some("ashikhmin_shirley"),
        GLOSSY_BECKMANN => Some("beckmann"),
        GLOSSY_GGX => Some("ggx"),
        GLOSSY_MULTI_GGX => Some("multi_ggx"),
        _ => None,
    }
}

fn glass_distribution(code: i16) -> Option<&'static str> {
    match code {
        GLOSSY_BECKMANN => Some("beckmann"),
        GLOSSY_GGX => Some("ggx"),
        GLOSSY_MULTI_GGX => Some("multi_ggx"),
        _ => None,
    }
}

fn refraction_distribution(code: i16) -> Option<&'static str> {
    match code {
        GLOSSY_BECKMANN => Some("beckmann"),
        GLOSSY_GGX => Some("ggx"),
        _ => None,
    }
}

fn subsurface_method(code: i16) -> Option<&'static str> {
    match code {
        SUBSURFACE_BURLEY => Some("burley"),
        SUBSURFACE_RANDOM_WALK => Some("random_walk"),
        SUBSURFACE_RANDOM_WALK_LEGACY => Some("random_walk_legacy"),
        SUBSURFACE_RANDOM_WALK_SKIN => Some("random_walk_skin"),
        _ => None,
    }
}

fn principled(n: &Node) -> Option<Definition> {
    let distribution = principled_distribution(n.custom1)?;
    let method = subsurface_method(n.custom2)?;
    Some(
        Definition::new("principled_bsdf")
            .input("Base Color", "base_color")
            .input("Metallic", "metallic")
            .input("Roughness", "roughness")
            .input("IOR", "ior")
            .input("Alpha", "alpha")
            .input("Thin Wall", "thin_wall")
            .input("Normal", "normal")
            .input("Diffuse Roughness", "diffuse_roughness")
            .input("Subsurface Weight", "subsurface_weight")
            .input("Subsurface Radius", "subsurface_radius")
            .input("Subsurface Scale", "subsurface_scale")
            .input("Subsurface IOR", "subsurface_ior")
            .input("Subsurface Anisotropy", "subsurface_anisotropy")
            .input("Specular IOR Level", "specular_ior_level")
            .input("Specular Tint", "specular_tint")
            .input("Anisotropic", "anisotropic")
            .input("Anisotropic Rotation", "anisotropic_rotation")
            .input("Tangent", "tangent")
            // v1 registry names these two without the _weight suffix.
            .input("Transmission Weight", "transmission")
            .input(
                "Transmission Dispersion Scale",
                "transmission_dispersion_scale",
            )
            .input(
                "Transmission Dispersion Abbe Number",
                "transmission_dispersion_abbe_number",
            )
            .input("Coat Weight", "coat")
            .input("Coat Roughness", "coat_roughness")
            .input("Coat IOR", "coat_ior")
            .input("Coat Tint", "coat_tint")
            .input("Coat Normal", "coat_normal")
            .input("Sheen Weight", "sheen_weight")
            .input("Sheen Roughness", "sheen_roughness")
            .input("Sheen Tint", "sheen_tint")
            .input("Emission Color", "emission_color")
            .input("Emission Strength", "emission_strength")
            .input("Thin Film Thickness", "thin_film_thickness")
            .input("Thin Film IOR", "thin_film_ior")
            .param("distribution", Value::Enum(distribution.to_owned()))
            .param("subsurface_method", Value::Enum(method.to_owned()))
            .out("BSDF", "BSDF"),
    )
}

fn canonical_idname(idname: &str) -> &str {
    match idname {
        // Blender keeps the pre-4.0 Glossy BSDF idname as an alias of the
        // unified anisotropic Glossy node.
        "ShaderNodeBsdfGlossy" => "ShaderNodeBsdfAnisotropic",
        other => other,
    }
}

pub(super) fn describe(_file: &Blend<'_>, n: &Node) -> Option<Definition> {
    match canonical_idname(n.idname.as_str()) {
        "ShaderNodeBsdfPrincipled" => principled(n),
        "ShaderNodeBsdfDiffuse" => Some(
            Definition::new("diffuse_bsdf")
                .input("Color", "color")
                .input("Roughness", "roughness")
                .input("Normal", "normal")
                .out("BSDF", "BSDF"),
        ),
        "ShaderNodeBsdfAnisotropic" => Some(
            Definition::new("glossy_bsdf")
                .input("Color", "color")
                .input("Roughness", "roughness")
                .input("Anisotropy", "anisotropy")
                .input("Rotation", "rotation")
                .input("Normal", "normal")
                .input("Tangent", "tangent")
                .param(
                    "distribution",
                    Value::Enum(glossy_distribution(n.custom1)?.to_owned()),
                )
                .out("BSDF", "BSDF"),
        ),
        "ShaderNodeBsdfRefraction" => Some(
            Definition::new("refraction_bsdf")
                .input("Color", "color")
                .input("Roughness", "roughness")
                .input("IOR", "IOR")
                .input("Normal", "normal")
                .param(
                    "distribution",
                    Value::Enum(refraction_distribution(n.custom1)?.to_owned()),
                )
                .out("BSDF", "BSDF"),
        ),
        "ShaderNodeBsdfGlass" => Some(
            Definition::new("glass_bsdf")
                .input("Color", "color")
                .input("Roughness", "roughness")
                .input("Anisotropy", "anisotropy")
                .input("Rotation", "rotation")
                .input("IOR", "IOR")
                .input("Normal", "normal")
                .input("Tangent", "tangent")
                .input("Thin Film Thickness", "thin_film_thickness")
                .input("Thin Film IOR", "thin_film_ior")
                .param(
                    "distribution",
                    Value::Enum(glass_distribution(n.custom1)?.to_owned()),
                )
                .out("BSDF", "BSDF"),
        ),
        "ShaderNodeBsdfTranslucent" => Some(
            Definition::new("translucent_bsdf")
                .input("Color", "color")
                .input("Normal", "normal")
                .out("BSDF", "BSDF"),
        ),
        "ShaderNodeBsdfTransparent" => Some(
            Definition::new("transparent_bsdf")
                .input("Color", "color")
                .out("BSDF", "BSDF"),
        ),
        "ShaderNodeSubsurfaceScattering" => Some(
            Definition::new("subsurface_scattering")
                .input("Color", "color")
                .input("Scale", "scale")
                .input("Radius", "radius")
                .input("IOR", "subsurface_ior")
                .input("Roughness", "subsurface_roughness")
                .input("Anisotropy", "subsurface_anisotropy")
                .input("Normal", "normal")
                .param(
                    "method",
                    Value::Enum(
                        subsurface_method(n.custom1)
                            .unwrap_or("random_walk")
                            .to_owned(),
                    ),
                )
                .out("BSSRDF", "BSSRDF"),
        ),
        "ShaderNodeBsdfToon" => {
            let component = match n.custom1 {
                0 => "diffuse",
                1 => "glossy",
                _ => return None,
            };
            Some(
                Definition::new("toon_bsdf")
                    .input("Color", "color")
                    .input("Size", "size")
                    .input("Smooth", "smooth")
                    .input("Normal", "normal")
                    .param("component", Value::Enum(component.to_owned()))
                    .out("BSDF", "BSDF"),
            )
        }
        "ShaderNodeBsdfSheen" => {
            let distribution = match n.custom1 {
                0 => "ashikhmin",
                1 => "microfiber",
                _ => return None,
            };
            Some(
                Definition::new("sheen_bsdf")
                    .input("Color", "color")
                    .input("Roughness", "roughness")
                    .input("Normal", "normal")
                    .param("distribution", Value::Enum(distribution.to_owned()))
                    .out("BSDF", "BSDF"),
            )
        }
        "ShaderNodeBsdfMetallic" => {
            let distribution = match n.custom1 {
                GLOSSY_BECKMANN => "beckmann",
                GLOSSY_GGX => "ggx",
                GLOSSY_MULTI_GGX => "multi_ggx",
                _ => return None,
            };
            let fresnel_type = match n.custom2 {
                0 => "physical_conductor",
                1 => "f82",
                _ => "f82",
            };
            Some(
                Definition::new("metallic_bsdf")
                    .input("Base Color", "color")
                    .input("Edge Tint", "edge_tint")
                    .input("IOR", "ior")
                    .input("Extinction", "k")
                    .input("Roughness", "roughness")
                    .input("Anisotropy", "anisotropy")
                    .input("Rotation", "rotation")
                    .input("Normal", "normal")
                    .input("Tangent", "tangent")
                    .input("Thin Film Thickness", "thin_film_thickness")
                    .input("Thin Film IOR", "thin_film_ior")
                    .param("distribution", Value::Enum(distribution.to_owned()))
                    .param("fresnel_type", Value::Enum(fresnel_type.to_owned()))
                    .out("BSDF", "BSDF"),
            )
        }
        "ShaderNodeHoldout" => Some(Definition::new("holdout").out("Holdout", "holdout")),
        "ShaderNodeEmission" => Some(
            Definition::new("emission")
                .input("Color", "color")
                .input("Strength", "strength")
                .out("Emission", "emission"),
        ),
        "ShaderNodeBackground" => Some(
            Definition::new("background_shader")
                .input("Color", "color")
                .input("Strength", "strength")
                .out("Background", "background"),
        ),
        "ShaderNodeMixShader" => Some(
            Definition::new("mix_closure")
                .at(0, "fac")
                .at(1, "closure1")
                .at(2, "closure2")
                .output_at(0, "closure"),
        ),
        "ShaderNodeAddShader" => Some(
            Definition::new("add_closure")
                .at(0, "closure1")
                .at(1, "closure2")
                .output_at(0, "closure"),
        ),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_glossy_idname_is_an_anisotropic_alias() {
        assert_eq!(
            canonical_idname("ShaderNodeBsdfGlossy"),
            "ShaderNodeBsdfAnisotropic"
        );
        assert_eq!(
            canonical_idname("ShaderNodeBsdfAnisotropic"),
            "ShaderNodeBsdfAnisotropic"
        );
        assert_eq!(glossy_distribution(0), Some("beckmann"));
        assert_eq!(glossy_distribution(1), None);
        assert_eq!(glossy_distribution(2), Some("ggx"));
        assert_eq!(glossy_distribution(4), Some("multi_ggx"));
        assert_eq!(glass_distribution(1), None);
        assert_eq!(glass_distribution(2), Some("ggx"));
        assert_eq!(refraction_distribution(1), None);
        assert_eq!(refraction_distribution(2), Some("ggx"));
    }
}
