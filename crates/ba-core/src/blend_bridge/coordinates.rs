//! Coordinates, normals, vectors and context input nodes.

use super::surface::Definition;
use ba_blend::{Blend, material::Node};
use ba_scene_graph::shader::Value;

pub(super) fn describe(file: &Blend<'_>, n: &Node) -> Option<Definition> {
    match n.idname.as_str() {
        "ShaderNodeAttribute" => {
            let storage = file.get(n.old)?.follow("storage")?;
            let name = storage.string("name");
            if storage.int("type") != 0 || name.is_empty() {
                return None;
            }
            Some(
                Definition::new("attribute")
                    .param("attribute", Value::Str(name.to_owned()))
                    .out("Color", "color")
                    .out("Alpha", "alpha")
                    .out("Vector", "vector")
                    .out("Fac", "fac"),
            )
        }
        "ShaderNodeAmbientOcclusion" => Some(
            Definition::new("ambient_occlusion")
                .input("Color", "color")
                .input("Distance", "distance")
                .input("Normal", "normal")
                .param("samples", Value::I32(i32::from(n.custom1).clamp(1, 128)))
                .param("inside", Value::Bool(n.custom2 & 1 != 0))
                .param("only_local", Value::Bool(n.custom2 & 2 != 0))
                .out("Color", "color")
                .out("AO", "ao"),
        ),
        "ShaderNodeBevel" => Some(
            Definition::new("bevel")
                .input("Radius", "radius")
                .input("Normal", "normal")
                .param("samples", Value::I32(i32::from(n.custom1).clamp(1, 128)))
                .out("Normal", "bevel"),
        ),
        "ShaderNodeMapping" => {
            let mapping_type = n
                .mapping()
                .map_or(i32::from(n.custom1), |mapping| mapping.mapping_type);
            let mapping_type = match mapping_type {
                0 => "point",
                1 => "texture",
                2 => "vector",
                3 => "normal",
                _ => return None,
            };
            Some(
                Definition::new("mapping")
                    .input("Vector", "vector")
                    .input("Location", "location")
                    .input("Rotation", "rotation")
                    .input("Scale", "scale")
                    .param("mapping_type", Value::Enum(mapping_type.to_owned()))
                    .out("Vector", "vector"),
            )
        }
        "ShaderNodeTexCoord" => Some(
            Definition::new("texture_coordinate")
                .param("from_dupli", Value::Bool(n.custom1 != 0))
                .out("Generated", "generated")
                .out("Normal", "normal")
                .out("UV", "UV")
                .out("Object", "object")
                .out("Camera", "camera")
                .out("Window", "window")
                .out("Reflection", "reflection"),
        ),
        "ShaderNodeUVMap" => Some(
            // Only the active UV layer is represented by texture_coordinate.UV.
            Definition::new("texture_coordinate")
                .param("from_dupli", Value::Bool(n.custom1 != 0))
                .out("UV", "UV"),
        ),
        "ShaderNodeNormalMap" => {
            let storage = file.get(n.old).and_then(|value| value.follow("storage"));
            let field = |name: &str, default: i64| match storage {
                Some(value) => value.field(name).map_or(default, |field| field.int("")),
                None => default,
            };
            let space = match field("space", 0) {
                0 => "tangent",
                1 => "object",
                2 => "world",
                3 => "blender_object",
                4 => "blender_world",
                _ => return None,
            };
            let convention = match field("convention", 0) {
                0 => "opengl",
                1 => "directx",
                _ => return None,
            };
            let base = match field("base", 1) {
                0 => "original",
                1 => "displaced",
                _ => return None,
            };
            Some(
                Definition::new("normal_map")
                    .input("Strength", "strength")
                    .input("Color", "color")
                    .param("space", Value::Enum(space.to_owned()))
                    .param("convention", Value::Enum(convention.to_owned()))
                    .param("base", Value::Enum(base.to_owned()))
                    .out("Normal", "normal"),
            )
        }
        "ShaderNodeBump" => {
            let invert = n.bump().map(|bump| bump.invert).unwrap_or(n.custom1 != 0);
            Some(
                Definition::new("bump")
                    .input("Strength", "strength")
                    .input("Distance", "distance")
                    .input("Filter Width", "filter_width")
                    .input("Height", "height")
                    .input("Normal", "normal")
                    .param("invert", Value::Bool(invert))
                    .out("Normal", "normal"),
            )
        }
        "ShaderNodeFresnel" => Some(
            Definition::new("fresnel")
                .input("IOR", "IOR")
                .out("Fac", "fac"),
        ),
        "ShaderNodeLayerWeight" => Some(
            Definition::new("layer_weight")
                .input("Blend", "blend")
                .out("Fresnel", "fresnel")
                .out("Facing", "facing"),
        ),
        "ShaderNodeNewGeometry" => Some(
            Definition::new("geometry")
                .out("Position", "position")
                .out("Normal", "normal")
                .out("Tangent", "tangent")
                .out("True Normal", "true_normal")
                .out("Incoming", "incoming")
                .out("Parametric", "parametric")
                .out("Backfacing", "backfacing"),
        ),
        "ShaderNodeLightPath" => Some(
            Definition::new("light_path")
                .out("Is Camera Ray", "is_camera_ray")
                .out("Is Shadow Ray", "is_shadow_ray")
                .out("Is Diffuse Ray", "is_diffuse_ray")
                .out("Is Glossy Ray", "is_glossy_ray")
                .out("Is Singular Ray", "is_singular_ray")
                .out("Is Reflection Ray", "is_reflection_ray")
                .out("Is Transmission Ray", "is_transmission_ray")
                .out("Is Volume Scatter Ray", "is_volume_scatter_ray")
                .out("Ray Length", "ray_length")
                .out("Ray Depth", "ray_depth")
                .out("Diffuse Depth", "diffuse_depth")
                .out("Glossy Depth", "glossy_depth")
                .out("Transparent Depth", "transparent_depth")
                .out("Transmission Depth", "transmission_depth")
                .out("Portal Depth", "portal_depth"),
        ),
        "ShaderNodeCameraData" => Some(
            Definition::new("camera_info")
                .out("View Vector", "view_vector")
                .out("View Z Depth", "view_z_depth")
                .out("View Distance", "view_distance"),
        ),
        "ShaderNodeHairInfo" => Some(
            Definition::new("hair_info")
                .out("Is Strand", "is_strand")
                .out("Intercept", "intercept")
                .out("Length", "length")
                .out("Thickness", "thickness")
                .out("Tangent Normal", "tangent_normal")
                .out("Random", "random"),
        ),
        "ShaderNodeObjectInfo" => Some(
            Definition::new("object_info")
                .out("Location", "location")
                .out("Color", "color")
                .out("Alpha", "alpha")
                .out("Object Index", "object_index")
                .out("Material Index", "material_index")
                .out("Random", "random"),
        ),
        "ShaderNodeParticleInfo" => Some(
            Definition::new("particle_info")
                .out("Age", "age")
                .out("Angular Velocity", "angular_velocity")
                .out("Index", "index")
                .out("Lifetime", "lifetime")
                .out("Location", "location")
                .out("Random", "random")
                .out("Size", "size")
                .out("Velocity", "velocity"),
        ),
        "ShaderNodeDisplacement" => {
            let space = if n.custom1 == 1 { "object" } else { "world" };
            Some(
                Definition::new("displacement")
                    .input("Height", "height")
                    .input("Midlevel", "midlevel")
                    .input("Scale", "scale")
                    .input("Normal", "normal")
                    .param("space", Value::Enum(space.into()))
                    .out("Displacement", "displacement"),
            )
        }
        "ShaderNodeVectorDisplacement" => {
            let space = match n.custom1 {
                0 => "tangent",
                1 => "object",
                2 => "world",
                _ => return None,
            };
            Some(
                Definition::new("vector_displacement")
                    .input("Vector", "vector")
                    .input("Midlevel", "midlevel")
                    .input("Scale", "scale")
                    .param("space", Value::Enum(space.into()))
                    .out("Displacement", "displacement"),
            )
        }
        "ShaderNodeNormal" => {
            let direction = n
                .output("Normal")
                .map(|socket| socket.vector())
                .unwrap_or([0., 0., 1.]);
            Some(
                Definition::new("normal")
                    .param("direction", Value::F3(direction))
                    .input("Normal", "normal")
                    .out("Dot", "dot")
                    .out("Normal", "normal"),
            )
        }
        _ => None,
    }
}
