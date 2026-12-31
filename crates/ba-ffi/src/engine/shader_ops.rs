//! Material, shader node tree, texture mapping and image operations on the
//! direct NativeEngine-backed scene.

use super::{EngineCtx, read_id_name, shim_err};
use crate::{Result, invalid, resolve_host_path};
use ba_core::dom::{
    BA_ERR_NOT_FOUND, Handle, Kind, NativeEngine, StorageField,
    media::{ImagePixels, decode_image_pixels, encode_image_pixels},
};
use ba_data_abi::scene_graph::shader::Value as GraphValue;
use serde_json::{Value as JsonValue, json};
use std::collections::{HashMap, HashSet};
use std::path::Path;

const BA_MAT_METALLIC: u32 = 0;
const BA_MAT_ROUGHNESS: u32 = 1;
const BA_MAT_IOR: u32 = 2;
const BA_MAT_ALPHA: u32 = 3;
const BA_MAT_SUBSURFACE: u32 = 4;
const BA_MAT_SUBSURFACE_SCALE: u32 = 5;
const BA_MAT_SPECULAR: u32 = 6;
const BA_MAT_ANISOTROPIC: u32 = 7;
const BA_MAT_TRANSMISSION: u32 = 8;
const BA_MAT_COAT: u32 = 9;
const BA_MAT_COAT_ROUGHNESS: u32 = 10;
const BA_MAT_COAT_IOR: u32 = 11;
const BA_MAT_SHEEN: u32 = 12;
const BA_MAT_SHEEN_ROUGHNESS: u32 = 13;
const BA_MAT_EMISSION_STRENGTH: u32 = 14;
const BA_MAT_THIN_FILM_THICKNESS: u32 = 15;
const BA_MAT_THIN_FILM_IOR: u32 = 16;
const BA_MAT_DIFFUSE_ROUGHNESS: u32 = 17;

const BA_MAT_BASE_COLOR: u32 = 100;
const BA_MAT_EMISSION_COLOR: u32 = 101;
const BA_MAT_SPECULAR_TINT: u32 = 102;
const BA_MAT_COAT_TINT: u32 = 103;
const BA_MAT_SHEEN_TINT: u32 = 104;
const BA_MAT_SUBSURFACE_RADIUS: u32 = 105;

#[derive(Clone, Copy, Debug)]
enum Def {
    None,
    F(f32),
    B(bool),
    V([f32; 3]),
    C([f32; 4]),
    S(&'static str),
}

fn add_socket_default(engine: &mut NativeEngine, socket: Handle, def: Def) -> Result<()> {
    match def {
        Def::None => Ok(()),
        Def::F(value) => engine.set_socket_float(socket, value).map_err(shim_err),
        Def::B(value) => engine.set_socket_bool(socket, value).map_err(shim_err),
        Def::V(value) => engine.set_socket_vector(socket, value).map_err(shim_err),
        Def::C(value) => engine.set_socket_color(socket, value).map_err(shim_err),
        Def::S(value) if !value.is_empty() => {
            engine.set_socket_string(socket, value).map_err(shim_err)
        }
        Def::S(_) => Ok(()),
    }
}

fn add_input(
    engine: &mut NativeEngine,
    node: Handle,
    idname: &str,
    identifier: &str,
    name: &str,
    def: Def,
) -> Result<Handle> {
    let socket = engine
        .create_input_socket(node, idname, identifier, name)
        .map_err(shim_err)?;
    add_socket_default(engine, socket, def)?;
    Ok(socket)
}

fn add_output(
    engine: &mut NativeEngine,
    node: Handle,
    idname: &str,
    identifier: &str,
    name: &str,
    def: Def,
) -> Result<Handle> {
    let socket = engine
        .create_output_socket(node, idname, identifier, name)
        .map_err(shim_err)?;
    add_socket_default(engine, socket, def)?;
    Ok(socket)
}

fn add_storage(
    engine: &mut NativeEngine,
    node: Handle,
    ty: &str,
    fields: &[StorageField<'_>],
) -> Result<()> {
    if engine.document().dna().find(ty).is_some() {
        engine
            .create_node_storage(node, ty, fields)
            .map_err(shim_err)?;
    }
    Ok(())
}

fn display_name(idname: &str) -> String {
    match idname {
        "ShaderNodeBsdfPrincipled" => "Principled BSDF".into(),
        "ShaderNodeBsdfDiffuse" => "Diffuse BSDF".into(),
        "ShaderNodeBsdfAnisotropic" => "Glossy BSDF".into(),
        "ShaderNodeBsdfGlossy" => "Glossy BSDF".into(),
        "ShaderNodeBsdfGlass" => "Glass BSDF".into(),
        "ShaderNodeBsdfRefraction" => "Refraction BSDF".into(),
        "ShaderNodeBsdfTranslucent" => "Translucent BSDF".into(),
        "ShaderNodeBsdfTransparent" => "Transparent BSDF".into(),
        "ShaderNodeSubsurfaceScattering" => "Subsurface Scattering".into(),
        "ShaderNodeBsdfToon" => "Toon BSDF".into(),
        "ShaderNodeBsdfSheen" => "Sheen BSDF".into(),
        "ShaderNodeBsdfMetallic" => "Metallic BSDF".into(),
        "ShaderNodeBsdfHair" => "Hair BSDF".into(),
        "ShaderNodeBsdfHairPrincipled" => "Principled Hair BSDF".into(),
        "ShaderNodeEmission" => "Emission".into(),
        "ShaderNodeBackground" => "Background".into(),
        "ShaderNodeMixShader" => "Mix Shader".into(),
        "ShaderNodeAddShader" => "Add Shader".into(),
        "ShaderNodeHoldout" => "Holdout".into(),
        "ShaderNodeVolumeScatter" => "Volume Scatter".into(),
        "ShaderNodeVolumeAbsorption" => "Volume Absorption".into(),
        "ShaderNodeVolumePrincipled" => "Principled Volume".into(),
        "ShaderNodeVolumeCoefficients" => "Volume Coefficients".into(),
        "ShaderNodeTexNoise" => "Noise Texture".into(),
        "ShaderNodeTexVoronoi" => "Voronoi Texture".into(),
        "ShaderNodeTexWave" => "Wave Texture".into(),
        "ShaderNodeTexBrick" => "Brick Texture".into(),
        "ShaderNodeTexChecker" => "Checker Texture".into(),
        "ShaderNodeTexGradient" => "Gradient Texture".into(),
        "ShaderNodeTexWhiteNoise" => "White Noise Texture".into(),
        "ShaderNodeTexGabor" => "Gabor Texture".into(),
        "ShaderNodeTexMagic" => "Magic Texture".into(),
        "ShaderNodeTexImage" => "Image Texture".into(),
        "ShaderNodeTexEnvironment" => "Environment Texture".into(),
        "ShaderNodeTexSky" => "Sky Texture".into(),
        "ShaderNodeTexIES" => "IES Texture".into(),
        "ShaderNodeValToRGB" => "Color Ramp".into(),
        "ShaderNodeRGBCurve" => "RGB Curves".into(),
        "ShaderNodeVectorCurve" => "Vector Curves".into(),
        "ShaderNodeFloatCurve" => "Float Curve".into(),
        "ShaderNodeAmbientOcclusion" => "Ambient Occlusion".into(),
        "ShaderNodeBevel" => "Bevel".into(),
        "ShaderNodeTexCoord" => "Texture Coordinate".into(),
        "ShaderNodeUVMap" => "UV Map".into(),
        "ShaderNodeVertexColor" => "Color Attribute".into(),
        "ShaderNodeAttribute" => "Attribute".into(),
        "ShaderNodeMapping" => "Mapping".into(),
        "ShaderNodeMath" => "Math".into(),
        "ShaderNodeVectorMath" => "Vector Math".into(),
        "ShaderNodeMix" => "Mix".into(),
        "ShaderNodeMixRGB" => "Mix".into(),
        "ShaderNodeMapRange" => "Map Range".into(),
        "ShaderNodeClamp" => "Clamp".into(),
        "ShaderNodeCombineXYZ" => "Combine XYZ".into(),
        "ShaderNodeSeparateXYZ" => "Separate XYZ".into(),
        "ShaderNodeCombineColor" => "Combine Color".into(),
        "ShaderNodeSeparateColor" => "Separate Color".into(),
        "ShaderNodeHueSaturation" => "Hue/Saturation/Value".into(),
        "ShaderNodeBrightContrast" => "Brightness/Contrast".into(),
        "ShaderNodeGamma" => "Gamma".into(),
        "ShaderNodeInvert" => "Invert".into(),
        "ShaderNodeLightFalloff" => "Light Falloff".into(),
        "ShaderNodeFresnel" => "Fresnel".into(),
        "ShaderNodeLayerWeight" => "Layer Weight".into(),
        "ShaderNodeBump" => "Bump".into(),
        "ShaderNodeNormalMap" => "Normal Map".into(),
        "ShaderNodeNormal" => "Normal".into(),
        "ShaderNodeDisplacement" => "Displacement".into(),
        "ShaderNodeVectorDisplacement" => "Vector Displacement".into(),
        "ShaderNodeNewGeometry" | "ShaderNodeGeometry" => "Geometry".into(),
        "ShaderNodeLightPath" => "Light Path".into(),
        "ShaderNodeCameraData" => "Camera Data".into(),
        "ShaderNodeHairInfo" => "Hair Info".into(),
        "ShaderNodeObjectInfo" => "Object Info".into(),
        "ShaderNodeParticleInfo" => "Particle Info".into(),
        "ShaderNodePointInfo" => "Point Info".into(),
        "ShaderNodeWireframe" => "Wireframe".into(),
        "ShaderNodeBlackbody" => "Blackbody".into(),
        "ShaderNodeWavelength" => "Wavelength".into(),
        "ShaderNodeRGBToBW" => "RGB to BW".into(),
        "ShaderNodeRGB" => "RGB".into(),
        "ShaderNodeValue" => "Value".into(),
        "ShaderNodeVectorRotate" => "Vector Rotate".into(),
        "ShaderNodeVectorTransform" => "Vector Transform".into(),
        "ShaderNodeSceneTime" => "Scene Time".into(),
        "ShaderNodeOutputMaterial" => "Material Output".into(),
        "ShaderNodeOutputWorld" => "World Output".into(),
        other => other.strip_prefix("ShaderNode").unwrap_or(other).to_owned(),
    }
}

fn create_principled_sockets(engine: &mut NativeEngine, node: Handle) -> Result<()> {
    add_input(
        engine,
        node,
        "NodeSocketColor",
        "Base Color",
        "Base Color",
        Def::C([0.8, 0.8, 0.8, 1.0]),
    )?;
    for (name, value) in [("Metallic", 0.0f32), ("Roughness", 0.5)] {
        add_input(
            engine,
            node,
            "NodeSocketFloatFactor",
            name,
            name,
            Def::F(value),
        )?;
    }
    add_input(engine, node, "NodeSocketFloat", "IOR", "IOR", Def::F(1.5))?;
    add_input(
        engine,
        node,
        "NodeSocketFloatFactor",
        "Alpha",
        "Alpha",
        Def::F(1.0),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketBool",
        "Thin Wall",
        "Thin Wall",
        Def::B(false),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketVector",
        "Normal",
        "Normal",
        Def::V([0.0; 3]),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloat",
        "Weight",
        "Weight",
        Def::F(0.0),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatFactor",
        "Diffuse Roughness",
        "Diffuse Roughness",
        Def::F(0.0),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatFactor",
        "Subsurface Weight",
        "Subsurface Weight",
        Def::F(0.0),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketVector",
        "Subsurface Radius",
        "Subsurface Radius",
        Def::V([1.0, 0.2, 0.1]),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatDistance",
        "Subsurface Scale",
        "Subsurface Scale",
        Def::F(0.005),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatFactor",
        "Subsurface IOR",
        "Subsurface IOR",
        Def::F(1.4),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatFactor",
        "Subsurface Anisotropy",
        "Subsurface Anisotropy",
        Def::F(0.0),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatFactor",
        "Specular IOR Level",
        "Specular IOR Level",
        Def::F(0.5),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketColor",
        "Specular Tint",
        "Specular Tint",
        Def::C([1.0; 4]),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatFactor",
        "Anisotropic",
        "Anisotropic",
        Def::F(0.0),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatFactor",
        "Anisotropic Rotation",
        "Anisotropic Rotation",
        Def::F(0.0),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketVector",
        "Tangent",
        "Tangent",
        Def::V([0.0; 3]),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatFactor",
        "Transmission Weight",
        "Transmission Weight",
        Def::F(0.0),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatFactor",
        "Transmission Dispersion Scale",
        "Transmission Dispersion Scale",
        Def::F(0.0),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloat",
        "Transmission Dispersion Abbe Number",
        "Transmission Dispersion Abbe Number",
        Def::F(20.0),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatFactor",
        "Coat Weight",
        "Coat Weight",
        Def::F(0.0),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatFactor",
        "Coat Roughness",
        "Coat Roughness",
        Def::F(0.03),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloat",
        "Coat IOR",
        "Coat IOR",
        Def::F(1.5),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketColor",
        "Coat Tint",
        "Coat Tint",
        Def::C([1.0; 4]),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketVector",
        "Coat Normal",
        "Coat Normal",
        Def::V([0.0; 3]),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatFactor",
        "Sheen Weight",
        "Sheen Weight",
        Def::F(0.0),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatFactor",
        "Sheen Roughness",
        "Sheen Roughness",
        Def::F(0.5),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketColor",
        "Sheen Tint",
        "Sheen Tint",
        Def::C([1.0; 4]),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketColor",
        "Emission Color",
        "Emission Color",
        Def::C([1.0; 4]),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloat",
        "Emission Strength",
        "Emission Strength",
        Def::F(0.0),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloatWavelength",
        "Thin Film Thickness",
        "Thin Film Thickness",
        Def::F(0.0),
    )?;
    add_input(
        engine,
        node,
        "NodeSocketFloat",
        "Thin Film IOR",
        "Thin Film IOR",
        Def::F(1.33),
    )?;
    add_output(engine, node, "NodeSocketShader", "BSDF", "BSDF", Def::None)?;
    Ok(())
}

fn create_node_template(
    engine: &mut NativeEngine,
    tree: Handle,
    idname: &str,
    kind: &str,
) -> Result<Handle> {
    let name = display_name(idname);
    let node = engine.create_node(tree, idname, &name).map_err(shim_err)?;
    match idname {
        "ShaderNodeBsdfPrincipled" => create_principled_sockets(engine, node)?,
        "ShaderNodeBsdfDiffuse" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Roughness",
                "Roughness",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(engine, node, "NodeSocketShader", "BSDF", "BSDF", Def::None)?;
        }
        "ShaderNodeBsdfAnisotropic" | "ShaderNodeBsdfGlossy" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Roughness",
                "Roughness",
                Def::F(0.5),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Anisotropy",
                "Anisotropy",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Rotation",
                "Rotation",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Tangent",
                "Tangent",
                Def::V([0.0; 3]),
            )?;
            add_output(engine, node, "NodeSocketShader", "BSDF", "BSDF", Def::None)?;
        }
        "ShaderNodeBsdfGlass" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([1.0, 1.0, 1.0, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Roughness",
                "Roughness",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Anisotropy",
                "Anisotropy",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Rotation",
                "Rotation",
                Def::F(0.0),
            )?;
            add_input(engine, node, "NodeSocketFloat", "IOR", "IOR", Def::F(1.5))?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Tangent",
                "Tangent",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Thin Film Thickness",
                "Thin Film Thickness",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Thin Film IOR",
                "Thin Film IOR",
                Def::F(1.33),
            )?;
            add_output(engine, node, "NodeSocketShader", "BSDF", "BSDF", Def::None)?;
        }
        "ShaderNodeBsdfRefraction" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([1.0, 1.0, 1.0, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Roughness",
                "Roughness",
                Def::F(0.0),
            )?;
            add_input(engine, node, "NodeSocketFloat", "IOR", "IOR", Def::F(1.45))?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(engine, node, "NodeSocketShader", "BSDF", "BSDF", Def::None)?;
        }
        "ShaderNodeBsdfTranslucent" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(engine, node, "NodeSocketShader", "BSDF", "BSDF", Def::None)?;
        }
        "ShaderNodeBsdfTransparent" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([1.0, 1.0, 1.0, 1.0]),
            )?;
            add_output(engine, node, "NodeSocketShader", "BSDF", "BSDF", Def::None)?;
        }
        "ShaderNodeSubsurfaceScattering" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Scale",
                "Scale",
                Def::F(0.005),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Radius",
                "Radius",
                Def::V([1.0, 0.2, 0.1]),
            )?;
            add_input(engine, node, "NodeSocketFloat", "IOR", "IOR", Def::F(1.4))?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Roughness",
                "Roughness",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Anisotropy",
                "Anisotropy",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketShader",
                "BSSRDF",
                "BSSRDF",
                Def::None,
            )?;
            engine
                .set_json(node, "falloff", json!("RANDOM_WALK"))
                .map_err(shim_err)?;
        }
        "ShaderNodeBsdfToon" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_input(engine, node, "NodeSocketFloat", "Size", "Size", Def::F(0.5))?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Smooth",
                "Smooth",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(engine, node, "NodeSocketShader", "BSDF", "BSDF", Def::None)?;
        }
        "ShaderNodeBsdfSheen" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Roughness",
                "Roughness",
                Def::F(0.5),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(engine, node, "NodeSocketShader", "BSDF", "BSDF", Def::None)?;
        }
        "ShaderNodeBsdfHair" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Offset",
                "Offset",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "RoughnessU",
                "RoughnessU",
                Def::F(0.1),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "RoughnessV",
                "RoughnessV",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Tangent",
                "Tangent",
                Def::V([0.0; 3]),
            )?;
            add_output(engine, node, "NodeSocketShader", "BSDF", "BSDF", Def::None)?;
        }
        "ShaderNodeBsdfHairPrincipled" => {
            // Identifiers, labels and order of Blender's node.
            for (identifier, label, default) in [
                ("Color", "Color", Def::C([0.017513, 0.005763, 0.002059, 1.0])),
                ("Melanin", "Melanin", Def::F(0.8)),
                ("Melanin Redness", "Melanin Redness", Def::F(1.0)),
                ("Tint", "Tint", Def::C([1.0; 4])),
                (
                    "Absorption Coefficient",
                    "Absorption Coefficient",
                    Def::V([0.245531, 0.52, 1.365]),
                ),
                ("Aspect Ratio", "Aspect Ratio", Def::F(0.85)),
                ("Roughness", "Roughness", Def::F(0.3)),
                ("Radial Roughness", "Radial Roughness", Def::F(0.3)),
                ("Coat", "Coat", Def::F(0.0)),
                ("IOR", "IOR", Def::F(1.55)),
                ("Offset", "Offset", Def::F(2.0_f32.to_radians())),
                ("Random Color", "Random Color", Def::F(0.0)),
                ("Random Roughness", "Random Roughness", Def::F(0.0)),
                ("Random", "Random", Def::F(0.0)),
                ("R lobe", "Reflection", Def::F(1.0)),
                ("TT lobe", "Transmission", Def::F(1.0)),
                ("TRT lobe", "Secondary Reflection", Def::F(1.0)),
            ] {
                let idname = match default {
                    Def::C(_) => "NodeSocketColor",
                    Def::V(_) => "NodeSocketVector",
                    _ => "NodeSocketFloat",
                };
                add_input(engine, node, idname, identifier, label, default)?;
            }
            add_output(engine, node, "NodeSocketShader", "BSDF", "BSDF", Def::None)?;
            add_storage(engine, node, "NodeShaderHairPrincipled", &[])?;
        }
        "ShaderNodeBsdfMetallic" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Base Color",
                "Base Color",
                Def::C([0.617, 0.577, 0.54, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Edge Tint",
                "Edge Tint",
                Def::C([0.695, 0.726, 0.77, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "IOR",
                "IOR",
                Def::V([2.757, 2.513, 2.231]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Extinction",
                "Extinction",
                Def::V([3.867, 3.404, 3.009]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Roughness",
                "Roughness",
                Def::F(0.5),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Anisotropy",
                "Anisotropy",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Rotation",
                "Rotation",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Tangent",
                "Tangent",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Thin Film Thickness",
                "Thin Film Thickness",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Thin Film IOR",
                "Thin Film IOR",
                Def::F(1.33),
            )?;
            add_output(engine, node, "NodeSocketShader", "BSDF", "BSDF", Def::None)?;
        }
        "ShaderNodeEmission" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([1.0; 4]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Strength",
                "Strength",
                Def::F(1.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketShader",
                "Emission",
                "Emission",
                Def::None,
            )?;
        }
        "ShaderNodeBackground" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Strength",
                "Strength",
                Def::F(1.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketShader",
                "Background",
                "Background",
                Def::None,
            )?;
        }
        "ShaderNodeMixShader" => {
            add_input(engine, node, "NodeSocketFloat", "Fac", "Factor", Def::F(0.5))?;
            add_input(
                engine,
                node,
                "NodeSocketShader",
                "Shader",
                "Shader",
                Def::None,
            )?;
            add_input(
                engine,
                node,
                "NodeSocketShader",
                "Shader_001",
                "Shader",
                Def::None,
            )?;
            add_output(
                engine,
                node,
                "NodeSocketShader",
                "Shader",
                "Shader",
                Def::None,
            )?;
        }
        "ShaderNodeAddShader" => {
            add_input(
                engine,
                node,
                "NodeSocketShader",
                "Shader",
                "Shader",
                Def::None,
            )?;
            add_input(
                engine,
                node,
                "NodeSocketShader",
                "Shader_001",
                "Shader",
                Def::None,
            )?;
            add_output(
                engine,
                node,
                "NodeSocketShader",
                "Shader",
                "Shader",
                Def::None,
            )?;
        }
        "ShaderNodeHoldout" => {
            add_output(
                engine,
                node,
                "NodeSocketShader",
                "Holdout",
                "Holdout",
                Def::None,
            )?;
        }
        "ShaderNodeVolumeScatter" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Density",
                "Density",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Anisotropy",
                "Anisotropy",
                Def::F(0.0),
            )?;
            add_input(engine, node, "NodeSocketFloat", "IOR", "IOR", Def::F(1.33))?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Backscatter",
                "Backscatter",
                Def::F(0.1),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Alpha",
                "Alpha",
                Def::F(0.5),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Diameter",
                "Diameter",
                Def::F(20.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketShader",
                "Volume",
                "Volume",
                Def::None,
            )?;
        }
        "ShaderNodeVolumeAbsorption" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Density",
                "Density",
                Def::F(1.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketShader",
                "Volume",
                "Volume",
                Def::None,
            )?;
        }
        "ShaderNodeVolumePrincipled" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.5, 0.5, 0.5, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketString",
                "Color Attribute",
                "Color Attribute",
                Def::S(""),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Density",
                "Density",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketString",
                "Density Attribute",
                "Density Attribute",
                Def::S("density"),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Anisotropy",
                "Anisotropy",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Absorption Color",
                "Absorption Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Emission Strength",
                "Emission Strength",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Emission Color",
                "Emission Color",
                Def::C([1.0; 4]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Blackbody Intensity",
                "Blackbody Intensity",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Blackbody Tint",
                "Blackbody Tint",
                Def::C([1.0; 4]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Temperature",
                "Temperature",
                Def::F(1000.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketString",
                "Temperature Attribute",
                "Temperature Attribute",
                Def::S("temperature"),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketShader",
                "Volume",
                "Volume",
                Def::None,
            )?;
        }
        "ShaderNodeVolumeCoefficients" => {
            add_input(engine, node, "NodeSocketFloat", "IOR", "IOR", Def::F(1.33))?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Absorption Coeffs",
                "Absorption Coeffs",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Alpha",
                "Alpha",
                Def::F(0.5),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Anisotropy",
                "Anisotropy",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Backscatter",
                "Backscatter",
                Def::F(0.1),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Diameter",
                "Diameter",
                Def::F(20.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Emission Coeffs",
                "Emission Coeffs",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Scatter Coeffs",
                "Scatter Coeffs",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketShader",
                "Volume",
                "Volume",
                Def::None,
            )?;
        }
        "ShaderNodeTexNoise" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(engine, node, "NodeSocketFloat", "W", "W", Def::F(0.0))?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Scale",
                "Scale",
                Def::F(5.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Detail",
                "Detail",
                Def::F(2.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Roughness",
                "Roughness",
                Def::F(0.5),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Lacunarity",
                "Lacunarity",
                Def::F(2.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Offset",
                "Offset",
                Def::F(0.0),
            )?;
            add_input(engine, node, "NodeSocketFloat", "Gain", "Gain", Def::F(1.0))?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Distortion",
                "Distortion",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Fac",
                "Factor",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_storage(
                engine,
                node,
                "NodeTexNoise",
                &[
                    StorageField::Int("dimensions", 3),
                    StorageField::Int("type", 1),
                    StorageField::Int("normalize", 1),
                ],
            )?;
        }
        "ShaderNodeTexVoronoi" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(engine, node, "NodeSocketFloat", "W", "W", Def::F(0.0))?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Scale",
                "Scale",
                Def::F(5.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Detail",
                "Detail",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Roughness",
                "Roughness",
                Def::F(0.5),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Lacunarity",
                "Lacunarity",
                Def::F(2.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Smoothness",
                "Smoothness",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Exponent",
                "Exponent",
                Def::F(0.5),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Randomness",
                "Randomness",
                Def::F(1.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Distance",
                "Distance",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Position",
                "Position",
                Def::V([0.0; 3]),
            )?;
            add_output(engine, node, "NodeSocketFloat", "W", "W", Def::F(0.0))?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Radius",
                "Radius",
                Def::F(0.0),
            )?;
            add_storage(
                engine,
                node,
                "NodeTexVoronoi",
                &[
                    StorageField::Int("dimensions", 3),
                    StorageField::Int("feature", 0),
                    StorageField::Int("distance", 0),
                    StorageField::Int("normalize", 0),
                ],
            )?;
        }
        "ShaderNodeTexWave" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Scale",
                "Scale",
                Def::F(5.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Distortion",
                "Distortion",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Detail",
                "Detail",
                Def::F(2.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Detail Scale",
                "Detail Scale",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Detail Roughness",
                "Detail Roughness",
                Def::F(0.5),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Phase Offset",
                "Phase Offset",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Fac",
                "Factor",
                Def::F(0.0),
            )?;
            add_storage(
                engine,
                node,
                "NodeTexWave",
                &[
                    StorageField::Int("wave_type", 0),
                    StorageField::Int("bands_direction", 0),
                    StorageField::Int("rings_direction", 0),
                    StorageField::Int("wave_profile", 0),
                ],
            )?;
        }
        "ShaderNodeTexBrick" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color1",
                "Color1",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color2",
                "Color2",
                Def::C([0.2, 0.2, 0.2, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Mortar",
                "Mortar",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Scale",
                "Scale",
                Def::F(5.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Mortar Size",
                "Mortar Size",
                Def::F(0.02),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Mortar Smooth",
                "Mortar Smooth",
                Def::F(0.1),
            )?;
            add_input(engine, node, "NodeSocketFloat", "Bias", "Bias", Def::F(0.0))?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Brick Width",
                "Brick Width",
                Def::F(0.5),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Row Height",
                "Row Height",
                Def::F(0.25),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Fac",
                "Factor",
                Def::F(0.0),
            )?;
            add_storage(
                engine,
                node,
                "NodeTexBrick",
                &[
                    StorageField::Floats("offset", &[0.5]),
                    StorageField::Int("offset_freq", 2),
                    StorageField::Floats("squash", &[1.0]),
                    StorageField::Int("squash_freq", 2),
                ],
            )?;
        }
        "ShaderNodeTexChecker" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color1",
                "Color1",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color2",
                "Color2",
                Def::C([0.2, 0.2, 0.2, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Scale",
                "Scale",
                Def::F(5.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Fac",
                "Factor",
                Def::F(0.0),
            )?;
            add_storage(engine, node, "NodeTexChecker", &[])?;
        }
        "ShaderNodeTexGradient" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Fac",
                "Factor",
                Def::F(0.0),
            )?;
            add_storage(
                engine,
                node,
                "NodeTexGradient",
                &[StorageField::Int("gradient_type", 0)],
            )?;
        }
        "ShaderNodeTexWhiteNoise" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(engine, node, "NodeSocketFloat", "W", "W", Def::F(0.0))?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Value",
                "Value",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            engine
                .set_json(node, "noise_dimensions", json!("3D"))
                .map_err(shim_err)?;
        }
        "ShaderNodeTexGabor" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Scale",
                "Scale",
                Def::F(5.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Frequency",
                "Frequency",
                Def::F(2.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Anisotropy",
                "Anisotropy",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Orientation 2D",
                "Orientation",
                Def::F(std::f32::consts::FRAC_PI_4),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Orientation 3D",
                "Orientation",
                Def::V([std::f32::consts::SQRT_2, std::f32::consts::SQRT_2, 0.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Value",
                "Value",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Phase",
                "Phase",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Intensity",
                "Intensity",
                Def::F(0.0),
            )?;
            add_storage(
                engine,
                node,
                "NodeTexGabor",
                &[StorageField::Int("type", 0)],
            )?;
        }
        "ShaderNodeTexMagic" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Scale",
                "Scale",
                Def::F(5.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Distortion",
                "Distortion",
                Def::F(1.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Fac",
                "Factor",
                Def::F(0.0),
            )?;
            add_storage(
                engine,
                node,
                "NodeTexMagic",
                &[StorageField::Int("depth", 2)],
            )?;
        }
        "ShaderNodeTexImage" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Alpha",
                "Alpha",
                Def::F(1.0),
            )?;
            add_storage(
                engine,
                node,
                "NodeTexImage",
                &[
                    StorageField::Int("projection", 0),
                    StorageField::Int("interpolation", 0),
                    StorageField::Int("extension", 0),
                    StorageField::Floats("projection_blend", &[0.0]),
                ],
            )?;
        }
        "ShaderNodeTexEnvironment" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_storage(
                engine,
                node,
                "NodeTexEnvironment",
                &[
                    StorageField::Int("projection", 0),
                    StorageField::Int("interpolation", 0),
                ],
            )?;
        }
        "ShaderNodeTexSky" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_storage(
                engine,
                node,
                "NodeTexSky",
                &[
                    StorageField::Int("sky_model", 3),
                    StorageField::Int("sun_disc", 1),
                    StorageField::Floats("sun_direction", &[0.0, 0.0, 1.0]),
                    StorageField::Floats("turbidity", &[2.2]),
                    StorageField::Floats("ground_albedo", &[0.3]),
                    StorageField::Floats("sun_size", &[0.009512]),
                    StorageField::Floats("sun_intensity", &[1.0]),
                    StorageField::Floats("sun_elevation", &[0.261_799_4]),
                    StorageField::Floats("sun_rotation", &[0.0]),
                    StorageField::Floats("altitude", &[100.0]),
                    StorageField::Floats("air_density", &[1.0]),
                    StorageField::Floats("dust_density", &[1.0]),
                    StorageField::Floats("ozone_density", &[1.0]),
                ],
            )?;
        }
        "ShaderNodeTexIES" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Strength",
                "Strength",
                Def::F(1.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Fac",
                "Factor",
                Def::F(0.0),
            )?;
            add_storage(
                engine,
                node,
                "NodeShaderTexIES",
                &[StorageField::Int("mode", 0)],
            )?;
        }
        "ShaderNodeValToRGB" => {
            add_input(engine, node, "NodeSocketFloat", "Fac", "Factor", Def::F(0.5))?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Alpha",
                "Alpha",
                Def::F(1.0),
            )?;
            engine
                .set_color_ramp(
                    node,
                    "LINEAR",
                    &[(0.0, [0.0, 0.0, 0.0, 1.0]), (1.0, [1.0, 1.0, 1.0, 1.0])],
                )
                .map_err(shim_err)?;
        }
        "ShaderNodeRGBCurve" => {
            add_input(engine, node, "NodeSocketFloat", "Fac", "Fac", Def::F(0.5))?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([1.0; 4]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([1.0; 4]),
            )?;
            engine
                .init_curve_mapping(node, 4, 0.0, 1.0)
                .map_err(shim_err)?;
        }
        "ShaderNodeVectorCurve" => {
            add_input(engine, node, "NodeSocketFloat", "Fac", "Fac", Def::F(0.5))?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            engine
                .init_curve_mapping(node, 3, -1.0, 1.0)
                .map_err(shim_err)?;
        }
        "ShaderNodeFloatCurve" => {
            add_input(engine, node, "NodeSocketFloat", "Fac", "Fac", Def::F(0.5))?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Value",
                "Value",
                Def::F(0.5),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Value",
                "Value",
                Def::F(0.0),
            )?;
            engine
                .init_curve_mapping(node, 1, 0.0, 1.0)
                .map_err(shim_err)?;
        }
        "ShaderNodeAmbientOcclusion" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([1.0; 4]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Distance",
                "Distance",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([1.0; 4]),
            )?;
            add_output(engine, node, "NodeSocketFloat", "AO", "AO", Def::F(1.0))?;
            engine
                .set_json(node, "samples", json!(16))
                .map_err(shim_err)?;
        }
        "ShaderNodeBevel" => {
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Radius",
                "Radius",
                Def::F(0.05),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            engine
                .set_json(node, "samples", json!(4))
                .map_err(shim_err)?;
        }
        "ShaderNodeTexCoord" => {
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Generated",
                "Generated",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "UV",
                "UV",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Object",
                "Object",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Camera",
                "Camera",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Window",
                "Window",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Reflection",
                "Reflection",
                Def::V([0.0; 3]),
            )?;
        }
        "ShaderNodeUVMap" => {
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "UV",
                "UV",
                Def::V([0.0; 3]),
            )?;
            add_storage(engine, node, "NodeShaderUVMap", &[])?;
        }
        "ShaderNodeVertexColor" => {
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Alpha",
                "Alpha",
                Def::F(1.0),
            )?;
            add_storage(engine, node, "NodeShaderVertexColor", &[])?;
        }
        "ShaderNodeAttribute" => {
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_output(engine, node, "NodeSocketFloat", "Fac", "Fac", Def::F(0.0))?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Alpha",
                "Alpha",
                Def::F(1.0),
            )?;
            add_storage(
                engine,
                node,
                "NodeShaderAttribute",
                &[StorageField::Int("type", 0)],
            )?;
        }
        "ShaderNodeMapping" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Location",
                "Location",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Rotation",
                "Rotation",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Scale",
                "Scale",
                Def::V([1.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
        }
        "ShaderNodeMath" => {
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Value",
                "Value",
                Def::F(0.5),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Value_001",
                "Value",
                Def::F(0.5),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Value_002",
                "Value",
                Def::F(0.5),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Value",
                "Value",
                Def::F(0.0),
            )?;
        }
        "ShaderNodeVectorMath" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector_001",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector_002",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Scale",
                "Scale",
                Def::F(1.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Value",
                "Value",
                Def::F(0.0),
            )?;
        }
        "ShaderNodeMix" => {
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Factor_Float",
                "Factor",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Factor_Vector",
                "Factor",
                Def::V([0.5; 3]),
            )?;
            add_input(engine, node, "NodeSocketFloat", "A_Float", "A", Def::F(0.0))?;
            add_input(engine, node, "NodeSocketFloat", "B_Float", "B", Def::F(0.0))?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "A_Vector",
                "A",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "B_Vector",
                "B",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "A_Color",
                "A",
                Def::C([0.5, 0.5, 0.5, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "B_Color",
                "B",
                Def::C([0.5, 0.5, 0.5, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Result_Float",
                "Result",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Result_Vector",
                "Result",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Result_Color",
                "Result",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            let (data_type, factor_mode) = match kind {
                "mix_float" => (0i64, 0i64),
                "mix_vector" => (1, 0),
                "mix_vector_non_uniform" => (1, 1),
                "mix" | "mix_color" => (2, 0),
                _ => (0, 0),
            };
            add_storage(
                engine,
                node,
                "NodeShaderMix",
                &[
                    StorageField::Int("data_type", data_type),
                    StorageField::Int("factor_mode", factor_mode),
                    StorageField::Int("clamp_factor", 1),
                    StorageField::Int("clamp_result", 0),
                    StorageField::Int("blend_type", 0),
                ],
            )?;
        }
        "ShaderNodeMixRGB" => {
            add_input(engine, node, "NodeSocketFloat", "Fac", "Fac", Def::F(0.5))?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color1",
                "Color1",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color2",
                "Color2",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
        }
        "ShaderNodeMapRange" => {
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Value",
                "Value",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "From Min",
                "From Min",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "From Max",
                "From Max",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "To Min",
                "To Min",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "To Max",
                "To Max",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Steps",
                "Steps",
                Def::F(4.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "From_Min_Vector",
                "From Min",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "From_Max_Vector",
                "From Max",
                Def::V([1.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "To_Min_Vector",
                "To Min",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "To_Max_Vector",
                "To Max",
                Def::V([1.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Steps_Vector",
                "Steps",
                Def::V([4.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Result",
                "Result",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            let data_type = if kind == "vector_map_range" { 48 } else { 10 };
            add_storage(
                engine,
                node,
                "NodeMapRange",
                &[
                    StorageField::Int("data_type", data_type),
                    StorageField::Int("interpolation_type", 0),
                    StorageField::Int("clamp", 1),
                ],
            )?;
        }
        "ShaderNodeClamp" => {
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Value",
                "Value",
                Def::F(1.0),
            )?;
            add_input(engine, node, "NodeSocketFloat", "Min", "Min", Def::F(0.0))?;
            add_input(engine, node, "NodeSocketFloat", "Max", "Max", Def::F(1.0))?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Result",
                "Result",
                Def::F(0.0),
            )?;
        }
        "ShaderNodeCombineXYZ" => {
            add_input(engine, node, "NodeSocketFloat", "X", "X", Def::F(0.0))?;
            add_input(engine, node, "NodeSocketFloat", "Y", "Y", Def::F(0.0))?;
            add_input(engine, node, "NodeSocketFloat", "Z", "Z", Def::F(0.0))?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
        }
        "ShaderNodeSeparateXYZ" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_output(engine, node, "NodeSocketFloat", "X", "X", Def::F(0.0))?;
            add_output(engine, node, "NodeSocketFloat", "Y", "Y", Def::F(0.0))?;
            add_output(engine, node, "NodeSocketFloat", "Z", "Z", Def::F(0.0))?;
        }
        "ShaderNodeCombineColor" => {
            add_input(engine, node, "NodeSocketFloat", "Red", "Red", Def::F(0.0))?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Green",
                "Green",
                Def::F(0.0),
            )?;
            add_input(engine, node, "NodeSocketFloat", "Blue", "Blue", Def::F(0.0))?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_storage(
                engine,
                node,
                "NodeCombSepColor",
                &[StorageField::Int("mode", 0)],
            )?;
        }
        "ShaderNodeSeparateColor" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_output(engine, node, "NodeSocketFloat", "Red", "Red", Def::F(0.0))?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Green",
                "Green",
                Def::F(0.0),
            )?;
            add_output(engine, node, "NodeSocketFloat", "Blue", "Blue", Def::F(0.0))?;
            add_storage(
                engine,
                node,
                "NodeCombSepColor",
                &[StorageField::Int("mode", 0)],
            )?;
        }
        "ShaderNodeHueSaturation" => {
            add_input(engine, node, "NodeSocketFloat", "Hue", "Hue", Def::F(0.5))?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Saturation",
                "Saturation",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Value",
                "Value",
                Def::F(1.0),
            )?;
            add_input(engine, node, "NodeSocketFloat", "Fac", "Factor", Def::F(1.0))?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
        }
        "ShaderNodeBrightContrast" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([1.0, 1.0, 1.0, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Bright",
                "Brightness",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Contrast",
                "Contrast",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
        }
        "ShaderNodeGamma" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([1.0, 1.0, 1.0, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Gamma",
                "Gamma",
                Def::F(1.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
        }
        "ShaderNodeInvert" => {
            add_input(engine, node, "NodeSocketFloat", "Fac", "Fac", Def::F(1.0))?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
        }
        "ShaderNodeLightFalloff" => {
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Strength",
                "Strength",
                Def::F(100.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Smooth",
                "Smooth",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Quadratic",
                "Quadratic",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Linear",
                "Linear",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Constant",
                "Constant",
                Def::F(0.0),
            )?;
        }
        "ShaderNodeFresnel" => {
            add_input(engine, node, "NodeSocketFloat", "IOR", "IOR", Def::F(1.5))?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(engine, node, "NodeSocketFloat", "Fac", "Factor", Def::F(0.0))?;
        }
        "ShaderNodeLayerWeight" => {
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Blend",
                "Blend",
                Def::F(0.5),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Fresnel",
                "Fresnel",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Facing",
                "Facing",
                Def::F(0.0),
            )?;
        }
        "ShaderNodeBump" => {
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Strength",
                "Strength",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Distance",
                "Distance",
                Def::F(0.001),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Filter Width",
                "Filter Width",
                Def::F(0.1),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Height",
                "Height",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
        }
        "ShaderNodeNormalMap" => {
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Strength",
                "Strength",
                Def::F(1.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.5, 0.5, 1.0, 1.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_storage(
                engine,
                node,
                "NodeShaderNormalMap",
                &[
                    StorageField::Int("space", 0),
                    StorageField::Int("convention", 0),
                    StorageField::Int("base", 1),
                ],
            )?;
        }
        "ShaderNodeNormal" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0, 0.0, 1.0]),
            )?;
            add_output(engine, node, "NodeSocketFloat", "Dot", "Dot", Def::F(0.0))?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0, 0.0, 1.0]),
            )?;
        }
        "ShaderNodeDisplacement" => {
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Height",
                "Height",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Midlevel",
                "Midlevel",
                Def::F(0.5),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Scale",
                "Scale",
                Def::F(0.01),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0, 0.0, 0.0]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Displacement",
                "Displacement",
                Def::V([0.0; 3]),
            )?;
        }
        "ShaderNodeVectorDisplacement" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Vector",
                "Vector",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Midlevel",
                "Midlevel",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Scale",
                "Scale",
                Def::F(0.01),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Displacement",
                "Displacement",
                Def::V([0.0; 3]),
            )?;
        }
        "ShaderNodeNewGeometry" | "ShaderNodeGeometry" => {
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Position",
                "Position",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Normal",
                "Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Tangent",
                "Tangent",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "True Normal",
                "True Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Incoming",
                "Incoming",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Parametric",
                "Parametric",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Backfacing",
                "Backfacing",
                Def::F(0.0),
            )?;
        }
        "ShaderNodeLightPath" => {
            for name in [
                "Is Camera Ray",
                "Is Shadow Ray",
                "Is Diffuse Ray",
                "Is Glossy Ray",
                "Is Singular Ray",
                "Is Reflection Ray",
                "Is Transmission Ray",
                "Is Volume Scatter Ray",
                "Ray Length",
                "Ray Depth",
                "Diffuse Depth",
                "Glossy Depth",
                "Transparent Depth",
                "Transmission Depth",
                "Portal Depth",
            ] {
                add_output(engine, node, "NodeSocketFloat", name, name, Def::F(0.0))?;
            }
        }
        "ShaderNodeCameraData" => {
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "View Vector",
                "View Vector",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "View Z Depth",
                "View Z Depth",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "View Distance",
                "View Distance",
                Def::F(0.0),
            )?;
        }
        "ShaderNodeHairInfo" => {
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Is Strand",
                "Is Strand",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Intercept",
                "Intercept",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Length",
                "Length",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Thickness",
                "Thickness",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Tangent Normal",
                "Tangent Normal",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Random",
                "Random",
                Def::F(0.0),
            )?;
        }
        "ShaderNodeObjectInfo" => {
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Location",
                "Location",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([1.0; 4]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Alpha",
                "Alpha",
                Def::F(1.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Object Index",
                "Object Index",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Material Index",
                "Material Index",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Random",
                "Random",
                Def::F(0.0),
            )?;
        }
        "ShaderNodeParticleInfo" => {
            for name in [
                "Age",
                "Lifetime",
                "Location",
                "Random",
                "Size",
                "Velocity",
                "Angular Velocity",
                "Index",
            ] {
                let id = if matches!(name, "Location" | "Velocity" | "Angular Velocity") {
                    "NodeSocketVector"
                } else {
                    "NodeSocketFloat"
                };
                let def = if id == "NodeSocketVector" {
                    Def::V([0.0; 3])
                } else {
                    Def::F(0.0)
                };
                add_output(engine, node, id, name, name, def)?;
            }
        }
        "ShaderNodePointInfo" => {
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Position",
                "Position",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Radius",
                "Radius",
                Def::F(0.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Random",
                "Random",
                Def::F(0.0),
            )?;
        }
        "ShaderNodeWireframe" => {
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Size",
                "Size",
                Def::F(0.01),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Fac",
                "Factor",
                Def::F(0.0),
            )?;
        }
        "ShaderNodeBlackbody" => {
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Temperature",
                "Temperature",
                Def::F(6500.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([1.0; 4]),
            )?;
        }
        "ShaderNodeWavelength" => {
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Wavelength",
                "Wavelength",
                Def::F(500.0),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([1.0; 4]),
            )?;
        }
        "ShaderNodeRGBToBW" => {
            add_input(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.0, 0.0, 0.0, 1.0]),
            )?;
            add_output(engine, node, "NodeSocketFloat", "Val", "Val", Def::F(0.0))?;
        }
        "ShaderNodeRGB" => {
            add_output(
                engine,
                node,
                "NodeSocketColor",
                "Color",
                "Color",
                Def::C([0.8, 0.8, 0.8, 1.0]),
            )?;
        }
        "ShaderNodeValue" => {
            add_output(
                engine,
                node,
                "NodeSocketFloat",
                "Value",
                "Value",
                Def::F(0.0),
            )?;
        }
        "ShaderNodeVectorRotate" => {
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Center",
                "Center",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Axis",
                "Axis",
                Def::V([0.0, 0.0, 1.0]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Angle",
                "Angle",
                Def::F(0.0),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Rotation",
                "Rotation",
                Def::V([0.0; 3]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
        }
        "ShaderNodeVectorTransform" => {
            add_input(
                engine,
                node,
                "NodeSocketInt",
                "LightIndex",
                "LightIndex",
                Def::None,
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.5, 0.5, 0.5]),
            )?;
            add_output(
                engine,
                node,
                "NodeSocketVector",
                "Vector",
                "Vector",
                Def::V([0.0; 3]),
            )?;
            add_storage(
                engine,
                node,
                "NodeShaderVectTransform",
                &[
                    StorageField::Int("type", 0),
                    StorageField::Int("convert_from", 0),
                    StorageField::Int("convert_to", 1),
                ],
            )?;
        }
        "ShaderNodeOutputMaterial" => {
            add_input(
                engine,
                node,
                "NodeSocketShader",
                "Surface",
                "Surface",
                Def::None,
            )?;
            add_input(
                engine,
                node,
                "NodeSocketShader",
                "Volume",
                "Volume",
                Def::None,
            )?;
            add_input(
                engine,
                node,
                "NodeSocketVector",
                "Displacement",
                "Displacement",
                Def::V([0.0; 3]),
            )?;
            add_input(
                engine,
                node,
                "NodeSocketFloat",
                "Thickness",
                "Thickness",
                Def::F(0.0),
            )?;
        }
        _ => {}
    }
    Ok(node)
}

fn norm_name(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn node_idname(engine: &NativeEngine, node: Handle) -> Result<String> {
    Ok(engine
        .value(node)
        .map_err(shim_err)?
        .string("idname")
        .to_owned())
}

fn storage_int(engine: &NativeEngine, node: Handle, field: &str) -> Option<i64> {
    let value = engine.value(node).ok()?;
    let storage = value.follow("storage")?;
    let field_value = storage.field(field)?;
    Some(field_value.int(""))
}

fn alias_candidates(idname: &str, key_norm: &str, input: bool) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    match idname {
        "ShaderNodeBsdfPrincipled" => match key_norm {
            "transmission" => out.push("Transmission Weight"),
            "transmissionweight" => {}
            "coat" => out.push("Coat Weight"),
            "specular" => out.push("Specular IOR Level"),
            "subsurface" => out.push("Subsurface Weight"),
            "sheen" => out.push("Sheen Weight"),
            "emission" => out.push("Emission Color"),
            "thinwall" => out.push("Thin Wall"),
            _ => {}
        },
        "ShaderNodeSubsurfaceScattering" => match key_norm {
            "subsurfaceior" => out.push("IOR"),
            "subsurfaceroughness" => out.push("Roughness"),
            "subsurfaceanisotropy" => out.push("Anisotropy"),
            _ => {}
        },
        "ShaderNodeBsdfHairPrincipled" => match key_norm {
            "r" => out.push("R lobe"),
            "tt" => out.push("TT lobe"),
            "trt" => out.push("TRT lobe"),
            _ => {}
        },
        "ShaderNodeTexWave" => {
            if key_norm == "phase" {
                out.push("Phase Offset");
            }
        }
        "ShaderNodeBevel" if !input => {
            if key_norm == "bevel" {
                out.push("Normal");
            }
        }
        "ShaderNodeRGBCurve" if input => {
            if key_norm == "value" {
                out.push("Color");
            }
        }
        "ShaderNodeVectorCurve" if input => {
            if key_norm == "value" {
                out.push("Vector");
            }
        }
        "ShaderNodeFloatCurve" if input => {
            if key_norm == "value" {
                out.push("Value");
            }
        }
        "ShaderNodeTexCoord" if !input => {
            if matches!(key_norm, "uvmap" | "uv") {
                out.push("UV");
            }
        }
        "ShaderNodeNormalMap" if input => {
            if key_norm == "attribute" {
                out.push("Color");
            }
        }
        "ShaderNodeCombineColor" => match key_norm {
            "r" | "colorr" => out.push("Red"),
            "g" => out.push("Green"),
            "b" => out.push("Blue"),
            _ => {}
        },
        "ShaderNodeSeparateColor" => match key_norm {
            "r" => out.push("Red"),
            "g" => out.push("Green"),
            "b" => out.push("Blue"),
            _ => {}
        },
        "ShaderNodeTexIES" if !input => {
            if matches!(key_norm, "factor" | "fac") {
                out.push("Fac");
            }
        }
        "ShaderNodeHairInfo" if !input
            && key_norm == "size" => {
                out.push("Length");
            }
        _ => {}
    }
    if input {
        match key_norm {
            "fac" | "factor" => out.extend(["Fac", "Factor", "Factor_Float"]),
            "result" => out.extend(["Result", "Result_Color", "Result_Float", "Result_Vector"]),
            _ => {}
        }
    } else {
        match key_norm {
            "color" => out.push("Color"),
            "value" => out.push("Value"),
            "vector" => out.push("Vector"),
            "normal" => out.push("Normal"),
            "result" => out.extend(["Result", "Result_Color", "Result_Float", "Result_Vector"]),
            _ => {}
        }
    }
    out
}

fn positional_socket(
    engine: &NativeEngine,
    node: Handle,
    idname: &str,
    key_norm: &str,
    input: bool,
    sockets: &[Handle],
) -> Result<Option<Handle>> {
    let pick = |index: usize| Ok(sockets.get(index).copied());
    match idname {
        "ShaderNodeMixShader" => {
            if input {
                match key_norm {
                    "fac" | "factor" => return pick(0),
                    "closure1" | "shader1" => return pick(1),
                    "closure2" | "shader2" => return pick(2),
                    _ => {}
                }
            } else if matches!(key_norm, "closure" | "shader" | "bsdf") {
                return pick(0);
            }
        }
        "ShaderNodeAddShader" => {
            if input {
                match key_norm {
                    "closure1" | "shader1" => return pick(0),
                    "closure2" | "shader2" => return pick(1),
                    _ => {}
                }
            } else if matches!(key_norm, "closure" | "shader" | "bsdf") {
                return pick(0);
            }
        }
        "ShaderNodeMath" => {
            if input {
                match key_norm {
                    "value1" => return pick(0),
                    "value2" => return pick(1),
                    "value3" => return pick(2),
                    _ => {}
                }
            } else if matches!(key_norm, "value" | "result") {
                return pick(0);
            }
        }
        "ShaderNodeVectorMath" => {
            if input {
                match key_norm {
                    "vector1" => return pick(0),
                    "vector2" => return pick(1),
                    "vector3" => return pick(2),
                    "scale" => return pick(3),
                    _ => {}
                }
            } else {
                match key_norm {
                    "vector" => return pick(0),
                    "value" => return pick(1),
                    _ => {}
                }
            }
        }
        "ShaderNodeMix" | "ShaderNodeMixRGB" => {
            if idname == "ShaderNodeMixRGB" {
                if input {
                    match key_norm {
                        "a" | "color1" => return pick(1),
                        "b" | "color2" => return pick(2),
                        "fac" | "factor" => return pick(0),
                        _ => {}
                    }
                } else if matches!(key_norm, "color" | "result") {
                    return pick(0);
                }
                return Ok(None);
            }
            let data_type = storage_int(engine, node, "data_type").unwrap_or(0);
            if input {
                match key_norm {
                    "fac" | "factor" => return pick(0),
                    "factorvector" => return pick(1),
                    "a" | "color1" => {
                        return pick(match data_type {
                            1 => 4,
                            2 => 6,
                            _ => 2,
                        });
                    }
                    "b" | "color2" => {
                        return pick(match data_type {
                            1 => 5,
                            2 => 7,
                            _ => 3,
                        });
                    }
                    _ => {}
                }
            } else if matches!(key_norm, "result" | "color") {
                return pick(match data_type {
                    1 => 1,
                    2 => 2,
                    _ => 0,
                });
            } else if key_norm == "vector" && data_type == 1 {
                return pick(1);
            } else if key_norm == "value" && data_type == 0 {
                return pick(0);
            }
        }
        "ShaderNodeMapRange" => {
            let data_type = storage_int(engine, node, "data_type").unwrap_or(10);
            if data_type == 48 {
                if input {
                    let index = match key_norm {
                        "vector" | "value" => 6,
                        "frommin" => 7,
                        "frommax" => 8,
                        "tomin" => 9,
                        "tomax" => 10,
                        "steps" => 11,
                        _ => return Ok(None),
                    };
                    return pick(index);
                }
                match key_norm {
                    "vector" => return pick(1),
                    "result" => return pick(0),
                    _ => {}
                }
            }
        }
        _ => {}
    }
    Ok(None)
}

fn resolve_io_socket(
    engine: &NativeEngine,
    node: Handle,
    key: &str,
    input: bool,
) -> Result<Option<Handle>> {
    let idname = node_idname(engine, node)?;
    let key_norm = norm_name(key);
    if key_norm.is_empty() {
        return Ok(None);
    }
    let sockets = if input {
        engine.inputs(node).map_err(shim_err)?
    } else {
        engine.outputs(node).map_err(shim_err)?
    };
    if let Some(socket) = positional_socket(engine, node, &idname, &key_norm, input, &sockets)? {
        return Ok(Some(socket));
    }
    let mut candidates: Vec<String> = vec![key.to_owned()];
    candidates.extend(
        alias_candidates(&idname, &key_norm, input)
            .into_iter()
            .map(str::to_owned),
    );
    for candidate in &candidates {
        for &socket in &sockets {
            let value = engine.value(socket).map_err(shim_err)?;
            if value.string("identifier") == candidate || value.string("name") == candidate {
                return Ok(Some(socket));
            }
        }
    }
    let candidate_norms: Vec<String> = candidates.iter().map(|s| norm_name(s)).collect();
    for &socket in &sockets {
        let value = engine.value(socket).map_err(shim_err)?;
        let identifier = norm_name(value.string("identifier"));
        let name = norm_name(value.string("name"));
        if candidate_norms
            .iter()
            .any(|candidate| candidate == &identifier || candidate == &name)
        {
            return Ok(Some(socket));
        }
    }
    Ok(None)
}

fn list_socket_names(engine: &NativeEngine, node: Handle, input: bool) -> Vec<String> {
    let sockets = if input {
        engine.inputs(node)
    } else {
        engine.outputs(node)
    };
    let Ok(sockets) = sockets else {
        return Vec::new();
    };
    let mut names = Vec::with_capacity(sockets.len());
    for socket in sockets {
        let Ok(value) = engine.value(socket) else {
            continue;
        };
        let name = value.string("name").trim().to_owned();
        let ident = value.string("identifier").trim().to_owned();
        let label = if name.is_empty() {
            ident
        } else if ident.is_empty() || ident == name {
            name
        } else {
            format!("{name} ({ident})")
        };
        if !label.is_empty() && !names.contains(&label) {
            names.push(label);
        }
    }
    names
}

fn format_node_label(engine: &NativeEngine, node: Handle, node_id: Option<u32>) -> String {
    let idname = node_idname(engine, node).unwrap_or_else(|_| "unknown".to_owned());
    let name = engine
        .value(node)
        .ok()
        .map(|v| v.string("name").trim().to_owned())
        .filter(|s| !s.is_empty());
    match (name, node_id) {
        (Some(name), Some(id)) => format!("node {name:?} (id {id}, type {idname})"),
        (Some(name), None) => format!("node {name:?} (type {idname})"),
        (None, Some(id)) => format!("node {id} (type {idname})"),
        (None, None) => format!("node (type {idname})"),
    }
}

fn format_missing_socket(
    engine: &NativeEngine,
    node: Handle,
    node_id: Option<u32>,
    key: &str,
    input: bool,
) -> String {
    let label = format_node_label(engine, node, node_id);
    let kind = if input { "input" } else { "output" };
    let valid = list_socket_names(engine, node, input).join(", ");
    format!("{label} has no {kind} {key:?}; valid {kind}s: [{valid}]")
}

fn resolve_writable_socket(
    engine: &NativeEngine,
    node: Handle,
    idname: &str,
    key: &str,
) -> Result<Option<(Handle, bool)>> {
    if let Some(socket) = resolve_io_socket(engine, node, key, true)? {
        return Ok(Some((socket, true)));
    }
    let key_norm = norm_name(key);
    let output_key = writable_output_sockets(idname)
        .iter()
        .find_map(|(k, sock)| (*k == key_norm.as_str()).then_some(*sock));
    if let Some(name) = output_key
        && let Some(socket) = resolve_io_socket(engine, node, name, false)?
    {
        return Ok(Some((socket, false)));
    }
    Ok(None)
}

fn writable_output_sockets(idname: &str) -> &'static [(&'static str, &'static str)] {
    match idname {
        "ShaderNodeValue" => &[("value", "Value")],
        "ShaderNodeRGB" => &[("color", "Color")],
        _ => &[],
    }
}

fn format_missing_input_or_prop(
    engine: &NativeEngine,
    node: Handle,
    node_id: Option<u32>,
    key: &str,
) -> String {
    let label = format_node_label(engine, node, node_id);
    let inputs = list_socket_names(engine, node, true);
    let idname = node_idname(engine, node).unwrap_or_default();
    let writable_outputs: Vec<&str> = writable_output_sockets(&idname)
        .iter()
        .map(|(k, _)| *k)
        .collect();
    if !writable_outputs.is_empty() {
        let outs = writable_outputs.join(", ");
        if inputs.is_empty() {
            return format!(
                "{label} has no input or property {key:?}; valid writable outputs: [{outs}]"
            );
        }
        let valid = inputs.join(", ");
        return format!(
            "{label} has no input or property {key:?}; valid inputs: [{valid}]; valid writable outputs: [{outs}]"
        );
    }
    let valid = inputs.join(", ");
    format!("{label} has no input or property {key:?}; valid inputs: [{valid}]")
}

fn required_input(engine: &NativeEngine, node: Handle, key: &str) -> Result<Handle> {
    resolve_io_socket(engine, node, key, true)?
        .ok_or_else(|| invalid(&format_missing_socket(engine, node, None, key, true)))
}

fn required_output(engine: &NativeEngine, node: Handle, key: &str) -> Result<Handle> {
    resolve_io_socket(engine, node, key, false)?
        .ok_or_else(|| invalid(&format_missing_socket(engine, node, None, key, false)))
}

fn required_input_for(
    engine: &NativeEngine,
    node: Handle,
    node_id: u32,
    key: &str,
) -> Result<Handle> {
    resolve_io_socket(engine, node, key, true)?
        .ok_or_else(|| invalid(&format_missing_socket(engine, node, Some(node_id), key, true)))
}

fn required_output_for(
    engine: &NativeEngine,
    node: Handle,
    node_id: u32,
    key: &str,
) -> Result<Handle> {
    resolve_io_socket(engine, node, key, false)?
        .ok_or_else(|| invalid(&format_missing_socket(engine, node, Some(node_id), key, false)))
}

fn socket_float_value(engine: &NativeEngine, socket: Handle) -> Result<f32> {
    let value = engine.value(socket).map_err(shim_err)?;
    let Some(default) = value.follow("default_value") else {
        return Err(invalid("socket has no default value"));
    };
    match default.ty() {
        "bNodeSocketValueFloat" => Ok(default.float("value")),
        "bNodeSocketValueInt" => Ok(default.int("value") as f32),
        "bNodeSocketValueBoolean" => Ok(f32::from(default.int("value") != 0)),
        other => Err(invalid(&format!("socket default is {other}, not a number"))),
    }
}

fn socket_vec3_value(engine: &NativeEngine, socket: Handle) -> Result<[f32; 3]> {
    let value = engine.value(socket).map_err(shim_err)?;
    let Some(default) = value.follow("default_value") else {
        return Err(invalid("socket has no default value"));
    };
    let [x, y, z, _] = default.floats::<4>("value");
    Ok([x, y, z])
}

fn socket_color_value(engine: &NativeEngine, socket: Handle) -> Result<[f32; 4]> {
    let value = engine.value(socket).map_err(shim_err)?;
    let Some(default) = value.follow("default_value") else {
        return Err(invalid("socket has no default value"));
    };
    let rgba = default.floats::<4>("value");
    if rgba == [0.0; 4] && default.ty() == "bNodeSocketValueVector" {
        let [r, g, b, _] = rgba;
        return Ok([r, g, b, 1.0]);
    }
    Ok(rgba)
}

fn socket_is_color(engine: &NativeEngine, socket: Handle) -> Result<bool> {
    let value = engine.value(socket).map_err(shim_err)?;
    Ok(value.int("type") == 2)
}

fn socket_is_vector(engine: &NativeEngine, socket: Handle) -> Result<bool> {
    let value = engine.value(socket).map_err(shim_err)?;
    Ok(value.int("type") == 1)
}

fn socket_is_bool(engine: &NativeEngine, socket: Handle) -> Result<bool> {
    let value = engine.value(socket).map_err(shim_err)?;
    Ok(value.int("type") == 4)
}

fn socket_is_int(engine: &NativeEngine, socket: Handle) -> Result<bool> {
    let value = engine.value(socket).map_err(shim_err)?;
    Ok(value.int("type") == 6)
}

fn has_incoming_link(engine: &NativeEngine, tree: Handle, socket: Handle) -> Result<bool> {
    let old = socket.old();
    for link in engine.links(tree).map_err(shim_err)? {
        if engine.value(link).map_err(shim_err)?.ptr("tosock") == old {
            return Ok(true);
        }
    }
    Ok(false)
}

fn incoming_link(
    engine: &NativeEngine,
    tree: Handle,
    socket: Handle,
) -> Result<Option<(Handle, u64)>> {
    let old = socket.old();
    for link in engine.links(tree).map_err(shim_err)? {
        let value = engine.value(link).map_err(shim_err)?;
        if value.ptr("tosock") == old {
            return Ok(Some((link, value.ptr("fromnode"))));
        }
    }
    Ok(None)
}

fn unlink_incoming(engine: &mut NativeEngine, tree: Handle, socket: Handle) -> Result<()> {
    let old = socket.old();
    let mut remove = Vec::new();
    for link in engine.links(tree).map_err(shim_err)? {
        if engine.value(link).map_err(shim_err)?.ptr("tosock") == old {
            remove.push(link);
        }
    }
    for link in remove {
        engine.remove_link(tree, link).map_err(shim_err)?;
    }
    Ok(())
}

fn output_has_cycle(
    engine: &NativeEngine,
    tree: Handle,
    src_node: Handle,
    dst_node: Handle,
) -> Result<bool> {
    if src_node == dst_node {
        return Ok(true);
    }
    let mut adjacency: HashMap<u64, Vec<u64>> = HashMap::new();
    for link in engine.links(tree).map_err(shim_err)? {
        let value = engine.value(link).map_err(shim_err)?;
        adjacency
            .entry(value.ptr("fromnode"))
            .or_default()
            .push(value.ptr("tonode"));
    }
    let mut stack = vec![dst_node.old()];
    let mut seen = HashSet::new();
    while let Some(node) = stack.pop() {
        if node == src_node.old() {
            return Ok(true);
        }
        if !seen.insert(node) {
            continue;
        }
        if let Some(next) = adjacency.get(&node) {
            stack.extend(next.iter().copied());
        }
    }
    Ok(false)
}

fn connect_sockets(
    engine: &mut NativeEngine,
    tree: Handle,
    from_node: Handle,
    from_socket: Handle,
    to_node: Handle,
    to_socket: Handle,
    replace: bool,
) -> Result<()> {
    if output_has_cycle(engine, tree, from_node, to_node)? {
        return Err(invalid("this link would feed the node back into itself | fix: link from a node that does not depend on the target"));
    }
    if replace && has_incoming_link(engine, tree, to_socket)? {
        unlink_incoming(engine, tree, to_socket)?;
    }
    engine
        .create_link(tree, from_node, from_socket, to_node, to_socket)
        .map_err(shim_err)?;
    Ok(())
}

fn connect_named(
    engine: &mut NativeEngine,
    tree: Handle,
    from_node: Handle,
    from_key: &str,
    to_node: Handle,
    to_key: &str,
    replace: bool,
) -> Result<()> {
    let from_socket = required_output(engine, from_node, from_key)?;
    let to_socket = required_input(engine, to_node, to_key)?;
    connect_sockets(
        engine,
        tree,
        from_node,
        from_socket,
        to_node,
        to_socket,
        replace,
    )
}

fn set_node_float_socket(engine: &mut NativeEngine, node: Handle, key: &str, value: f32) -> Result {
    let socket = required_input(engine, node, key)?;
    engine.set_socket_float(socket, value).map_err(shim_err)
}

fn set_node_color_socket(
    engine: &mut NativeEngine,
    node: Handle,
    key: &str,
    value: [f32; 4],
) -> Result {
    let socket = required_input(engine, node, key)?;
    engine.set_socket_color(socket, value).map_err(shim_err)
}

fn set_node_vector_socket(
    engine: &mut NativeEngine,
    node: Handle,
    key: &str,
    value: [f32; 3],
) -> Result {
    let socket = required_input(engine, node, key)?;
    engine.set_socket_vector(socket, value).map_err(shim_err)
}

fn ensure_node_tree(engine: &mut NativeEngine, mat: Handle) -> Result<Handle> {
    engine.enable_nodes(mat).map_err(shim_err)?;
    engine
        .node_tree(mat)
        .map_err(shim_err)?
        .ok_or_else(|| invalid("material has no shader node tree"))
}

fn material_output_node(engine: &NativeEngine, tree: Handle) -> Result<Option<Handle>> {
    for node in engine.nodes(tree).map_err(shim_err)? {
        if node_idname(engine, node)? == "ShaderNodeOutputMaterial" {
            return Ok(Some(node));
        }
    }
    Ok(None)
}

fn ordered_shader_nodes(engine: &NativeEngine, tree: Handle) -> Result<Vec<Handle>> {
    let mut principled = None;
    let mut others = Vec::new();
    for node in engine.nodes(tree).map_err(shim_err)? {
        let value = engine.value(node).map_err(shim_err)?;
        let idname = value.string("idname");
        let name = value.string("name");
        if matches!(idname, "ShaderNodeOutputMaterial" | "ShaderNodeOutputWorld") {
            continue;
        }
        if principled.is_none() && idname == "ShaderNodeBsdfPrincipled" && name == "Principled BSDF"
        {
            principled = Some(node);
        } else {
            others.push(node);
        }
    }
    if principled.is_none()
        && let Some(index) = others.iter().position(|&node| {
            engine
                .value(node)
                .is_ok_and(|value| value.string("idname") == "ShaderNodeBsdfPrincipled")
        })
    {
        principled = Some(others.remove(index));
    }
    let mut ordered = Vec::new();
    if let Some(node) = principled {
        ordered.push(node);
    }
    ordered.extend(others);
    Ok(ordered)
}

fn resolve_shader_node(
    ctx: &EngineCtx<'_>,
    mat_id: u32,
    tree: Handle,
    node_id: u32,
) -> Result<Handle> {
    if node_id == 0 {
        return material_output_node(ctx.engine, tree)?
            .ok_or_else(|| invalid("material has no output node"));
    }
    if let Some(&node) = ctx.map.shader_nodes.get(&(mat_id, node_id)) {
        ctx.engine.value(node).map_err(shim_err)?;
        return Ok(node);
    }
    if node_id == 1 {
        return ordered_shader_nodes(ctx.engine, tree)?
            .first()
            .copied()
            .ok_or_else(|| invalid("unknown shader node"));
    }
    Err(invalid("unknown shader node"))
}

const NODE_KINDS: &[&str] = &[
    "principled", "principled_bsdf", "principled_hair", "principled_hair_bsdf", "hair_bsdf",
    "glass", "glass_bsdf", "transparent", "transparent_bsdf", "diffuse", "diffuse_bsdf", "glossy",
    "glossy_bsdf", "refraction", "refraction_bsdf", "translucent", "translucent_bsdf", "toon",
    "toon_bsdf", "sheen", "sheen_bsdf", "metallic_bsdf", "subsurface_scattering",
    "subsurface_scattering_bsdf", "emission", "background_shader", "background", "mix_shader",
    "mix_closure", "add_shader", "add_closure", "holdout", "volume_scatter", "scatter_volume",
    "volume_absorption", "absorption_volume", "principled_volume", "volume_coefficients", "noise",
    "noise_texture", "voronoi", "voronoi_texture", "wave", "wave_texture", "brick",
    "brick_texture", "checker", "checker_texture", "gradient", "gradient_texture", "white_noise",
    "white_noise_texture", "gabor", "gabor_texture", "magic", "magic_texture", "image_tex",
    "image_texture", "environment_texture", "sky_texture", "ies_light", "color_ramp", "rgb_ramp",
    "curve_rgb", "rgb_curves", "vector_curves", "vector_curve", "curve_float", "float_curve", "ao",
    "ambient_occlusion", "bevel_node", "bevel", "tex_coord", "texture_coordinate", "uv_map",
    "uvmap", "vertex_color", "attribute", "mapping", "math", "vector_math", "mix_shader_color",
    "mix_color", "mix", "mix_float", "mix_vector", "mix_vector_non_uniform", "mix_rgb",
    "mix_rgb_legacy", "map_range", "vector_map_range", "clamp", "combine_xyz", "separate_xyz",
    "combine_color", "combine_rgb", "separate_color", "separate_rgb", "hsv", "hue_saturation",
    "bright_contrast", "brightness_contrast", "gamma", "invert", "light_falloff", "fresnel",
    "layer_weight", "bump", "normal_map", "normal", "displacement", "vector_displacement",
    "geometry", "new_geometry", "light_path", "camera_info", "hair_info", "object_info",
    "particle_info", "point_info", "wireframe", "blackbody", "wavelength", "rgb_to_bw", "color",
    "rgb", "value", "vector_rotate", "vector_transform", "scene_time", "set_normal", "tangent",
    "volume_info", "ray_portal_bsdf", "raycast", "radial_tiling", "boolean_math", "integer_math",
    "get_vector_component", "mix_closure_weight", "output", "material_output",
];

fn blender_idname(kind: &str) -> Result<String> {
    if kind.is_empty() {
        return Err(invalid("empty shader node kind"));
    }
    if kind.starts_with("ShaderNode") {
        return Ok(kind.to_owned());
    }
    if kind.starts_with("convert_") && kind.contains("_to_") {
        let mut pascal = String::from("ShaderNode");
        for part in kind.split('_') {
            let mut chars = part.chars();
            if let Some(first) = chars.next() {
                pascal.push(first.to_ascii_uppercase());
                pascal.extend(chars);
            }
        }
        return Ok(pascal);
    }
    let mapped = match kind {
        "principled" | "principled_bsdf" => "ShaderNodeBsdfPrincipled",
        "principled_hair" | "principled_hair_bsdf" => "ShaderNodeBsdfHairPrincipled",
        "hair_bsdf" => "ShaderNodeBsdfHair",
        "glass" | "glass_bsdf" => "ShaderNodeBsdfGlass",
        "transparent" | "transparent_bsdf" => "ShaderNodeBsdfTransparent",
        "diffuse" | "diffuse_bsdf" => "ShaderNodeBsdfDiffuse",
        "glossy" | "glossy_bsdf" => "ShaderNodeBsdfAnisotropic",
        "refraction" | "refraction_bsdf" => "ShaderNodeBsdfRefraction",
        "translucent" | "translucent_bsdf" => "ShaderNodeBsdfTranslucent",
        "toon" | "toon_bsdf" => "ShaderNodeBsdfToon",
        "sheen" | "sheen_bsdf" => "ShaderNodeBsdfSheen",
        "metallic_bsdf" => "ShaderNodeBsdfMetallic",
        "subsurface_scattering" | "subsurface_scattering_bsdf" => "ShaderNodeSubsurfaceScattering",
        "emission" => "ShaderNodeEmission",
        "background_shader" | "background" => "ShaderNodeBackground",
        "mix_shader" | "mix_closure" => "ShaderNodeMixShader",
        "add_shader" | "add_closure" => "ShaderNodeAddShader",
        "holdout" => "ShaderNodeHoldout",
        "volume_scatter" | "scatter_volume" => "ShaderNodeVolumeScatter",
        "volume_absorption" | "absorption_volume" => "ShaderNodeVolumeAbsorption",
        "principled_volume" => "ShaderNodeVolumePrincipled",
        "volume_coefficients" => "ShaderNodeVolumeCoefficients",
        "noise" | "noise_texture" => "ShaderNodeTexNoise",
        "voronoi" | "voronoi_texture" => "ShaderNodeTexVoronoi",
        "wave" | "wave_texture" => "ShaderNodeTexWave",
        "brick" | "brick_texture" => "ShaderNodeTexBrick",
        "checker" | "checker_texture" => "ShaderNodeTexChecker",
        "gradient" | "gradient_texture" => "ShaderNodeTexGradient",
        "white_noise" | "white_noise_texture" => "ShaderNodeTexWhiteNoise",
        "gabor" | "gabor_texture" => "ShaderNodeTexGabor",
        "magic" | "magic_texture" => "ShaderNodeTexMagic",
        "image_tex" | "image_texture" => "ShaderNodeTexImage",
        "environment_texture" => "ShaderNodeTexEnvironment",
        "sky_texture" => "ShaderNodeTexSky",
        "ies_light" => "ShaderNodeTexIES",
        "color_ramp" | "rgb_ramp" => "ShaderNodeValToRGB",
        "curve_rgb" | "rgb_curves" => "ShaderNodeRGBCurve",
        "vector_curves" | "vector_curve" => "ShaderNodeVectorCurve",
        "curve_float" | "float_curve" => "ShaderNodeFloatCurve",
        "ao" | "ambient_occlusion" => "ShaderNodeAmbientOcclusion",
        "bevel_node" | "bevel" => "ShaderNodeBevel",
        "tex_coord" | "texture_coordinate" => "ShaderNodeTexCoord",
        "uv_map" | "uvmap" => "ShaderNodeUVMap",
        "vertex_color" => "ShaderNodeVertexColor",
        "attribute" => "ShaderNodeAttribute",
        "mapping" => "ShaderNodeMapping",
        "math" => "ShaderNodeMath",
        "vector_math" => "ShaderNodeVectorMath",
        "mix_shader_color" => "ShaderNodeMixShader",
        "mix_color" | "mix" | "mix_float" | "mix_vector" | "mix_vector_non_uniform" | "mix_rgb" => {
            "ShaderNodeMix"
        }
        "mix_rgb_legacy" => "ShaderNodeMixRGB",
        "map_range" | "vector_map_range" => "ShaderNodeMapRange",
        "clamp" => "ShaderNodeClamp",
        "combine_xyz" => "ShaderNodeCombineXYZ",
        "separate_xyz" => "ShaderNodeSeparateXYZ",
        "combine_color" | "combine_rgb" => "ShaderNodeCombineColor",
        "separate_color" | "separate_rgb" => "ShaderNodeSeparateColor",
        "hsv" | "hue_saturation" => "ShaderNodeHueSaturation",
        "bright_contrast" | "brightness_contrast" => "ShaderNodeBrightContrast",
        "gamma" => "ShaderNodeGamma",
        "invert" => "ShaderNodeInvert",
        "light_falloff" => "ShaderNodeLightFalloff",
        "fresnel" => "ShaderNodeFresnel",
        "layer_weight" => "ShaderNodeLayerWeight",
        "bump" => "ShaderNodeBump",
        "normal_map" => "ShaderNodeNormalMap",
        "normal" => "ShaderNodeNormal",
        "displacement" => "ShaderNodeDisplacement",
        "vector_displacement" => "ShaderNodeVectorDisplacement",
        "geometry" | "new_geometry" => "ShaderNodeNewGeometry",
        "light_path" => "ShaderNodeLightPath",
        "camera_info" => "ShaderNodeCameraData",
        "hair_info" => "ShaderNodeHairInfo",
        "object_info" => "ShaderNodeObjectInfo",
        "particle_info" => "ShaderNodeParticleInfo",
        "point_info" => "ShaderNodePointInfo",
        "wireframe" => "ShaderNodeWireframe",
        "blackbody" => "ShaderNodeBlackbody",
        "wavelength" => "ShaderNodeWavelength",
        "rgb_to_bw" => "ShaderNodeRGBToBW",
        "color" | "rgb" => "ShaderNodeRGB",
        "value" => "ShaderNodeValue",
        "vector_rotate" => "ShaderNodeVectorRotate",
        "vector_transform" => "ShaderNodeVectorTransform",
        "scene_time" => "ShaderNodeSceneTime",
        "set_normal" => "ShaderNodeSetNormal",
        "tangent" => "ShaderNodeTangent",
        "volume_info" => "ShaderNodeVolumeInfo",
        "ray_portal_bsdf" => "ShaderNodeBsdfRayPortal",
        "raycast" => "ShaderNodeRaycast",
        "radial_tiling" => "ShaderNodeRadialTiling",
        "boolean_math" => "FunctionNodeBooleanMath",
        "integer_math" => "FunctionNodeIntegerMath",
        "get_vector_component" => "ShaderNodeSeparateXYZ",
        "mix_closure_weight" => "ShaderNodeMixShader",
        "output" | "material_output" => "ShaderNodeOutputMaterial",
        other => {
            let close = ba_shape::shape::diag::nearest(other, NODE_KINDS, 3).join("\", \"");
            return Err(invalid(&if close.is_empty() {
                format!("shader node \"{other}\" does not exist | fix: pick a node name from `ba guide shaders`")
            } else {
                format!("shader node \"{other}\" does not exist; the closest is \"{close}\" | fix: use the exact name")
            }));
        }
    };
    Ok(mapped.to_owned())
}

fn property_path(idname: &str, key: &str) -> Option<&'static str> {
    let key = norm_name(key);
    
    match idname {
        "ShaderNodeBsdfPrincipled" => match key.as_str() {
            "distribution" => Some("distribution"),
            "subsurfacemethod" | "method" => Some("subsurface_method"),
            _ => None,
        },
        "ShaderNodeBsdfGlass"
        | "ShaderNodeBsdfAnisotropic"
        | "ShaderNodeBsdfGlossy"
        | "ShaderNodeBsdfRefraction" => match key.as_str() {
            "distribution" => Some("distribution"),
            _ => None,
        },
        "ShaderNodeBsdfMetallic" => match key.as_str() {
            "distribution" => Some("distribution"),
            "fresneltype" => Some("fresnel_type"),
            _ => None,
        },
        "ShaderNodeBsdfSheen" => match key.as_str() {
            "distribution" => Some("distribution"),
            _ => None,
        },
        "ShaderNodeBsdfToon" => match key.as_str() {
            "component" => Some("component"),
            _ => None,
        },
        "ShaderNodeBsdfHair" => match key.as_str() {
            "component" => Some("component"),
            _ => None,
        },
        "ShaderNodeBsdfHairPrincipled" => match key.as_str() {
            "model" => Some("model"),
            "parametrization" | "parameterization" => Some("parametrization"),
            _ => None,
        },
        "ShaderNodeSubsurfaceScattering" => match key.as_str() {
            "method" | "falloff" => Some("falloff"),
            _ => None,
        },
        "ShaderNodeTexNoise" => match key.as_str() {
            "dimensions" | "noisedimensions" => Some("noise_dimensions"),
            "type" | "noisetype" => Some("noise_type"),
            "usenormalize" | "normalize" => Some("normalize"),
            _ => None,
        },
        "ShaderNodeTexVoronoi" => match key.as_str() {
            "dimensions" | "voronoidimensions" => Some("voronoi_dimensions"),
            "feature" => Some("feature"),
            "metric" | "distance" => Some("distance"),
            "usenormalize" | "normalize" => Some("normalize"),
            _ => None,
        },
        "ShaderNodeTexWave" => match key.as_str() {
            "wavetype" => Some("wave_type"),
            "bandsdirection" => Some("bands_direction"),
            "ringsdirection" => Some("rings_direction"),
            "profile" | "waveprofile" => Some("wave_profile"),
            _ => None,
        },
        "ShaderNodeTexBrick" => match key.as_str() {
            "offset" => Some("offset"),
            "offsetfrequency" | "offsetfreq" => Some("offset_frequency"),
            "squash" => Some("squash"),
            "squashfrequency" | "squashfreq" => Some("squash_frequency"),
            _ => None,
        },
        "ShaderNodeTexGradient" => match key.as_str() {
            "gradienttype" => Some("gradient_type"),
            _ => None,
        },
        "ShaderNodeTexWhiteNoise" => match key.as_str() {
            "dimensions" | "noisedimensions" => Some("noise_dimensions"),
            _ => None,
        },
        "ShaderNodeTexGabor" => match key.as_str() {
            "type" | "gabortype" => Some("gabor_type"),
            _ => None,
        },
        "ShaderNodeTexMagic" => match key.as_str() {
            "depth" | "turbulencedepth" => Some("turbulence_depth"),
            _ => None,
        },
        "ShaderNodeTexImage" => match key.as_str() {
            "interpolation" => Some("interpolation"),
            "extension" => Some("extension"),
            "projection" => Some("projection"),
            _ => None,
        },
        "ShaderNodeTexEnvironment" => match key.as_str() {
            "interpolation" => Some("interpolation"),
            "projection" => Some("projection"),
            _ => None,
        },
        "ShaderNodeTexSky" => match key.as_str() {
            "skytype" | "skymodel" => Some("sky_type"),
            "sundisc" => Some("sun_disc"),
            "sundirection" => Some("sun_direction"),
            "sunsize" => Some("sun_size"),
            "sunintensity" => Some("sun_intensity"),
            "sunelevation" => Some("sun_elevation"),
            "sunrotation" => Some("sun_rotation"),
            "altitude" => Some("altitude"),
            "airdensity" => Some("air_density"),
            "dustdensity" | "aerosoldensity" => Some("dust_density"),
            "ozonedensity" => Some("ozone_density"),
            "turbidity" => Some("turbidity"),
            "groundalbedo" => Some("ground_albedo"),
            _ => None,
        },
        "ShaderNodeTexIES" => match key.as_str() {
            "mode" => Some("mode"),
            "filepath" => Some("filepath"),
            _ => None,
        },
        "ShaderNodeAttribute" => match key.as_str() {
            "attribute" | "attributename" | "name" => Some("attribute_name"),
            "attributetype" => Some("attribute_type"),
            _ => None,
        },
        "ShaderNodeVertexColor" => match key.as_str() {
            "layername" | "attributename" | "name" => Some("layer_name"),
            _ => None,
        },
        "ShaderNodeUVMap" => match key.as_str() {
            "uvmap" | "name" => Some("uv_map"),
            "frominstancer" | "fromdupli" => Some("from_instancer"),
            _ => None,
        },
        "ShaderNodeNormalMap" => match key.as_str() {
            "space" => Some("space"),
            "uvmap" | "attribute" => Some("uv_map"),
            "convention" => Some("convention"),
            "base" => Some("base"),
            _ => None,
        },
        "ShaderNodeBump" => match key.as_str() {
            "invert" => Some("invert"),
            _ => None,
        },
        "ShaderNodeMapping" => match key.as_str() {
            "mappingtype" | "vectortype" => Some("vector_type"),
            _ => None,
        },
        "ShaderNodeDisplacement" | "ShaderNodeVectorDisplacement" => match key.as_str() {
            "space" => Some("space"),
            _ => None,
        },
        "ShaderNodeMath" => match key.as_str() {
            "mathtype" | "operation" => Some("operation"),
            "useclamp" | "clamp" | "doclamp" => Some("use_clamp"),
            _ => None,
        },
        "ShaderNodeVectorMath" => match key.as_str() {
            "mathtype" | "operation" => Some("operation"),
            _ => None,
        },
        "ShaderNodeMix" => match key.as_str() {
            "blendtype" | "mixtype" | "blend" => Some("blend_type"),
            "datatype" => Some("data_type"),
            "factormode" => Some("factor_mode"),
            "useclamp" | "clamp" | "clampfactor" => Some("clamp_factor"),
            "useclampresult" | "clampresult" => Some("clamp_result"),
            _ => None,
        },
        "ShaderNodeMixRGB" => match key.as_str() {
            "blendtype" | "mixtype" | "blend" => Some("blend_type"),
            "useclamp" | "clamp" | "clampresult" | "useclampresult" => Some("use_clamp"),
            _ => None,
        },
        "ShaderNodeMapRange" => match key.as_str() {
            "clamp" | "doclamp" | "useclamp" => Some("clamp"),
            "rangetype" | "interpolationtype" | "interpolation" => Some("interpolation_type"),
            "datatype" => Some("data_type"),
            _ => None,
        },
        "ShaderNodeAmbientOcclusion" => match key.as_str() {
            "samples" => Some("samples"),
            "inside" => Some("inside"),
            "onlylocal" => Some("only_local"),
            _ => None,
        },
        "ShaderNodeBevel" => match key.as_str() {
            "samples" => Some("samples"),
            _ => None,
        },
        "ShaderNodeCombineColor" | "ShaderNodeSeparateColor" => match key.as_str() {
            "colortype" | "mode" => Some("mode"),
            _ => None,
        },
        "ShaderNodeClamp" => match key.as_str() {
            "clamptype" => Some("clamp_type"),
            _ => None,
        },
        "ShaderNodeVectorRotate" => match key.as_str() {
            "rotationtype" => Some("rotation_type"),
            "invert" => Some("invert"),
            _ => None,
        },
        "ShaderNodeVectorTransform" => match key.as_str() {
            "vectortype" => Some("vector_type"),
            "convertfrom" => Some("convert_from"),
            "convertto" => Some("convert_to"),
            _ => None,
        },
        "ShaderNodeWireframe" => match key.as_str() {
            "usepixelsize" => Some("use_pixel_size"),
            _ => None,
        },
        _ => None,
    }
}

fn normalize_property_text(idname: &str, path: &str, value: &str) -> Result<String> {
    let text = value.trim();
    if matches!(
        path,
        "attribute_name" | "layer_name" | "uv_map" | "filepath"
    ) {
        return Ok(text.to_owned());
    }
    let lower = text.to_ascii_lowercase();
    match path {
        "interpolation" => match lower.as_str() {
            "linear" => Ok("Linear"),
            "closest" => Ok("Closest"),
            "cubic" => Ok("Cubic"),
            "smart" => Ok("Smart"),
            _ => Err(invalid(&format!("image interpolation {value:?} does not exist | fix: pass \"linear\", \"closest\", \"cubic\" or \"smart\""))),
        }
        .map(str::to_owned),
        "extension" => match lower.as_str() {
            "periodic" | "repeat" => Ok("REPEAT"),
            "clamp" | "extend" => Ok("EXTEND"),
            "black" | "clip" => Ok("CLIP"),
            "mirror" => Ok("MIRROR"),
            _ => Err(invalid(&format!("image extension {value:?} does not exist | fix: pass \"repeat\", \"extend\", \"clip\" or \"mirror\""))),
        }
        .map(str::to_owned),
        "projection" if idname == "ShaderNodeTexEnvironment" => match lower.as_str() {
            "equirectangular" => Ok("EQUIRECTANGULAR"),
            "mirror_ball" => Ok("MIRROR_BALL"),
            _ => Err(invalid(&format!(
                "environment projection {value:?} does not exist | fix: pass \"equirectangular\" or \"mirror_ball\""
            ))),
        }
        .map(str::to_owned),
        "wave_profile" => match lower.as_str() {
            "sin" | "sine" => Ok("SIN"),
            "saw" => Ok("SAW"),
            "tri" | "triangle" => Ok("TRI"),
            _ => Err(invalid(&format!("wave profile {value:?} does not exist | fix: pass \"sine\", \"saw\" or \"triangle\""))),
        }
        .map(str::to_owned),
        "rotation_type" => match lower.as_str() {
            "axis" => Ok("AXIS_ANGLE".to_owned()),
            _ => Ok(text
                .chars()
                .map(|c| match c {
                    ' ' | '-' => '_',
                    other => other,
                })
                .collect::<String>()
                .to_ascii_uppercase()),
        },
        // Blender's names, or the Cycles ones a document scene takes.
        "parametrization" => match lower.replace(['_', '-'], " ").as_str() {
            "color" | "direct coloring" => Ok("COLOR"),
            "melanin" | "melanin concentration" => Ok("MELANIN"),
            "absorption" | "absorption coefficient" => Ok("ABSORPTION"),
            _ => Err(invalid(&format!("hair parametrization {value:?} does not exist | fix: pass \"color\", \"melanin\" or \"absorption\""))),
        }
        .map(str::to_owned),
        "component" if idname == "ShaderNodeBsdfHair" => match lower.as_str() {
            "reflection" => Ok("Reflection"),
            "transmission" => Ok("Transmission"),
            _ => Err(invalid(&format!("hair component {value:?} does not exist | fix: pass \"reflection\" or \"transmission\""))),
        }
        .map(str::to_owned),
        _ => Ok(text
            .chars()
            .map(|c| match c {
                ' ' | '-' => '_',
                other => other,
            })
            .collect::<String>()
            .to_ascii_uppercase()),
    }
}

fn set_node_property(
    engine: &mut NativeEngine,
    node: Handle,
    path: &str,
    value: JsonValue,
) -> Result {
    engine.set_json(node, path, value).map_err(shim_err)
}

fn incoming_source_node(
    engine: &NativeEngine,
    tree: Handle,
    source_old: u64,
) -> Result<Option<Handle>> {
    for node in engine.nodes(tree).map_err(shim_err)? {
        if node.old() == source_old {
            return Ok(Some(node));
        }
    }
    Ok(None)
}

fn image_name_for_path(path: &str) -> String {
    Path::new(path)
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("Image")
        .to_owned()
}

fn validate_alpha(alpha: &str) -> Result<()> {
    if matches!(alpha, "straight" | "premul" | "none" | "auto") {
        Ok(())
    } else {
        Err(invalid(&format!("image alpha \"{alpha}\" does not exist | fix: pass \"straight\", \"premul\", \"none\" or \"auto\"")))
    }
}

fn set_image_colorspace(engine: &mut NativeEngine, image: Handle, space: &str) -> Result<()> {
    if space.is_empty() {
        return Err(invalid("the color space is empty | fix: pass \"sRGB\" for colors or \"Non-Color\" for data"));
    }
    engine
        .set_json(image, "colorspace_settings.name", json!(space))
        .map_err(shim_err)
}

fn set_image_alpha_metadata(engine: &mut NativeEngine, image: Handle, alpha: &str) -> Result<()> {
    validate_alpha(alpha)?;
    engine
        .set_json(image, "[\"baku_alpha\"]", json!(alpha))
        .map_err(shim_err)
}

fn read_image_handle(engine: &NativeEngine, node: Handle) -> Result<Option<Handle>> {
    let old = engine.value(node).map_err(shim_err)?.ptr("id");
    if old == 0 {
        return Ok(None);
    }
    Ok(engine
        .items(Kind::Image)
        .into_iter()
        .find(|image| image.old() == old))
}

fn node_idprop(engine: &NativeEngine, node: Handle, name: &str) -> Result<Option<JsonValue>> {
    match engine.get_json(node, &format!("[\"{name}\"]")) {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.code == BA_ERR_NOT_FOUND => Ok(None),
        Err(error) => Err(shim_err(error)),
    }
}

fn set_node_idprop(
    engine: &mut NativeEngine,
    node: Handle,
    name: &str,
    value: JsonValue,
) -> Result<()> {
    engine
        .set_json(node, &format!("[\"{name}\"]"), value)
        .map_err(shim_err)
}

fn set_node_image(engine: &mut NativeEngine, node: Handle, path: &str) -> Result<()> {
    let idname = node_idname(engine, node)?;
    let resolved = resolve_host_path(path.to_owned());
    let bytes = std::fs::read(&resolved).map_err(crate::io_at(&resolved))?;
    if idname == "ShaderNodeTexIES" {
        engine
            .set_json(node, "mode", json!("EXTERNAL"))
            .map_err(shim_err)?;
        engine
            .set_json(node, "filepath", json!(path))
            .map_err(shim_err)?;
        return Ok(());
    }
    if !matches!(
        idname.as_str(),
        "ShaderNodeTexImage" | "ShaderNodeTexEnvironment"
    ) {
        return Err(invalid("this node holds no image | fix: call it on an image_texture, environment_texture or ies_light node"));
    }
    let name = image_name_for_path(&resolved);
    let image = engine
        .create_packed_image(&name, &resolved, &bytes)
        .map_err(shim_err)?;
    match node_idprop(engine, node, "baku_colorspace")? {
        Some(JsonValue::String(space)) => set_image_colorspace(engine, image, &space)?,
        Some(_) => return Err(invalid("invalid node color space")),
        None => {}
    }
    if let Some(alpha) = node_idprop(engine, node, "baku_alpha_type")? {
        if let Some(alpha) = alpha.as_str() {
            set_image_alpha_metadata(engine, image, alpha)?;
        } else {
            return Err(invalid("invalid node alpha type"));
        }
    }
    engine.set_ptr(node, "id", Some(image)).map_err(shim_err)?;
    Ok(())
}

pub(crate) fn find_principled_bsdf(
    engine: &NativeEngine,
    mat: Handle,
) -> Result<Option<(Handle, Handle)>> {
    let Some(tree) = engine.node_tree(mat).map_err(shim_err)? else {
        return Ok(None);
    };
    for node in engine.nodes(tree).map_err(shim_err)? {
        if engine.value(node).map_err(shim_err)?.string("idname") == "ShaderNodeBsdfPrincipled" {
            return Ok(Some((node, tree)));
        }
    }
    Ok(None)
}

pub(crate) fn find_material(ctx: &mut EngineCtx<'_>, name: &str) -> Result<u32> {
    for material in ctx.engine.items(Kind::Material) {
        if read_id_name(ctx.engine, material) == name {
            return Ok(ctx.intern_material(material));
        }
    }
    let materials = ctx.engine.items(Kind::Material);
    let names: Vec<_> = materials.iter().map(|&mat| read_id_name(ctx.engine, mat)).collect();
    Err(crate::unknown_name("material", name, &names))
}

pub(crate) fn material_name(ctx: &mut EngineCtx<'_>, mat_id: u32) -> Result<String> {
    let mat = ctx.resolve_material(mat_id)?;
    Ok(read_id_name(ctx.engine, mat))
}

fn material_name_exists(engine: &NativeEngine, name: &str) -> bool {
    engine.document().has_id_name("MA", name)
}

fn material_ranges(
    colors: &[(&str, [f32; 3])],
    shares: &[(&str, f32)],
    amounts: &[(&str, f32)],
) -> Result<()> {
    for &(name, color) in colors {
        if color.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(invalid(&format!(
                "material {name} is {color:?} | fix: pass three numbers of 0 or more"
            )));
        }
    }
    for &(name, value) in shares {
        crate::within(&format!("material {name}"), value, 0.0, 1.0)?;
    }
    for &(name, value) in amounts {
        crate::within(&format!("material {name}"), value, 0.0, f32::MAX)?;
    }
    Ok(())
}

fn validate_ba_material(mat: &crate::film::BaMaterial) -> Result<()> {
    material_ranges(
        &[("base color", mat.rgb), ("emission color", mat.emission)],
        &[
            ("metallic", mat.metallic),
            ("roughness", mat.roughness),
            ("transmission", mat.transmission),
            ("bump", mat.bump),
        ],
        &[("emission strength", mat.strength), ("noise scale", mat.noise_scale)],
    )
}

fn validate_pbr(spec: &crate::physical::BaPbr) -> Result<()> {
    material_ranges(
        &[
            ("base color", spec.base_color),
            ("emission color", spec.emission),
            ("volume absorption color", spec.volume_absorption_color),
            ("volume scatter color", spec.volume_scatter_color),
        ],
        &[
            ("roughness", spec.roughness),
            ("metallic", spec.metallic),
            ("specular", spec.specular),
            ("coat", spec.coat),
            ("coat roughness", spec.coat_roughness),
            ("transmission", spec.transmission),
            ("subsurface", spec.sss),
            ("anisotropy", spec.aniso),
            ("bump", spec.bump),
        ],
        &[
            ("emission strength", spec.emission_strength),
            ("volume scatter density", spec.volume_scatter_density),
            ("volume absorption density", spec.volume_absorption_density),
            ("noise scale", spec.noise_scale),
        ],
    )?;
    crate::within("material index of refraction", spec.ior, 1.0, f32::MAX)?;
    crate::within("material volume anisotropy", spec.volume_anisotropy, -1.0, 1.0)?;
    if spec.thin_wall > 1 {
        return Err(invalid(&format!("material thin_wall is {} | fix: pass 0 or 1", spec.thin_wall)));
    }
    Ok(())
}

fn set_principled_float(engine: &mut NativeEngine, bsdf: Handle, name: &str, value: f32) -> Result {
    let socket = required_input(engine, bsdf, name)?;
    engine.set_socket_float(socket, value).map_err(shim_err)
}

fn set_principled_color(
    engine: &mut NativeEngine,
    bsdf: Handle,
    name: &str,
    rgba: [f32; 4],
) -> Result<()> {
    let socket = required_input(engine, bsdf, name)?;
    engine.set_socket_color(socket, rgba).map_err(shim_err)
}

fn set_principled_bool(engine: &mut NativeEngine, bsdf: Handle, name: &str, value: bool) -> Result {
    let socket = required_input(engine, bsdf, name)?;
    engine.set_socket_bool(socket, value).map_err(shim_err)
}

fn sync_legacy_material(
    engine: &mut NativeEngine,
    mat: Handle,
    rgba: [f32; 4],
    metallic: f32,
    roughness: f32,
) -> Result<()> {
    engine
        .set_json(
            mat,
            "diffuse_color",
            json!([rgba[0], rgba[1], rgba[2], rgba[3]]),
        )
        .map_err(shim_err)?;
    engine
        .set_json(mat, "roughness", json!(roughness))
        .map_err(shim_err)?;
    engine
        .set_json(mat, "metallic", json!(metallic))
        .map_err(shim_err)
}

fn add_bump_chain(
    engine: &mut NativeEngine,
    tree: Handle,
    bsdf: Handle,
    strength: f32,
    noise_scale: f32,
) -> Result<()> {
    let noise = create_node_template(engine, tree, "ShaderNodeTexNoise", "noise_texture")?;
    set_node_float_socket(engine, noise, "Scale", noise_scale)?;
    let bump = create_node_template(engine, tree, "ShaderNodeBump", "bump")?;
    set_node_float_socket(engine, bump, "Strength", strength)?;
    connect_named(engine, tree, noise, "Fac", bump, "Height", true)?;
    connect_named(engine, tree, bump, "Normal", bsdf, "Normal", true)?;
    Ok(())
}

fn create_material_handle(engine: &mut NativeEngine, name: &str) -> Result<Handle> {
    if name.is_empty() || name.contains('\0') {
        return Err(invalid("the material name is empty | fix: pass a non-empty name"));
    }
    if material_name_exists(engine, name) {
        return Err(invalid(&format!(
            "duplicate material name '{name}': this scene already has it | fix: edit it with s.find_material(\"{name}\")?.update(...), or start from an empty scene with `ba run --reset`"
        )));
    }
    engine.create(Kind::Material, name).map_err(shim_err)
}

fn apply_ba_material(
    engine: &mut NativeEngine,
    mat: Handle,
    material: &crate::film::BaMaterial,
) -> Result<()> {
    let tree = ensure_node_tree(engine, mat)?;
    let (bsdf, _) = find_principled_bsdf(engine, mat)?
        .ok_or_else(|| invalid("this material has no Principled BSDF, which this call edits | fix: edit its own nodes with .graph(), or make a new material with s.material(...)"))?;
    let base = [material.rgb[0], material.rgb[1], material.rgb[2], 1.0];
    set_principled_color(engine, bsdf, "Base Color", base)?;
    set_principled_float(engine, bsdf, "Metallic", material.metallic)?;
    set_principled_float(engine, bsdf, "Roughness", material.roughness)?;
    set_principled_color(
        engine,
        bsdf,
        "Emission Color",
        [
            material.emission[0],
            material.emission[1],
            material.emission[2],
            1.0,
        ],
    )?;
    set_principled_float(engine, bsdf, "Emission Strength", material.strength)?;
    set_principled_float(engine, bsdf, "Transmission Weight", material.transmission)?;
    sync_legacy_material(engine, mat, base, material.metallic, material.roughness)?;
    if material.bump > 0.0 {
        add_bump_chain(engine, tree, bsdf, material.bump, material.noise_scale)?;
    }
    Ok(())
}

fn apply_pbr_sockets(
    engine: &mut NativeEngine,
    bsdf: Handle,
    spec: &crate::physical::BaPbr,
) -> Result<()> {
    set_principled_color(
        engine,
        bsdf,
        "Base Color",
        [
            spec.base_color[0],
            spec.base_color[1],
            spec.base_color[2],
            1.0,
        ],
    )?;
    for (name, value) in [
        ("Metallic", spec.metallic),
        ("Roughness", spec.roughness),
        ("IOR", spec.ior),
        ("Specular IOR Level", spec.specular),
        ("Coat Weight", spec.coat),
        ("Coat Roughness", spec.coat_roughness),
        ("Transmission Weight", spec.transmission),
        ("Subsurface Weight", spec.sss),
        ("Anisotropic", spec.aniso),
        ("Emission Strength", spec.emission_strength),
    ] {
        set_principled_float(engine, bsdf, name, value)?;
    }
    set_principled_color(
        engine,
        bsdf,
        "Emission Color",
        [spec.emission[0], spec.emission[1], spec.emission[2], 1.0],
    )?;
    set_principled_bool(engine, bsdf, "Thin Wall", spec.thin_wall != 0)?;
    Ok(())
}

/// Pack homogeneous Beer-Lambert absorption and Henyey-Greenstein scattering into one
/// Principled Volume node, keeping the Cycles closure count at a single 32-closure medium.
fn install_principled_volume(
    engine: &mut NativeEngine,
    tree: Handle,
    absorption: [f32; 3],
    scatter: [f32; 3],
    anisotropy: f32,
) -> Result<Handle> {
    let absorption = absorption.map(|value| value.max(0.0));
    let scatter = scatter.map(|value| value.max(0.0));
    let density = (0..3)
        .map(|i| scatter[i] + absorption[i])
        .fold(0.0_f32, f32::max);
    let mut color = [0.0_f32, 0.0, 0.0, 1.0];
    let mut absorption_color = [1.0_f32; 4];
    for i in 0..3 {
        if density > 0.0 {
            color[i] = scatter[i] / density;
        }
        let rest = density - scatter[i];
        if rest > 0.0 {
            absorption_color[i] = (1.0 - (absorption[i] / rest).min(1.0)).powi(2);
        }
    }
    let node = create_node_template(engine, tree, "ShaderNodeVolumePrincipled", "principled_volume")?;
    set_node_color_socket(engine, node, "Color", color)?;
    set_node_float_socket(engine, node, "Density", density)?;
    for key in ["Color Attribute", "Density Attribute"] {
        let socket = required_input(engine, node, key)?;
        engine.set_socket_string(socket, "").map_err(shim_err)?;
    }
    set_node_float_socket(engine, node, "Anisotropy", anisotropy)?;
    set_node_color_socket(engine, node, "Absorption Color", absorption_color)?;
    set_node_float_socket(engine, node, "Emission Strength", 0.0)?;
    set_node_float_socket(engine, node, "Blackbody Intensity", 0.0)?;
    Ok(node)
}

fn apply_pbr_volume(
    engine: &mut NativeEngine,
    tree: Handle,
    spec: &crate::physical::BaPbr,
) -> Result<()> {
    let output = material_output_node(engine, tree)?
        .ok_or_else(|| invalid("material has no output node"))?;
    let absorption = spec.volume_absorption_density > 0.0;
    let scatter = spec.volume_scatter_density > 0.0;
    let (volume, out_key) = if absorption && scatter {
        let coefficients = spec
            .volume_absorption_color
            .map(|c| (1.0 - c).max(0.0) * spec.volume_absorption_density);
        let scatter_coefficients = spec
            .volume_scatter_color
            .map(|c| c.max(0.0) * spec.volume_scatter_density);
        let node = install_principled_volume(
            engine,
            tree,
            coefficients,
            scatter_coefficients,
            spec.volume_anisotropy,
        )?;
        (node, "Volume")
    } else if absorption {
        let node = create_node_template(
            engine,
            tree,
            "ShaderNodeVolumeAbsorption",
            "volume_absorption",
        )?;
        set_node_color_socket(
            engine,
            node,
            "Color",
            [
                spec.volume_absorption_color[0],
                spec.volume_absorption_color[1],
                spec.volume_absorption_color[2],
                1.0,
            ],
        )?;
        set_node_float_socket(engine, node, "Density", spec.volume_absorption_density)?;
        (node, "Volume")
    } else if scatter {
        let node = create_node_template(engine, tree, "ShaderNodeVolumeScatter", "volume_scatter")?;
        set_node_color_socket(
            engine,
            node,
            "Color",
            [
                spec.volume_scatter_color[0],
                spec.volume_scatter_color[1],
                spec.volume_scatter_color[2],
                1.0,
            ],
        )?;
        set_node_float_socket(engine, node, "Density", spec.volume_scatter_density)?;
        set_node_float_socket(engine, node, "Anisotropy", spec.volume_anisotropy)?;
        (node, "Volume")
    } else {
        return Ok(());
    };
    let out_socket = required_output(engine, volume, out_key)?;
    let dst = required_input(engine, output, "Volume")?;
    connect_sockets(engine, tree, volume, out_socket, output, dst, true)
}

fn graph_volume_present(meta: Option<&crate::optics::OpticsMatMeta>) -> bool {
    meta.is_some_and(|meta| {
        meta.absorption.iter().any(|value| *value > 0.0)
            || meta.scatter.iter().any(|value| *value > 0.0)
    })
}

fn graph_helper_node(
    node: &ba_data_abi::scene_graph::shader::Node,
    meta: Option<&crate::optics::OpticsMatMeta>,
) -> bool {
    if !graph_volume_present(meta) {
        return false;
    }
    match node.ty {
        "add_closure" | "emission" => true,
        "environment_texture" | "image_texture" => node
            .params
            .values()
            .any(|value| matches!(value, GraphValue::Asset(_))),
        _ => false,
    }
}

fn set_graph_node_param(
    engine: &mut NativeEngine,
    tree: Handle,
    node: Handle,
    idname: &str,
    key: &str,
    value: &GraphValue,
) -> Result {
    if idname == "ShaderNodeValToRGB" && key == "interpolate" {
        let GraphValue::Bool(flag) = value else {
            return Err(invalid("color ramp interpolate must be boolean"));
        };
        let interp = if *flag { "LINEAR" } else { "CONSTANT" };
        let (_, mode, hue, stops) = engine
            .read_color_ramp(node)
            .unwrap_or_else(|_| {
                (
                    interp.to_owned(),
                    "RGB".to_owned(),
                    "NEAR".to_owned(),
                    vec![(0.0, [0.0, 0.0, 0.0, 1.0]), (1.0, [1.0, 1.0, 1.0, 1.0])],
                )
            });
        return engine
            .set_color_ramp_full(node, interp, &mode, &hue, &stops)
            .map_err(shim_err);
    }
    if let Some((socket, is_input)) = resolve_writable_socket(engine, node, idname, key)? {
        if is_input {
            unlink_incoming(engine, tree, socket)?;
        }
        return match value {
            GraphValue::Bool(flag) => {
                if socket_is_bool(engine, socket)? {
                    engine.set_socket_bool(socket, *flag).map_err(shim_err)
                } else if socket_is_int(engine, socket)? {
                    engine
                        .set_socket_int(socket, i32::from(*flag))
                        .map_err(shim_err)
                } else {
                    engine
                        .set_socket_float(socket, f32::from(*flag))
                        .map_err(shim_err)
                }
            }
            GraphValue::I32(number) => {
                if socket_is_bool(engine, socket)? {
                    engine
                        .set_socket_bool(socket, *number != 0)
                        .map_err(shim_err)
                } else if socket_is_int(engine, socket)? {
                    engine.set_socket_int(socket, *number).map_err(shim_err)
                } else {
                    engine
                        .set_socket_float(socket, *number as f32)
                        .map_err(shim_err)
                }
            }
            GraphValue::U32(number) => {
                let number = i32::try_from(*number)
                    .map_err(|_| invalid("shader integer out of range"))?;
                if socket_is_bool(engine, socket)? {
                    engine
                        .set_socket_bool(socket, number != 0)
                        .map_err(shim_err)
                } else if socket_is_int(engine, socket)? {
                    engine.set_socket_int(socket, number).map_err(shim_err)
                } else {
                    engine
                        .set_socket_float(socket, number as f32)
                        .map_err(shim_err)
                }
            }
            GraphValue::F32(number) => {
                if socket_is_int(engine, socket)? {
                    engine
                        .set_socket_int(socket, *number as i32)
                        .map_err(shim_err)
                } else if socket_is_bool(engine, socket)? {
                    engine
                        .set_socket_bool(socket, *number != 0.0)
                        .map_err(shim_err)
                } else {
                    engine.set_socket_float(socket, *number).map_err(shim_err)
                }
            }
            GraphValue::F3(color) => {
                if socket_is_color(engine, socket)? {
                    engine
                        .set_socket_color(socket, [color[0], color[1], color[2], 1.0])
                        .map_err(shim_err)
                } else if socket_is_vector(engine, socket)? {
                    engine.set_socket_vector(socket, *color).map_err(shim_err)
                } else {
                    Err(invalid("shader vector parameter has incompatible socket"))
                }
            }
            GraphValue::Enum(text) | GraphValue::Str(text) => {
                if socket_is_string(engine, socket)? {
                    engine.set_socket_string(socket, text).map_err(shim_err)
                } else {
                    Err(invalid("shader string parameter has incompatible socket"))
                }
            }
            GraphValue::F2(_)
            | GraphValue::Affine(_)
            | GraphValue::Asset(_)
            | GraphValue::Array(_)
            | GraphValue::U64(_) => Err(invalid("unsupported shader node parameter value")),
        };
    }
    let Some(path) = property_path(idname, key) else {
        return Err(invalid(&format_missing_input_or_prop(engine, node, None, key)));
    };
    match value {
        GraphValue::Bool(flag) => set_node_property(engine, node, path, json!(flag)),
        GraphValue::I32(number) => set_node_property(engine, node, path, json!(number)),
        GraphValue::U32(number) => set_node_property(engine, node, path, json!(number)),
        GraphValue::F32(number) => set_node_property(engine, node, path, json!(number)),
        GraphValue::Enum(text) | GraphValue::Str(text) => {
            let text = normalize_property_text(idname, path, text)?;
            set_node_property(engine, node, path, json!(text))
        }
        GraphValue::F3(color) => set_node_property(engine, node, path, json!(color)),
        GraphValue::F2(_)
        | GraphValue::Affine(_)
        | GraphValue::Asset(_)
        | GraphValue::Array(_)
        | GraphValue::U64(_) => Err(invalid(&format!(
            "{idname} has unsupported property {key:?}"
        ))),
    }
}

fn install_graph_volume(
    engine: &mut NativeEngine,
    tree: Handle,
    output: Handle,
    meta: &crate::optics::OpticsMatMeta,
) -> Result<()> {
    let absorption_density = meta
        .absorption
        .iter()
        .copied()
        .fold(0.0_f32, f32::max);
    let scatter_density = meta.scatter.iter().copied().fold(0.0_f32, f32::max);
    let (volume, out_key): (Handle, &str) = if absorption_density > 0.0 && scatter_density > 0.0 {
        let node = install_principled_volume(
            engine,
            tree,
            meta.absorption,
            meta.scatter,
            meta.anisotropy,
        )?;
        (node, "Volume")
    } else if absorption_density > 0.0 {
        let node = create_node_template(
            engine,
            tree,
            "ShaderNodeVolumeAbsorption",
            "absorption_volume",
        )?;
        set_node_color_socket(
            engine,
            node,
            "Color",
            [
                (1.0 - meta.absorption[0] / absorption_density).clamp(0.0, 1.0),
                (1.0 - meta.absorption[1] / absorption_density).clamp(0.0, 1.0),
                (1.0 - meta.absorption[2] / absorption_density).clamp(0.0, 1.0),
                1.0,
            ],
        )?;
        set_node_float_socket(engine, node, "Density", absorption_density)?;
        (node, "Volume")
    } else if scatter_density > 0.0 {
        let node = create_node_template(
            engine,
            tree,
            "ShaderNodeVolumeScatter",
            "scatter_volume",
        )?;
        set_node_color_socket(
            engine,
            node,
            "Color",
            [
                meta.scatter[0] / scatter_density,
                meta.scatter[1] / scatter_density,
                meta.scatter[2] / scatter_density,
                1.0,
            ],
        )?;
        set_node_float_socket(engine, node, "Density", scatter_density)?;
        set_node_float_socket(engine, node, "Anisotropy", meta.anisotropy)?;
        (node, "Volume")
    } else {
        return Ok(());
    };
    let from = required_output(engine, volume, out_key)?;
    let to = required_input(engine, output, "Volume")?;
    connect_sockets(engine, tree, volume, from, output, to, true)
}

/// The image files that a material graph names by hash, and the images made of them.
pub(crate) struct GraphImages<'a> {
    pub name: String,
    pub files: &'a ba_data_abi::scene_graph::AssetIndex,
    pub made: HashMap<(ba_data_abi::scene_graph::H, String), Handle>,
}

impl GraphImages<'_> {
    /// Give an image node its image.
    fn bind(
        &mut self,
        engine: &mut NativeEngine,
        node: Handle,
        params: &std::collections::BTreeMap<&'static str, GraphValue>,
    ) -> Result {
        let Some(GraphValue::Asset(hash)) = params.get("filename") else {
            return Err(invalid("an image node names no image"));
        };
        let space = match params.get("colorspace") {
            Some(GraphValue::Str(space)) => space.clone(),
            _ => "sRGB".to_owned(),
        };
        let key = (*hash, space);
        let image = match self.made.get(&key) {
            Some(&image) => image,
            None => {
                let file = (self.files.0)
                    .get(&hash[..16])
                    .ok_or_else(|| invalid("an image is missing"))?;
                let name = format!("{}.{}", self.name, self.made.len());
                let image = store_image_for_node(engine, &name, "", file, &key.1)?;
                self.made.insert(key, image);
                image
            }
        };
        engine.set_ptr(node, "id", Some(image)).map_err(shim_err)
    }
}

pub(crate) fn install_material_graph(
    engine: &mut NativeEngine,
    mat_h: Handle,
    graph: &ba_data_abi::scene_graph::MaterialGraph,
    meta: Option<&crate::optics::OpticsMatMeta>,
) -> Result {
    install_graph(engine, mat_h, graph, meta, None)
}

pub(crate) fn install_textured_graph(
    engine: &mut NativeEngine,
    mat_h: Handle,
    graph: &ba_data_abi::scene_graph::MaterialGraph,
    images: &mut GraphImages<'_>,
) -> Result {
    install_graph(engine, mat_h, graph, None, Some(images))
}

fn install_graph(
    engine: &mut NativeEngine,
    mat_h: Handle,
    graph: &ba_data_abi::scene_graph::MaterialGraph,
    meta: Option<&crate::optics::OpticsMatMeta>,
    mut images: Option<&mut GraphImages<'_>>,
) -> Result {
    if engine.kind(mat_h).map_err(shim_err)? != Kind::Material {
        return Err(invalid("expected a material"));
    }
    if engine.node_tree(mat_h).map_err(shim_err)?.is_some() {
        engine.remove_node_tree(mat_h).map_err(shim_err)?;
    }
    engine.enable_nodes(mat_h).map_err(shim_err)?;
    let tree = engine
        .node_tree(mat_h)
        .map_err(shim_err)?
        .ok_or_else(|| invalid("material has no shader node tree"))?;
    let output = material_output_node(engine, tree)?
        .ok_or_else(|| invalid("material has no output node"))?;
    let existing_principled = ordered_shader_nodes(engine, tree)?
        .into_iter()
        .find(|&node| {
            engine
                .value(node)
                .is_ok_and(|value| value.string("idname") == "ShaderNodeBsdfPrincipled")
        });
    let mut handles: HashMap<u32, Handle> = HashMap::new();
    let mut skipped: HashSet<u32> = HashSet::new();
    for (&id, node) in &graph.nodes {
        if graph_helper_node(node, meta) {
            skipped.insert(id);
        }
    }
    let mut ids: Vec<u32> = graph.nodes.keys().copied().collect();
    ids.sort_unstable();
    for id in ids {
        if skipped.contains(&id) {
            continue;
        }
        let node = &graph.nodes[&id];
        let idname = blender_idname(node.ty)?;
        let handle = if id == 1
            && node.ty == "principled_bsdf"
            && let Some(existing) = existing_principled
        {
            existing
        } else {
            create_node_template(engine, tree, &idname, node.ty)?
        };
        if idname == "ShaderNodeMix" {
            set_node_property(engine, handle, "data_type", json!("RGBA"))?;
        }
        let image = images.as_mut().filter(|_| node.ty == "image_texture");
        let textured = image.is_some();
        if let Some(images) = image {
            images.bind(engine, handle, &node.params)?;
        }
        for (&key, value) in &node.params {
            if textured && matches!(key, "filename" | "colorspace" | "alpha_type") {
                continue;
            }
            if idname == "ShaderNodeValToRGB" && key == "color_ramp" {
                continue;
            }
            if idname == "ShaderNodeAttribute" && matches!(key, "missing" | "missing_alpha") {
                continue;
            }
            let value = match (node.ty, key, value) {
                ("attribute", "attribute", GraphValue::Str(name)) => {
                    GraphValue::Str(
                        name.strip_prefix(".cycles.attr.")
                            .unwrap_or(name)
                            .to_owned(),
                    )
                }
                _ => value.clone(),
            };
            set_graph_node_param(engine, tree, handle, &idname, key, &value)?;
        }
        if idname == "ShaderNodeValToRGB"
            && let Some(meta) = meta
            && !meta.ramp_stops.is_empty()
        {
            engine
                .set_color_ramp(handle, "LINEAR", &meta.ramp_stops)
                .map_err(shim_err)?;
        }
        handles.insert(id, handle);
    }
    for link in &graph.links {
        if skipped.contains(&link.src) || (link.dst != 0 && skipped.contains(&link.dst)) {
            continue;
        }
        let src = *handles
            .get(&link.src)
            .ok_or_else(|| invalid("shader link source node was not created"))?;
        if link.dst == 0 {
            let inlet = match link.inlet {
                "surface" => "Surface",
                "volume" => "Volume",
                "displacement" => "Displacement",
                other => {
                    return Err(invalid(&format!(
                        "unsupported material output inlet {other:?}"
                    )));
                }
            };
            let from = required_output(engine, src, link.out)?;
            let to = required_input(engine, output, inlet)?;
            connect_sockets(engine, tree, src, from, output, to, true)?;
            continue;
        }
        let dst = *handles
            .get(&link.dst)
            .ok_or_else(|| invalid("shader link destination node was not created"))?;
        connect_named(engine, tree, src, link.out, dst, link.inlet, true)?;
    }
    if let Some(meta) = meta
        && graph_volume_present(Some(meta))
    {
        // Reconnect a skipped add_closure surface root directly to Material Output.
        let has_surface = graph.links.iter().any(|link| {
            link.dst == 0
                && link.inlet == "surface"
                && !skipped.contains(&link.src)
        });
        if !has_surface {
            for link in &graph.links {
                if link.dst != 0 || link.inlet != "surface" || !skipped.contains(&link.src) {
                    continue;
                }
                if let Some(inner) = graph
                    .links
                    .iter()
                    .find(|inner| inner.dst == link.src && inner.inlet == "closure1")
                {
                    let src = *handles
                        .get(&inner.src)
                        .ok_or_else(|| invalid("shader surface root was not created"))?;
                    let from = required_output(engine, src, inner.out)?;
                    let to = required_input(engine, output, "Surface")?;
                    connect_sockets(engine, tree, src, from, output, to, true)?;
                }
            }
        }
        install_graph_volume(engine, tree, output, meta)?;
    }
    Ok(())
}

fn incoming_link_endpoints(
    engine: &NativeEngine,
    tree: Handle,
    socket: Handle,
) -> Result<Option<(Handle, Handle)>> {
    let old = socket.old();
    let mut found = None;
    for link in engine.links(tree).map_err(shim_err)? {
        let value = engine.value(link).map_err(shim_err)?;
        if value.ptr("tosock") == old {
            found = Some((value.ptr("fromnode"), value.ptr("fromsock")));
            break;
        }
    }
    let Some((from_node_old, from_sock_old)) = found else {
        return Ok(None);
    };
    let Some(from_node) = engine
        .nodes(tree)
        .map_err(shim_err)?
        .into_iter()
        .find(|n| n.old() == from_node_old)
    else {
        return Ok(None);
    };
    let Some(from_sock) = engine
        .outputs(from_node)
        .map_err(shim_err)?
        .into_iter()
        .find(|s| s.old() == from_sock_old)
    else {
        return Ok(None);
    };
    Ok(Some((from_node, from_sock)))
}

pub(crate) fn has_node_label(engine: &NativeEngine, mat_h: Handle, marker: &str) -> Result<bool> {
    let Some(tree) = engine.node_tree(mat_h).map_err(shim_err)? else {
        return Ok(false);
    };
    for node in engine.nodes(tree).map_err(shim_err)? {
        let value = engine.value(node).map_err(shim_err)?;
        if value.string("label") == marker || value.string("name") == marker {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Append the universal snow-contact surface layer onto an existing
/// `NativeEngine` material node tree without rebuilding or disturbing any
/// existing nodes, textures, ramps, or node groups. Strictly idempotent via
/// `marker` stored on the outer gate `ShaderNodeMixShader`'s `label`.
pub(crate) fn splice_snow_contact_material(
    engine: &mut NativeEngine,
    mat_h: Handle,
    marker: &str,
) -> Result<bool> {
    if engine.kind(mat_h).map_err(shim_err)? != Kind::Material {
        return Err(invalid("expected a material"));
    }
    if engine.node_tree(mat_h).map_err(shim_err)?.is_none() {
        engine.enable_nodes(mat_h).map_err(shim_err)?;
    }
    let Some(tree) = engine.node_tree(mat_h).map_err(shim_err)? else {
        return Ok(false);
    };
    if has_node_label(engine, mat_h, marker)? {
        return Ok(false);
    }
    let Some(output) = material_output_node(engine, tree)? else {
        return Ok(false);
    };
    let surface_in = required_input(engine, output, "Surface")?;
    let Some((orig_node, orig_sock)) = incoming_link_endpoints(engine, tree, surface_in)? else {
        return Ok(false);
    };
    let is_principled = node_idname(engine, orig_node)? == "ShaderNodeBsdfPrincipled";
    let (fragment, pins) = crate::snow::build_snow_contact_fragment(is_principled)?;

    let mut handles: HashMap<u32, Handle> = HashMap::with_capacity(fragment.nodes.len());
    for (&id, node) in &fragment.nodes {
        let idname = blender_idname(node.ty)?;
        let handle = create_node_template(engine, tree, &idname, node.ty)?;
        if idname == "ShaderNodeMix" {
            set_node_property(engine, handle, "data_type", json!("RGBA"))?;
        }
        for (&key, value) in &node.params {
            if idname == "ShaderNodeAttribute" && matches!(key, "missing" | "missing_alpha") {
                continue;
            }
            let value = match (node.ty, key, value) {
                ("attribute", "attribute", GraphValue::Str(name)) => GraphValue::Str(
                    name.strip_prefix(".cycles.attr.")
                        .unwrap_or(name)
                        .to_owned(),
                ),
                _ => value.clone(),
            };
            set_graph_node_param(engine, tree, handle, &idname, key, &value)?;
        }
        handles.insert(id, handle);
    }
    for link in &fragment.links {
        let src = *handles
            .get(&link.src)
            .ok_or_else(|| invalid("snow contact link source missing"))?;
        let dst = *handles
            .get(&link.dst)
            .ok_or_else(|| invalid("snow contact link destination missing"))?;
        connect_named(engine, tree, src, link.out, dst, link.inlet, true)?;
    }

    let outer_gate = handles[&pins.outer_gate];
    engine
        .set_str(outer_gate, "label", marker)
        .map_err(shim_err)?;

    if let Some(p) = pins.principled {
        let bc_in = required_input(engine, orig_node, "base_color")?;
        let bc_mul = handles[&p.base_color_mul];
        let bc_mul_in = required_input(engine, bc_mul, "vector1")?;
        if let Some((src_n, src_s)) = incoming_link_endpoints(engine, tree, bc_in)? {
            connect_sockets(engine, tree, src_n, src_s, bc_mul, bc_mul_in, true)?;
        } else {
            let [r, g, b, _] = socket_color_value(engine, bc_in)?;
            engine
                .set_socket_vector(bc_mul_in, [r, g, b])
                .map_err(shim_err)?;
        }
        let bc_mul_out = required_output(engine, bc_mul, "vector")?;
        connect_sockets(engine, tree, bc_mul, bc_mul_out, orig_node, bc_in, true)?;

        let r_in = required_input(engine, orig_node, "roughness")?;
        let r_mul = handles[&p.rough_mul];
        let r_mul_in = required_input(engine, r_mul, "value1")?;
        if let Some((src_n, src_s)) = incoming_link_endpoints(engine, tree, r_in)? {
            connect_sockets(engine, tree, src_n, src_s, r_mul, r_mul_in, true)?;
        } else {
            let val = socket_float_value(engine, r_in)?;
            engine.set_socket_float(r_mul_in, val).map_err(shim_err)?;
        }
        let r_mul_out = required_output(engine, r_mul, "value")?;
        connect_sockets(engine, tree, r_mul, r_mul_out, orig_node, r_in, true)?;

        if let Ok(c_in) = required_input(engine, orig_node, "coat") {
            let c_max = handles[&p.coat_max];
            let c_max_in = required_input(engine, c_max, "value1")?;
            if let Some((src_n, src_s)) = incoming_link_endpoints(engine, tree, c_in)? {
                connect_sockets(engine, tree, src_n, src_s, c_max, c_max_in, true)?;
            } else {
                let val = socket_float_value(engine, c_in)?;
                engine.set_socket_float(c_max_in, val).map_err(shim_err)?;
                if val <= 0.0 {
                    if let Ok(ior_in) = required_input(engine, orig_node, "coat_ior")
                        && !has_incoming_link(engine, tree, ior_in)?
                    {
                        engine.set_socket_float(ior_in, 1.333).map_err(shim_err)?;
                    }
                    if let Ok(cr_in) = required_input(engine, orig_node, "coat_roughness")
                        && !has_incoming_link(engine, tree, cr_in)?
                    {
                        engine.set_socket_float(cr_in, 0.14).map_err(shim_err)?;
                    }
                }
            }
            let c_max_out = required_output(engine, c_max, "value")?;
            connect_sockets(engine, tree, c_max, c_max_out, orig_node, c_in, true)?;
        }

        let frosted = handles[&pins.frosted_mix];
        let frosted_c1 = required_input(engine, frosted, "closure1")?;
        connect_sockets(engine, tree, orig_node, orig_sock, frosted, frosted_c1, true)?;
    } else if let Some(damp_id) = pins.closure_damp {
        let damp = handles[&damp_id];
        let damp_c1 = required_input(engine, damp, "closure1")?;
        connect_sockets(engine, tree, orig_node, orig_sock, damp, damp_c1, true)?;
    }

    let outer_c1 = required_input(engine, outer_gate, "closure1")?;
    connect_sockets(engine, tree, orig_node, orig_sock, outer_gate, outer_c1, true)?;
    let outer_out = required_output(engine, outer_gate, "closure")?;
    connect_sockets(engine, tree, outer_gate, outer_out, output, surface_in, true)?;
    Ok(true)
}

pub(crate) fn create_material(
    ctx: &mut EngineCtx<'_>,
    name: &str,
    mat: &crate::film::BaMaterial,
) -> Result<u32> {
    validate_ba_material(mat)?;
    let handle = create_material_handle(ctx.engine, name)?;
    apply_ba_material(ctx.engine, handle, mat)?;
    let id = ctx.intern_material(handle);
    ctx.mark_edited();
    Ok(id)
}

pub(crate) fn create_pbr(
    ctx: &mut EngineCtx<'_>,
    name: &str,
    spec: &crate::physical::BaPbr,
) -> Result<u32> {
    validate_pbr(spec)?;
    let handle = create_material_handle(ctx.engine, name)?;
    let tree = ensure_node_tree(ctx.engine, handle)?;
    let (bsdf, _) = find_principled_bsdf(ctx.engine, handle)?
        .ok_or_else(|| invalid("this material has no Principled BSDF, which this call edits | fix: edit its own nodes with .graph(), or make a new material with s.material(...)"))?;
    apply_pbr_sockets(ctx.engine, bsdf, spec)?;
    let base = [
        spec.base_color[0],
        spec.base_color[1],
        spec.base_color[2],
        1.0,
    ];
    sync_legacy_material(ctx.engine, handle, base, spec.metallic, spec.roughness)?;
    if spec.bump > 0.0 {
        add_bump_chain(ctx.engine, tree, bsdf, spec.bump, spec.noise_scale)?;
    }
    apply_pbr_volume(ctx.engine, tree, spec)?;
    let id = ctx.intern_material(handle);
    ctx.mark_edited();
    Ok(id)
}

pub(crate) fn set_pbr(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    spec: &crate::physical::BaPbr,
) -> Result {
    validate_pbr(spec)?;
    let mat = ctx.resolve_material(mat_id)?;
    let tree = ensure_node_tree(ctx.engine, mat)?;
    let (bsdf, _) = find_principled_bsdf(ctx.engine, mat)?
        .ok_or_else(|| invalid("this material has no Principled BSDF, which this call edits | fix: edit its own nodes with .graph(), or make a new material with s.material(...)"))?;
    apply_pbr_sockets(ctx.engine, bsdf, spec)?;
    let base = [
        spec.base_color[0],
        spec.base_color[1],
        spec.base_color[2],
        1.0,
    ];
    sync_legacy_material(ctx.engine, mat, base, spec.metallic, spec.roughness)?;
    let mut bump_node = None;
    let mut noise_node = None;
    for node in ctx.engine.nodes(tree).map_err(shim_err)? {
        let idname = node_idname(ctx.engine, node)?;
        match idname.as_str() {
            "ShaderNodeBump" if bump_node.is_none() => bump_node = Some(node),
            "ShaderNodeTexNoise" if noise_node.is_none() => noise_node = Some(node),
            _ => {}
        }
    }
    if let Some(noise) = noise_node {
        let socket = required_input(ctx.engine, noise, "Scale")?;
        ctx.engine
            .set_socket_float(socket, spec.noise_scale)
            .map_err(shim_err)?;
    }
    if let Some(bump) = bump_node {
        let socket = required_input(ctx.engine, bump, "Strength")?;
        ctx.engine
            .set_socket_float(socket, spec.bump)
            .map_err(shim_err)?;
    } else if spec.bump > 0.0 {
        let normal = required_input(ctx.engine, bsdf, "Normal")?;
        if !has_incoming_link(ctx.engine, tree, normal)? {
            add_bump_chain(ctx.engine, tree, bsdf, spec.bump, spec.noise_scale)?;
        }
    }
    ctx.mark_edited();
    Ok(())
}

fn material_float_param(param: u32) -> Result<(&'static str, Option<&'static str>)> {
    Ok(match param {
        BA_MAT_METALLIC => ("Metallic", Some("metallic")),
        BA_MAT_ROUGHNESS => ("Roughness", Some("roughness")),
        BA_MAT_IOR => ("IOR", None),
        BA_MAT_ALPHA => ("Alpha", Some("alpha")),
        BA_MAT_SUBSURFACE => ("Subsurface Weight", None),
        BA_MAT_SUBSURFACE_SCALE => ("Subsurface Scale", None),
        BA_MAT_SPECULAR => ("Specular IOR Level", Some("specular_intensity")),
        BA_MAT_ANISOTROPIC => ("Anisotropic", None),
        BA_MAT_TRANSMISSION => ("Transmission Weight", None),
        BA_MAT_COAT => ("Coat Weight", None),
        BA_MAT_COAT_ROUGHNESS => ("Coat Roughness", None),
        BA_MAT_COAT_IOR => ("Coat IOR", None),
        BA_MAT_SHEEN => ("Sheen Weight", None),
        BA_MAT_SHEEN_ROUGHNESS => ("Sheen Roughness", None),
        BA_MAT_EMISSION_STRENGTH => ("Emission Strength", None),
        BA_MAT_THIN_FILM_THICKNESS => ("Thin Film Thickness", None),
        BA_MAT_THIN_FILM_IOR => ("Thin Film IOR", None),
        BA_MAT_DIFFUSE_ROUGHNESS => ("Diffuse Roughness", None),
        _ => return Err(invalid("unknown material float parameter")),
    })
}

fn material_color_param(param: u32) -> Result<(&'static str, bool, Option<&'static str>)> {
    Ok(match param {
        BA_MAT_BASE_COLOR => ("Base Color", false, Some("diffuse_color")),
        BA_MAT_EMISSION_COLOR => ("Emission Color", false, None),
        BA_MAT_SPECULAR_TINT => ("Specular Tint", false, None),
        BA_MAT_COAT_TINT => ("Coat Tint", false, None),
        BA_MAT_SHEEN_TINT => ("Sheen Tint", false, None),
        BA_MAT_SUBSURFACE_RADIUS => ("Subsurface Radius", true, None),
        _ => return Err(invalid("unknown material color parameter")),
    })
}

fn material_has_tree(engine: &NativeEngine, mat: Handle) -> Result<bool> {
    Ok(engine
        .value(mat)
        .map_err(shim_err)?
        .follow("nodetree")
        .is_some_and(|tree| tree.ty() == "bNodeTree"))
}

fn material_use_nodes(engine: &NativeEngine, mat: Handle) -> Result<bool> {
    let value = engine.value(mat).map_err(shim_err)?;
    Ok(value.field("use_nodes").is_none() || value.int("use_nodes") != 0)
}

fn principled_socket_name(engine: &NativeEngine, bsdf: Handle, name: &str) -> Result<Handle> {
    resolve_io_socket(engine, bsdf, name, true)?
        .ok_or_else(|| invalid(&format!("Principled BSDF has no input {name:?}")))
}

fn legacy_get_number(engine: &NativeEngine, mat: Handle, path: &str) -> Result<f32> {
    let value = engine.get_json(mat, path).map_err(shim_err)?;
    value
        .as_f64()
        .map(|v| v as f32)
        .or_else(|| value.as_i64().map(|v| v as f32))
        .or_else(|| value.as_bool().map(f32::from))
        .ok_or_else(|| invalid(&format!("material property {path:?} is not a number")))
}

fn json_rgba(value: &JsonValue) -> Result<[f32; 4]> {
    let Some(items) = value.as_array() else {
        return Err(invalid("material color property is not an array"));
    };
    if items.len() != 4 && items.len() != 3 {
        return Err(invalid("material color property has invalid length"));
    }
    let mut out = [0.0f32, 0.0, 0.0, 1.0];
    for (slot, item) in out.iter_mut().zip(items) {
        *slot = item
            .as_f64()
            .map(|v| v as f32)
            .ok_or_else(|| invalid("material color property is not numeric"))?;
    }
    Ok(out)
}

fn material_default_float(param: u32) -> Result<f32> {
    Ok(match param {
        BA_MAT_METALLIC => 0.0,
        BA_MAT_ROUGHNESS => 0.5,
        BA_MAT_IOR => 1.5,
        BA_MAT_ALPHA => 1.0,
        BA_MAT_SUBSURFACE => 0.0,
        BA_MAT_SUBSURFACE_SCALE => 0.005,
        BA_MAT_SPECULAR => 0.5,
        BA_MAT_ANISOTROPIC => 0.0,
        BA_MAT_TRANSMISSION => 0.0,
        BA_MAT_COAT => 0.0,
        BA_MAT_COAT_ROUGHNESS => 0.03,
        BA_MAT_COAT_IOR => 1.5,
        BA_MAT_SHEEN => 0.0,
        BA_MAT_SHEEN_ROUGHNESS => 0.5,
        BA_MAT_EMISSION_STRENGTH => 0.0,
        BA_MAT_THIN_FILM_THICKNESS => 0.0,
        BA_MAT_THIN_FILM_IOR => 1.33,
        BA_MAT_DIFFUSE_ROUGHNESS => 0.0,
        _ => return Err(invalid("unknown material float parameter")),
    })
}

fn material_default_color(param: u32) -> Result<[f32; 4]> {
    Ok(match param {
        BA_MAT_BASE_COLOR => [0.8, 0.8, 0.8, 1.0],
        BA_MAT_EMISSION_COLOR => [0.0, 0.0, 0.0, 1.0],
        BA_MAT_SPECULAR_TINT | BA_MAT_COAT_TINT | BA_MAT_SHEEN_TINT => [1.0, 1.0, 1.0, 1.0],
        BA_MAT_SUBSURFACE_RADIUS => [1.0, 0.2, 0.1, 1.0],
        _ => return Err(invalid("unknown material color parameter")),
    })
}

fn legacy_sidecar(
    engine: &NativeEngine,
    mat: Handle,
    prefix: &str,
    param: u32,
) -> Result<Option<JsonValue>> {
    let path = format!("[\"{prefix}{param}\"]");
    match engine.get_json(mat, &path) {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.code == BA_ERR_NOT_FOUND => Ok(None),
        Err(error) => Err(shim_err(error)),
    }
}

fn legacy_set_sidecar(
    engine: &mut NativeEngine,
    mat: Handle,
    prefix: &str,
    param: u32,
    value: JsonValue,
) -> Result<()> {
    let path = format!("[\"{prefix}{param}\"]");
    engine.set_json(mat, &path, value).map_err(shim_err)
}

pub(crate) fn material_set_float(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    param: u32,
    value: f32,
) -> Result {
    let (socket_name, legacy_path) = material_float_param(param)?;
    super::check_finite(value, socket_name)?;
    let mat = ctx.resolve_material(mat_id)?;
    let has_tree = material_has_tree(ctx.engine, mat)?;
    if has_tree {
        let (bsdf, _) = find_principled_bsdf(ctx.engine, mat)?
            .ok_or_else(|| invalid("this material has no Principled BSDF, which this call edits | fix: edit its own nodes with .graph(), or make a new material with s.material(...)"))?;
        let socket = principled_socket_name(ctx.engine, bsdf, socket_name)?;
        ctx.engine
            .set_socket_float(socket, value)
            .map_err(shim_err)?;
    } else if material_use_nodes(ctx.engine, mat)? {
        ensure_node_tree(ctx.engine, mat)?;
        let (bsdf, _) = find_principled_bsdf(ctx.engine, mat)?
            .ok_or_else(|| invalid("this material has no Principled BSDF, which this call edits | fix: edit its own nodes with .graph(), or make a new material with s.material(...)"))?;
        let socket = principled_socket_name(ctx.engine, bsdf, socket_name)?;
        ctx.engine
            .set_socket_float(socket, value)
            .map_err(shim_err)?;
    } else if let Some(path) = legacy_path {
        ctx.engine
            .set_json(mat, path, json!(value))
            .map_err(shim_err)?;
    } else {
        legacy_set_sidecar(ctx.engine, mat, "baku_mat_f_", param, json!(value))?;
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn material_get_float(ctx: &mut EngineCtx<'_>, mat_id: u32, param: u32) -> Result<f32> {
    let (socket_name, legacy_path) = material_float_param(param)?;
    let mat = ctx.resolve_material(mat_id)?;
    let has_tree = material_has_tree(ctx.engine, mat)?;
    let value = if has_tree {
        let (bsdf, _) = find_principled_bsdf(ctx.engine, mat)?
            .ok_or_else(|| invalid("this material has no Principled BSDF, which this call edits | fix: edit its own nodes with .graph(), or make a new material with s.material(...)"))?;
        let socket = principled_socket_name(ctx.engine, bsdf, socket_name)?;
        socket_float_value(ctx.engine, socket)?
    } else if material_use_nodes(ctx.engine, mat)? {
        return Err(invalid("material has no shader node tree"));
    } else if let Some(path) = legacy_path {
        match ctx.engine.get_json(mat, path) {
            Ok(_) => legacy_get_number(ctx.engine, mat, path)?,
            Err(error) if error.code == BA_ERR_NOT_FOUND => material_default_float(param)?,
            Err(error) => return Err(shim_err(error)),
        }
    } else if let Some(value) = legacy_sidecar(ctx.engine, mat, "baku_mat_f_", param)? {
        value
            .as_f64()
            .map(|v| v as f32)
            .ok_or_else(|| invalid("material float sidecar is not numeric"))?
    } else {
        material_default_float(param)?
    };
    Ok(value)
}

pub(crate) fn material_set_color(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    param: u32,
    rgba: [f32; 4],
) -> Result {
    if !rgba.iter().all(|v| v.is_finite()) {
        return Err(invalid(&format!("the material color is {rgba:?} | fix: pass finite numbers")));
    }
    let (socket_name, is_vector, legacy_path) = material_color_param(param)?;
    let mat = ctx.resolve_material(mat_id)?;
    let has_tree = material_has_tree(ctx.engine, mat)?;
    if has_tree {
        let (bsdf, _) = find_principled_bsdf(ctx.engine, mat)?
            .ok_or_else(|| invalid("this material has no Principled BSDF, which this call edits | fix: edit its own nodes with .graph(), or make a new material with s.material(...)"))?;
        let socket = principled_socket_name(ctx.engine, bsdf, socket_name)?;
        if is_vector {
            ctx.engine
                .set_socket_vector(socket, [rgba[0], rgba[1], rgba[2]])
                .map_err(shim_err)?;
        } else {
            ctx.engine
                .set_socket_color(socket, rgba)
                .map_err(shim_err)?;
        }
    } else if material_use_nodes(ctx.engine, mat)? {
        ensure_node_tree(ctx.engine, mat)?;
        let (bsdf, _) = find_principled_bsdf(ctx.engine, mat)?
            .ok_or_else(|| invalid("this material has no Principled BSDF, which this call edits | fix: edit its own nodes with .graph(), or make a new material with s.material(...)"))?;
        let socket = principled_socket_name(ctx.engine, bsdf, socket_name)?;
        if is_vector {
            ctx.engine
                .set_socket_vector(socket, [rgba[0], rgba[1], rgba[2]])
                .map_err(shim_err)?;
        } else {
            ctx.engine
                .set_socket_color(socket, rgba)
                .map_err(shim_err)?;
        }
    } else if let Some(path) = legacy_path {
        ctx.engine
            .set_json(mat, path, json!([rgba[0], rgba[1], rgba[2], rgba[3]]))
            .map_err(shim_err)?;
    } else {
        legacy_set_sidecar(
            ctx.engine,
            mat,
            "baku_mat_c_",
            param,
            json!([rgba[0], rgba[1], rgba[2], rgba[3]]),
        )?;
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn material_get_color(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    param: u32,
) -> Result<[f32; 4]> {
    let (socket_name, is_vector, legacy_path) = material_color_param(param)?;
    let mat = ctx.resolve_material(mat_id)?;
    let has_tree = material_has_tree(ctx.engine, mat)?;
    let value = if has_tree {
        let (bsdf, _) = find_principled_bsdf(ctx.engine, mat)?
            .ok_or_else(|| invalid("this material has no Principled BSDF, which this call edits | fix: edit its own nodes with .graph(), or make a new material with s.material(...)"))?;
        let socket = principled_socket_name(ctx.engine, bsdf, socket_name)?;
        if is_vector {
            let [r, g, b] = socket_vec3_value(ctx.engine, socket)?;
            [r, g, b, 1.0]
        } else {
            socket_color_value(ctx.engine, socket)?
        }
    } else if material_use_nodes(ctx.engine, mat)? {
        return Err(invalid("material has no shader node tree"));
    } else if let Some(path) = legacy_path {
        let value = ctx.engine.get_json(mat, path).map_err(shim_err)?;
        json_rgba(&value)?
    } else if let Some(value) = legacy_sidecar(ctx.engine, mat, "baku_mat_c_", param)? {
        json_rgba(&value)?
    } else {
        material_default_color(param)?
    };
    Ok(value)
}

pub(crate) fn shader_node_add(ctx: &mut EngineCtx<'_>, mat_id: u32, ty: &str) -> Result<u32> {
    let idname = blender_idname(ty)?;
    let mat = ctx.resolve_material(mat_id)?;
    let tree = ensure_node_tree(ctx.engine, mat)?;
    let node = create_node_template(ctx.engine, tree, &idname, ty)?;
    let node_id = ctx.map.next_shader_node.get(&mat_id).copied().unwrap_or(2).max(2);
    let next_id = node_id
        .checked_add(1)
        .ok_or_else(|| invalid("shader node id overflow"))?;
    ctx.map.next_shader_node.insert(mat_id, next_id);
    ctx.map.shader_nodes.insert((mat_id, node_id), node);
    ctx.mark_edited();
    Ok(node_id)
}

fn shader_node_handles(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    node_id: u32,
) -> Result<(Handle, Handle)> {
    let mat = ctx.resolve_material(mat_id)?;
    let tree = ctx
        .engine
        .node_tree(mat)
        .map_err(shim_err)?
        .ok_or_else(|| invalid("material has no shader node tree"))?;
    let node = resolve_shader_node(ctx, mat_id, tree, node_id)?;
    Ok((tree, node))
}

pub(crate) fn shader_set_float(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    node_id: u32,
    key: &str,
    value: f32,
) -> Result {
    super::check_finite(value, key)?;
    let (tree, node) = shader_node_handles(ctx, mat_id, node_id)?;
    let idname = node_idname(ctx.engine, node)?;
    if let Some((socket, is_input)) = resolve_writable_socket(ctx.engine, node, &idname, key)? {
        if is_input {
            unlink_incoming(ctx.engine, tree, socket)?;
        }
        if socket_is_int(ctx.engine, socket)? {
            ctx.engine
                .set_socket_int(socket, value as i32)
                .map_err(shim_err)?;
        } else if socket_is_bool(ctx.engine, socket)? {
            ctx.engine
                .set_socket_bool(socket, value != 0.0)
                .map_err(shim_err)?;
        } else {
            ctx.engine
                .set_socket_float(socket, value)
                .map_err(shim_err)?;
        }
    } else if idname == "ShaderNodeAttribute" && key == "missing_alpha" {
        // Cycles Attribute nodes default missing attributes to 0 in engine scenes
        // (matching install_material_graph); accept cleanly for snow_look_ex parity.
    } else if let Some(path) = property_path(&idname, key) {
        set_node_property(ctx.engine, node, path, json!(value))?;
    } else {
        return Err(invalid(&format_missing_input_or_prop(
            ctx.engine,
            node,
            Some(node_id),
            key,
        )));
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn shader_set_int(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    node_id: u32,
    key: &str,
    value: i32,
) -> Result {
    let (tree, node) = shader_node_handles(ctx, mat_id, node_id)?;
    let idname = node_idname(ctx.engine, node)?;
    if let Some((socket, is_input)) = resolve_writable_socket(ctx.engine, node, &idname, key)? {
        if is_input {
            unlink_incoming(ctx.engine, tree, socket)?;
        }
        if socket_is_bool(ctx.engine, socket)? {
            ctx.engine
                .set_socket_bool(socket, value != 0)
                .map_err(shim_err)?;
        } else if socket_is_int(ctx.engine, socket)? {
            ctx.engine.set_socket_int(socket, value).map_err(shim_err)?;
        } else {
            ctx.engine
                .set_socket_float(socket, value as f32)
                .map_err(shim_err)?;
        }
    } else if let Some(path) = property_path(&idname, key) {
        set_node_property(ctx.engine, node, path, json!(value))?;
    } else {
        return Err(invalid(&format_missing_input_or_prop(
            ctx.engine,
            node,
            Some(node_id),
            key,
        )));
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) trait BoolArg {
    fn bool_arg(self) -> Result<bool>;
}

impl BoolArg for bool {
    fn bool_arg(self) -> Result<bool> {
        Ok(self)
    }
}

impl BoolArg for u32 {
    fn bool_arg(self) -> Result<bool> {
        match self {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid("expected boolean 0 or 1")),
        }
    }
}

impl BoolArg for i32 {
    fn bool_arg(self) -> Result<bool> {
        match self {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid("expected boolean 0 or 1")),
        }
    }
}

pub(crate) fn shader_set_bool<B: BoolArg>(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    node_id: u32,
    key: &str,
    value: B,
) -> Result {
    let value = value.bool_arg()?;
    let (tree, node) = shader_node_handles(ctx, mat_id, node_id)?;
    let idname = node_idname(ctx.engine, node)?;
    if let Some(socket) = resolve_io_socket(ctx.engine, node, key, true)? {
        unlink_incoming(ctx.engine, tree, socket)?;
        if socket_is_bool(ctx.engine, socket)? {
            ctx.engine
                .set_socket_bool(socket, value)
                .map_err(shim_err)?;
        } else if socket_is_int(ctx.engine, socket)? {
            ctx.engine
                .set_socket_int(socket, i32::from(value))
                .map_err(shim_err)?;
        } else {
            ctx.engine
                .set_socket_float(socket, f32::from(value))
                .map_err(shim_err)?;
        }
    } else if matches!(
        idname.as_str(),
        "ShaderNodeRGBCurve" | "ShaderNodeVectorCurve" | "ShaderNodeFloatCurve"
    ) && norm_name(key) == "extrapolate"
    {
        let (use_clip, _, curves) = ctx.engine.read_curve_mapping(node).map_err(shim_err)?;
        let extend = if value { "HORIZONTAL" } else { "EXTRAPOLATED" };
        ctx.engine
            .write_curve_mapping(node, use_clip, extend, &curves)
            .map_err(shim_err)?;
    } else if let Some(path) = property_path(&idname, key) {
        set_node_property(ctx.engine, node, path, json!(value))?;
    } else {
        return Err(invalid(&format_missing_input_or_prop(
            ctx.engine,
            node,
            Some(node_id),
            key,
        )));
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn shader_set_vec(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    node_id: u32,
    key: &str,
    value: [f32; 3],
) -> Result {
    super::check_finite3(value, key)?;
    let (tree, node) = shader_node_handles(ctx, mat_id, node_id)?;
    let idname = node_idname(ctx.engine, node)?;
    if let Some((socket, is_input)) = resolve_writable_socket(ctx.engine, node, &idname, key)? {
        if is_input {
            unlink_incoming(ctx.engine, tree, socket)?;
        }
        if socket_is_color(ctx.engine, socket)? {
            ctx.engine
                .set_socket_color(socket, [value[0], value[1], value[2], 1.0])
                .map_err(shim_err)?;
        } else if socket_is_vector(ctx.engine, socket)? {
            ctx.engine
                .set_socket_vector(socket, value)
                .map_err(shim_err)?;
        } else {
            return Err(invalid(&format!("input {key:?} takes one number, not three | fix: set it with .float(\"{key}\", value)")));
        }
    } else if idname == "ShaderNodeAttribute" && key == "missing" {
        // Cycles Attribute nodes default missing attributes to [0, 0, 0] in engine
        // scenes (matching install_material_graph); accept cleanly for snow_look_ex parity.
    } else if let Some(path) = property_path(&idname, key) {
        set_node_property(
            ctx.engine,
            node,
            path,
            json!([value[0], value[1], value[2]]),
        )?;
    } else {
        return Err(invalid(&format_missing_input_or_prop(
            ctx.engine,
            node,
            Some(node_id),
            key,
        )));
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn shader_set_str(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    node_id: u32,
    key: &str,
    value: &str,
) -> Result {
    let (tree, node) = shader_node_handles(ctx, mat_id, node_id)?;
    let idname = node_idname(ctx.engine, node)?;
    let key_norm = norm_name(key);
    if key_norm == "colorspace"
        && matches!(
            idname.as_str(),
            "ShaderNodeTexImage" | "ShaderNodeTexEnvironment"
        )
    {
        if value.is_empty() {
            return Err(invalid("the color space is empty | fix: pass \"sRGB\" for colors or \"Non-Color\" for data"));
        }
        if let Some(image) = read_image_handle(ctx.engine, node)? {
            set_image_colorspace(ctx.engine, image, value)?;
        } else {
            set_node_idprop(ctx.engine, node, "baku_colorspace", json!(value))?;
        }
        ctx.mark_edited();
        return Ok(());
    }
    if key_norm == "alphatype"
        && matches!(
            idname.as_str(),
            "ShaderNodeTexImage" | "ShaderNodeTexEnvironment"
        )
    {
        validate_alpha(value)?;
        set_node_idprop(ctx.engine, node, "baku_alpha_type", json!(value))?;
        if let Some(image) = read_image_handle(ctx.engine, node)? {
            set_image_alpha_metadata(ctx.engine, image, value)?;
        }
        ctx.mark_edited();
        return Ok(());
    }
    if key_norm == "filename"
        && matches!(
            idname.as_str(),
            "ShaderNodeTexImage" | "ShaderNodeTexEnvironment"
        )
    {
        set_node_image(ctx.engine, node, value)?;
        ctx.mark_edited();
        return Ok(());
    }
    if idname == "ShaderNodeValToRGB"
        && matches!(
            key_norm.as_str(),
            "interpolation" | "colormode" | "hueinterpolation"
        )
    {
        let (interp, mode, hue, stops) = ctx.engine.read_color_ramp(node).map_err(shim_err)?;
        let interp = if key_norm == "interpolation" {
            value.to_ascii_uppercase()
        } else {
            interp
        };
        let mode = if key_norm == "colormode" {
            value.to_ascii_uppercase()
        } else {
            mode
        };
        let hue = if key_norm == "hueinterpolation" {
            value.to_ascii_uppercase()
        } else {
            hue
        };
        ctx.engine
            .set_color_ramp_full(node, &interp, &mode, &hue, &stops)
            .map_err(shim_err)?;
        ctx.mark_edited();
        return Ok(());
    }
    if let Some(socket) = resolve_io_socket(ctx.engine, node, key, true)?
        && socket_is_string(ctx.engine, socket)? {
            unlink_incoming(ctx.engine, tree, socket)?;
            ctx.engine
                .set_socket_string(socket, value)
                .map_err(shim_err)?;
            ctx.mark_edited();
            return Ok(());
        }
    if let Some(path) = property_path(&idname, key) {
        let text = normalize_property_text(&idname, path, value)?;
        set_node_property(ctx.engine, node, path, json!(text))?;
        ctx.mark_edited();
        return Ok(());
    }
    Err(invalid(&format_missing_input_or_prop(
        ctx.engine,
        node,
        Some(node_id),
        key,
    )))
}

fn socket_is_string(engine: &NativeEngine, socket: Handle) -> Result<bool> {
    let value = engine.value(socket).map_err(shim_err)?;
    Ok(value.int("type") == 7)
}

pub(crate) fn shader_set_image(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    node_id: u32,
    path: &str,
) -> Result {
    let (_, node) = shader_node_handles(ctx, mat_id, node_id)?;
    set_node_image(ctx.engine, node, path)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn shader_set_image_id(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    node_id: u32,
    image_id: u32,
) -> Result {
    let image = ctx.resolve_image(image_id)?;
    if ctx.engine.kind(image).map_err(shim_err)? != Kind::Image {
        return Err(invalid("expected an image"));
    }
    let (_, node) = shader_node_handles(ctx, mat_id, node_id)?;
    let idname = node_idname(ctx.engine, node)?;
    if !matches!(
        idname.as_str(),
        "ShaderNodeTexImage" | "ShaderNodeTexEnvironment"
    ) {
        return Err(invalid("this node holds no image | fix: call it on an image_texture or environment_texture node"));
    }
    if let Some(space) = node_idprop(ctx.engine, node, "baku_colorspace")? {
        if let Some(space) = space.as_str() {
            set_image_colorspace(ctx.engine, image, space)?;
        } else {
            return Err(invalid("invalid node color space"));
        }
    }
    ctx.engine
        .set_ptr(node, "id", Some(image))
        .map_err(shim_err)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) trait RgbaStops {
    fn rgba_colors(&self) -> Result<Vec<[f32; 4]>>;
}

impl RgbaStops for [f32] {
    fn rgba_colors(&self) -> Result<Vec<[f32; 4]>> {
        if !self.len().is_multiple_of(4) {
            return Err(invalid("RGBA stop array length must be a multiple of 4"));
        }
        Ok(self
            .as_chunks::<4>().0.iter()
            .map(|chunk| [chunk[0], chunk[1], chunk[2], chunk[3]])
            .collect())
    }
}

impl RgbaStops for Vec<f32> {
    fn rgba_colors(&self) -> Result<Vec<[f32; 4]>> {
        self.as_slice().rgba_colors()
    }
}

impl<const N: usize> RgbaStops for [f32; N] {
    fn rgba_colors(&self) -> Result<Vec<[f32; 4]>> {
        self.as_slice().rgba_colors()
    }
}

impl RgbaStops for [[f32; 4]] {
    fn rgba_colors(&self) -> Result<Vec<[f32; 4]>> {
        Ok(self.to_vec())
    }
}

impl RgbaStops for Vec<[f32; 4]> {
    fn rgba_colors(&self) -> Result<Vec<[f32; 4]>> {
        Ok(self.clone())
    }
}

impl<const N: usize> RgbaStops for [[f32; 4]; N] {
    fn rgba_colors(&self) -> Result<Vec<[f32; 4]>> {
        Ok(self.to_vec())
    }
}

impl RgbaStops for [(f32, [f32; 4])] {
    fn rgba_colors(&self) -> Result<Vec<[f32; 4]>> {
        Ok(self.iter().map(|(_, color)| *color).collect())
    }
}

impl RgbaStops for Vec<(f32, [f32; 4])> {
    fn rgba_colors(&self) -> Result<Vec<[f32; 4]>> {
        Ok(self.iter().map(|(_, color)| *color).collect())
    }
}

pub(crate) fn shader_set_ramp<R: RgbaStops + ?Sized>(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    node_id: u32,
    pos: &[f32],
    rgba: &R,
) -> Result {
    let colors = rgba.rgba_colors()?;
    if pos.is_empty() || colors.len() != pos.len() {
        return Err(invalid(&format!(
            "the color ramp has {} positions and {} colors | fix: pass r, g, b, a for every position",
            pos.len(),
            colors.len()
        )));
    }
    if pos
        .iter()
        .any(|position| !position.is_finite() || !(0.0..=1.0).contains(position))
        || pos.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(invalid(&format!(
            "the color ramp positions are {pos:?} | fix: pass them in rising order from 0 to 1"
        )));
    }
    if colors
        .iter()
        .flatten()
        .any(|component| !component.is_finite())
    {
        return Err(invalid("a color ramp color is not finite | fix: pass finite r, g, b, a"));
    }
    let (_, node) = shader_node_handles(ctx, mat_id, node_id)?;
    let idname = node_idname(ctx.engine, node)?;
    let stops: Vec<(f32, [f32; 4])> = pos.iter().copied().zip(colors).collect();
    match idname.as_str() {
        "ShaderNodeValToRGB" => {
            ctx.engine
                .set_color_ramp(node, "LINEAR", &stops)
                .map_err(shim_err)?;
        }
        "ShaderNodeRGBCurve" | "ShaderNodeVectorCurve" | "ShaderNodeFloatCurve" => {
            let count = match idname.as_str() {
                "ShaderNodeRGBCurve" => 4,
                "ShaderNodeVectorCurve" => 3,
                _ => 1,
            };
            if ctx.engine.value(node).map_err(shim_err)?.ptr("storage") == 0 {
                let (low, high) = if idname == "ShaderNodeVectorCurve" {
                    (-1.0, 1.0)
                } else {
                    (0.0, 1.0)
                };
                ctx.engine
                    .init_curve_mapping(node, count, low, high)
                    .map_err(shim_err)?;
            }
            let mut curves = Vec::with_capacity(count);
            for channel in 0..count {
                let points = stops
                    .iter()
                    .map(|(position, color)| {
                        let value = match idname.as_str() {
                            "ShaderNodeFloatCurve" => color[0],
                            "ShaderNodeVectorCurve" => color[channel.min(2)],
                            _ => color[channel.min(3)],
                        };
                        (*position, value, 0i16)
                    })
                    .collect();
                curves.push(points);
            }
            ctx.engine
                .write_curve_mapping(node, true, "EXTRAPOLATED", &curves)
                .map_err(shim_err)?;
        }
        _ => return Err(invalid("this node has no ramp or curve | fix: call .ramp(...) on a color_ramp, rgb_curves or float_curve node")),
    }
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn shader_link(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    src_id: u32,
    out_name: &str,
    dst_id: u32,
    in_name: &str,
) -> Result {
    let mat = ctx.resolve_material(mat_id)?;
    let tree = ctx
        .engine
        .node_tree(mat)
        .map_err(shim_err)?
        .ok_or_else(|| invalid("material has no shader node tree"))?;
    let src_node = resolve_shader_node(ctx, mat_id, tree, src_id)?;
    let dst_node = resolve_shader_node(ctx, mat_id, tree, dst_id)?;
    let from = required_output_for(ctx.engine, src_node, src_id, out_name)?;
    let to = required_input_for(ctx.engine, dst_node, dst_id, in_name)?;
    let from_type = ctx.engine.value(from).map_err(shim_err)?.int("type");
    let to_type = ctx.engine.value(to).map_err(shim_err)?.int("type");
    if (from_type == 3) != (to_type == 3) {
        return Err(mixed_sockets(out_name, from_type == 3, in_name));
    }
    connect_sockets(ctx.engine, tree, src_node, from, dst_node, to, true)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn shader_output(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    slot: &str,
    src_id: u32,
    out_name: &str,
) -> Result {
    let mat = ctx.resolve_material(mat_id)?;
    let tree = ensure_node_tree(ctx.engine, mat)?;
    let output = material_output_node(ctx.engine, tree)?
        .ok_or_else(|| invalid("material has no output node"))?;
    let slot_norm = norm_name(slot);
    let input_name = match slot_norm.as_str() {
        "surface" => "Surface",
        "volume" => "Volume",
        "displacement" => "Displacement",
        "thickness" => "Thickness",
        _ => {
            return Err(invalid(&format!(
                "material output slot \"{slot}\" does not exist | fix: pass \"surface\", \"volume\", \"displacement\" or \"thickness\""
            )));
        }
    };
    let src_node = resolve_shader_node(ctx, mat_id, tree, src_id)?;
    let from = required_output_for(ctx.engine, src_node, src_id, out_name)?;
    let to = required_input(ctx.engine, output, input_name)?;
    let from_type = ctx.engine.value(from).map_err(shim_err)?.int("type");
    if matches!(slot_norm.as_str(), "surface" | "volume") && from_type != 3 {
        return Err(mixed_sockets(out_name, from_type == 3, input_name));
    }
    if matches!(slot_norm.as_str(), "displacement" | "thickness") && from_type == 3 {
        return Err(mixed_sockets(out_name, from_type == 3, input_name));
    }
    connect_sockets(ctx.engine, tree, src_node, from, output, to, true)?;
    ctx.mark_edited();
    Ok(())
}

fn mixed_sockets(from: &str, from_shader: bool, to: &str) -> crate::Failure {
    invalid(&if from_shader {
        format!("output {from:?} carries a shader but {to:?} takes a color or number | fix: link a texture, color or value node")
    } else {
        format!("output {from:?} carries a color or number but {to:?} takes a shader | fix: feed it into a BSDF or emission node and link that node")
    })
}

fn read_uv_scale(engine: &NativeEngine, mat: Handle) -> Result<Option<[f32; 2]>> {
    match engine.get_json(mat, "[\"baku_uv_scale\"]") {
        Ok(JsonValue::Array(items)) if items.len() == 2 => {
            let u = items[0]
                .as_f64()
                .ok_or_else(|| invalid("invalid UV scale property"))? as f32;
            let v = items[1]
                .as_f64()
                .ok_or_else(|| invalid("invalid UV scale property"))? as f32;
            Ok(Some([u, v]))
        }
        Ok(_) => Err(invalid("invalid UV scale property")),
        Err(error) if error.code == BA_ERR_NOT_FOUND => Ok(None),
        Err(error) => Err(shim_err(error)),
    }
}

fn apply_uv_mapping_chain(
    engine: &mut NativeEngine,
    tree: Handle,
    tex_node: Handle,
    u: f32,
    v: f32,
) -> Result<()> {
    let tex_vector = required_input(engine, tex_node, "Vector")?;
    if has_incoming_link(engine, tree, tex_vector)? {
        if let Some((_link, source_old)) = incoming_link(engine, tree, tex_vector)?
            && let Some(source) = incoming_source_node(engine, tree, source_old)?
                && node_idname(engine, source)? == "ShaderNodeMapping"
                && node_idprop(engine, source, "baku_uv_scale_map")?.is_some()
            {
                let scale_socket = required_input(engine, source, "Scale")?;
                engine
                    .set_socket_vector(scale_socket, [u, v, 1.0])
                    .map_err(shim_err)?;
            }
        return Ok(());
    }
    if (u - 1.0).abs() <= f32::EPSILON && (v - 1.0).abs() <= f32::EPSILON {
        return Ok(());
    }
    let coord = create_node_template(engine, tree, "ShaderNodeTexCoord", "texture_coordinate")?;
    let mapping = create_node_template(engine, tree, "ShaderNodeMapping", "mapping")?;
    set_node_idprop(engine, mapping, "baku_uv_scale_map", json!(true))?;
    set_node_vector_socket(engine, mapping, "Scale", [u, v, 1.0])?;
    connect_named(engine, tree, coord, "UV", mapping, "Vector", true)?;
    connect_named(engine, tree, mapping, "Vector", tex_node, "Vector", true)?;
    Ok(())
}

fn apply_stored_uv_scale(
    engine: &mut NativeEngine,
    mat: Handle,
    tree: Handle,
    tex_node: Handle,
) -> Result<()> {
    if let Some([u, v]) = read_uv_scale(engine, mat)?
        && ((u - 1.0).abs() > f32::EPSILON || (v - 1.0).abs() > f32::EPSILON)
    {
        apply_uv_mapping_chain(engine, tree, tex_node, u, v)?;
    }
    Ok(())
}

fn store_image_for_node(
    engine: &mut NativeEngine,
    name: &str,
    path: &str,
    bytes: &[u8],
    space: &str,
) -> Result<Handle> {
    let image = engine
        .create_packed_image(name, path, bytes)
        .map_err(shim_err)?;
    set_image_colorspace(engine, image, space)?;
    Ok(image)
}

pub(crate) fn scene_texture(ctx: &mut EngineCtx<'_>, mat_id: u32, path: &str) -> Result {
    let mat = ctx.resolve_material(mat_id)?;
    let tree = ensure_node_tree(ctx.engine, mat)?;
    let (bsdf, _) = find_principled_bsdf(ctx.engine, mat)?
        .ok_or_else(|| invalid("this material has no Principled BSDF, which this call edits | fix: edit its own nodes with .graph(), or make a new material with s.material(...)"))?;
    let base = required_input(ctx.engine, bsdf, "Base Color")?;
    if has_incoming_link(ctx.engine, tree, base)? {
        return Err(invalid("this material already has a base color texture | fix: replace it through .graph(), or make a new material"));
    }
    let resolved = resolve_host_path(path.to_owned());
    let bytes = std::fs::read(&resolved).map_err(crate::io_at(&resolved))?;
    let name = image_name_for_path(&resolved);
    let image = store_image_for_node(ctx.engine, &name, &resolved, &bytes, "sRGB")?;
    ctx.intern_image(image);
    let tex = create_node_template(ctx.engine, tree, "ShaderNodeTexImage", "image_texture")?;
    ctx.engine
        .set_ptr(tex, "id", Some(image))
        .map_err(shim_err)?;
    apply_stored_uv_scale(ctx.engine, mat, tree, tex)?;
    connect_named(
        ctx.engine,
        tree,
        tex,
        "Color",
        bsdf,
        "Base Color",
        true,
    )?;
    ctx.mark_edited();
    Ok(())
}

struct MapTarget {
    tree: Handle,
    bsdf: Handle,
    inlet: &'static str,
}

fn prepare_map_target(engine: &mut NativeEngine, mat: Handle, channel: u32) -> Result<MapTarget> {
    let inlet = match channel {
        0 => "Base Color",
        1 => "Normal",
        2 => "Roughness",
        3 => "Metallic",
        4 => "Emission Color",
        _ => return Err(invalid("unknown texture channel")),
    };
    let tree = ensure_node_tree(engine, mat)?;
    let (bsdf, _) = find_principled_bsdf(engine, mat)?
        .ok_or_else(|| invalid("this material has no Principled BSDF, which this call edits | fix: edit its own nodes with .graph(), or make a new material with s.material(...)"))?;
    let target = required_input(engine, bsdf, inlet)?;
    if has_incoming_link(engine, tree, target)? {
        return Err(invalid(&format!("this material already has a {inlet} texture | fix: replace it through .graph(), or make a new material")));
    }
    Ok(MapTarget { tree, bsdf, inlet })
}

fn bind_map_image(
    engine: &mut NativeEngine,
    mat: Handle,
    target: MapTarget,
    channel: u32,
    image: Handle,
    strength: f32,
    scale_strength: bool,
) -> Result<()> {
    let MapTarget { tree, bsdf, inlet } = target;
    let tex = create_node_template(engine, tree, "ShaderNodeTexImage", "image_texture")?;
    engine.set_ptr(tex, "id", Some(image)).map_err(shim_err)?;
    apply_stored_uv_scale(engine, mat, tree, tex)?;
    if channel == 1 {
        let normal_map = create_node_template(engine, tree, "ShaderNodeNormalMap", "normal_map")?;
        set_node_float_socket(engine, normal_map, "Strength", strength)?;
        connect_named(engine, tree, tex, "Color", normal_map, "Color", true)?;
        connect_named(engine, tree, normal_map, "Normal", bsdf, "Normal", true)?;
    } else if scale_strength && (strength - 1.0).abs() > f32::EPSILON {
        let scale = create_node_template(engine, tree, "ShaderNodeVectorMath", "vector_math")?;
        set_node_property(engine, scale, "operation", json!("SCALE"))?;
        set_node_float_socket(engine, scale, "Scale", strength)?;
        connect_named(engine, tree, tex, "Color", scale, "Vector", true)?;
        connect_named(engine, tree, scale, "Vector", bsdf, inlet, true)?;
    } else {
        connect_named(engine, tree, tex, "Color", bsdf, inlet, true)?;
    }
    Ok(())
}

pub(crate) fn scene_map(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    channel: u32,
    path: &str,
    strength: f32,
) -> Result {
    if channel > 4 || !strength.is_finite() || strength < 0.0 {
        return Err(invalid(&format!("the texture map got channel {channel} and strength {strength} | fix: pass a channel from 0 to 4 and a strength of 0 or more")));
    }
    let mat = ctx.resolve_material(mat_id)?;
    let target = prepare_map_target(ctx.engine, mat, channel)?;
    let resolved = resolve_host_path(path.to_owned());
    let bytes = std::fs::read(&resolved).map_err(crate::io_at(&resolved))?;
    let name = image_name_for_path(&resolved);
    let space = if matches!(channel, 0 | 4) {
        "sRGB"
    } else {
        "Non-Color"
    };
    let image = store_image_for_node(ctx.engine, &name, &resolved, &bytes, space)?;
    ctx.intern_image(image);
    bind_map_image(
        ctx.engine,
        mat,
        target,
        channel,
        image,
        strength,
        false,
    )?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn scene_map_image(
    ctx: &mut EngineCtx<'_>,
    mat_id: u32,
    channel: u32,
    image_id: u32,
    strength: f32,
) -> Result {
    if channel > 4 || !strength.is_finite() || strength < 0.0 {
        return Err(invalid(&format!("the texture map got channel {channel} and strength {strength} | fix: pass a channel from 0 to 4 and a strength of 0 or more")));
    }
    let mat = ctx.resolve_material(mat_id)?;
    let image = ctx.resolve_image(image_id)?;
    if ctx.engine.kind(image).map_err(shim_err)? != Kind::Image {
        return Err(invalid("expected an image"));
    }
    let target = prepare_map_target(ctx.engine, mat, channel)?;
    bind_map_image(ctx.engine, mat, target, channel, image, strength, true)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn scene_uv_scale(ctx: &mut EngineCtx<'_>, mat_id: u32, u: f32, v: f32) -> Result {
    if !(u.is_finite() && v.is_finite()) {
        return Err(invalid("nonfinite UV scale"));
    }
    let mat = ctx.resolve_material(mat_id)?;
    ctx.engine
        .set_json(mat, "[\"baku_uv_scale\"]", json!([u, v]))
        .map_err(shim_err)?;
    if let Some(tree) = ctx.engine.node_tree(mat).map_err(shim_err)? {
        let nodes = ctx.engine.nodes(tree).map_err(shim_err)?;
        for node in nodes {
            let idname = node_idname(ctx.engine, node)?;
            if matches!(
                idname.as_str(),
                "ShaderNodeTexImage" | "ShaderNodeTexEnvironment"
            ) {
                apply_uv_mapping_chain(ctx.engine, tree, node, u, v)?;
            }
        }
    }
    ctx.mark_edited();
    Ok(())
}

fn expected_rgba_len(width: u32, height: u32) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(invalid(&format!("the image is {width} x {height} pixels | fix: pass a width and height of 1 or more")));
    }
    usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| invalid("image size overflow"))
}

pub(crate) fn image_load(
    ctx: &mut EngineCtx<'_>,
    path: &str,
    space: &str,
    alpha: &str,
) -> Result<u32> {
    validate_alpha(alpha)?;
    if space.is_empty() {
        return Err(invalid("the color space is empty | fix: pass \"sRGB\" for colors or \"Non-Color\" for data"));
    }
    let resolved = resolve_host_path(path.to_owned());
    let bytes = std::fs::read(&resolved).map_err(crate::io_at(&resolved))?;
    let pixels = decode_image_pixels(&bytes).map_err(shim_err)?;
    let name = image_name_for_path(&resolved);
    let stored = std::fs::canonicalize(&resolved)
        .map(|canonical| canonical.to_string_lossy().into_owned())
        .unwrap_or_else(|_| resolved.clone());
    // Keep an external texture unpacked until Image.pack(): missing-file
    // checks, the magenta placeholder and save/reopen parity depend on it.
    let image = ctx
        .engine
        .transaction(|engine| {
            let handle = engine.create(Kind::Image, &name)?;
            engine.set_json(handle, "colorspace_settings.name", json!(space))?;
            engine.set_json(handle, "[\"baku_alpha\"]", json!(alpha))?;
            engine.set_image_external_meta(handle, &stored, pixels.width, pixels.height)?;
            Ok(handle)
        })
        .map_err(shim_err)?;
    let id = ctx.intern_image(image);
    ctx.mark_edited();
    Ok(id)
}

pub(crate) fn image_from_rgba8(
    ctx: &mut EngineCtx<'_>,
    name: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
    space: &str,
    alpha: &str,
) -> Result<u32> {
    validate_alpha(alpha)?;
    if space.is_empty() {
        return Err(invalid("the color space is empty | fix: pass \"sRGB\" for colors or \"Non-Color\" for data"));
    }
    let expected = expected_rgba_len(width, height)?;
    if rgba.len() != expected {
        return Err(invalid(&format!("got {} pixel numbers for a {width} x {height} image | fix: pass {expected}: r, g, b, a for every pixel", rgba.len())));
    }
    let row = usize::try_from(width).map_err(|_| invalid("image width overflow"))? * 4;
    let height_usize = usize::try_from(height).map_err(|_| invalid("image height overflow"))?;
    let mut bottom_up = Vec::with_capacity(expected);
    for y in (0..height_usize).rev() {
        let start = y * row;
        for value in &rgba[start..start + row] {
            bottom_up.push(f32::from(*value) / 255.0);
        }
    }
    let pixels = ImagePixels::new(width, height, bottom_up).map_err(shim_err)?;
    let bytes = encode_image_pixels("PNG", &pixels).map_err(shim_err)?;
    let image = ctx
        .engine
        .create_packed_image(name, "", &bytes)
        .map_err(shim_err)?;
    set_image_colorspace(ctx.engine, image, space)?;
    set_image_alpha_metadata(ctx.engine, image, alpha)?;
    let id = ctx.intern_image(image);
    ctx.mark_edited();
    Ok(id)
}

pub(crate) fn image_from_rgba32f(
    ctx: &mut EngineCtx<'_>,
    name: &str,
    width: u32,
    height: u32,
    rgba: &[f32],
    space: &str,
    alpha: &str,
) -> Result<u32> {
    validate_alpha(alpha)?;
    if space.is_empty() {
        return Err(invalid("the color space is empty | fix: pass \"sRGB\" for colors or \"Non-Color\" for data"));
    }
    let expected = expected_rgba_len(width, height)?;
    if rgba.len() != expected {
        return Err(invalid(&format!("got {} pixel numbers for a {width} x {height} image | fix: pass {expected}: r, g, b, a for every pixel", rgba.len())));
    }
    if rgba.iter().any(|value| !value.is_finite()) {
        return Err(invalid("a pixel value is not finite | fix: pass finite numbers"));
    }
    let row = usize::try_from(width).map_err(|_| invalid("image width overflow"))? * 4;
    let height_usize = usize::try_from(height).map_err(|_| invalid("image height overflow"))?;
    let mut bottom_up = Vec::with_capacity(expected);
    for y in (0..height_usize).rev() {
        let start = y * row;
        bottom_up.extend_from_slice(&rgba[start..start + row]);
    }
    let pixels = ImagePixels::new(width, height, bottom_up).map_err(shim_err)?;
    let bytes = encode_image_pixels("OPEN_EXR", &pixels).map_err(shim_err)?;
    let image = ctx
        .engine
        .create_packed_image(name, "", &bytes)
        .map_err(shim_err)?;
    set_image_colorspace(ctx.engine, image, space)?;
    set_image_alpha_metadata(ctx.engine, image, alpha)?;
    let id = ctx.intern_image(image);
    ctx.mark_edited();
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::overlay::EngineOverlay;
    use crate::host::last_error_string;
    use crate::{
        BaPbr, BaStatus, ba_scene_pbr, ba_shader_node_add, ba_shader_set_float, ba_shader_set_vec,
    };

    #[test]
    fn shader_rgb_alias_and_writable_output_error_hints() {
        let mut eng = NativeEngine::new().unwrap();
        let mut overlay = EngineOverlay::default();
        let (val_err, rgb_err) =
            crate::with_engine_scene_overlay(&mut eng, &mut overlay, |s| unsafe {
                let mut mat = 0u32;
                let pbr = BaPbr {
                    base_color: [0.5, 0.5, 0.5],
                    roughness: 0.5,
                    ior: 1.5,
                    specular: 0.5,
                    ..Default::default()
                };
                assert_eq!(
                    ba_scene_pbr(s, c"RgbAliasMat".as_ptr(), &pbr, &mut mat),
                    BaStatus::Ok
                );

                let mut val_node = 0u32;
                let mut rgb_node = 0u32;
                assert_eq!(
                    ba_shader_node_add(s, mat, c"value".as_ptr(), &mut val_node),
                    BaStatus::Ok
                );
                assert_eq!(
                    ba_shader_node_add(s, mat, c"rgb".as_ptr(), &mut rgb_node),
                    BaStatus::Ok
                );

                let col = [0.1f32, 0.3, 0.7];
                assert_eq!(
                    ba_shader_set_vec(s, mat, rgb_node, c"color".as_ptr(), col.as_ptr()),
                    BaStatus::Ok
                );

                assert_eq!(
                    ba_shader_set_float(s, mat, val_node, c"default_value".as_ptr(), 1.0),
                    BaStatus::InvalidArgument
                );
                let val_err = last_error_string();

                assert_eq!(
                    ba_shader_set_vec(s, mat, rgb_node, c"rgb".as_ptr(), col.as_ptr()),
                    BaStatus::InvalidArgument
                );
                let rgb_err = last_error_string();
                (val_err, rgb_err)
            })
            .0;

        assert!(val_err.contains("ShaderNodeValue"), "{val_err}");
        assert!(val_err.contains("valid writable outputs: [value]"), "{val_err}");
        assert!(!val_err.contains("valid inputs: []"), "{val_err}");

        assert!(rgb_err.contains("ShaderNodeRGB"), "{rgb_err}");
        assert!(rgb_err.contains("valid writable outputs: [color]"), "{rgb_err}");
        assert!(!rgb_err.contains("valid inputs: []"), "{rgb_err}");
    }
}
