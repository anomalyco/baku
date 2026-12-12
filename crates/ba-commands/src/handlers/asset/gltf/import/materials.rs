//! glTF materials for the native importer: Principled node trees, packed images, sampler and
//! UV mapping, factors and KHR material extensions, following the stock Blender importer.
//!
//! Images are decoded into Blender images and packed, so the document is self-contained. Blender
//! stores pixels bottom-up while glTF images are top-down, so the rows are flipped on import.

use std::collections::HashMap;

use serde_json::Value;

use super::{Arg, Input, R, Result};

const REPEAT: i64 = 10497;
const CLAMP: i64 = 33071;
const MIRROR: i64 = 33648;
const COAT_ROUGHNESS: f64 = 0.03;
const IRIDESCENCE_IOR: f64 = 1.3;

static NULL: Value = Value::Null;

/// Every glTF material, in document order.
pub(super) fn read(input: &Input) -> Result<Vec<R>> {
    let Some(materials) = input.root.get("materials").and_then(Value::as_array) else {
        return Ok(vec![]);
    };
    let mut color_materials = std::collections::HashSet::new();
    for p in super::items(&input.root["meshes"])
        .iter()
        .flat_map(|m| super::items(&m["primitives"]))
    {
        if p["attributes"]["COLOR_0"].is_number()
            && let Some(i) = p["material"].as_u64()
        {
            color_materials.insert(i as usize);
        }
    }
    let animated = super::items(&input.root["animations"])
        .iter()
        .flat_map(|a| super::items(&a["channels"]))
        .filter_map(super::pointers::pointer)
        .collect();
    // KTX transcodes are independent of Blender. Limit the lookahead to
    // two textures; keep all RNA calls, including image creation, on the
    // scene thread. Scoped workers cannot outlive the import.
    std::thread::scope(|scope| {
        let mut pending = HashMap::new();
        for texture in super::items(&input.root["textures"]) {
            let Some(id) = texture["extensions"]["KHR_texture_basisu"]["source"]
                .as_u64()
                .map(|v| v as usize)
            else {
                continue;
            };
            if pending.contains_key(&id) {
                continue;
            }
            let Some(uri) = input.root["images"][id]["uri"]
                .as_str()
                .filter(|v| v.to_ascii_lowercase().ends_with(".ktx2"))
            else {
                continue;
            };
            let Ok(path) = input.file_resource(uri) else {
                continue;
            };
            pending.insert(
                id,
                scope.spawn(move || super::super::ktx::decode(&[], Some(&path))),
            );
            if pending.len() == 2 {
                break;
            }
        }
        let mut ctx = Ctx {
            pending,
            animated,
            vertex_color: false,
            material_id: 0,
            input,
            images: HashMap::new(),
        };
        let mut out = Vec::with_capacity(materials.len());
        for (index, material) in materials.iter().enumerate() {
            ctx.material_id = index;
            ctx.vertex_color = color_materials.contains(&index);
            out.push(ctx.material(index, material)?);
        }
        Ok(out)
    })
}

type Decoded = Result<(u32, u32, Vec<f32>)>;
struct Ctx<'a, 'scope> {
    pending: HashMap<usize, std::thread::ScopedJoinHandle<'scope, Decoded>>,
    animated: std::collections::HashSet<&'a str>,
    vertex_color: bool,
    material_id: usize,
    input: &'a Input,
    images: HashMap<usize, R>,
}

impl Ctx<'_, '_> {
    fn animated(&self, path: &str) -> bool {
        !self.animated.is_empty()
            && self
                .animated
                .contains(format!("/materials/{}/{path}", self.material_id).as_str())
    }
    fn material(&mut self, index: usize, m: &Value) -> Result<R> {
        let name = m
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| format!("Material_{index}"));
        let mat = R::data()?
            .ptr("materials")?
            .make("new", &[Arg::Str(&name)])?;
        let double = m
            .get("doubleSided")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        mat.write("use_backface_culling", Arg::Bool(!double))?;
        let method = if alpha_mode(m) == "BLEND" {
            "BLENDED"
        } else {
            "DITHERED"
        };
        mat.write("surface_render_method", Arg::Str(method))?;

        let sg = ext(m, "KHR_materials_pbrSpecularGlossiness");
        if !sg.is_null() {
            self.spec_gloss(mat, m, sg)?;
            return Ok(mat);
        }
        if !ext(m, "KHR_materials_unlit").is_null() {
            self.unlit(mat, m)?;
            return Ok(mat);
        }
        let pbr = m.get("pbrMetallicRoughness").unwrap_or(&NULL);
        if pbr.get("baseColorTexture").is_none() && !self.vertex_color {
            let factor = color4(pbr, "baseColorFactor", [1., 1., 1., 1.]);
            mat.write("diffuse_color", Arg::Array(&factor))?;
        }
        self.pbr(mat, m)?;
        Ok(mat)
    }

    fn pbr(&mut self, mat: R, m: &Value) -> Result<()> {
        let tree = mat.ptr("node_tree")?;
        tree.ptr("nodes")?.exec("clear", &[])?;
        let pbr = m.get("pbrMetallicRoughness").unwrap_or(&NULL);
        let principled = node(tree, "ShaderNodeBsdfPrincipled")?;
        let output = node(tree, "ShaderNodeOutputMaterial")?;
        link(tree, inp(output, "Surface")?, out(principled, "BSDF")?)?;

        let volume = ext(m, "KHR_materials_volume");
        let settings = if m.get("occlusionTexture").is_some()
            || !ext(m, "KHR_materials_dispersion").is_null()
            || !ext(m, "KHR_materials_iridescence").is_null()
            || num(volume, "thicknessFactor", 0.) != 0.
        {
            settings_node(tree)
        } else {
            None
        };

        self.emission(
            tree,
            m,
            inp(principled, "Emission Color")?,
            inp(principled, "Emission Strength")?,
        )?;
        let factor = color4(pbr, "baseColorFactor", [1., 1., 1., 1.]);
        self.base_color(
            tree,
            factor,
            pbr.get("baseColorTexture").unwrap_or(&NULL),
            m,
            inp(principled, "Base Color")?,
            Some(inp(principled, "Alpha")?),
        )?;
        self.metal_rough(tree, pbr, principled)?;
        self.normal(tree, m, inp(principled, "Normal")?)?;
        self.occlusion(tree, m, settings)?;
        self.clearcoat(tree, m, principled)?;
        self.transmission(tree, mat, m, principled)?;
        self.dispersion(tree, m, settings)?;
        self.volume(tree, m, output, settings)?;
        self.specular(tree, m, principled)?;
        self.anisotropy(tree, m, principled)?;
        self.sheen(tree, m, principled)?;
        self.iridescence(tree, m, principled, settings)?;
        let ior = num(ext(m, "KHR_materials_ior"), "ior", 1.5);
        set_num(inp(principled, "IOR")?, ior)?;
        Ok(())
    }

    fn spec_gloss(&mut self, mat: R, m: &Value, sg: &Value) -> Result<()> {
        let tree = mat.ptr("node_tree")?;
        tree.ptr("nodes")?.exec("clear", &[])?;
        let principled = node(tree, "ShaderNodeBsdfPrincipled")?;
        let output = node(tree, "ShaderNodeOutputMaterial")?;
        link(tree, inp(output, "Surface")?, out(principled, "BSDF")?)?;
        let factor = color4(sg, "diffuseFactor", [1., 1., 1., 1.]);
        self.base_color(
            tree,
            factor,
            sg.get("diffuseTexture").unwrap_or(&NULL),
            m,
            inp(principled, "Base Color")?,
            Some(inp(principled, "Alpha")?),
        )?;
        self.emission(
            tree,
            m,
            inp(principled, "Emission Color")?,
            inp(principled, "Emission Strength")?,
        )?;
        self.normal(tree, m, inp(principled, "Normal")?)?;
        let settings = if m.get("occlusionTexture").is_some() {
            settings_node(tree)
        } else {
            None
        };
        self.occlusion(tree, m, settings)?;
        // IOR 1000 makes specular tint the F0 colour, as the stock importer does.
        set_num(inp(principled, "IOR")?, 1000.)?;
        let info = sg.get("specularGlossinessTexture").unwrap_or(&NULL);
        self.color_factor(
            tree,
            info,
            "Specular Color",
            inp(principled, "Specular Tint")?,
            color3(sg, "specularFactor", [1., 1., 1.]),
        )?;

        let gloss = num(sg, "glossinessFactor", 1.);
        if info.is_null() || gloss == 0. {
            set_num(inp(principled, "Roughness")?, 1. - gloss)?;
        } else {
            // Roughness = 1 - gloss * alpha; the stock importer bakes the same into an image.
            let mul = math_node(tree, "MULTIPLY")?;
            set_num(inp_at(mul, 1)?, gloss)?;
            let sub = math_node(tree, "SUBTRACT")?;
            set_num(inp_at(sub, 0)?, 1.)?;
            link(tree, inp(principled, "Roughness")?, out_at(sub, 0)?)?;
            link(tree, inp_at(sub, 1)?, out_at(mul, 0)?)?;
            self.texture(tree, info, "ROUGHNESS", None, Some(inp_at(mul, 0)?), false)?;
        }
        Ok(())
    }

    fn unlit(&mut self, mat: R, m: &Value) -> Result<()> {
        let tree = mat.ptr("node_tree")?;
        tree.ptr("nodes")?.exec("clear", &[])?;
        let emission = node(tree, "ShaderNodeEmission")?;
        let lightpath = node(tree, "ShaderNodeLightPath")?;
        let transparent = node(tree, "ShaderNodeBsdfTransparent")?;
        let mix = node(tree, "ShaderNodeMixShader")?;
        link(tree, inp(mix, "Fac")?, out(lightpath, "Is Camera Ray")?)?;
        link(tree, inp_at(mix, 1)?, out_at(transparent, 0)?)?;
        link(tree, inp_at(mix, 2)?, out_at(emission, 0)?)?;
        let output = node(tree, "ShaderNodeOutputMaterial")?;
        let alpha = if alpha_mode(m) == "OPAQUE" {
            link(tree, inp(output, "Surface")?, out_at(mix, 0)?)?;
            None
        } else {
            let mix2 = node(tree, "ShaderNodeMixShader")?;
            link(tree, inp_at(mix2, 1)?, out_at(transparent, 0)?)?;
            link(tree, inp_at(mix2, 2)?, out_at(mix, 0)?)?;
            link(tree, inp(output, "Surface")?, out_at(mix2, 0)?)?;
            Some(inp(mix2, "Fac")?)
        };
        let pbr = m.get("pbrMetallicRoughness").unwrap_or(&NULL);
        self.base_color(
            tree,
            color4(pbr, "baseColorFactor", [1., 1., 1., 1.]),
            pbr.get("baseColorTexture").unwrap_or(&NULL),
            m,
            inp(emission, "Color")?,
            alpha,
        )
    }

    fn emission(&mut self, tree: R, m: &Value, color: R, strength: R) -> Result<()> {
        let mut factor = color3(m, "emissiveFactor", [0., 0., 0.]);
        let mut value = num(
            ext(m, "KHR_materials_emissive_strength"),
            "emissiveStrength",
            1.,
        );
        if factor[0] == factor[1] && factor[1] == factor[2] && !self.animated("emissiveFactor") {
            value *= factor[0];
            factor = [1., 1., 1.];
        }
        self.color_factor(
            tree,
            m.get("emissiveTexture").unwrap_or(&NULL),
            "Emissive",
            color,
            factor,
        )?;
        set_num(strength, value)
    }

    fn base_color(
        &mut self,
        tree: R,
        factor: [f32; 4],
        info: &Value,
        m: &Value,
        color_socket: R,
        alpha_socket: Option<R>,
    ) -> Result<()> {
        let mut alpha = alpha_socket;
        if info.is_null() && !self.vertex_color {
            set_rgba(color_socket, [factor[0], factor[1], factor[2], 1.])?;
            if let Some(a) = alpha {
                let cutoff = num(m, "alphaCutoff", 0.5);
                let value = match alpha_mode(m) {
                    "OPAQUE" => 1.,
                    "MASK" if factor[3] >= cutoff => 1.,
                    "MASK" => 0.,
                    _ => factor[3],
                };
                set_num(a, value)?;
            }
            return Ok(());
        }

        if let Some(a) = alpha {
            if alpha_mode(m) == "OPAQUE" {
                set_num(a, 1.)?;
                alpha = None;
            } else if alpha_mode(m) == "MASK" {
                let cutoff = num(m, "alphaCutoff", 0.5);
                if cutoff <= 0. {
                    set_num(a, 1.)?;
                    alpha = None;
                } else if cutoff > 1. {
                    set_num(a, 0.)?;
                    alpha = None;
                } else {
                    // alpha = 1 - (alpha < cutoff): Blender has no greater-or-equal math node.
                    let sub = math_node(tree, "SUBTRACT")?;
                    link(tree, a, out_at(sub, 0)?)?;
                    set_num(inp_at(sub, 0)?, 1.)?;
                    let less = math_node(tree, "LESS_THAN")?;
                    link(tree, inp_at(sub, 1)?, out_at(less, 0)?)?;
                    set_num(inp_at(less, 1)?, cutoff)?;
                    alpha = Some(inp_at(less, 0)?);
                }
            }
        }

        let mut color = color_socket;
        if factor[..3] != [1., 1., 1.] || self.animated("pbrMetallicRoughness/baseColorFactor") {
            let mix = mix_node(tree)?;
            link(tree, color, out_at(mix, 2)?)?;
            set_num(inp(mix, "Factor")?, 1.)?;
            color = inp_at(mix, 6)?;
            set_rgba(inp_at(mix, 7)?, [factor[0], factor[1], factor[2], 1.])?;
        }
        if factor[3] != 1.
            && let Some(a) = alpha
        {
            let mul = math_node(tree, "MULTIPLY")?;
            link(tree, a, out_at(mul, 0)?)?;
            set_num(inp_at(mul, 1)?, factor[3])?;
            alpha = Some(inp_at(mul, 0)?);
        }
        if self.vertex_color {
            let attr = node(tree, "ShaderNodeAttribute")?;
            attr.write("attribute_name", Arg::Str("Color"))?;
            if info.is_null() {
                link(tree, color, out(attr, "Color")?)?;
                if let Some(a) = alpha {
                    link(tree, a, out(attr, "Alpha")?)?;
                }
                return Ok(());
            }
            let mix = mix_node(tree)?;
            set_num(inp_at(mix, 0)?, 1.)?;
            link(tree, color, out_at(mix, 2)?)?;
            link(tree, inp_at(mix, 7)?, out(attr, "Color")?)?;
            color = inp_at(mix, 6)?;
            if let Some(a) = alpha {
                let mul = math_node(tree, "MULTIPLY")?;
                link(tree, a, out_at(mul, 0)?)?;
                link(tree, inp_at(mul, 1)?, out(attr, "Alpha")?)?;
                alpha = Some(inp_at(mul, 0)?);
            }
        }
        self.texture(tree, info, "BASE COLOR", Some(color), alpha, false)?;
        Ok(())
    }

    fn metal_rough(&mut self, tree: R, pbr: &Value, principled: R) -> Result<()> {
        let metallic = num(pbr, "metallicFactor", 1.);
        let rough = num(pbr, "roughnessFactor", 1.);
        let info = pbr.get("metallicRoughnessTexture").unwrap_or(&NULL);
        let mut metal = inp(principled, "Metallic")?;
        let mut roughness = inp(principled, "Roughness")?;
        if info.is_null() {
            set_num(metal, metallic)?;
            set_num(roughness, rough)?;
            return Ok(());
        }
        if metallic != 1. {
            let mul = math_node(tree, "MULTIPLY")?;
            link(tree, metal, out_at(mul, 0)?)?;
            set_num(inp_at(mul, 1)?, metallic)?;
            metal = inp_at(mul, 0)?;
        }
        if rough != 1. {
            let mul = math_node(tree, "MULTIPLY")?;
            link(tree, roughness, out_at(mul, 0)?)?;
            set_num(inp_at(mul, 1)?, rough)?;
            roughness = inp_at(mul, 0)?;
        }
        let sep = node(tree, "ShaderNodeSeparateColor")?;
        link(tree, metal, out(sep, "Blue")?)?;
        link(tree, roughness, out(sep, "Green")?)?;
        self.texture(
            tree,
            info,
            "METALLIC ROUGHNESS",
            Some(inp_at(sep, 0)?),
            None,
            true,
        )?;
        Ok(())
    }

    fn normal(&mut self, tree: R, m: &Value, socket: R) -> Result<()> {
        let Some(info) = m.get("normalTexture") else {
            return Ok(());
        };
        let map = normal_map(tree, info)?;
        link(tree, socket, out(map, "Normal")?)?;
        self.texture(
            tree,
            info,
            "NORMAL MAP",
            Some(inp(map, "Color")?),
            None,
            true,
        )?;
        Ok(())
    }

    fn occlusion(&mut self, tree: R, m: &Value, settings: Option<R>) -> Result<()> {
        let info = m.get("occlusionTexture").unwrap_or(&NULL);
        if info.is_null() {
            return Ok(());
        }
        let Some(settings) = settings else {
            return Ok(());
        };
        let Ok(mut socket) = inp_at(settings, 0) else {
            return Ok(());
        };
        let strength = num(info, "strength", 1.);
        if strength != 1. || self.animated("occlusionTexture/strength") {
            let mix = mix_node(tree)?;
            mix.write("blend_type", Arg::Str("MIX"))?;
            link(tree, socket, out_at(mix, 2)?)?;
            set_num(inp(mix, "Factor")?, strength)?;
            set_rgba(inp_at(mix, 6)?, [1., 1., 1., 1.])?;
            socket = inp_at(mix, 7)?;
        }
        let sep = node(tree, "ShaderNodeSeparateColor")?;
        link(tree, socket, out(sep, "Red")?)?;
        self.texture(tree, info, "OCCLUSION", Some(inp_at(sep, 0)?), None, true)?;
        Ok(())
    }

    fn clearcoat(&mut self, tree: R, m: &Value, principled: R) -> Result<()> {
        let e = ext(m, "KHR_materials_clearcoat");
        self.scalar_factor(
            tree,
            e.get("clearcoatTexture").unwrap_or(&NULL),
            "Clearcoat",
            inp(principled, "Coat Weight")?,
            num(e, "clearcoatFactor", 0.),
            0,
        )?;
        let rough = e.get("clearcoatRoughnessTexture").unwrap_or(&NULL);
        let factor = num(
            e,
            "clearcoatRoughnessFactor",
            if rough.is_null() { COAT_ROUGHNESS } else { 0. },
        );
        self.scalar_factor(
            tree,
            rough,
            "Clearcoat Roughness",
            inp(principled, "Coat Roughness")?,
            factor,
            1,
        )?;
        if let Some(info) = e.get("clearcoatNormalTexture") {
            let map = normal_map(tree, info)?;
            link(tree, inp(principled, "Coat Normal")?, out(map, "Normal")?)?;
            self.texture(
                tree,
                info,
                "CLEARCOAT NORMAL",
                Some(inp(map, "Color")?),
                None,
                true,
            )?;
        }
        Ok(())
    }

    fn transmission(&mut self, tree: R, mat: R, m: &Value, principled: R) -> Result<()> {
        let e = ext(m, "KHR_materials_transmission");
        let factor = num(e, "transmissionFactor", 0.);
        if factor > 0. {
            mat.write("use_raytrace_refraction", Arg::Bool(true))?;
        }
        self.scalar_factor(
            tree,
            e.get("transmissionTexture").unwrap_or(&NULL),
            "Transmission",
            inp(principled, "Transmission Weight")?,
            factor,
            0,
        )
    }

    fn dispersion(&mut self, _tree: R, m: &Value, settings: Option<R>) -> Result<()> {
        let value = num(ext(m, "KHR_materials_dispersion"), "dispersion", 0.);
        if let Some(settings) = settings
            && let Ok(socket) = inp_at(settings, 2)
        {
            set_num(socket, value)?;
        }
        Ok(())
    }

    fn volume(&mut self, tree: R, m: &Value, output: R, settings: Option<R>) -> Result<()> {
        let e = ext(m, "KHR_materials_volume");
        if e.is_null() {
            return Ok(());
        }
        let volume = node(tree, "ShaderNodeVolumeAbsorption")?;
        link(tree, inp(output, "Volume")?, out_at(volume, 0)?)?;
        let color = color3(e, "attenuationColor", [1., 1., 1.]);
        set_rgba(inp_at(volume, 0)?, [color[0], color[1], color[2], 1.])?;
        let distance = num(e, "attenuationDistance", f64::INFINITY);
        let density = if distance > 0. { 1. / distance } else { 0. };
        set_num(inp_at(volume, 1)?, density)?;
        if let Some(settings) = settings
            && let Ok(socket) = inp_at(settings, 1)
        {
            self.scalar_factor(
                tree,
                e.get("thicknessTexture").unwrap_or(&NULL),
                "Thickness",
                socket,
                num(e, "thicknessFactor", 0.),
                1,
            )?;
        }
        Ok(())
    }

    fn specular(&mut self, tree: R, m: &Value, principled: R) -> Result<()> {
        let e = ext(m, "KHR_materials_specular");
        self.scalar_factor(
            tree,
            e.get("specularTexture").unwrap_or(&NULL),
            "Specular",
            inp(principled, "Specular IOR Level")?,
            0.5 * num(e, "specularFactor", 1.),
            4,
        )?;
        self.color_factor(
            tree,
            e.get("specularColorTexture").unwrap_or(&NULL),
            "Specular Color",
            inp(principled, "Specular Tint")?,
            color3(e, "specularColorFactor", [1., 1., 1.]),
        )
    }

    fn anisotropy(&mut self, tree: R, m: &Value, principled: R) -> Result<()> {
        let e = ext(m, "KHR_materials_anisotropy");
        if e.is_null() {
            return Ok(());
        }
        let strength = num(e, "anisotropyStrength", 0.);
        let rotation = num(e, "anisotropyRotation", 0.);
        if let Some(info) = e.get("anisotropyTexture") {
            let separate = node(tree, "ShaderNodeSeparateXYZ")?;
            self.texture(
                tree,
                info,
                "Anisotropy",
                Some(inp_at(separate, 0)?),
                None,
                true,
            )?;
            let mul = math_node(tree, "MULTIPLY")?;
            set_num(inp_at(mul, 1)?, strength)?;
            link(tree, inp_at(mul, 0)?, out_at(separate, 2)?)?;
            link(tree, inp(principled, "Anisotropic")?, out_at(mul, 0)?)?;
            let angle = math_node(tree, "ARCTAN2")?;
            for i in 0..2 {
                let remap = math_node(tree, "MULTIPLY_ADD")?;
                set_num(inp_at(remap, 1)?, 2.)?;
                set_num(inp_at(remap, 2)?, -1.)?;
                link(tree, inp_at(remap, 0)?, out_at(separate, i)?)?;
                link(tree, inp_at(angle, 1 - i)?, out_at(remap, 0)?)?;
            }
            let add = math_node(tree, "ADD")?;
            link(tree, inp_at(add, 0)?, out_at(angle, 0)?)?;
            set_num(inp_at(add, 1)?, rotation)?;
            let turns = math_node(tree, "DIVIDE")?;
            set_num(inp_at(turns, 1)?, std::f32::consts::TAU)?;
            link(tree, inp_at(turns, 0)?, out_at(add, 0)?)?;
            link(
                tree,
                inp(principled, "Anisotropic Rotation")?,
                out_at(turns, 0)?,
            )?;
        } else {
            set_num(inp(principled, "Anisotropic")?, strength)?;
            set_num(
                inp(principled, "Anisotropic Rotation")?,
                rotation / std::f32::consts::TAU,
            )?;
        }
        Ok(())
    }

    fn sheen(&mut self, tree: R, m: &Value, principled: R) -> Result<()> {
        let e = ext(m, "KHR_materials_sheen");
        if e.is_null() {
            return Ok(());
        }
        set_num(inp(principled, "Sheen Weight")?, 1.)?;
        self.color_factor(
            tree,
            e.get("sheenColorTexture").unwrap_or(&NULL),
            "Sheen Color",
            inp(principled, "Sheen Tint")?,
            color3(e, "sheenColorFactor", [0., 0., 0.]),
        )?;
        self.scalar_factor(
            tree,
            e.get("sheenRoughnessTexture").unwrap_or(&NULL),
            "Sheen Roughness",
            inp(principled, "Sheen Roughness")?,
            num(e, "sheenRoughnessFactor", 0.),
            4,
        )
    }

    fn iridescence(
        &mut self,
        tree: R,
        m: &Value,
        principled: R,
        settings: Option<R>,
    ) -> Result<()> {
        let e = ext(m, "KHR_materials_iridescence");
        if e.is_null() {
            return Ok(());
        }
        let factor_socket = settings.and_then(|s| inp_at(s, 3).ok());
        let min_socket = settings.and_then(|s| inp_at(s, 4).ok());
        let max_socket = inp(principled, "Thin Film Thickness")?;
        let factor = num(e, "iridescenceFactor", 0.);
        let max = num(e, "iridescenceThicknessMaximum", 400.);
        let min = num(e, "iridescenceThicknessMinimum", 100.);
        set_num(
            inp(principled, "Thin Film IOR")?,
            num(e, "iridescenceIor", IRIDESCENCE_IOR),
        )?;

        let info = e.get("iridescenceTexture").unwrap_or(&NULL);
        let thickness = e.get("iridescenceThicknessTexture").unwrap_or(&NULL);
        if info.is_null() {
            if let Some(socket) = factor_socket {
                set_num(socket, factor)?;
            }
        } else if let Some(socket) = factor_socket {
            self.scalar_factor(tree, info, "Iridescence", socket, factor, 0)?;
        }

        if thickness.is_null() {
            set_num(max_socket, max)?;
            if let Some(socket) = min_socket {
                set_num(socket, min)?;
            }
            return Ok(());
        }

        let mix = mix_node(tree)?;
        link(tree, max_socket, out_at(mix, 0)?)?;
        let sep = node(tree, "ShaderNodeSeparateColor")?;
        link(tree, inp_at(mix, 0)?, out_at(sep, 1)?)?;
        let low = value_node(tree, "Iridescence Thickness Minimum", min)?;
        link(tree, inp_at(mix, 2)?, out_at(low, 0)?)?;
        let high = value_node(tree, "Iridescence Thickness Maximum", max)?;
        link(tree, inp_at(mix, 3)?, out_at(high, 0)?)?;
        if let Some(socket) = min_socket {
            link(tree, socket, out_at(low, 0)?)?;
        }
        self.texture(
            tree,
            thickness,
            "IRIDESCENCE THICKNESS",
            Some(inp_at(sep, 0)?),
            None,
            true,
        )?;
        Ok(())
    }

    fn scalar_factor(
        &mut self,
        tree: R,
        info: &Value,
        label: &str,
        target: R,
        factor: f32,
        channel: usize,
    ) -> Result<()> {
        if info.is_null() {
            return set_num(target, factor);
        }
        let mut socket = target;
        if factor != 1. {
            let mul = math_node(tree, "MULTIPLY")?;
            link(tree, socket, out_at(mul, 0)?)?;
            set_num(inp_at(mul, 1)?, factor)?;
            socket = inp_at(mul, 0)?;
        }
        if channel != 4 {
            let sep = node(tree, "ShaderNodeSeparateColor")?;
            link(tree, socket, out_at(sep, channel)?)?;
            socket = inp_at(sep, 0)?;
        }
        let (color, alpha) = if channel == 4 {
            (None, Some(socket))
        } else {
            (Some(socket), None)
        };
        self.texture(tree, info, label, color, alpha, channel < 4)?;
        Ok(())
    }

    fn color_factor(
        &mut self,
        tree: R,
        info: &Value,
        label: &str,
        target: R,
        factor: [f32; 3],
    ) -> Result<()> {
        if info.is_null() {
            return set_rgba(target, [factor[0], factor[1], factor[2], 1.]);
        }
        let mut socket = target;
        if factor != [1., 1., 1.] || label == "Emissive" && self.animated("emissiveFactor") {
            let mix = mix_node(tree)?;
            link(tree, socket, out_at(mix, 2)?)?;
            set_num(inp(mix, "Factor")?, 1.)?;
            socket = inp_at(mix, 6)?;
            set_rgba(inp_at(mix, 7)?, [factor[0], factor[1], factor[2], 1.])?;
        }
        self.texture(tree, info, label, Some(socket), None, false)?;
        Ok(())
    }

    fn texture(
        &mut self,
        tree: R,
        info: &Value,
        label: &str,
        color: Option<R>,
        alpha: Option<R>,
        data: bool,
    ) -> Result<Option<R>> {
        if info.is_null() {
            return Ok(None);
        }
        let Some(index) = info.get("index").and_then(Value::as_u64) else {
            return Ok(None);
        };
        let Some(texture) = array(&self.input.root, "textures").and_then(|t| t.get(index as usize))
        else {
            return Ok(None);
        };
        let sampler = texture
            .get("sampler")
            .and_then(Value::as_u64)
            .and_then(|s| array(&self.input.root, "samplers").and_then(|a| a.get(s as usize)))
            .unwrap_or(&NULL);

        let tex = node(tree, "ShaderNodeTexImage")?;
        tex.write("label", Arg::Str(label))?;
        let source = texture["extensions"]["KHR_texture_basisu"]["source"]
            .as_u64()
            .or_else(|| texture.get("source").and_then(Value::as_u64))
            .or_else(|| {
                texture
                    .get("extensions")
                    .and_then(|e| e.get("EXT_texture_webp"))
                    .and_then(|w| w.get("source"))
                    .and_then(Value::as_u64)
            });
        if let Some(source) = source {
            let image = self.image(source as usize)?;
            tex.write("image", Arg::Ptr(image))?;
            if data {
                image
                    .ptr("colorspace_settings")?
                    .write("is_data", Arg::Bool(true))?;
            }
        }

        let min = match sampler.get("minFilter").and_then(Value::as_i64) {
            Some(9984 | 9985 | 9728) => Some(9728),
            Some(9986 | 9987 | 9729) => Some(9729),
            other => other,
        };
        let mag = sampler.get("magFilter").and_then(Value::as_i64);
        let closest = matches!(
            (min, mag),
            (Some(9728), Some(9728)) | (Some(9728), None) | (None, Some(9728))
        );
        tex.write(
            "interpolation",
            Arg::Str(if closest { "Closest" } else { "Linear" }),
        )?;
        if let Some(socket) = color {
            link(tree, socket, out(tex, "Color")?)?;
        }
        if let Some(socket) = alpha {
            link(tree, socket, out(tex, "Alpha")?)?;
        }

        let wrap_s = sampler
            .get("wrapS")
            .and_then(Value::as_i64)
            .unwrap_or(REPEAT);
        let wrap_t = sampler
            .get("wrapT")
            .and_then(Value::as_i64)
            .unwrap_or(REPEAT);
        let mut uv = inp_at(tex, 0)?;
        if wrap_s == wrap_t {
            let extension = match wrap_s {
                CLAMP => "EXTEND",
                MIRROR => "MIRROR",
                _ => "REPEAT",
            };
            tex.write("extension", Arg::Str(extension))?;
        } else {
            // Different wrap modes per axis: wrap U and V separately with math nodes.
            tex.write("extension", Arg::Str("EXTEND"))?;
            let combine = node(tree, "ShaderNodeCombineXYZ")?;
            link(tree, uv, out_at(combine, 0)?)?;
            let mut axes = [inp_at(combine, 0)?, inp_at(combine, 1)?];
            for (axis, wrap) in axes.iter_mut().zip([wrap_s, wrap_t]) {
                if wrap == REPEAT || wrap == MIRROR {
                    let math = math_node(tree, if wrap == MIRROR { "PINGPONG" } else { "WRAP" })?;
                    link(tree, *axis, out_at(math, 0)?)?;
                    if wrap == MIRROR {
                        set_num(inp_at(math, 1)?, 1.)?;
                    } else {
                        set_num(inp_at(math, 1)?, 0.)?;
                        set_num(inp_at(math, 2)?, 1.)?;
                    }
                    *axis = inp_at(math, 0)?;
                }
            }
            let sep = node(tree, "ShaderNodeSeparateXYZ")?;
            link(tree, axes[0], out_at(sep, 0)?)?;
            link(tree, axes[1], out_at(sep, 1)?)?;
            uv = inp_at(sep, 0)?;
        }

        let transform = info
            .get("extensions")
            .and_then(|e| e.get("KHR_texture_transform"));
        let mut needs_uv = wrap_s != wrap_t;
        if let Some(transform) = transform {
            let mapping = node(tree, "ShaderNodeMapping")?;
            mapping.write("vector_type", Arg::Str("POINT"))?;
            link(tree, uv, out_at(mapping, 0)?)?;
            uv = inp_at(mapping, 0)?;
            let offset = values(transform, "offset", [0., 0.]);
            let scale = values(transform, "scale", [1., 1.]);
            let rotation = num(transform, "rotation", 0.);
            let location = [
                offset[0] + scale[1] * rotation.sin(),
                1. - offset[1] - scale[1] * rotation.cos(),
                0.,
            ];
            inp(mapping, "Location")?.write("default_value", Arg::Array(&location))?;
            inp(mapping, "Rotation")?.write("default_value", Arg::Array(&[0., 0., rotation]))?;
            let scale = [scale[0], scale[1], 1.];
            inp(mapping, "Scale")?.write("default_value", Arg::Array(&scale))?;
            needs_uv = true;
        }

        let index = transform
            .and_then(|t| t.get("texCoord"))
            .and_then(Value::as_i64)
            .or_else(|| info.get("texCoord").and_then(Value::as_i64))
            .unwrap_or(0);
        if index != 0 || needs_uv {
            let uv_map = node(tree, "ShaderNodeUVMap")?;
            uv_map.write("uv_map", Arg::Str(&uv_name(index)))?;
            link(tree, uv, out(uv_map, "UV")?)?;
        }
        Ok(Some(tex))
    }

    fn image(&mut self, index: usize) -> Result<R> {
        if let Some(image) = self.images.get(&index) {
            return Ok(*image);
        }
        let name = array(&self.input.root, "images")
            .and_then(|a| a.get(index))
            .and_then(|i| i.get("name"))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| {
                let uri = self.input.root["images"][index]["uri"].as_str()?;
                if uri.starts_with("data:") {
                    return None;
                }
                Some(std::path::Path::new(uri).file_stem()?.to_str()?.to_owned())
            })
            .unwrap_or_else(|| format!("Image_{index}"));
        let images = R::data()?.ptr("images")?;
        let uri = self.input.root["images"][index]["uri"]
            .as_str()
            .filter(|s| !s.starts_with("data:"));
        let path = uri.map(|v| self.input.file_resource(v)).transpose()?;
        let ktx = path
            .as_ref()
            .and_then(|p| p.extension())
            .is_some_and(|s| s.eq_ignore_ascii_case("ktx2"));
        let bytes = if path.is_none() {
            self.input.image(index)?
        } else {
            vec![]
        };
        let image = if ktx || bytes.starts_with(b"\xABKTX 20\xBB") {
            let (width, height, mut pixels) = if let Some(task) = self.pending.remove(&index) {
                task.join().map_err(|_| "KTX decoder failed")??
            } else {
                super::super::ktx::decode(&bytes, path.as_deref())?
            };
            let image = images.make(
                "new",
                &[
                    Arg::Str(&name),
                    Arg::Num(width as f64),
                    Arg::Num(height as f64),
                    Arg::Bool(true),
                    Arg::Bool(true),
                ],
            )?;
            image.write("alpha_mode", Arg::Str("CHANNEL_PACKED"))?;
            image.set_pixels(&mut pixels)?;
            image.exec("pack", &[])?;
            image
        } else {
            // Keep the original encoded image in the .blend. Loading through
            // RNA avoids a lossy decode -> float -> PNG cycle for file textures.
            // Only embedded images need a private file during load and pack.
            let scratch;
            let embedded = path.is_none();
            let source = if let Some(path) = path {
                path
            } else {
                let ext = match image::guess_format(&bytes).map_err(|e| e.to_string())? {
                    image::ImageFormat::Png => "png",
                    image::ImageFormat::Jpeg => "jpg",
                    image::ImageFormat::WebP => "webp",
                    _ => return Err(format!("unsupported image {index}")),
                };
                scratch = tempfile::tempdir().map_err(|e| e.to_string())?;
                let path = scratch.path().join(format!("image.{ext}"));
                std::fs::write(&path, &bytes).map_err(|e| e.to_string())?;
                path
            };
            let image = images.make(
                "load",
                &[
                    Arg::Str(source.to_str().ok_or("invalid image path")?),
                    Arg::Bool(false),
                ],
            )?;
            image.write("name", Arg::Str(&name))?;
            image.exec("pack", &[])?;
            if embedded {
                let ext = source.extension().unwrap().to_string_lossy();
                let relative = format!("//{}.{ext}", name.replace(['/', '\\'], "_"));
                image.write("filepath_raw", Arg::Str(&relative))?;
            }
            image
        };
        self.images.insert(index, image);
        Ok(image)
    }
}

fn alpha_mode(m: &Value) -> &str {
    m.get("alphaMode")
        .and_then(Value::as_str)
        .unwrap_or("OPAQUE")
}

fn array<'a>(v: &'a Value, key: &str) -> Option<&'a [Value]> {
    v.get(key).and_then(Value::as_array).map(Vec::as_slice)
}

fn ext<'a>(v: &'a Value, name: &str) -> &'a Value {
    v.get("extensions")
        .and_then(|e| e.get(name))
        .unwrap_or(&NULL)
}

fn num(v: &Value, key: &str, default: f64) -> f32 {
    v.get(key).and_then(Value::as_f64).unwrap_or(default) as f32
}

fn values<const N: usize>(v: &Value, key: &str, default: [f32; N]) -> [f32; N] {
    let Some(items) = v.get(key).and_then(Value::as_array) else {
        return default;
    };
    let mut out = default;
    for (slot, item) in out.iter_mut().zip(items) {
        if let Some(value) = item.as_f64() {
            *slot = value as f32;
        }
    }
    out
}

fn color3(v: &Value, key: &str, default: [f32; 3]) -> [f32; 3] {
    values(v, key, default)
}

fn color4(v: &Value, key: &str, default: [f32; 4]) -> [f32; 4] {
    values(v, key, default)
}

fn tex_coord(info: &Value) -> i64 {
    info.get("extensions")
        .and_then(|e| e.get("KHR_texture_transform"))
        .and_then(|t| t.get("texCoord"))
        .and_then(Value::as_i64)
        .or_else(|| info.get("texCoord").and_then(Value::as_i64))
        .unwrap_or(0)
}

fn uv_name(index: i64) -> String {
    if index == 0 {
        "UVMap".to_owned()
    } else {
        format!("UVMap.{index:03}")
    }
}

fn node(tree: R, kind: &str) -> Result<R> {
    tree.ptr("nodes")?.make("new", &[Arg::Str(kind)])
}

fn inp(node: R, key: &str) -> Result<R> {
    node.ptr("inputs")?
        .named(key)?
        .ok_or_else(|| format!("node has no input '{key}'"))
}

fn out(node: R, key: &str) -> Result<R> {
    node.ptr("outputs")?
        .named(key)?
        .ok_or_else(|| format!("node has no output '{key}'"))
}

fn inp_at(node: R, index: usize) -> Result<R> {
    node.ptr("inputs")?.at(index)
}

fn out_at(node: R, index: usize) -> Result<R> {
    node.ptr("outputs")?.at(index)
}

fn link(tree: R, input: R, output: R) -> Result<()> {
    tree.ptr("links")?
        .make("new", &[Arg::Ptr(input), Arg::Ptr(output)])?;
    Ok(())
}

fn set_num(socket: R, value: f32) -> Result<()> {
    socket.write("default_value", Arg::Num(value as f64))
}

fn set_rgba(socket: R, value: [f32; 4]) -> Result<()> {
    socket.write("default_value", Arg::Array(&value))
}

fn math_node(tree: R, operation: &str) -> Result<R> {
    let node = node(tree, "ShaderNodeMath")?;
    node.write("operation", Arg::Str(operation))?;
    Ok(node)
}

fn value_node(tree: R, label: &str, value: f32) -> Result<R> {
    let node = node(tree, "ShaderNodeValue")?;
    node.write("label", Arg::Str(label))?;
    set_num(out_at(node, 0)?, value)?;
    Ok(node)
}

fn mix_node(tree: R) -> Result<R> {
    let node = node(tree, "ShaderNodeMix")?;
    node.write("data_type", Arg::Str("RGBA"))?;
    node.write("blend_type", Arg::Str("MULTIPLY"))?;
    Ok(node)
}

fn normal_map(tree: R, info: &Value) -> Result<R> {
    let node = node(tree, "ShaderNodeNormalMap")?;
    node.write("uv_map", Arg::Str(&uv_name(tex_coord(info))))?;
    set_num(inp(node, "Strength")?, num(info, "scale", 1.))?;
    Ok(node)
}

/// The exporter-facing meta group for occlusion, thickness, dispersion and iridescence. Missing
/// sockets (if the group cannot be extended) only cost those export hints, not the render tree.
fn settings_node(tree: R) -> Option<R> {
    let groups = R::data().ok()?.ptr("node_groups").ok()?;
    let group = match groups.named("glTF Material Output").ok()? {
        Some(group) => group,
        None => {
            let group = groups
                .make(
                    "new",
                    &[Arg::Str("glTF Material Output"), Arg::Str("ShaderNodeTree")],
                )
                .ok()?;
            let interface = group.ptr("interface").ok()?;
            for (name, default) in [
                ("Occlusion", 0.),
                ("Thickness", 0.),
                ("Dispersion", 0.),
                ("Iridescence Factor", 0.),
                ("Iridescence Thickness Minimum", 100.),
            ] {
                let socket = interface
                    .make(
                        "new_socket",
                        &[Arg::Str(name), Arg::Skip, Arg::Str("NodeSocketFloat")],
                    )
                    .or_else(|_| interface.make("new_socket", &[Arg::Str(name)]))
                    .ok()?;
                socket.write("default_value", Arg::Num(default)).ok()?;
            }
            let nodes = group.ptr("nodes").ok()?;
            nodes.make("new", &[Arg::Str("NodeGroupOutput")]).ok()?;
            nodes.make("new", &[Arg::Str("NodeGroupInput")]).ok()?;
            group
        }
    };
    let node = tree
        .ptr("nodes")
        .ok()?
        .make("new", &[Arg::Str("ShaderNodeGroup")])
        .ok()?;
    node.write("node_tree", Arg::Ptr(group)).ok()?;
    Some(node)
}

pub(super) fn vertex_color() -> Result<R> {
    let mat = R::data()?
        .ptr("materials")?
        .make("new", &[Arg::Str("DefaultMaterial")])?;
    let tree = mat.ptr("node_tree")?;
    let attr = node(tree, "ShaderNodeAttribute")?;
    attr.write("attribute_name", Arg::Str("Color"))?;
    let p = tree
        .ptr("nodes")?
        .named("Principled BSDF")?
        .ok_or("missing Principled BSDF")?;
    link(tree, inp(p, "Base Color")?, out(attr, "Color")?)?;
    Ok(mat)
}
