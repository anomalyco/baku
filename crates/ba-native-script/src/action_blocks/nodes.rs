//! Emit linked Blender shader nodes and packed image IDs into the SDNA
//! container. Keep the embedded bNodeTree address and replace its owned
//! node/socket/link blocks; references never leave the owning ID namespace.
use super::{Blocks, Record};
use anyhow::{Context, Result, ensure};
use ba_blend::{Blend, Block};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

impl Record<'_> {
    pub(super) fn links(&mut self, ids: &[u64], i: usize) -> Result<()> {
        self.set("prev", ids.get(i.wrapping_sub(1)).copied().unwrap_or(0))?;
        self.set("next", ids.get(i + 1).copied().unwrap_or(0))
    }
    pub(super) fn list(&mut self, key: &str, ids: &[u64]) -> Result<()> {
        self.set(&format!("{key}.first"), ids.first().copied().unwrap_or(0))?;
        self.set(&format!("{key}.last"), ids.last().copied().unwrap_or(0))
    }
    pub(super) fn floats(&mut self, key: &str, values: &[f32]) -> Result<()> {
        let dst = self.field(key)?;
        ensure!(
            dst.len() >= values.len() * 4 && values.iter().all(|v| v.is_finite()),
            "invalid {key}"
        );
        for (chunk, v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            *chunk = v.to_le_bytes();
        }
        Ok(())
    }
}
impl Blocks<'_> {
    pub(super) fn ids(&mut self, n: usize) -> Result<Vec<u64>> {
        (0..n).map(|_| self.alloc()).collect()
    }
    pub(super) fn data_at(&mut self, old: u64, r: Record<'_>) -> Result<()> {
        self.data.extend(
            Block {
                old,
                code: *b"DATA",
                count: 1,
                start: 0,
                sdna: r.index,
                len: r.bytes.len(),
            }
            .encode(self.header)?,
        );
        self.data.extend(r.bytes);
        Ok(())
    }
    fn image(&mut self, raw: &Value, old: u64) -> Result<Vec<u8>> {
        let mut img = self.record("Image")?;
        let name = raw["name"].as_str().context("missing image name")?;
        let path = raw["filepath"].as_str().context("missing image file")?;
        img.text("id.name", &format!("IM{name}"))?;
        img.text("name", path)?;
        img.set("id.us", 1)?;
        img.set("source", if raw["source"] == "SEQUENCE" { 2 } else { 1 })?;
        img.float("aspx", 1.)?;
        img.float("aspy", 1.)?;
        img.text(
            "colorspace_settings.name",
            raw["colorspace_settings"]["name"]
                .as_str()
                .unwrap_or("sRGB"),
        )?;
        let mut tile = self.record("ImageTile")?;
        tile.set("tile_number", 1001)?;
        for field in ["gen_x", "gen_y"] {
            tile.set(field, 1024)?;
            img.set(field, 1024)?;
        }
        img.list("tiles", &[self.push(tile)?])?;
        img.set(
            "stereo3d_format",
            self.push(self.record("Stereo3dFormat")?)?,
        )?;
        if raw["packed"] == true {
            let mut bytes = crate::images::embedded_data(raw)?.context("missing packed data")?;
            let mut pack = self.record("PackedFile")?;
            pack.set("size", bytes.len() as u64)?;
            bytes.resize(bytes.len().next_multiple_of(4), 0);
            pack.set("data", self.emit(0, 1, &bytes)?)?;
            let mut entry = self.record("ImagePackedFile")?;
            entry.text("filepath", path)?;
            entry.set("packedfile", self.push(pack)?)?;
            entry.set("tile_number", 1001)?;
            img.list("packedfiles", &[self.push(entry)?])?;
        }
        let mut out = Block {
            old,
            code: *b"IM\0\0",
            count: 1,
            start: 0,
            sdna: img.index,
            len: img.bytes.len(),
        }
        .encode(self.header)?;
        out.extend(img.bytes);
        out.append(&mut self.data);
        Ok(out)
    }
    fn storage(&mut self, n: &Value, ty: &str) -> Result<u64> {
        let mut storage = match ty {
            "ShaderNodeTexNoise" => self.record("NodeTexNoise")?,
            "ShaderNodeTexImage" => self.record("NodeTexImage")?,
            "ShaderNodeTexVoronoi" => self.record("NodeTexVoronoi")?,
            "ShaderNodeTexWave" => self.record("NodeTexWave")?,
            "ShaderNodeTexChecker" => self.record("NodeTexChecker")?,
            "ShaderNodeTexGradient" => self.record("NodeTexGradient")?,
            "ShaderNodeTexSky" => self.record("NodeTexSky")?,
            "ShaderNodeTexBrick" => self.record("NodeTexBrick")?,
            "ShaderNodeAttribute" => self.record("NodeShaderAttribute")?,
            "ShaderNodeUVMap" => self.record("NodeShaderUVMap")?,
            "ShaderNodeVertexColor" => self.record("NodeShaderVertexColor")?,
            "ShaderNodeNormalMap" => self.record("NodeShaderNormalMap")?,
            "ShaderNodeMix" => self.record("NodeShaderMix")?,
            "ShaderNodeMapRange" => self.record("NodeMapRange")?,
            "ShaderNodeSeparateColor" | "ShaderNodeCombineColor" => self.record("NodeCombSepColor")?,
            "ShaderNodeValToRGB" => self.record("ColorBand")?,
            _ => return Ok(0),
        };
        if ty == "ShaderNodeValToRGB" {
            let stops = n["ramp"]["elements"].as_array().context("missing stops")?;
            ensure!((1..=32).contains(&stops.len()), "ramp stop count");
            storage.set("tot", stops.len() as u64)?;
            let bytes = storage.field("data")?;
            for (i, s) in stops.iter().enumerate() {
                let mut stop = self.record("CBData")?;
                for (ch, key) in ["r", "g", "b", "a"].iter().enumerate() {
                    stop.float(key, s["color"][ch].as_f64().unwrap_or(1.) as f32)?;
                }
                stop.float(
                    "pos",
                    s["position"].as_f64().context("stop position")? as f32,
                )?;
                let len = stop.bytes.len();
                bytes
                    .get_mut(i * len..(i + 1) * len)
                    .context("bad stop layout")?
                    .copy_from_slice(&stop.bytes);
            }
        } else {
            if ty.starts_with("ShaderNodeTex") {
                let _ = storage.floats("base.tex_mapping.size", &[1.; 3]);
                let _ = storage.floats("base.tex_mapping.max", &[1.; 3]);
                for (axis, i) in [("projx", 1), ("projy", 2), ("projz", 3)] {
                    let _ = storage.set(&format!("base.tex_mapping.{axis}"), i);
                }
                let _ = storage.floats("base.tex_mapping.mat", &glam::Mat4::IDENTITY.to_cols_array());
            }
            if ty == "ShaderNodeTexNoise" {
                let dimensions = match n["props"]["noise_dimensions"].as_str() {
                    Some("2D") => 2,
                    Some("4D") => 4,
                    _ => 3,
                };
                storage.set("dimensions", dimensions)?;
                storage.set("type", 1)?;
                storage.set("normalize", 1)?;
            } else if ty == "ShaderNodeTexVoronoi" {
                let dimensions = match n["props"]["voronoi_dimensions"].as_str() {
                    Some("1D") => 1,
                    Some("2D") => 2,
                    Some("4D") => 4,
                    _ => 3,
                };
                let _ = storage.set("dimensions", dimensions);
                let _ = storage.set("feature", 0);
                let _ = storage.set("distance", 0);
                let _ = storage.set("normalize", 1);
            } else if ty == "ShaderNodeTexWave" {
                let wave_type = u64::from(n["props"]["wave_type"].as_str() == Some("RINGS"));
                let _ = storage.set("wave_type", wave_type);
                let _ = storage.set("bands_direction", 0);
                let _ = storage.set("rings_direction", 0);
                let _ = storage.set("wave_profile", 0);
            } else if ty == "ShaderNodeTexGradient" {
                let gt = match n["props"]["gradient_type"].as_str() {
                    Some("QUADRATIC") => 1, Some("EASING") => 2, Some("DIAGONAL") => 3,
                    Some("SPHERICAL") => 4, Some("QUADRATIC_SPHERE") => 5, Some("RADIAL") => 6, _ => 0,
                };
                let _ = storage.set("gradient_type", gt);
            } else if ty == "ShaderNodeTexBrick" {
                let p = &n["props"];
                let _ = storage.set("offset_freq", p["offset_frequency"].as_u64().unwrap_or(2));
                let _ = storage.set("squash_freq", p["squash_frequency"].as_u64().unwrap_or(2));
                let _ = storage.float("offset", p["offset"].as_f64().unwrap_or(0.5) as f32);
                let _ = storage.float("squash", p["squash"].as_f64().unwrap_or(1.0) as f32);
            } else if ty == "ShaderNodeAttribute" {
                let _ = storage.text("name", n["props"]["attribute_name"].as_str().unwrap_or(""));
            } else if ty == "ShaderNodeUVMap" {
                let _ = storage.text("uv_map", n["props"]["uv_map"].as_str().unwrap_or(""));
            } else if ty == "ShaderNodeVertexColor" {
                let _ = storage.text("layer_name", n["props"]["layer_name"].as_str().unwrap_or(""));
            } else if ty == "ShaderNodeNormalMap" {
                let space = match n["props"]["space"].as_str() {
                    Some("OBJECT") => 1, Some("WORLD") => 2, Some("BLENDER_OBJECT") => 3, Some("BLENDER_WORLD") => 4, _ => 0,
                };
                let _ = storage.set("space", space);
                let _ = storage.text("uv_map", n["props"]["uv_map"].as_str().unwrap_or(""));
            } else if ty == "ShaderNodeMix" {
                let dt = match n["props"]["data_type"].as_str() {
                    Some("VECTOR") => 1, Some("RGBA") => 2, _ => 0,
                };
                let bt = match n["props"]["blend_type"].as_str() {
                    Some("ADD") => 1, Some("MULTIPLY") => 2, Some("SUBTRACT") => 3, Some("SCREEN") => 4,
                    Some("DIVIDE") => 5, Some("DIFFERENCE") => 6, Some("DARKEN") => 7, Some("LIGHTEN") => 8,
                    Some("OVERLAY") => 9, Some("DODGE") => 10, Some("BURN") => 11, Some("HUE") => 12,
                    Some("SATURATION") => 13, Some("VALUE") => 14, Some("COLOR") => 15, Some("SOFT_LIGHT") => 16,
                    Some("LINEAR_LIGHT") => 17, Some("EXCLUSION") => 18, _ => 0,
                };
                let _ = storage.set("data_type", dt);
                let _ = storage.set("blend_type", bt);
                let _ = storage.set("clamp_factor", u64::from(n["props"]["clamp_factor"] != false));
                let _ = storage.set("clamp_result", u64::from(n["props"]["clamp_result"] == true));
            } else if ty == "ShaderNodeMapRange" {
                let dt = if n["props"]["data_type"].as_str() == Some("FLOAT_VECTOR") { 48u64 } else { 10u64 }; // CD_PROP_FLOAT=10
                let interp = match n["props"]["interpolation_type"].as_str() {
                    Some("STEPPED") => 1, Some("SMOOTHSTEP") => 2, Some("SMOOTHERSTEP") => 3, _ => 0,
                };
                let _ = storage.set("data_type", dt);
                let _ = storage.set("interpolation_type", interp);
                let _ = storage.set("clamp", u64::from(n["props"]["clamp"] != false));
            } else if matches!(ty, "ShaderNodeSeparateColor" | "ShaderNodeCombineColor") {
                let mode = match n["props"]["mode"].as_str() { Some("HSV") => 1, Some("HSL") => 2, _ => 0 };
                let _ = storage.set("mode", mode);
            } else if ty == "ShaderNodeTexSky" {
                let props = &n["props"];
                let model = match props["sky_type"].as_str().unwrap_or("NISHITA") {
                    "PREETHAM" => 0,
                    "HOSEK_WILKIE" => 1,
                    "MULTIPLE_SCATTERING" => 3,
                    _ => 2, // NISHITA
                };
                let _ = storage.set("sky_model", model);
                let disc = u64::from(props["sun_disc"].as_bool().unwrap_or(true));
                let _ = storage.set("sun_disc", disc);
                let elev = props["sun_elevation"].as_f64().unwrap_or(0.261_799) as f32;
                let rot = props["sun_rotation"].as_f64().unwrap_or(0.0) as f32;
                let dir = props["sun_direction"]
                    .as_array()
                    .filter(|a| a.len() == 3)
                    .map(|a| [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(1.0) as f32])
                    .unwrap_or_else(|| {
                        let ce = elev.cos();
                        [rot.sin() * ce, -rot.cos() * ce, elev.sin()]
                    });
                let _ = storage.floats("sun_direction", &dir);
                for (key, def) in [
                    ("turbidity", 2.2f32),
                    ("ground_albedo", 0.3),
                    ("sun_size", 0.009_512),
                    ("sun_intensity", 1.0),
                    ("sun_elevation", elev),
                    ("sun_rotation", rot),
                    ("altitude", 0.0),
                    ("air_density", 1.0),
                    ("ozone_density", 1.0),
                ] {
                    let v = props[key].as_f64().map_or(def, |x| x as f32);
                    let _ = storage.float(key, v);
                }
                let dust = props["dust_density"]
                    .as_f64()
                    .or_else(|| props["aerosol_density"].as_f64())
                    .map_or(1.0f32, |x| x as f32);
                let _ = storage.float("dust_density", dust);
                let _ = storage.float("aerosol_density", dust);
            } else if ty == "ShaderNodeTexImage" {
                storage.set(
                    "iuser.frames",
                    n["image_user"]["frame_duration"].as_u64().unwrap_or(1),
                )?;
                storage.set(
                    "iuser.sfra",
                    n["image_user"]["frame_start"].as_u64().unwrap_or(1),
                )?;
            }
        }
        self.push(storage)
    }
}

fn socket(ty: &str, name: &str, value: &Value, mix_dt: &str) -> (&'static str, u64) {
    if ty == "ShaderNodeMix" {
        if matches!(name, "Factor" | "Fac") && value.is_array() {
            return ("Vector", 1);
        }
        if matches!(name, "A" | "B" | "Result") {
            return match mix_dt {
                "RGBA" => ("Color", 2),
                "VECTOR" => ("Vector", 1),
                _ => ("Float", 0),
            };
        }
    }
    if name == "Scale" {
        return if ty == "ShaderNodeMapping" || value.is_array() {
            ("Vector", 1)
        } else {
            ("Float", 0)
        };
    }
    match name {
        "Surface" | "Shader" | "BSDF" | "Emission" | "Background" | "Volume" | "Holdout" => ("Shader", 3),
        "Vector" | "Normal" | "Object" | "Generated" | "UV" | "Tangent" | "Coat Normal"
        | "Displacement" | "Location" | "Rotation" | "Position" | "True Normal"
        | "Incoming" | "Parametric" | "View Vector" | "Camera" | "Window" | "Reflection" => ("Vector", 1),
        "Color" | "Color1" | "Color2" | "Mortar" | "Base Color" | "Emission Color" | "Coat Tint"
        | "Specular Tint" | "Sheen Tint" | "Absorption Color" | "Blackbody Tint" => ("Color", 2),
        _ if value.is_boolean() => ("Bool", 4),
        _ if value.as_array().is_some_and(|a| a.len() == 4) => ("Color", 2),
        _ if value.is_array() => ("Vector", 1),
        _ => ("Float", 0),
    }
}

fn canonical_idname(s: &str) -> &str {
    match s {
        "ShaderNodeGeometry" => "ShaderNodeNewGeometry",
        "ShaderNodeBsdfAnisotropic" => "ShaderNodeBsdfGlossy",
        other => other,
    }
}

/// Exact upstream Blender 5.3 `BKE_node_legacy_types.hh` `SH_NODE_*` IDs.
fn node_type(s: &str) -> Result<u64> {
    Ok(match canonical_idname(s) {
        "ShaderNodeRGB" => 101,
        "ShaderNodeValue" => 102,
        "ShaderNodeMixRGB" => 103,
        "ShaderNodeValToRGB" => 104,
        "ShaderNodeRGBToBW" => 105,
        "ShaderNodeMapping" => 109,
        "ShaderNodeCameraData" => 114,
        "ShaderNodeMath" => 115,
        "ShaderNodeVectorMath" => 116,
        "ShaderNodeInvert" => 119,
        "ShaderNodeHueSaturation" => 122,
        "ShaderNodeOutputMaterial" => 124,
        "ShaderNodeOutputWorld" => 125,
        "ShaderNodeFresnel" => 127,
        "ShaderNodeMixShader" => 128,
        "ShaderNodeAttribute" => 129,
        "ShaderNodeBackground" => 130,
        "ShaderNodeBsdfGlossy" | "ShaderNodeBsdfAnisotropic" => 131,
        "ShaderNodeBsdfDiffuse" => 132,
        "ShaderNodeBsdfGlass" => 134,
        "ShaderNodeBsdfTranslucent" => 137,
        "ShaderNodeBsdfTransparent" => 138,
        "ShaderNodeEmission" => 140,
        "ShaderNodeNewGeometry" => 141,
        "ShaderNodeLightPath" => 142,
        "ShaderNodeTexImage" => 143,
        "ShaderNodeTexSky" => 145,
        "ShaderNodeTexGradient" => 146,
        "ShaderNodeTexVoronoi" => 147,
        "ShaderNodeTexWave" => 149,
        "ShaderNodeTexNoise" => 150,
        "ShaderNodeTexCoord" => 155,
        "ShaderNodeAddShader" => 156,

        "ShaderNodeHoldout" => 159,
        "ShaderNodeLayerWeight" => 160,
        "ShaderNodeVolumeAbsorption" => 161,
        "ShaderNodeVolumeScatter" => 162,
        "ShaderNodeGamma" => 163,
        "ShaderNodeTexChecker" => 164,
        "ShaderNodeBrightContrast" => 165,
        "ShaderNodeObjectInfo" => 167,
        "ShaderNodeTexBrick" => 169,
        "ShaderNodeBump" => 170,
        "ShaderNodeAmbientOcclusion" => 172,
        "ShaderNodeBsdfRefraction" => 173,
        "ShaderNodeNormalMap" => 175,
        "ShaderNodeBsdfToon" => 179,
        "ShaderNodeBlackbody" => 181,
        "ShaderNodeBsdfHair" => 185,
        "ShaderNodeUVMap" => 187,
        "ShaderNodeSeparateXYZ" => 188,
        "ShaderNodeCombineXYZ" => 189,
        "ShaderNodeBsdfPrincipled" => 193,
        "ShaderNodeBevel" => 197,
        "ShaderNodeDisplacement" => 198,
        "ShaderNodeVolumePrincipled" => 200,
        "ShaderNodeMapRange" => 702,
        "ShaderNodeClamp" => 703,
        "ShaderNodeVertexColor" => 706,
        "ShaderNodeCombineColor" => 711,
        "ShaderNodeSeparateColor" => 712,
        "ShaderNodeMix" => 713,
        _ => return Err(crate::fallback(format!("blend.shader: {s}"))),
    })
}

fn tree(
    b: &mut Blocks<'_>,
    tree: &Value,
    template: ba_blend::Value<'_>,
    images: &HashMap<&str, u64>,
) -> Result<Vec<u8>> {
    let nodes = tree["nodes"].as_array().context("missing nodes")?;
    let links = tree["links"].as_array().context("missing links")?;
    ensure!(u32::try_from(nodes.len()).is_ok() && u32::try_from(links.len()).is_ok(), "shader graph exceeds u32 index space");
    let ids = b.ids(nodes.len())?;
    let edges = b.ids(links.len())?;
    let mut nt = b.record("bNodeTree")?;
    nt.bytes.copy_from_slice(template.bytes());
    nt.list("nodes", &ids)?;
    nt.list("links", &edges)?;
    b.data_at(template.old(), nt)?;
    let mut sockets = HashMap::new();
    let mut by_id = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        let id = n["id"].as_u64().context("missing node ID")?;
        ensure!(by_id.insert(id, ids[i]).is_none(), "duplicate shader node");
        let ty = canonical_idname(n["type"].as_str().context("missing node type")?);
        let mut r = b.record("bNode")?;
        r.links(&ids, i)?;
        r.text("name", n["name"].as_str().unwrap_or(ty))?;
        r.text("idname", ty)?;
        r.set("type", node_type(ty)?)?;
        r.set("identifier", i as u64 + 1)?;
        r.set(
            "flag",
            if ty.starts_with("ShaderNodeOutput") {
                65619
            } else {
                65539
            },
        )?;
        r.set("ui_order", i as u64 + 1)?;
        r.float("width", 160.)?;
        r.float("height", 100.)?;
        if ty == "ShaderNodeBsdfPrincipled" {
            r.set("custom1", 4)?;
            r.set("custom2", 6)?;
        } else if ty == "ShaderNodeAmbientOcclusion" {
            let samples = n["props"]["samples"].as_u64().unwrap_or(16).clamp(1, 128);
            let only_local = u64::from(n["props"]["only_local"] == true);
            r.set("custom1", samples)?;
            r.set("custom2", only_local << 1)?;
        } else if ty == "ShaderNodeBevel" {
            let samples = n["props"]["samples"].as_u64().unwrap_or(4).clamp(1, 16);
            r.set("custom1", samples)?;
        } else if ty == "ShaderNodeMixRGB" {
            let blend = match n["props"]["blend_type"].as_str() {
                Some("ADD") => 1, Some("MULTIPLY") => 2, Some("SUBTRACT") => 3, Some("SCREEN") => 4,
                Some("DIVIDE") => 5, Some("DIFFERENCE") => 6, Some("DARKEN") => 7, Some("LIGHTEN") => 8,
                Some("OVERLAY") => 9, Some("DODGE") => 10, Some("BURN") => 11, Some("HUE") => 12,
                Some("SATURATION") => 13, Some("VALUE") => 14, Some("COLOR") => 15, Some("SOFT_LIGHT") => 16,
                Some("LINEAR_LIGHT") => 17, Some("EXCLUSION") => 18, _ => 0,
            };
            r.set("custom1", blend)?;
            r.set("custom2", u64::from(n["props"]["use_clamp"] == true) << 1)?;
        } else if matches!(ty, "ShaderNodeBsdfGlossy" | "ShaderNodeBsdfGlass" | "ShaderNodeBsdfRefraction" | "ShaderNodeBsdfAnisotropic") {
            let dist = match n["props"]["distribution"].as_str() {
                Some("BECKMANN") => 0, Some("ASHIKHMIN_SHIRLEY") => 3, Some("MULTI_GGX") => 4, _ => 2,
            };
            r.set("custom1", dist)?;
        } else if ty == "ShaderNodeMath" {
            let op = match n["props"]["operation"].as_str().unwrap_or("ADD") {
                "ADD" => 0, "SUBTRACT" => 1, "MULTIPLY" => 2, "DIVIDE" => 3, "SINE" => 4, "COSINE" => 5,
                "TANGENT" => 6, "ARCSINE" => 7, "ARCCOSINE" => 8, "ARCTANGENT" => 9, "POWER" => 10,
                "LOGARITHM" => 11, "MINIMUM" => 12, "MAXIMUM" => 13, "ROUND" => 14, "LESS_THAN" => 15,
                "GREATER_THAN" => 16, "MODULO" => 17, "ABSOLUTE" => 18, "ARCTAN2" => 19, "FLOOR" => 20,
                "CEIL" => 21, "FRACT" | "FRACTION" => 22, "SQRT" => 23, "INV_SQRT" | "INVERSE_SQRT" => 24,
                "SIGN" => 25, "EXPONENT" => 26, "RADIANS" => 27, "DEGREES" => 28, "SINH" => 29, "COSH" => 30,
                "TANH" => 31, "TRUNC" => 32, "SNAP" => 33, "WRAP" => 34, "COMPARE" => 35, "MULTIPLY_ADD" => 36,
                "PINGPONG" => 37, "SMOOTH_MIN" => 38, "SMOOTH_MAX" => 39, "FLOORED_MODULO" => 40, _ => 0,
            };
            r.set("custom1", op)?;
            r.set("custom2", u64::from(n["props"]["use_clamp"] == true))?;
        } else if ty == "ShaderNodeVectorMath" {
            let op = match n["props"]["operation"].as_str().unwrap_or("ADD") {
                "ADD" => 0, "SUBTRACT" => 1, "MULTIPLY" => 2, "DIVIDE" => 3, "CROSS_PRODUCT" => 4,
                "PROJECT" => 5, "REFLECT" => 6, "DOT_PRODUCT" => 7, "DISTANCE" => 8, "LENGTH" => 9,
                "SCALE" => 10, "NORMALIZE" => 11, "SNAP" => 12, "FLOOR" => 13, "CEIL" => 14,
                "MODULO" => 15, "FRACTION" => 16, "ABSOLUTE" => 17, "MINIMUM" => 18, "MAXIMUM" => 19,
                "WRAP" => 20, "SINE" => 21, "COSINE" => 22, "TANGENT" => 23, "REFRACT" => 24,
                "FACEFORWARD" => 25, "MULTIPLY_ADD" => 26, _ => 0,
            };
            r.set("custom1", op)?;
        } else if ty == "ShaderNodeClamp" {
            r.set("custom1", u64::from(n["props"]["clamp_type"].as_str() == Some("RANGE")))?;
        } else if ty == "ShaderNodeDisplacement" {
            r.set("custom1", u64::from(n["props"]["space"].as_str() == Some("WORLD")))?;
        } else if ty == "ShaderNodeVolumeScatter" {
            r.set("custom1", 0)?;
        }
        if let Some(img) = n["image"].as_str() {
            r.set("id", *images.get(img).context("missing image")?)?;
        }
        r.set("storage", b.storage(n, ty)?)?;
        for output in [false, true] {
            let mut values: Vec<(&str, &Value, usize)> = Vec::new();
            let list_key = if output { "outputs" } else { "inputs" };
            let raw_arr = n[list_key].as_array();
            if let Some(arr) = raw_arr && !arr.is_empty() {
                for (orig_idx, item) in arr.iter().enumerate() {
                    let name = item["name"].as_str().context("missing socket name")?;
                    values.push((name, &item["value"], orig_idx));
                }
            } else if output && ty == "ShaderNodeSeparateXYZ" {
                for (idx, axis) in ["X", "Y", "Z"].into_iter().enumerate() {
                    values.push((axis, &Value::Null, idx));
                }
            }
            let mut linked_by_pos: BTreeMap<usize, u64> = BTreeMap::new();
            let idx_key = if output { "out_index" } else { "input_index" };
            for (j, e) in links.iter().enumerate() {
                if e[if output { "from" } else { "to" }] != id {
                    continue;
                }
                let key = e[if output { "out" } else { "input" }].as_str().context("socket name")?;
                let want_idx = e.get(idx_key).and_then(Value::as_u64).map(|x| x as usize);
                let oi = match want_idx {
                    Some(wi) => {
                        if !values.iter().any(|(_, _, o)| *o == wi) {
                            values.push((key, &Value::Null, wi));
                        }
                        wi
                    }
                    None => {
                        if let Some(&(_, _, o)) = values.iter().find(|(name, _, _)| *name == key) {
                            o
                        } else {
                            let next_oi = values.iter().map(|(_, _, o)| o + 1).max().unwrap_or(0);
                            values.push((key, &Value::Null, next_oi));
                            next_oi
                        }
                    }
                };
                linked_by_pos.insert(oi, edges[j]);
            }
            values.sort_by_key(|&(_, _, oi)| oi);
            let socket_ids = b.ids(values.len())?;
            r.list(list_key, &socket_ids)?;
            let mix_dt = n["props"]["data_type"].as_str().unwrap_or("FLOAT");
            let mut name_counts: HashMap<&str, usize> = HashMap::new();
            for (k, (name, value, orig_idx)) in values.into_iter().enumerate() {
                let occ = *name_counts.entry(name).and_modify(|c| *c += 1).or_insert(0);
                let mut s = b.record("bNodeSocket")?;
                s.links(&socket_ids, k)?;
                s.text("name", name)?;
                let ident = if ty == "ShaderNodeMix" && matches!(name, "A" | "B" | "Result") {
                    match mix_dt {
                        "RGBA" => format!("{name}_Color"),
                        "VECTOR" => format!("{name}_Vector"),
                        _ => format!("{name}_Float"),
                    }
                } else if ty == "ShaderNodeMix" && (name == "Factor" || name == "Fac") {
                    if value.is_array() { "Factor_Vector".to_owned() } else { "Factor_Float".to_owned() }
                } else if (name == "Factor" || name == "Fac")
                    && matches!(
                        ty,
                        "ShaderNodeValToRGB" | "ShaderNodeTexNoise" | "ShaderNodeTexChecker"
                            | "ShaderNodeTexWave" | "ShaderNodeMixShader" | "ShaderNodeMixRGB"
                            | "ShaderNodeInvert" | "ShaderNodeHueSaturation" | "ShaderNodeFresnel"
                            | "ShaderNodeTexGradient" | "ShaderNodeTexBrick"
                    )
                {
                    "Fac".to_owned()
                } else if occ > 0 {
                    format!("{name}_{:03}", occ)
                } else {
                    name.to_owned()
                };
                s.text("identifier", &ident)?;
                let (kind, code) = socket(ty, name, value, mix_dt);
                s.text("idname", &format!("NodeSocket{kind}"))?;
                s.set("type", code)?;
                s.set("in_out", if output { 2 } else { 1 })?;
                s.set("limit", if output { 4095 } else { 1 })?;
                s.set("flag", if linked_by_pos.contains_key(&orig_idx) { 68 } else { 64 })?;
                if !output && let Some(link) = linked_by_pos.get(&orig_idx) {
                    s.set("link", *link)?;
                }
                if code != 3 {
                    let mut v = b.record(match code {
                        0 => "bNodeSocketValueFloat",
                        1 => "bNodeSocketValueVector",
                        2 => "bNodeSocketValueRGBA",
                        _ => "bNodeSocketValueBoolean",
                    })?;
                    if code == 4 {
                        v.set("value", u64::from(value == true))?;
                    } else if code == 0 {
                        let def_f = if output && ty == "ShaderNodeValue" { n["props"]["default_value"].as_f64().unwrap_or(0.5) } else { value.as_f64().unwrap_or(0.) };
                        v.float("value", def_f as f32)?;
                        v.float("min", f32::MIN)?;
                        v.float("max", f32::MAX)?;
                    } else {
                        if code == 1 {
                            v.set("dimensions", 3)?;
                        }
                        let src_v = if output && ty == "ShaderNodeRGB" { &n["props"]["default_value"] } else { value };
                        let arr = std::array::from_fn::<_, 4, _>(|j| src_v[j].as_f64().unwrap_or(0.) as f32);
                        v.floats("value", &arr)?;
                    }
                    s.set("default_value", b.push(v)?)?;
                }
                sockets.insert((id, output, Some(orig_idx), name), socket_ids[k]);
                sockets.entry((id, output, None, name)).or_insert(socket_ids[k]);
                b.data_at(socket_ids[k], s)?;
            }
        }
        b.data_at(ids[i], r)?;
    }
    for (i, edge) in links.iter().enumerate() {
        let mut r = b.record("bNodeLink")?;
        r.links(&edges, i)?;
        r.set("flag", 2)?;
        for (out, key, sock, idx_key) in [(true, "from", "out", "out_index"), (false, "to", "input", "input_index")] {
            let id = edge[key].as_u64().context("missing link id")?;
            let name = edge[sock].as_str().context("missing socket")?;
            let wi = edge.get(idx_key).and_then(Value::as_u64).map(|x| x as usize);
            r.set(
                &format!("{key}node"),
                *by_id.get(&id).context("dangling edge")?,
            )?;
            let sock_addr = wi
                .and_then(|idx| sockets.get(&(id, out, Some(idx), name)).copied())
                .or_else(|| sockets.get(&(id, out, None, name)).copied())
                .context("missing linked socket")?;
            r.set(&format!("{key}sock"), sock_addr)?;
        }
        b.data_at(edges[i], r)?;
    }
    Ok(std::mem::take(&mut b.data))
}

pub(crate) fn write(file: &Blend<'_>, studio: &Value) -> Result<Option<Vec<u8>>> {
    let h = file.header();
    let mut b = Blocks {
        header: h,
        dna: file.dna(),
        next: file.blocks().iter().map(|b| b.old).max().unwrap_or(0),
        data: Vec::new(),
    };
    let mut images = HashMap::new();
    let mut additions = Vec::new();
    for img in studio["images"].as_array().into_iter().flatten() {
        let old = b.alloc()?;
        images.insert(img["name"].as_str().context("image name")?, old);
        additions.extend(b.image(img, old)?);
    }
    let mut fonts = super::font::replace(file, &mut b, studio, &mut additions)?;
    let mut trees = HashMap::new();
    let mut mat_disp: HashMap<u64, u8> = HashMap::new();
    for code in ["MA", "WO"] {
        for id in file.ids(code) {
            let owner = if code == "MA" {
                crate::studio::named(&studio["materials"], id.id_name())
            } else {
                studio["scene"]["world"]
                    .as_str()
                    .and_then(|name| crate::studio::named(&studio["worlds"], name))
            };
            let Some(owner) = owner.filter(|v| v["use_nodes"] == true) else {
                continue;
            };
            if code == "MA" && let Some(dm) = owner.get("displacement_method").and_then(Value::as_str) {
                let code_u8 = match dm.to_ascii_lowercase().as_str() {
                    "true" | "displacement" => 1u8,
                    "both" => 2u8,
                    _ => 0u8,
                };
                mat_disp.insert(id.old(), code_u8);
            }
            let nt = id.follow("nodetree").context("missing owned tree")?;
            trees.insert(id.old(), tree(&mut b, &owner["tree"], nt, &images)?);
        }
    }
    if trees.is_empty() && additions.is_empty() {
        return Ok(None);
    }
    let mut out = h.encode()?;
    out.reserve_exact(file.as_bytes().len() + additions.len());
    let mut skip = false;
    for block in file.blocks() {
        if block.code == *b"DATA" && skip {
            continue;
        }
        if block.code == *b"DNA1" {
            out.append(&mut additions);
        }
        if let Some(mut replacement) = fonts.remove(&block.old) {
            out.append(&mut replacement);
            skip = true;
            continue;
        }
        out.extend(block.encode(h)?);
        let p_start = out.len();
        out.extend(file.payload(block));
        if let Some(&dm) = mat_disp.get(&block.old)
            && let Some(v) = file.get(block.old)
            && let Some(f) = v.field("displacement_method")
            && !f.bytes().is_empty()
        {
            out[p_start + f.offset()] = dm;
        }
        if block.code != *b"DATA" {
            skip = false;
            if let Some(mut bytes) = trees.remove(&block.old) {
                out.append(&mut bytes);
                skip = true;
            }
        }
    }
    Ok(Some(out))
}
