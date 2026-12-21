//! Emit linked Blender shader nodes and packed image IDs into the SDNA
//! container. Keep the embedded bNodeTree address and replace its owned
//! node/socket/link blocks; references never leave the owning ID namespace.
use super::{Blocks, Record};
use anyhow::{Context, Result, ensure};
use ba_blend::{Blend, Block};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

impl Record<'_> {
    fn links(&mut self, ids: &[u64], i: usize) -> Result<()> {
        self.set("prev", ids.get(i.wrapping_sub(1)).copied().unwrap_or(0))?;
        self.set("next", ids.get(i + 1).copied().unwrap_or(0))
    }
    fn list(&mut self, key: &str, ids: &[u64]) -> Result<()> {
        self.set(&format!("{key}.first"), ids.first().copied().unwrap_or(0))?;
        self.set(&format!("{key}.last"), ids.last().copied().unwrap_or(0))
    }
    fn floats(&mut self, key: &str, values: &[f32]) -> Result<()> {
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
    fn ids(&mut self, n: usize) -> Result<Vec<u64>> {
        (0..n).map(|_| self.alloc()).collect()
    }
    fn data_at(&mut self, old: u64, r: Record<'_>) -> Result<()> {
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
            storage.floats("base.tex_mapping.size", &[1.; 3])?;
            storage.floats("base.tex_mapping.max", &[1.; 3])?;
            for (axis, i) in [("projx", 1), ("projy", 2), ("projz", 3)] {
                storage.set(&format!("base.tex_mapping.{axis}"), i)?;
            }
            storage.floats(
                "base.tex_mapping.mat",
                &glam::Mat4::IDENTITY.to_cols_array(),
            )?;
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
                let _ = storage.set("gradient_type", 0);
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

fn socket(name: &str, value: &Value) -> (&'static str, u64) {
    match name {
        "Surface" | "Shader" | "BSDF" | "Emission" | "Background" | "Volume" => ("Shader", 3),
        "Vector" | "Normal" | "Object" | "Generated" | "UV" | "Tangent" | "Coat Normal"
        | "Displacement" | "Location" | "Rotation" | "Scale" | "Position" => ("Vector", 1),
        "Color" | "Color1" | "Color2" | "Base Color" | "Emission Color" | "Coat Tint"
        | "Specular Tint" | "Sheen Tint" => ("Color", 2),
        _ if value.is_boolean() => ("Bool", 4),
        _ if value.as_array().is_some_and(|a| a.len() == 4) => ("Color", 2),
        _ if value.is_array() => ("Vector", 1),
        _ => ("Float", 0),
    }
}

fn node_type(s: &str) -> Result<u64> {
    Ok(match s {
        "ShaderNodeBsdfPrincipled" => 193,
        "ShaderNodeOutputMaterial" => 124,
        "ShaderNodeOutputWorld" => 125,
        "ShaderNodeBackground" => 130,
        "ShaderNodeTexImage" => 143,
        "ShaderNodeTexNoise" => 150,
        "ShaderNodeTexCoord" => 155,
        "ShaderNodeBump" => 170,
        "ShaderNodeValToRGB" => 104,
        "ShaderNodeEmission" => 133,
        "ShaderNodeBsdfGlass" => 132,
        // Upstream Blender BKE_node_legacy_types.hh SH_NODE_* integer IDs.
        "ShaderNodeMixRGB" => 103,
        "ShaderNodeMapping" => 109,
        "ShaderNodeTexSky" => 145,
        "ShaderNodeTexGradient" => 146,
        "ShaderNodeTexVoronoi" => 147,
        "ShaderNodeTexWave" => 149,
        "ShaderNodeTexChecker" => 164,
        "ShaderNodeAmbientOcclusion" => 172,
        "ShaderNodeSeparateXYZ" => 188,
        "ShaderNodeBevel" => 197,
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
    ensure!(nodes.len() <= 1024 && links.len() <= 8192, "shader size");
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
        let ty = n["type"].as_str().context("missing node type")?;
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
                Some("MULTIPLY") => 2,
                Some("ADD") => 1,
                Some("SUBTRACT") => 3,
                Some("SCREEN") => 4,
                _ => 0,
            };
            r.set("custom1", blend)?;
            r.set("custom2", u64::from(n["props"]["use_clamp"] == true) << 1)?;
        }
        if let Some(img) = n["image"].as_str() {
            r.set("id", *images.get(img).context("missing image")?)?;
        }
        r.set("storage", b.storage(n, ty)?)?;
        for output in [false, true] {
            let mut values = Vec::new();
            if output && ty == "ShaderNodeSeparateXYZ" {
                for axis in ["X", "Y", "Z"] {
                    values.push((axis, &Value::Null));
                }
            }
            if !output {
                for input in n["inputs"].as_array().into_iter().flatten() {
                    let name = input["name"].as_str().context("missing input name")?;
                    if !input["value"].is_null() {
                        values.push((name, &input["value"]));
                    }
                }
            }
            let mut linked = BTreeMap::new();
            for (j, e) in links.iter().enumerate() {
                if e[if output { "from" } else { "to" }] != id {
                    continue;
                }
                let key = e[if output { "out" } else { "input" }]
                    .as_str()
                    .context("socket name")?;
                if !values.iter().any(|(name, _)| *name == key) {
                    values.push((key, &Value::Null));
                }
                linked.insert(key, edges[j]);
            }
            let socket_ids = b.ids(values.len())?;
            r.list(if output { "outputs" } else { "inputs" }, &socket_ids)?;
            for (k, (name, value)) in values.into_iter().enumerate() {
                let mut s = b.record("bNodeSocket")?;
                s.links(&socket_ids, k)?;
                s.text("name", name)?;
                s.text(
                    "identifier",
                    if (name == "Factor" || name == "Fac")
                        && matches!(
                            ty,
                            "ShaderNodeValToRGB"
                                | "ShaderNodeTexNoise"
                                | "ShaderNodeTexChecker"
                                | "ShaderNodeTexWave"
                        )
                    {
                        "Fac"
                    } else {
                        name
                    },
                )?;
                let (kind, code) = socket(name, value);
                s.text("idname", &format!("NodeSocket{kind}"))?;
                s.set("type", code)?;
                s.set("in_out", if output { 2 } else { 1 })?;
                s.set("limit", if output { 4095 } else { 1 })?;
                s.set("flag", if linked.contains_key(name) { 68 } else { 64 })?;
                if !output && let Some(link) = linked.get(name) {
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
                        v.float("value", value.as_f64().unwrap_or(0.) as f32)?;
                        v.float("min", f32::MIN)?;
                        v.float("max", f32::MAX)?;
                    } else {
                        if code == 1 {
                            v.set("dimensions", 3)?;
                        }
                        let arr = std::array::from_fn::<_, 4, _>(|j| {
                            value[j].as_f64().unwrap_or(0.) as f32
                        });
                        v.floats("value", &arr)?;
                    }
                    s.set("default_value", b.push(v)?)?;
                }
                sockets.insert((id, output, name), socket_ids[k]);
                b.data_at(socket_ids[k], s)?;
            }
        }
        b.data_at(ids[i], r)?;
    }
    for (i, edge) in links.iter().enumerate() {
        let mut r = b.record("bNodeLink")?;
        r.links(&edges, i)?;
        r.set("flag", 2)?;
        for (out, key, sock) in [(true, "from", "out"), (false, "to", "input")] {
            let id = edge[key].as_u64().context("missing link id")?;
            let name = edge[sock].as_str().context("missing socket")?;
            r.set(
                &format!("{key}node"),
                *by_id.get(&id).context("dangling edge")?,
            )?;
            r.set(
                &format!("{key}sock"),
                *sockets
                    .get(&(id, out, name))
                    .context("missing linked socket")?,
            )?;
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
        out.extend(file.payload(block));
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
