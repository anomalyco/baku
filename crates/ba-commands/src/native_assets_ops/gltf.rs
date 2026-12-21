//! glTF 2.0: read a .glb or .gltf into a [`Model`], measure a written file,
//! resize its textures, and split a GLB into .gltf + .bin.
use super::{
    ktx2,
    model::{
        Camera, Light, LightKind, Material, Mesh, Model, Projection, Texture, rows, y_up_to_z_up,
    },
};
use ba_imaging::texture_cap::{TextureUse, cap_texture};
use base64::Engine;
use glam::Mat4;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// Required extensions a file stays readable without: its core data is whole.
const OPTIONAL: &[&str] = &[
    "KHR_texture_basisu",
    "EXT_texture_webp",
    "KHR_texture_transform",
    "KHR_lights_punctual",
];

pub struct Container {
    pub json: Value,
    pub bin: Option<Vec<u8>>,
}

fn le32(bytes: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?) as usize)
}

/// A .glb's JSON and binary chunks, or a .gltf's JSON.
pub fn container(bytes: &[u8]) -> Result<Container, String> {
    if !bytes.starts_with(b"glTF") {
        let json = serde_json::from_slice(bytes).map_err(|e| format!("invalid glTF JSON: {e}"))?;
        return Ok(Container { json, bin: None });
    }
    let truncated = || "truncated GLB".to_string();
    if le32(bytes, 4) != Some(2) {
        return Err("unsupported GLB version".into());
    }
    // The length a reader trusts is the header's: it must be the file's.
    let total = le32(bytes, 8).ok_or_else(truncated)?;
    if total != bytes.len() {
        return Err("the GLB header's length is not the file's".into());
    }
    let (mut at, mut json, mut bin) = (12, None, None);
    while at + 8 <= total {
        let len = le32(bytes, at).ok_or_else(truncated)?;
        let kind = &bytes[at + 4..at + 8];
        let data = bytes
            .get(at + 8..(at + 8).checked_add(len).ok_or_else(truncated)?)
            .ok_or_else(truncated)?;
        match kind {
            b"JSON" if json.is_none() => {
                json = Some(
                    serde_json::from_slice(data).map_err(|e| format!("invalid GLB JSON: {e}"))?,
                );
            }
            b"BIN\0" if bin.is_none() => bin = Some(data.to_vec()),
            _ => {}
        }
        at += 8 + len;
    }
    Ok(Container {
        json: json.ok_or("GLB has no JSON chunk")?,
        bin,
    })
}

fn percent_decode(uri: &str) -> String {
    let bytes = uri.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = (bytes[i] == b'%')
            .then(|| uri.get(i + 1..i + 3))
            .flatten()
            .and_then(|pair| u8::from_str_radix(pair, 16).ok());
        match hex {
            Some(byte) => {
                out.push(byte);
                i += 3;
            }
            None => {
                out.push(bytes[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn resource(uri: &str, load: &dyn Fn(&str) -> Result<Vec<u8>, String>) -> Result<Vec<u8>, String> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let (_, data) = rest
            .split_once(";base64,")
            .ok_or("only base64 data URIs are supported")?;
        return base64::engine::general_purpose::STANDARD
            .decode(data)
            .map_err(|e| format!("invalid base64 data URI: {e}"));
    }
    if uri.contains("://") {
        return Err(format!("'{uri}' is not a local file"));
    }
    load(&percent_decode(uri))
}

/// The attribute accessors this reader decodes must have the types glTF gives
/// them: the accessor iterators assume it.
fn check_primitives(json: &Value) -> Result<(), String> {
    let accessors = json["accessors"].as_array().cloned().unwrap_or_default();
    let shape = |index: &Value, kinds: &[&str], components: &[u64], what: &str| {
        let Some(index) = index.as_u64() else {
            return Ok(());
        };
        let accessor = accessors
            .get(index as usize)
            .ok_or_else(|| format!("{what} names a missing accessor"))?;
        let kind = accessor["type"].as_str().unwrap_or("");
        let component = accessor["componentType"].as_u64().unwrap_or(0);
        if !kinds.contains(&kind) || !components.contains(&component) {
            return Err(format!("{what} accessor {index} has an invalid type"));
        }
        Ok(())
    };
    for mesh in json["meshes"].as_array().into_iter().flatten() {
        for primitive in mesh["primitives"].as_array().into_iter().flatten() {
            let attributes = &primitive["attributes"];
            shape(
                &primitive["indices"],
                &["SCALAR"],
                &[5121, 5123, 5125],
                "indices",
            )?;
            // Every spelling a reader takes for an attribute: it parses the
            // number after TEXCOORD_, so TEXCOORD_00 is set 0 too.
            for (key, accessor) in attributes.as_object().into_iter().flatten() {
                match key.as_str() {
                    "POSITION" | "NORMAL" => shape(accessor, &["VEC3"], &[5126], key)?,
                    key if key.starts_with("TEXCOORD_") => {
                        shape(accessor, &["VEC2"], &[5121, 5123, 5126], key)?
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

/// Every accessor must lie inside its view, and every view inside its buffer:
/// the document validator checks indices, not byte ranges.
fn check_ranges(json: &Value, buffers: &[&[u8]]) -> Result<(), String> {
    let list = |key: &str| json[key].as_array().cloned().unwrap_or_default();
    let number = |value: &Value| value.as_u64().unwrap_or(0);
    let views = list("bufferViews");
    for (index, view) in views.iter().enumerate() {
        let buffer = buffers
            .get(number(&view["buffer"]) as usize)
            .ok_or_else(|| format!("bufferView {index} names a missing buffer"))?;
        let end = number(&view["byteOffset"]).checked_add(number(&view["byteLength"]));
        if end.is_none_or(|end| end > buffer.len() as u64) {
            return Err(format!("bufferView {index} lies outside its buffer"));
        }
    }
    let fits = |view: &Value, offset: u64, count: u64, size: u64, what: String| {
        let view = view
            .as_u64()
            .and_then(|v| views.get(v as usize))
            .ok_or_else(|| format!("{what} names a missing bufferView"))?;
        // The accessor iterators assume at least one element, each a whole stride.
        if count == 0 {
            return Err(format!("{what} has no elements"));
        }
        let stride = match number(&view["byteStride"]) {
            0 => size,
            stride if stride < size => {
                return Err(format!("{what} has a byteStride smaller than its elements"));
            }
            stride => stride,
        };
        let needed = stride
            .checked_mul(count - 1)
            .and_then(|span| span.checked_add(size))
            .and_then(|span| span.checked_add(offset));
        if needed.is_none_or(|needed| needed > number(&view["byteLength"])) {
            return Err(format!("{what} lies outside its bufferView"));
        }
        Ok(())
    };
    let component = |code: u64| match code {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        _ => 4,
    };
    for (index, accessor) in list("accessors").iter().enumerate() {
        let width = match accessor["type"].as_str().unwrap_or("") {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" | "MAT2" => 4,
            "MAT3" => 9,
            _ => 16,
        };
        let size = width * component(number(&accessor["componentType"]));
        let count = number(&accessor["count"]);
        if !accessor["bufferView"].is_null() {
            fits(
                &accessor["bufferView"],
                number(&accessor["byteOffset"]),
                count,
                size,
                format!("accessor {index}"),
            )?;
        }
        if count == 0 {
            return Err(format!("accessor {index} has no elements"));
        }
        let sparse = &accessor["sparse"];
        if sparse.is_object() {
            let n = number(&sparse["count"]);
            if n == 0 || n > count {
                return Err(format!(
                    "accessor {index} has more sparse items than elements"
                ));
            }
            fits(
                &sparse["indices"]["bufferView"],
                number(&sparse["indices"]["byteOffset"]),
                n,
                component(number(&sparse["indices"]["componentType"])),
                format!("accessor {index} sparse indices"),
            )?;
            fits(
                &sparse["values"]["bufferView"],
                number(&sparse["values"]["byteOffset"]),
                n,
                size,
                format!("accessor {index} sparse values"),
            )?;
        }
    }
    Ok(())
}

/// The checks a reader needs before it iterates accessors: byte ranges
/// against the binary chunk, attribute types, and mesh indices in range.
pub fn precheck(bytes: &[u8]) -> Result<(), String> {
    let Container { json, bin } = container(bytes)?;
    // A loader hands the binary chunk to whatever the file calls a buffer.
    if let Some(bin) = &bin {
        let buffers = json["buffers"].as_array().map_or(0, Vec::len);
        check_ranges(&json, &vec![bin.as_slice(); buffers])?;
    }
    check_primitives(&json)?;
    // An index a reader would truncate into range is no index.
    let meshes = json["meshes"].as_array().map_or(0, Vec::len) as u64;
    for node in json["nodes"].as_array().into_iter().flatten() {
        if node["mesh"].as_u64().is_some_and(|mesh| mesh >= meshes) {
            return Err("a node names a missing mesh".into());
        }
    }
    Ok(())
}

fn total(counts: &mut dyn Iterator<Item = u64>) -> u64 {
    counts.fold(0, u64::saturating_add)
}

fn image_name(image: &Value, index: usize) -> String {
    image["name"]
        .as_str()
        .or_else(|| {
            image["uri"]
                .as_str()
                .filter(|uri| !uri.starts_with("data:"))
                .and_then(|uri| uri.rsplit('/').next())
        })
        .filter(|name| !name.is_empty())
        .map(percent_decode)
        .unwrap_or_else(|| format!("Image_{index}"))
}

/// Read a glTF scene. `load` returns a resource by its path relative to the file.
pub fn read(bytes: &[u8], load: &dyn Fn(&str) -> Result<Vec<u8>, String>) -> Result<Model, String> {
    // The accessor iterators assert on what the checks below are there to
    // rule out; whatever they still find wrong is an error like any other.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decode(bytes, load)))
        .unwrap_or_else(|_| Err("the glTF file is malformed".into()))
}

fn decode(bytes: &[u8], load: &dyn Fn(&str) -> Result<Vec<u8>, String>) -> Result<Model, String> {
    let Container { mut json, bin } = container(bytes)?;
    let mut model = Model::default();
    let required: Vec<String> = json["extensionsRequired"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|name| name.as_str().map(str::to_owned))
        .collect();
    if let Some(name) = required
        .iter()
        .find(|name| !OPTIONAL.contains(&name.as_str()) && !name.starts_with("KHR_materials_"))
    {
        return Err(format!(
            "the file requires {name}, which the native reader does not decode; re-export it without that extension"
        ));
    }
    // The validator refuses required extensions it does not know by name.
    if let Some(root) = json.as_object_mut() {
        root.remove("extensionsRequired");
    }
    // The validator indexes what a primitive names before it has checked it.
    check_primitives(&json)?;
    let root: gltf::json::Root =
        serde_json::from_value(json.clone()).map_err(|e| format!("invalid glTF: {e}"))?;
    let validated = std::panic::catch_unwind(|| gltf::Document::from_json(root));
    let document = validated
        .map_err(|_| "invalid glTF: the document does not validate".to_string())?
        .map_err(|e| format!("invalid glTF: {e}"))?;

    let mut bin = bin;
    let mut buffers = Vec::new();
    for buffer in document.buffers() {
        let data = match buffer.source() {
            // Only the first buffer may be the GLB's binary chunk.
            gltf::buffer::Source::Bin => (buffer.index() == 0)
                .then(|| bin.take())
                .flatten()
                .ok_or_else(|| format!("buffer {} has no data", buffer.index()))?,
            gltf::buffer::Source::Uri(uri) => {
                resource(uri, load).map_err(|e| format!("buffer {}: {e}", buffer.index()))?
            }
        };
        if data.len() < buffer.length() {
            return Err(format!(
                "buffer {} is shorter than it declares",
                buffer.index()
            ));
        }
        buffers.push(data);
    }
    check_ranges(
        &json,
        &buffers.iter().map(Vec::as_slice).collect::<Vec<_>>(),
    )?;

    // Images, by file index; None when the image could not be decoded.
    let mut images: Vec<Option<usize>> = Vec::new();
    for (index, image) in json["images"].as_array().into_iter().flatten().enumerate() {
        let name = image_name(image, index);
        let data = match image["bufferView"].as_u64() {
            Some(view) => {
                let view = &json["bufferViews"][view as usize];
                let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
                let len = view["byteLength"].as_u64().unwrap_or(0) as usize;
                buffers
                    .get(view["buffer"].as_u64().unwrap_or(0) as usize)
                    .and_then(|buffer| buffer.get(start..start + len))
                    .map(<[u8]>::to_vec)
                    .ok_or_else(|| "image data lies outside its buffer".to_string())
            }
            None => match image["uri"].as_str() {
                Some(uri) => resource(uri, load),
                None => Err("image has neither a bufferView nor a uri".into()),
            },
        };
        let decoded = data.and_then(|data| {
            if ktx2::is_ktx2(&data) {
                ktx2::to_png(&data).map_err(|e| format!("KTX2: {e}"))
            } else if matches!(
                image::guess_format(&data),
                Ok(image::ImageFormat::Png | image::ImageFormat::Jpeg | image::ImageFormat::WebP)
            ) {
                Ok(data)
            } else {
                Err("not a PNG, JPEG, WebP or KTX2 image".into())
            }
        });
        images.push(match decoded {
            Ok(bytes) => {
                model.textures.push(Texture { name, bytes });
                Some(model.textures.len() - 1)
            }
            Err(reason) => {
                model
                    .warnings
                    .push(format!("image '{name}' not imported: {reason}"));
                None
            }
        });
    }
    // A texture prefers its KTX2 source and falls back to the plain one.
    let texture_image = |texture: usize| -> Option<usize> {
        let texture = &json["textures"][texture];
        let basis = texture["extensions"]["KHR_texture_basisu"]["source"].as_u64();
        let webp = texture["extensions"]["EXT_texture_webp"]["source"].as_u64();
        [basis, webp, texture["source"].as_u64()]
            .into_iter()
            .flatten()
            .find_map(|image| images.get(image as usize).copied().flatten())
    };

    for (index, material) in document.materials().enumerate() {
        let Some(material_index) = material.index() else {
            continue;
        };
        let pbr = material.pbr_metallic_roughness();
        let mut out = Material::named(
            material
                .name()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("Material_{index}")),
        );
        out.base_color = pbr.base_color_factor();
        out.metallic = pbr.metallic_factor();
        out.roughness = pbr.roughness_factor();
        let strength = json["materials"][material_index]["extensions"]
            ["KHR_materials_emissive_strength"]["emissiveStrength"]
            .as_f64()
            .unwrap_or(1.0) as f32;
        out.emissive = material.emissive_factor().map(|c| c * strength);
        out.texture = pbr
            .base_color_texture()
            .and_then(|info| texture_image(info.texture().index()));
        out.alpha_texture = material.alpha_mode() != gltf::material::AlphaMode::Opaque;
        out.metallic_roughness_texture = pbr
            .metallic_roughness_texture()
            .and_then(|info| texture_image(info.texture().index()));
        if let Some(normal) = material.normal_texture() {
            out.normal_texture = texture_image(normal.texture().index());
            out.normal_scale = normal.scale();
        }
        out.emissive_texture = material
            .emissive_texture()
            .and_then(|info| texture_image(info.texture().index()));
        // Only the first UV set is read: a texture on another would be mapped wrongly.
        let slots = [
            (
                "base colour",
                pbr.base_color_texture().map(|t| t.tex_coord()),
            ),
            (
                "metallic-roughness",
                pbr.metallic_roughness_texture().map(|t| t.tex_coord()),
            ),
            ("normal", material.normal_texture().map(|t| t.tex_coord())),
            (
                "emissive",
                material.emissive_texture().map(|t| t.tex_coord()),
            ),
        ];
        for (what, set) in slots {
            if set.is_some_and(|set| set != 0) {
                model.warnings.push(format!(
                    "material '{}': the {what} texture uses UV set {}, which is not imported; it is mapped by the first",
                    out.name,
                    set.unwrap_or_default()
                ));
            }
        }
        if material.occlusion_texture().is_some() {
            model.warnings.push(format!(
                "material '{}': the occlusion texture is not connected: Principled BSDF has no occlusion input",
                out.name
            ));
        }
        model.materials.push(out);
    }

    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next());
    let mut stack: Vec<(gltf::Node<'_>, Mat4)> = match &scene {
        Some(scene) => scene.nodes().map(|node| (node, Mat4::IDENTITY)).collect(),
        // A file without scenes draws its root nodes.
        None => {
            let children: BTreeSet<usize> = document
                .nodes()
                .flat_map(|node| node.children().map(|child| child.index()))
                .collect();
            document
                .nodes()
                .filter(|node| !children.contains(&node.index()))
                .map(|node| (node, Mat4::IDENTITY))
                .collect()
        }
    };
    let up = y_up_to_z_up();
    let mut visited = BTreeSet::new();
    let (mut skins, mut loose) = (0usize, 0usize);
    while let Some((node, parent)) = stack.pop() {
        if !visited.insert(node.index()) {
            return Err("a node is reachable more than once".into());
        }
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        if !world.is_finite() {
            return Err(format!("node {} has a non-finite transform", node.index()));
        }
        stack.extend(node.children().map(|child| (child, world)));
        // A camera or light keeps its own axes: only the world turns Z up.
        let named = |own: Option<&str>, fallback: &str| {
            node.name()
                .or(own)
                .map(str::to_owned)
                .unwrap_or_else(|| format!("{fallback}_{}", node.index()))
        };
        if let Some(camera) = node.camera() {
            use gltf::camera::Projection as Source;
            let (projection, near, far) = match camera.projection() {
                Source::Perspective(p) => (
                    Projection::Perspective { yfov: p.yfov() },
                    p.znear(),
                    p.zfar(),
                ),
                Source::Orthographic(o) => (
                    Projection::Orthographic {
                        xmag: o.xmag(),
                        ymag: o.ymag(),
                    },
                    o.znear(),
                    Some(o.zfar()),
                ),
            };
            model.cameras.push(Camera {
                name: named(camera.name(), "Camera"),
                transform: rows(up * world),
                projection,
                near,
                far,
            });
        }
        if let Some(light) = node.light() {
            use gltf::khr_lights_punctual::Kind;
            model.lights.push(Light {
                name: named(light.name(), "Light"),
                transform: rows(up * world),
                kind: match light.kind() {
                    Kind::Directional => LightKind::Sun,
                    Kind::Point => LightKind::Point,
                    Kind::Spot {
                        inner_cone_angle,
                        outer_cone_angle,
                    } => LightKind::Spot {
                        inner: inner_cone_angle,
                        outer: outer_cone_angle,
                    },
                },
                color: light.color(),
                intensity: light.intensity(),
                range: light.range(),
            });
        }
        let Some(source) = node.mesh() else { continue };
        skins += usize::from(node.skin().is_some());
        let mut mesh = Mesh::named(
            node.name()
                .or(source.name())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("Mesh_{}", source.index())),
        );
        // Faces whose primitive carried no normals, and whether any carried UVs.
        let mut unlit = Vec::new();
        let mut any_uvs = false;
        for primitive in source.primitives() {
            let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(Vec::as_slice));
            let Some(positions) = reader.read_positions() else {
                continue;
            };
            // A mesh indexes its vertices in 32 bits.
            let too_many = || format!("mesh '{}' has more vertices than it can index", mesh.name);
            let base = u32::try_from(mesh.positions.len()).map_err(|_| too_many())?;
            mesh.positions.extend(positions);
            let count = u32::try_from(mesh.positions.len()).map_err(|_| too_many())? - base;
            let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(Iterator::collect);
            let uvs: Option<Vec<[f32; 2]>> = reader
                .read_tex_coords(0)
                .map(|uvs| uvs.into_f32().collect());
            let indices: Vec<u32> = match reader.read_indices() {
                Some(indices) => indices.into_u32().collect(),
                None => (0..count).collect(),
            };
            if indices.iter().any(|&i| i >= count) {
                return Err(format!(
                    "mesh '{}' indexes a vertex it has not got",
                    mesh.name
                ));
            }
            let triangles: Vec<[u32; 3]> = match primitive.mode() {
                gltf::mesh::Mode::Triangles => indices.as_chunks::<3>().0.to_vec(),
                gltf::mesh::Mode::TriangleStrip => indices
                    .windows(3)
                    .enumerate()
                    .map(|(i, t)| {
                        if i % 2 == 0 {
                            [t[0], t[1], t[2]]
                        } else {
                            [t[1], t[0], t[2]]
                        }
                    })
                    .collect(),
                gltf::mesh::Mode::TriangleFan => indices
                    .windows(2)
                    .skip(1)
                    .map(|t| [indices[0], t[0], t[1]])
                    .collect(),
                _ => {
                    loose += 1;
                    Vec::new()
                }
            };
            let slot = mesh.slots.len() as u32;
            mesh.slots.push(primitive.material().index());
            any_uvs |= uvs.is_some();
            for triangle in triangles {
                if normals.is_none() {
                    unlit.push(mesh.face_count());
                }
                mesh.push_face(&triangle.map(|i| i + base));
                mesh.face_slots.push(slot);
                for i in triangle {
                    let n = normals.as_ref().and_then(|n| n.get(i as usize));
                    mesh.normals.push(n.copied().unwrap_or_default());
                    let uv = uvs.as_ref().and_then(|uv| uv.get(i as usize));
                    // glTF's v axis points down.
                    mesh.uvs
                        .push(uv.map(|uv| [uv[0], 1.0 - uv[1]]).unwrap_or_default());
                }
            }
        }
        // A primitive without normals is flat; one without UVs maps to the origin.
        if unlit.len() == mesh.face_count() {
            mesh.normals.clear();
        } else {
            for face in unlit {
                let corners = face * 3..face * 3 + 3;
                let normal = mesh.face_normal(corners.clone()).to_array();
                mesh.normals[corners].fill(normal);
            }
        }
        if !any_uvs {
            mesh.uvs.clear();
        }
        if mesh.slots.iter().all(Option::is_none) {
            mesh.slots.clear();
            mesh.face_slots.clear();
        }
        if mesh.positions.is_empty() {
            continue;
        }
        mesh.apply(up);
        mesh.set_matrix(up * world * up.transpose());
        model.meshes.push(mesh);
    }
    for (count, what) in [
        (skins, "skinned mesh(es) imported in their rest pose"),
        (
            loose,
            "point or line primitive(s) imported as loose vertices",
        ),
        (document.animations().count(), "animation(s) not imported"),
    ] {
        if count > 0 {
            model.warnings.push(format!("{count} {what}"));
        }
    }
    if model.meshes.is_empty() && model.cameras.is_empty() && model.lights.is_empty() {
        return Err("the glTF scene has no mesh, camera or light".into());
    }
    model.sanitize()?;
    Ok(model)
}

/// What the written file makes a renderer draw and hold: `asset.export`'s
/// `gltf` receipt. `total_bytes` is every file a loader fetches.
pub fn measure(json: &Value, bin: &[u8], total_bytes: u64) -> Result<Value, String> {
    let count = |accessor: &Value| -> u64 {
        accessor
            .as_u64()
            .and_then(|i| json["accessors"][i as usize]["count"].as_u64())
            .unwrap_or(0)
    };
    let meshes = json["meshes"].as_array().cloned().unwrap_or_default();
    let per_mesh: Vec<(u64, u64)> = meshes
        .iter()
        .map(|mesh| {
            let primitives = mesh["primitives"].as_array().cloned().unwrap_or_default();
            let triangles = primitives
                .iter()
                .map(|p| {
                    let n = if p["indices"].is_null() {
                        count(&p["attributes"]["POSITION"])
                    } else {
                        count(&p["indices"])
                    };
                    match p["mode"].as_u64().unwrap_or(4) {
                        4 => n / 3,
                        5 | 6 => n.saturating_sub(2),
                        _ => 0,
                    }
                })
                .fold(0u64, u64::saturating_add);
            (triangles, primitives.len() as u64)
        })
        .collect();
    let mut instances = vec![0u64; meshes.len()];
    let mut stack: Vec<u64> = match json["scenes"].as_array() {
        Some(scenes) if !scenes.is_empty() => scenes
            .get(json["scene"].as_u64().unwrap_or(0) as usize)
            .and_then(|scene| scene["nodes"].as_array())
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
            .collect(),
        _ => (0..json["nodes"].as_array().map_or(0, Vec::len) as u64).collect(),
    };
    let mut seen = BTreeSet::new();
    while let Some(index) = stack.pop() {
        if !seen.insert(index) {
            continue;
        }
        let node = &json["nodes"][index as usize];
        if let Some(slot) = node["mesh"]
            .as_u64()
            .and_then(|m| instances.get_mut(m as usize))
        {
            *slot += 1;
        }
        stack.extend(
            node["children"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_u64),
        );
    }
    // The images materials sample, each once.
    let mut sampled = BTreeSet::new();
    fn texture_indices(value: &Value, out: &mut BTreeSet<u64>) {
        match value {
            Value::Object(map) => {
                for (key, item) in map {
                    match item["index"].as_u64() {
                        Some(index) if key.ends_with("Texture") => {
                            out.insert(index);
                        }
                        _ => texture_indices(item, out),
                    }
                }
            }
            Value::Array(items) => items.iter().for_each(|item| texture_indices(item, out)),
            _ => {}
        }
    }
    let mut textures = BTreeSet::new();
    texture_indices(&json["materials"], &mut textures);
    for texture in textures {
        let texture = &json["textures"][texture as usize];
        // An extension's image is what a renderer holds, over its fallback.
        let extensions = &texture["extensions"];
        if let Some(image) = extensions["KHR_texture_basisu"]["source"]
            .as_u64()
            .or(extensions["EXT_texture_webp"]["source"].as_u64())
            .or(texture["source"].as_u64())
        {
            sampled.insert(image);
        }
    }
    let (mut texture_bytes, mut max_edge) = (0u64, 0u32);
    for &image in &sampled {
        let view = &json["bufferViews"][json["images"][image as usize]["bufferView"]
            .as_u64()
            .ok_or_else(|| format!("image {image} is not embedded"))?
            as usize];
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = view["byteLength"].as_u64().unwrap_or(0) as usize;
        let data = start
            .checked_add(len)
            .and_then(|end| bin.get(start..end))
            .ok_or_else(|| format!("image {image} lies outside the binary chunk"))?;
        // PNG, JPEG and WebP decode to RGBA8 with a full mip chain; a KTX2
        // image is held as its format and level count say.
        let (width, height, resident) = if ktx2::is_ktx2(data) {
            let header = ktx2::header(data)?;
            (header.width, header.height.max(1), header.resident_bytes())
        } else {
            let (width, height) = ba_imaging::texture_cap::encoded_dimensions(data)
                .map_err(|e| format!("image {image}: {e}"))?;
            (
                width,
                height,
                ktx2::level_bytes(width, height, 0, (1, 1), 1, 4),
            )
        };
        texture_bytes = texture_bytes.saturating_add(resident);
        max_edge = max_edge.max(width.max(height));
    }
    Ok(json!({
        "triangles": total(&mut per_mesh.iter().zip(&instances).map(|((t, _), n)| t.saturating_mul(*n))),
        "unique_triangles": total(&mut per_mesh.iter().map(|m| m.0)),
        "primitives": total(&mut per_mesh.iter().zip(&instances).map(|((_, p), n)| p.saturating_mul(*n))),
        "materials": json["materials"].as_array().map_or(0, Vec::len),
        "textures": sampled.len(),
        "max_texture_edge": max_edge,
        "texture_bytes": texture_bytes,
        "extensions_required": json["extensionsRequired"].as_array().cloned().unwrap_or_default(),
        "total_bytes": total_bytes,
    }))
}

/// A GLB as separate files: the .gltf text naming `bin_name`, and the buffer.
pub fn split(glb: &[u8], bin_name: &str) -> Result<(Vec<u8>, Vec<u8>), String> {
    let Container { mut json, bin } = container(glb)?;
    let bin = bin.unwrap_or_default();
    match json["buffers"].as_array_mut().and_then(|b| b.first_mut()) {
        Some(buffer) => {
            // A URI reference: everything outside the unreserved set is escaped.
            let uri: String = bin_name
                .bytes()
                .map(|byte| match byte {
                    b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                        char::from(byte).to_string()
                    }
                    _ => format!("%{byte:02X}"),
                })
                .collect();
            buffer["uri"] = json!(uri);
            buffer["byteLength"] = json!(bin.len());
        }
        None if bin.is_empty() => {}
        None => return Err("the GLB has a binary chunk but no buffer".into()),
    }
    let text = serde_json::to_vec(&json).map_err(|e| e.to_string())?;
    Ok((text, bin))
}

/// A GLB file of the document and its binary chunk.
pub fn pack(json: &Value, bin: &[u8]) -> Result<Vec<u8>, String> {
    let mut text = serde_json::to_vec(json).map_err(|e| e.to_string())?;
    text.resize(text.len().next_multiple_of(4), b' ');
    let bin_len = bin.len().next_multiple_of(4);
    let chunk = if bin.is_empty() { 0 } else { 8 + bin_len };
    let total = u32::try_from(12 + 8 + text.len() + chunk)
        .map_err(|_| "the GLB would exceed 4 GiB".to_string())?;
    let mut out = Vec::with_capacity(total as usize);
    out.extend(b"glTF");
    out.extend(2u32.to_le_bytes());
    out.extend(total.to_le_bytes());
    out.extend((text.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(&text);
    if !bin.is_empty() {
        out.extend((bin_len as u32).to_le_bytes());
        out.extend(b"BIN\0");
        out.extend(bin);
        out.resize(total as usize, 0);
    }
    Ok(out)
}

/// How a material slot (`baseColorTexture`, `normalTexture`, ...) reads its image.
fn slot_use(key: &str) -> TextureUse {
    let key = key.to_ascii_lowercase();
    if key.contains("normal") {
        TextureUse::Normal
    } else if ["color", "emissive", "diffuse", "specularglossiness"]
        .iter()
        .any(|k| key.contains(k))
    {
        TextureUse::Colour
    } else {
        TextureUse::Data
    }
}

/// Every texture the materials sample, with how: any `...Texture` object
/// holding an index, core and extension slots alike.
fn texture_slots(value: &Value, key: Option<&str>, out: &mut Vec<(usize, TextureUse)>) {
    match value {
        Value::Object(map) => {
            if let (Some(key), Some(index)) = (key, map.get("index").and_then(Value::as_u64))
                && key.ends_with("Texture")
            {
                out.push((index as usize, slot_use(key)));
            }
            for (k, v) in map {
                texture_slots(v, Some(k), out);
            }
        }
        Value::Array(items) => items.iter().for_each(|v| texture_slots(v, None, out)),
        _ => {}
    }
}

/// JPEG quality of a resized texture.
const IMAGE_QUALITY: u8 = 75;

/// Bring every embedded image's longest side down to `max_edge` and pack the
/// binary chunk again, every view 4-byte aligned in its original order.
/// Returns the number of images resized.
pub fn cap_textures(json: &mut Value, bin: &mut Vec<u8>, max_edge: u32) -> Result<usize, String> {
    let mut slots = Vec::new();
    texture_slots(&json["materials"], None, &mut slots);
    // An image read two ways is resized as data: no transfer, no renormalising.
    let mut uses: BTreeMap<usize, TextureUse> = BTreeMap::new();
    for (texture, usage) in slots {
        let texture = &json["textures"][texture];
        let sources = ["KHR_texture_basisu", "EXT_texture_webp", "EXT_texture_avif"]
            .iter()
            .filter_map(|name| texture["extensions"][name]["source"].as_u64())
            .chain(texture["source"].as_u64());
        for image in sources {
            uses.entry(image as usize)
                .and_modify(|previous| {
                    if *previous != usage {
                        *previous = TextureUse::Data;
                    }
                })
                .or_insert(usage);
        }
    }
    let view_bytes = |json: &Value, bin: &[u8], view: usize| -> Result<Vec<u8>, String> {
        let view = &json["bufferViews"][view];
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = view["byteLength"].as_u64().unwrap_or(0) as usize;
        if view["buffer"].as_u64().unwrap_or(0) != 0 {
            return Err("a view lies outside the binary chunk".into());
        }
        start
            .checked_add(len)
            .and_then(|end| bin.get(start..end))
            .map(<[u8]>::to_vec)
            .ok_or_else(|| "a view lies outside the binary chunk".to_string())
    };
    let mut replaced: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    for (index, image) in json["images"].as_array().into_iter().flatten().enumerate() {
        let name = image_name(image, index);
        let Some(view) = image["bufferView"].as_u64() else {
            return Err(format!("image '{name}' is not embedded in the file"));
        };
        let bytes = view_bytes(json, bin, view as usize)?;
        if ktx2::is_ktx2(&bytes) {
            return Err(format!(
                "image '{name}' is KTX2, which max_texture_edge cannot resize after encoding"
            ));
        }
        let usage = uses.get(&index).copied().unwrap_or(TextureUse::Data);
        if let Some(smaller) = cap_texture(&bytes, max_edge, usage, IMAGE_QUALITY)
            .map_err(|e| format!("image '{name}': {e}"))?
        {
            replaced.insert(view as usize, smaller);
        }
    }
    if replaced.is_empty() {
        return Ok(0);
    }
    // Its extension addresses buffer ranges of its own, which moving views would break.
    let used = |name: &str| {
        json["extensionsUsed"]
            .as_array()
            .is_some_and(|list| list.iter().any(|entry| entry == name))
    };
    if used("EXT_meshopt_compression") {
        return Err(
            "max_texture_edge cannot repack a file that uses EXT_meshopt_compression".into(),
        );
    }
    let resized = replaced.len();
    let count = json["bufferViews"].as_array().map_or(0, Vec::len);
    let mut order: Vec<usize> = (0..count)
        .filter(|&view| json["bufferViews"][view]["buffer"].as_u64().unwrap_or(0) == 0)
        .collect();
    order.sort_by_key(|&view| {
        json["bufferViews"][view]["byteOffset"]
            .as_u64()
            .unwrap_or(0)
    });
    let mut packed = Vec::new();
    for view in order {
        let bytes = match replaced.remove(&view) {
            Some(bytes) => bytes,
            None => view_bytes(json, bin, view)?,
        };
        packed.resize(packed.len().next_multiple_of(4), 0);
        json["bufferViews"][view]["byteOffset"] = json!(packed.len());
        json["bufferViews"][view]["byteLength"] = json!(bytes.len());
        packed.extend_from_slice(&bytes);
    }
    packed.resize(packed.len().next_multiple_of(4), 0);
    json["buffers"][0]["byteLength"] = json!(packed.len());
    *bin = packed;
    Ok(resized)
}
