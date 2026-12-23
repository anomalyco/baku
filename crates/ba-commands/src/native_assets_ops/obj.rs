//! Wavefront OBJ and MTL. Polygons, corner normals, corner UVs and `usemtl`
//! groups are kept as written; the file is Y up with -Z forward, as Blender's
//! own OBJ operators read and write it by default.
use super::model::{Mesh, Model, Texture, y_up_to_z_up, z_up_to_y_up};
use std::collections::HashMap;
use std::fmt::Write;

/// A name on one OBJ line: a line break would start another statement, '#' a
/// comment and a trailing backslash a continuation.
fn line_name(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_control() || matches!(c, '#' | '\\') {
                '_'
            } else {
                c
            }
        })
        .collect();
    let cleaned = cleaned.trim();
    if cleaned.is_empty() {
        "unnamed".into()
    } else {
        cleaned.into()
    }
}

/// Whether a name can stand on an OBJ line as it is.
pub fn representable(name: &str) -> bool {
    line_name(name) == name
}

/// A material's name in the file. "None" and "(null)" mean no material there.
fn material_name(name: &str) -> String {
    let name = line_name(name);
    if matches!(name.as_str(), "None" | "(null)") {
        format!("{name}_")
    } else {
        name
    }
}

pub struct Written {
    pub obj: Vec<u8>,
    /// The material library, when any mesh has a material.
    pub mtl: Option<Vec<u8>>,
    /// Sidecar texture files referenced by the .mtl (filename, bytes).
    pub textures: Vec<(String, Vec<u8>)>,
}

/// World-space geometry of every mesh; `mtl_name` is the library's file name.
pub fn write(model: &Model, mtl_name: &str) -> Written {
    let mut out = String::from("# Baku OBJ\n");
    let used = model
        .meshes
        .iter()
        .any(|m| m.slots.iter().any(Option::is_some));
    if used {
        // A name the line cannot hold is written as near as a line gets; the
        // caller reports that readers will not find the library.
        let _ = writeln!(out, "mtllib {}", line_name(mtl_name));
    }
    let (mut v0, mut vt0, mut vn0) = (1usize, 1usize, 1usize);
    let mut current: Option<usize> = None;
    for source in &model.meshes {
        let mut mesh = source.clone();
        mesh.bake();
        mesh.apply(z_up_to_y_up());
        let _ = writeln!(out, "o {}", line_name(&mesh.name));
        for p in &mesh.positions {
            let _ = writeln!(out, "v {} {} {}", p[0], p[1], p[2]);
        }
        for uv in &mesh.uvs {
            let _ = writeln!(out, "vt {} {}", uv[0], uv[1]);
        }
        for n in &mesh.normals {
            let _ = writeln!(out, "vn {} {} {}", n[0], n[1], n[2]);
        }
        for (index, face) in mesh.faces().enumerate() {
            let material = mesh
                .slots
                .get(mesh.slot_of(index) as usize)
                .copied()
                .flatten();
            if material != current {
                match material {
                    Some(m) => {
                        let _ = writeln!(out, "usemtl {}", material_name(&model.materials[m].name));
                    }
                    None => out.push_str("usemtl None\n"),
                }
                current = material;
            }
            out.push('f');
            for corner in face {
                let v = mesh.corners[corner] as usize + v0;
                let _ = match (mesh.uvs.is_empty(), mesh.normals.is_empty()) {
                    (true, true) => write!(out, " {v}"),
                    (false, true) => write!(out, " {v}/{}", corner + vt0),
                    (true, false) => write!(out, " {v}//{}", corner + vn0),
                    (false, false) => write!(out, " {v}/{}/{}", corner + vt0, corner + vn0),
                };
            }
            out.push('\n');
        }
        v0 += mesh.positions.len();
        vt0 += mesh.uvs.len();
        vn0 += mesh.normals.len();
    }
    let mut textures: Vec<(String, Vec<u8>)> = Vec::new();
    let mut tex_names: HashMap<usize, String> = HashMap::new();
    let mut register_tex = |idx: usize| -> Option<String> {
        if let Some(existing) = tex_names.get(&idx) {
            return Some(existing.clone());
        }
        let tex = model.textures.get(idx)?;
        let ext = match image::guess_format(&tex.bytes) {
            Ok(image::ImageFormat::Jpeg) => "jpg",
            Ok(image::ImageFormat::WebP) => "webp",
            _ => "png",
        };
        let clean = line_name(&tex.name).replace(['/', '\\', ' '], "_");
        let fname = if clean.to_ascii_lowercase().ends_with(&format!(".{ext}")) {
            clean
        } else {
            format!("{clean}.{ext}")
        };
        let unique = if textures.iter().any(|(n, _)| n == &fname) {
            format!("{idx}_{fname}")
        } else {
            fname
        };
        textures.push((unique.clone(), tex.bytes.clone()));
        tex_names.insert(idx, unique.clone());
        Some(unique)
    };
    let mtl = used.then(|| {
        let mut text = String::from("# Baku MTL\n");
        for material in &model.materials {
            let [r, g, b, a] = material.base_color;
            let [er, eg, eb] = material.emissive;
            let _ = write!(
                text,
                "newmtl {}\nKd {r} {g} {b}\nd {a}\nPr {}\nPm {}\nKe {er} {eg} {eb}\nillum 2\n",
                material_name(&material.name),
                material.roughness,
                material.metallic
            );
            if let Some(idx) = material.texture
                && let Some(file) = register_tex(idx)
            {
                let _ = writeln!(text, "map_Kd {file}");
                if material.alpha_texture {
                    let _ = writeln!(text, "map_d {file}");
                }
            }
            if let Some(idx) = material.normal_texture
                && let Some(file) = register_tex(idx)
            {
                let _ = writeln!(text, "map_Bump -bm {} {file}", material.normal_scale);
            } else if let Some(idx) = material.bump_texture
                && let Some(file) = register_tex(idx)
            {
                let _ = writeln!(text, "map_Bump {file}");
            }
            if let Some(idx) = material.emissive_texture
                && let Some(file) = register_tex(idx)
            {
                let _ = writeln!(text, "map_Ke {file}");
            }
            if let Some(idx) = material.roughness_texture
                && let Some(file) = register_tex(idx)
            {
                let _ = writeln!(text, "map_Pr {file}");
            }
            if let Some(idx) = material.metallic_texture
                && let Some(file) = register_tex(idx)
            {
                let _ = writeln!(text, "map_Pm {file}");
            }
            if let Some(idx) = material.alpha_map_texture
                && let Some(file) = register_tex(idx)
            {
                let _ = writeln!(text, "map_d {file}");
            }
        }
        text.into_bytes()
    });
    Written {
        obj: out.into_bytes(),
        mtl,
        textures,
    }
}

fn numbers<const N: usize>(fields: &[&str], line: usize) -> Result<[f32; N], String> {
    let mut out = [0.0; N];
    for (slot, field) in out.iter_mut().zip(fields) {
        *slot = field
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("OBJ line {line}: '{field}' is not a finite number"))?;
    }
    if fields.len() < N {
        return Err(format!("OBJ line {line}: expected {N} numbers"));
    }
    Ok(out)
}

/// A 1-based (or negative, relative) OBJ index as an offset into `len` items.
fn index(field: &str, len: usize, line: usize) -> Result<usize, String> {
    let n: i64 = field
        .parse()
        .map_err(|_| format!("OBJ line {line}: '{field}' is not an index"))?;
    let at = if n < 0 { len as i64 + n } else { n - 1 };
    usize::try_from(at)
        .ok()
        .filter(|&at| at < len)
        .ok_or_else(|| format!("OBJ line {line}: index {n} is outside 1..={len}"))
}

struct Pending {
    mesh: Mesh,
    local: HashMap<usize, u32>,
    slot_of: HashMap<Option<usize>, u32>,
    slot: u32,
    /// Corners that carried a normal or a UV, to tell a mixed mesh.
    normals: usize,
    uvs: usize,
}

impl Pending {
    fn new(name: &str) -> Self {
        Self {
            mesh: Mesh::named(name),
            local: HashMap::new(),
            slot_of: HashMap::new(),
            slot: 0,
            normals: 0,
            uvs: 0,
        }
    }

    fn use_material(&mut self, material: Option<usize>) {
        let next = self.mesh.slots.len() as u32;
        self.slot = *self.slot_of.entry(material).or_insert_with(|| {
            self.mesh.slots.push(material);
            next
        });
    }

    fn finish(mut self, out: &mut Model) {
        if self.mesh.face_count() == 0 {
            return;
        }
        // An attribute only some corners carry cannot be told from a default.
        if self.normals != self.mesh.corners.len() {
            self.mesh.normals.clear();
        }
        if self.uvs != self.mesh.corners.len() {
            self.mesh.uvs.clear();
        }
        if self.mesh.slots.iter().all(Option::is_none) {
            self.mesh.slots.clear();
            self.mesh.face_slots.clear();
        }
        self.mesh.apply(y_up_to_z_up());
        out.meshes.push(self.mesh);
    }
}

/// The text after its first word.
fn skip_word(words: &str) -> &str {
    words
        .trim_start()
        .split_once(char::is_whitespace)
        .map_or("", |(_, tail)| tail)
}

fn parse_mtl(text: &str, model: &mut Model, load: &dyn Fn(&str) -> Option<Vec<u8>>) {
    let mut current = None;
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        let (key, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let rest = rest.trim();
        let fields: Vec<&str> = rest.split_whitespace().collect();
        let scalar = || fields.first().and_then(|f| f.parse::<f32>().ok());
        if key == "newmtl" {
            current = Some(model.material(rest));
            continue;
        }
        let Some(index) = current else { continue };
        match key {
            "Kd" => {
                if let Ok([r, g, b]) = numbers::<3>(&fields, 0) {
                    model.materials[index].base_color[..3].copy_from_slice(&[r, g, b]);
                }
            }
            "Ke" => {
                if let Ok(rgb) = numbers::<3>(&fields, 0) {
                    model.materials[index].emissive = rgb;
                }
            }
            "d" => {
                if let Some(v) = scalar() {
                    model.materials[index].base_color[3] = v;
                }
            }
            "Tr" => {
                if let Some(v) = scalar() {
                    model.materials[index].base_color[3] = 1.0 - v;
                }
            }
            "Pr" => {
                if let Some(v) = scalar() {
                    model.materials[index].roughness = v;
                }
            }
            "Pm" => {
                if let Some(v) = scalar() {
                    model.materials[index].metallic = v;
                }
            }
            "map_Kd" | "map_Bump" | "bump" | "norm" | "map_Ke" | "map_Pr" | "map_Pm" | "map_d" => {
                // Options and their arguments precede the file name, which may hold spaces.
                let mut words = rest;
                let mut bump_scale: Option<f32> = None;
                while let Some(option) = words
                    .split_whitespace()
                    .next()
                    .filter(|w| w.starts_with('-'))
                {
                    let numbers = match option {
                        "-s" | "-o" | "-t" => 3,
                        "-mm" => 2,
                        "-bm" => 1,
                        _ => 0,
                    };
                    words = skip_word(words);
                    if option == "-bm" {
                        bump_scale = words
                            .split_whitespace()
                            .next()
                            .and_then(|w| w.parse::<f32>().ok());
                    }
                    if numbers == 0 {
                        words = skip_word(words);
                    }
                    for _ in 0..numbers {
                        let numeric = words
                            .split_whitespace()
                            .next()
                            .is_some_and(|word| word.parse::<f32>().is_ok());
                        if !numeric {
                            break;
                        }
                        words = skip_word(words);
                    }
                }
                let file = words.trim();
                let known = model.textures.iter().position(|t| t.name == file);
                let texture = known.or_else(|| {
                    let bytes = load(file).filter(|bytes| {
                        matches!(
                            image::guess_format(bytes),
                            Ok(image::ImageFormat::Png
                                | image::ImageFormat::Jpeg
                                | image::ImageFormat::WebP)
                        )
                    })?;
                    model.textures.push(Texture {
                        name: file.to_owned(),
                        bytes,
                    });
                    Some(model.textures.len() - 1)
                });
                if texture.is_none() {
                    model.warnings.push(format!(
                        "texture '{file}' not imported: not a readable PNG, JPEG or WebP"
                    ));
                }
                match key {
                    "map_Kd" => model.materials[index].texture = texture,
                    "norm" => {
                        model.materials[index].normal_texture = texture;
                        if let Some(bm) = bump_scale {
                            model.materials[index].normal_scale = bm;
                        }
                    }
                    "map_Bump" | "bump" => {
                        model.materials[index].normal_texture = texture;
                        if let Some(bm) = bump_scale {
                            model.materials[index].normal_scale = bm;
                        }
                    }
                    "map_Ke" => {
                        model.materials[index].emissive_texture = texture;
                        if texture.is_some() && model.materials[index].emissive == [0.0; 3] {
                            model.materials[index].emissive = [1.0; 3];
                        }
                    }
                    "map_Pr" => model.materials[index].roughness_texture = texture,
                    "map_Pm" => model.materials[index].metallic_texture = texture,
                    "map_d" => model.materials[index].alpha_map_texture = texture,
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

/// Read an OBJ. `load` returns a file named beside it (material library, texture).
pub fn read(
    bytes: &[u8],
    default_name: &str,
    load: &dyn Fn(&str) -> Option<Vec<u8>>,
) -> Result<Model, String> {
    let text = String::from_utf8_lossy(bytes);
    let mut model = Model::default();
    let (mut positions, mut uvs, mut normals) = (Vec::new(), Vec::new(), Vec::new());
    let mut pending = Pending::new(default_name);
    let mut material = None;
    let mut named = false;
    let mut skipped = 0usize;
    let mut joined = String::new();
    for (number, raw) in text.lines().enumerate() {
        let number = number + 1;
        let part = raw.split('#').next().unwrap_or("");
        if let Some(head) = part.trim_end().strip_suffix('\\') {
            joined.push_str(head);
            joined.push(' ');
            continue;
        }
        joined.push_str(part);
        let line = std::mem::take(&mut joined);
        let line = line.trim();
        let (key, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let rest = rest.trim();
        let fields: Vec<&str> = rest.split_whitespace().collect();
        match key {
            "v" => positions.push(numbers::<3>(&fields, number)?),
            "vt" => uvs.push(numbers::<2>(&fields, number)?),
            "vn" => normals.push(numbers::<3>(&fields, number)?),
            "o" => {
                named = true;
                if pending.mesh.face_count() == 0 {
                    pending.mesh.name = line_name(rest);
                } else {
                    std::mem::replace(&mut pending, Pending::new(&line_name(rest)))
                        .finish(&mut model);
                }
            }
            // A group is part of its object; it names a file that has no objects.
            "g" => {
                if !named && !rest.is_empty() && pending.mesh.face_count() == 0 {
                    pending.mesh.name = line_name(rest);
                }
            }
            "usemtl" => {
                material = (!matches!(rest, "" | "None" | "(null)")).then(|| model.material(rest));
            }
            "mtllib" => match load(rest) {
                Some(data) => parse_mtl(&String::from_utf8_lossy(&data), &mut model, load),
                None => model
                    .warnings
                    .push(format!("material library '{rest}' not found")),
            },
            "f" => {
                pending.use_material(material);
                let mut ring = Vec::with_capacity(fields.len());
                for field in &fields {
                    let mut parts = field.split('/');
                    let v = index(parts.next().unwrap_or(""), positions.len(), number)?;
                    let next = pending.mesh.positions.len() as u32;
                    let vertex = *pending.local.entry(v).or_insert_with(|| {
                        pending.mesh.positions.push(positions[v]);
                        next
                    });
                    ring.push(vertex);
                    let uv = match parts.next().filter(|p| !p.is_empty()) {
                        Some(p) => {
                            pending.uvs += 1;
                            uvs[index(p, uvs.len(), number)?]
                        }
                        None => [0.0; 2],
                    };
                    pending.mesh.uvs.push(uv);
                    let normal = match parts.next().filter(|p| !p.is_empty()) {
                        Some(p) => {
                            pending.normals += 1;
                            normals[index(p, normals.len(), number)?]
                        }
                        None => [0.0; 3],
                    };
                    pending.mesh.normals.push(normal);
                }
                pending.mesh.push_face(&ring);
                pending.mesh.face_slots.push(pending.slot);
            }
            "l" | "p" => skipped += 1,
            _ => {}
        }
    }
    pending.finish(&mut model);
    if skipped > 0 {
        model.warnings.push(format!(
            "{skipped} line and point element(s) were not imported"
        ));
    }
    model.sanitize()?;
    model.meshes.retain(|mesh| mesh.face_count() > 0);
    if model.meshes.is_empty() {
        return Err("the OBJ file has no faces".into());
    }
    Ok(model)
}
