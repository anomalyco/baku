//! Stanford PLY (.ply): ASCII, Binary Little-Endian, and Binary Big-Endian reader and writer.
//! Preserves arbitrary polygons, per-vertex normals, UVs, and RGBA vertex colors.

use super::model::{Mesh, Model};
use std::fmt::Write as _;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Ascii,
    BinaryLe,
    BinaryBe,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScalarType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl ScalarType {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "char" | "int8" => Ok(Self::I8),
            "uchar" | "uint8" => Ok(Self::U8),
            "short" | "int16" => Ok(Self::I16),
            "ushort" | "uint16" => Ok(Self::U16),
            "int" | "int32" => Ok(Self::I32),
            "uint" | "uint32" => Ok(Self::U32),
            "float" | "float32" => Ok(Self::F32),
            "double" | "float64" => Ok(Self::F64),
            other => Err(format!("PLY: unknown scalar type '{other}'")),
        }
    }

    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    fn color_scale(self) -> f64 {
        match self {
            Self::I8 => 1.0 / 127.0,
            Self::U8 => 1.0 / 255.0,
            Self::I16 => 1.0 / 32767.0,
            Self::U16 => 1.0 / 65535.0,
            Self::I32 => 1.0 / 2_147_483_647.0,
            Self::U32 => 1.0 / 4_294_967_295.0,
            Self::F32 | Self::F64 => 1.0,
        }
    }

    fn read_bin(self, bytes: &[u8], pos: &mut usize, le: bool) -> Result<f64, String> {
        let sz = self.size();
        let slice = bytes
            .get(*pos..*pos + sz)
            .ok_or("PLY: unexpected end of binary data")?;
        *pos += sz;
        Ok(match (self, le) {
            (Self::I8, _) => f64::from(slice[0] as i8),
            (Self::U8, _) => f64::from(slice[0]),
            (Self::I16, true) => f64::from(i16::from_le_bytes([slice[0], slice[1]])),
            (Self::I16, false) => f64::from(i16::from_be_bytes([slice[0], slice[1]])),
            (Self::U16, true) => f64::from(u16::from_le_bytes([slice[0], slice[1]])),
            (Self::U16, false) => f64::from(u16::from_be_bytes([slice[0], slice[1]])),
            (Self::I32, true) => f64::from(i32::from_le_bytes(slice.try_into().unwrap())),
            (Self::I32, false) => f64::from(i32::from_be_bytes(slice.try_into().unwrap())),
            (Self::U32, true) => f64::from(u32::from_le_bytes(slice.try_into().unwrap())),
            (Self::U32, false) => f64::from(u32::from_be_bytes(slice.try_into().unwrap())),
            (Self::F32, true) => f64::from(f32::from_le_bytes(slice.try_into().unwrap())),
            (Self::F32, false) => f64::from(f32::from_be_bytes(slice.try_into().unwrap())),
            (Self::F64, true) => f64::from_le_bytes(slice.try_into().unwrap()),
            (Self::F64, false) => f64::from_be_bytes(slice.try_into().unwrap()),
        })
    }
}

enum Property {
    Scalar { name: String, ty: ScalarType },
    List {
        name: String,
        count_ty: ScalarType,
        item_ty: ScalarType,
    },
}

struct Element {
    name: String,
    count: usize,
    props: Vec<Property>,
}

pub(super) fn srgb_to_linear(c: f32) -> f32 {
    if c < 0.040_45 {
        if c < 0.0 { 0.0 } else { c * (1.0 / 12.92) }
    } else {
        ((c + 0.055) * (1.0 / 1.055)).powf(2.4)
    }
}

pub(super) fn linear_to_srgb(c: f32) -> f32 {
    if c < 0.003_130_8 {
        if c < 0.0 { 0.0 } else { c * 12.92 }
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Write all meshes of `model` (world space, Z-up) as a Binary Little-Endian or ASCII PLY.
pub fn write(model: &Model, ascii: bool) -> Result<Vec<u8>, String> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut colors: Vec<[u8; 4]> = Vec::new();
    let mut faces: Vec<Vec<u32>> = Vec::new();

    // Match Blender 5.3 wm.ply_export defaults: export_normals = false, export_colors = SRGB.
    let has_normals = false;
    let has_uvs = model.meshes.iter().any(|m| !m.uvs.is_empty());
    let has_colors = model.meshes.iter().any(|m| !m.colors.is_empty());
    let _ = &mut normals;

    for source in &model.meshes {
        let mut mesh = source.clone();
        mesh.bake();
        let vcount = mesh.positions.len();
        // Split vertices across UV / color seams so per-corner attributes are preserved.
        let mut dedup: std::collections::HashMap<(u32, [u32; 2], [u8; 4]), u32> =
            std::collections::HashMap::with_capacity(vcount);
        let mut used_vert = vec![false; vcount];
        for face in mesh.faces() {
            if face.len() < 3 {
                continue;
            }
            let mut ring = Vec::with_capacity(face.len());
            for c_idx in face {
                let v = mesh.corners[c_idx];
                let vi = v as usize;
                if vi >= vcount {
                    continue;
                }
                used_vert[vi] = true;
                let uv = if has_uvs {
                    mesh.uvs.get(c_idx).copied().unwrap_or([0.0, 0.0])
                } else {
                    [0.0, 0.0]
                };
                let col = if has_colors
                    && let Some((_, cols)) = mesh.colors.first()
                    && let Some(&c) = cols.get(c_idx)
                {
                    [
                        (linear_to_srgb(c[0]).clamp(0.0, 1.0) * 255.0) as u8,
                        (linear_to_srgb(c[1]).clamp(0.0, 1.0) * 255.0) as u8,
                        (linear_to_srgb(c[2]).clamp(0.0, 1.0) * 255.0) as u8,
                        (c[3].clamp(0.0, 1.0) * 255.0) as u8,
                    ]
                } else {
                    [255u8; 4]
                };
                let key = (v, [uv[0].to_bits(), uv[1].to_bits()], col);
                let out_idx = *dedup.entry(key).or_insert_with(|| {
                    let idx = positions.len() as u32;
                    positions.push(mesh.positions[vi]);
                    if has_uvs {
                        uvs.push(uv);
                    }
                    if has_colors {
                        colors.push(col);
                    }
                    idx
                });
                ring.push(out_idx);
            }
            if ring.len() >= 3 {
                faces.push(ring);
            }
        }
        // Preserve any loose vertices not referenced by a face.
        for (vi, &used) in used_vert.iter().enumerate() {
            if !used {
                positions.push(mesh.positions[vi]);
                if has_uvs {
                    uvs.push([0.0, 0.0]);
                }
                if has_colors {
                    colors.push([255u8; 4]);
                }
            }
        }
    }

    let mut header = String::from("ply\n");
    if ascii {
        header.push_str("format ascii 1.0\n");
    } else {
        header.push_str("format binary_little_endian 1.0\n");
    }
    header.push_str("comment Baku PLY\n");
    let _ = writeln!(header, "element vertex {}", positions.len());
    header.push_str("property float x\nproperty float y\nproperty float z\n");
    if has_normals {
        header.push_str("property float nx\nproperty float ny\nproperty float nz\n");
    }
    if has_uvs {
        header.push_str("property float s\nproperty float t\n");
    }
    if has_colors {
        header.push_str(
            "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n",
        );
    }
    let _ = writeln!(header, "element face {}", faces.len());
    header.push_str("property list uchar uint vertex_indices\n");
    header.push_str("end_header\n");

    let mut out = header.into_bytes();
    if ascii {
        let mut body = String::new();
        for i in 0..positions.len() {
            let p = positions[i];
            let _ = write!(body, "{} {} {}", p[0], p[1], p[2]);
            if has_normals {
                let n = normals[i];
                let _ = write!(body, " {} {} {}", n[0], n[1], n[2]);
            }
            if has_uvs {
                let uv = uvs[i];
                let _ = write!(body, " {} {}", uv[0], uv[1]);
            }
            if has_colors {
                let c = colors[i];
                let _ = write!(body, " {} {} {} {}", c[0], c[1], c[2], c[3]);
            }
            body.push('\n');
        }
        for ring in &faces {
            let _ = write!(body, "{}", ring.len());
            for &v in ring {
                let _ = write!(body, " {v}");
            }
            body.push('\n');
        }
        out.extend_from_slice(body.as_bytes());
    } else {
        for i in 0..positions.len() {
            for v in positions[i] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            if has_normals {
                for v in normals[i] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            if has_uvs {
                for v in uvs[i] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            if has_colors {
                out.extend_from_slice(&colors[i]);
            }
        }
        for ring in &faces {
            let n = u8::try_from(ring.len())
                .map_err(|_| "PLY binary face has more than 255 vertices".to_string())?;
            out.push(n);
            for &v in ring {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Read an ASCII or Binary (LE/BE) PLY file into a [`Model`].
pub fn read(bytes: &[u8], default_name: &str) -> Result<Model, String> {
    // Locate `end_header\n` (or `\r\n`)
    let marker = b"end_header";
    let header_pos = bytes
        .windows(marker.len())
        .position(|w| w == marker)
        .ok_or("PLY: missing 'end_header'")?;
    let mut body_start = header_pos + marker.len();
    if bytes.get(body_start) == Some(&b'\r') {
        body_start += 1;
    }
    if bytes.get(body_start) == Some(&b'\n') {
        body_start += 1;
    }
    let header_str = std::str::from_utf8(&bytes[..header_pos])
        .map_err(|_| "PLY: header is not valid UTF-8")?;
    let mut lines = header_str.lines();
    let first = lines.next().unwrap_or("").trim();
    if first != "ply" {
        return Err("not a PLY file (missing 'ply' magic)".into());
    }
    let mut format = None;
    let mut elements: Vec<Element> = Vec::new();
    for raw in lines {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("comment") || line.starts_with("obj_info") {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["format", kind, ..] => {
                format = Some(match *kind {
                    "ascii" => Format::Ascii,
                    "binary_little_endian" => Format::BinaryLe,
                    "binary_big_endian" => Format::BinaryBe,
                    other => return Err(format!("PLY: unsupported format '{other}'")),
                });
            }
            ["element", name, count] => {
                let count: usize = count
                    .parse()
                    .map_err(|_| format!("PLY: invalid count '{count}'"))?;
                elements.push(Element {
                    name: (*name).to_owned(),
                    count,
                    props: Vec::new(),
                });
            }
            ["property", "list", count_ty, item_ty, name] => {
                let el = elements
                    .last_mut()
                    .ok_or("PLY: property before element")?;
                el.props.push(Property::List {
                    name: (*name).to_owned(),
                    count_ty: ScalarType::parse(count_ty)?,
                    item_ty: ScalarType::parse(item_ty)?,
                });
            }
            ["property", ty, name] => {
                let el = elements
                    .last_mut()
                    .ok_or("PLY: property before element")?;
                el.props.push(Property::Scalar {
                    name: (*name).to_owned(),
                    ty: ScalarType::parse(ty)?,
                });
            }
            _ => {}
        }
    }
    let format = format.ok_or("PLY: missing format declaration")?;
    let body = &bytes[body_start..];

    let mut mesh = Mesh::named(default_name);
    let mut v_normals: Vec<[f32; 3]> = Vec::new();
    let mut v_uvs: Vec<[f32; 2]> = Vec::new();
    let mut v_colors: Vec<[f32; 4]> = Vec::new();
    let mut has_normals = false;
    let mut has_uvs = false;
    let mut has_colors = false;

    match format {
        Format::Ascii => {
            let text = String::from_utf8_lossy(body);
            let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
            for el in &elements {
                if el.name == "vertex" {
                    mesh.positions.reserve(el.count);
                    for _ in 0..el.count {
                        let line = lines
                            .next()
                            .ok_or("PLY: unexpected EOF in ASCII vertex data")?;
                        let toks: Vec<&str> = line.split_whitespace().collect();
                        let mut ti = 0usize;
                        let mut pos = [0.0f32; 3];
                        let mut norm = [0.0f32; 3];
                        let mut uv = [0.0f32; 2];
                        let mut col = [1.0f32; 4];
                        for prop in &el.props {
                            match prop {
                                Property::Scalar { name, ty } => {
                                    let v: f64 = toks
                                        .get(ti)
                                        .ok_or("PLY: truncated vertex line")?
                                        .parse()
                                        .map_err(|_| "PLY: invalid number")?;
                                    ti += 1;
                                    let scale_c = ty.color_scale();
                                    match name.as_str() {
                                        "x" => pos[0] = v as f32,
                                        "y" => pos[1] = v as f32,
                                        "z" => pos[2] = v as f32,
                                        "nx" => {
                                            norm[0] = v as f32;
                                            has_normals = true;
                                        }
                                        "ny" => norm[1] = v as f32,
                                        "nz" => norm[2] = v as f32,
                                        "s" | "u" | "texture_u" => {
                                            uv[0] = v as f32;
                                            has_uvs = true;
                                        }
                                        "t" | "v" | "texture_v" => uv[1] = v as f32,
                                        "red" | "r" => {
                                            col[0] = srgb_to_linear((v * scale_c) as f32);
                                            has_colors = true;
                                        }
                                        "green" | "g" => {
                                            col[1] = srgb_to_linear((v * scale_c) as f32)
                                        }
                                        "blue" | "b" => {
                                            col[2] = srgb_to_linear((v * scale_c) as f32)
                                        }
                                        "alpha" | "a" => col[3] = (v * scale_c) as f32,
                                        _ => {}
                                    }
                                }
                                Property::List { .. } => {
                                    let cnt: usize = toks
                                        .get(ti)
                                        .ok_or("PLY: truncated list")?
                                        .parse()
                                        .map_err(|_| "PLY: invalid list count")?;
                                    ti += 1 + cnt;
                                }
                            }
                        }
                        mesh.positions.push(pos);
                        v_normals.push(norm);
                        v_uvs.push(uv);
                        v_colors.push(col);
                    }
                } else if el.name == "face" {
                    for _ in 0..el.count {
                        let line = lines
                            .next()
                            .ok_or("PLY: unexpected EOF in ASCII face data")?;
                        let toks: Vec<&str> = line.split_whitespace().collect();
                        let mut ti = 0usize;
                        for prop in &el.props {
                            match prop {
                                Property::List { name, .. } => {
                                    let cnt: usize = toks
                                        .get(ti)
                                        .ok_or("PLY: truncated face line")?
                                        .parse()
                                        .map_err(|_| "PLY: invalid face count")?;
                                    ti += 1;
                                    if matches!(name.as_str(), "vertex_indices" | "vertex_index") {
                                        let mut ring = Vec::with_capacity(cnt);
                                        for k in 0..cnt {
                                            let idx: u32 = toks
                                                .get(ti + k)
                                                .ok_or("PLY: truncated face indices")?
                                                .parse()
                                                .map_err(|_| "PLY: invalid face index")?;
                                            ring.push(idx);
                                        }
                                        if ring.len() >= 3 {
                                            mesh.push_face(&ring);
                                        }
                                    }
                                    ti += cnt;
                                }
                                Property::Scalar { .. } => ti += 1,
                            }
                        }
                    }
                } else {
                    for _ in 0..el.count {
                        let _ = lines.next();
                    }
                }
            }
        }
        Format::BinaryLe | Format::BinaryBe => {
            let le = format == Format::BinaryLe;
            let mut pos = 0usize;
            for el in &elements {
                if el.name == "vertex" {
                    mesh.positions.reserve(el.count);
                    for _ in 0..el.count {
                        let mut p = [0.0f32; 3];
                        let mut n = [0.0f32; 3];
                        let mut uv = [0.0f32; 2];
                        let mut col = [1.0f32; 4];
                        for prop in &el.props {
                            match prop {
                                Property::Scalar { name, ty } => {
                                    let v = ty.read_bin(body, &mut pos, le)?;
                                    let scale_c = ty.color_scale();
                                    match name.as_str() {
                                        "x" => p[0] = v as f32,
                                        "y" => p[1] = v as f32,
                                        "z" => p[2] = v as f32,
                                        "nx" => {
                                            n[0] = v as f32;
                                            has_normals = true;
                                        }
                                        "ny" => n[1] = v as f32,
                                        "nz" => n[2] = v as f32,
                                        "s" | "u" | "texture_u" => {
                                            uv[0] = v as f32;
                                            has_uvs = true;
                                        }
                                        "t" | "v" | "texture_v" => uv[1] = v as f32,
                                        "red" | "r" => {
                                            col[0] = srgb_to_linear((v * scale_c) as f32);
                                            has_colors = true;
                                        }
                                        "green" | "g" => {
                                            col[1] = srgb_to_linear((v * scale_c) as f32)
                                        }
                                        "blue" | "b" => {
                                            col[2] = srgb_to_linear((v * scale_c) as f32)
                                        }
                                        "alpha" | "a" => col[3] = (v * scale_c) as f32,
                                        _ => {}
                                    }
                                }
                                Property::List {
                                    count_ty, item_ty, ..
                                } => {
                                    let cnt = count_ty.read_bin(body, &mut pos, le)? as usize;
                                    for _ in 0..cnt {
                                        let _ = item_ty.read_bin(body, &mut pos, le)?;
                                    }
                                }
                            }
                        }
                        mesh.positions.push(p);
                        v_normals.push(n);
                        v_uvs.push(uv);
                        v_colors.push(col);
                    }
                } else if el.name == "face" {
                    for _ in 0..el.count {
                        for prop in &el.props {
                            match prop {
                                Property::List {
                                    name,
                                    count_ty,
                                    item_ty,
                                } => {
                                    let cnt = count_ty.read_bin(body, &mut pos, le)? as usize;
                                    let is_verts =
                                        matches!(name.as_str(), "vertex_indices" | "vertex_index");
                                    let mut ring = Vec::with_capacity(if is_verts { cnt } else { 0 });
                                    for _ in 0..cnt {
                                        let v = item_ty.read_bin(body, &mut pos, le)?;
                                        if is_verts {
                                            ring.push(v as u32);
                                        }
                                    }
                                    if is_verts && ring.len() >= 3 {
                                        mesh.push_face(&ring);
                                    }
                                }
                                Property::Scalar { ty, .. } => {
                                    let _ = ty.read_bin(body, &mut pos, le)?;
                                }
                            }
                        }
                    }
                } else {
                    for _ in 0..el.count {
                        for prop in &el.props {
                            match prop {
                                Property::Scalar { ty, .. } => {
                                    let _ = ty.read_bin(body, &mut pos, le)?;
                                }
                                Property::List {
                                    count_ty, item_ty, ..
                                } => {
                                    let cnt = count_ty.read_bin(body, &mut pos, le)? as usize;
                                    for _ in 0..cnt {
                                        let _ = item_ty.read_bin(body, &mut pos, le)?;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if mesh.positions.is_empty() {
        return Err("the PLY file has no vertices".into());
    }
    // Expand per-vertex normals, UVs, and colors to per-corner
    if has_normals {
        mesh.normals = mesh
            .corners
            .iter()
            .map(|&v| v_normals.get(v as usize).copied().unwrap_or([0., 0., 1.]))
            .collect();
    }
    if has_uvs {
        mesh.uvs = mesh
            .corners
            .iter()
            .map(|&v| v_uvs.get(v as usize).copied().unwrap_or([0., 0.]))
            .collect();
    }
    if has_colors {
        let cols: Vec<[f32; 4]> = mesh
            .corners
            .iter()
            .map(|&v| v_colors.get(v as usize).copied().unwrap_or([1.; 4]))
            .collect();
        mesh.colors.push(("Col".into(), cols));
    }
    let mut model = Model {
        meshes: vec![mesh],
        ..Default::default()
    };
    model.sanitize()?;
    Ok(model)
}