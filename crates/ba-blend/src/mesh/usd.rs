//! Pure-Rust OpenUSD (`.usda` ASCII and `.usdc` Crate binary) mesh cache reader.
//!
//! Decodes static and time-sampled `UsdGeomMesh` primitives for Blender's
//! `MESH_SEQUENCE_CACHE` modifier, including topology-changing vertex/face
//! counts across frames, normals, indexed/non-indexed UVs, and custom
//! `primvars:*` attributes (`Cd`, `displayColor`, scalars, vectors, colors).

use super::{
    AttributeValues, ColorAttribute, Float2Attribute, GenericAttribute, Mesh, MeshDomain,
};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsdInterpolation {
    Constant,
    Uniform,
    Varying,
    Vertex,
    FaceVarying,
}

impl UsdInterpolation {
    fn from_str(s: &str) -> Self {
        match s {
            "constant" => Self::Constant,
            "uniform" => Self::Uniform,
            "varying" => Self::Varying,
            "faceVarying" => Self::FaceVarying,
            _ => Self::Vertex,
        }
    }

    fn to_domain(self) -> MeshDomain {
        match self {
            Self::Uniform => MeshDomain::Face,
            Self::FaceVarying => MeshDomain::Corner,
            Self::Vertex | Self::Varying | Self::Constant => MeshDomain::Point,
        }
    }
}

#[derive(Clone, Debug)]
enum UsdValue {
    Bool(Vec<bool>),
    Int(Vec<i32>),
    Float(Vec<f32>),
    Vec2(Vec<[f32; 2]>),
    Vec3(Vec<[f32; 3]>),
    Vec4(Vec<[f32; 4]>),
    Color3(Vec<[f32; 3]>),
    Color4(Vec<[f32; 4]>),
    TexCoord2(Vec<[f32; 2]>),
}

impl UsdValue {
    fn len(&self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::Int(v) => v.len(),
            Self::Float(v) => v.len(),
            Self::Vec2(v) | Self::TexCoord2(v) => v.len(),
            Self::Vec3(v) | Self::Color3(v) => v.len(),
            Self::Vec4(v) | Self::Color4(v) => v.len(),
        }
    }

    fn lerp(&self, other: &Self, t: f32) -> Option<Self> {
        if self.len() != other.len() {
            return None;
        }
        let inv = 1.0 - t;
        match (self, other) {
            (Self::Float(a), Self::Float(b)) => Some(Self::Float(
                a.iter().zip(b).map(|(x, y)| x * inv + y * t).collect(),
            )),
            (Self::Vec2(a), Self::Vec2(b)) => Some(Self::Vec2(
                a.iter()
                    .zip(b)
                    .map(|(x, y)| [x[0] * inv + y[0] * t, x[1] * inv + y[1] * t])
                    .collect(),
            )),
            (Self::TexCoord2(a), Self::TexCoord2(b)) => Some(Self::TexCoord2(
                a.iter()
                    .zip(b)
                    .map(|(x, y)| [x[0] * inv + y[0] * t, x[1] * inv + y[1] * t])
                    .collect(),
            )),
            (Self::Vec3(a), Self::Vec3(b)) => Some(Self::Vec3(
                a.iter()
                    .zip(b)
                    .map(|(x, y)| {
                        [
                            x[0] * inv + y[0] * t,
                            x[1] * inv + y[1] * t,
                            x[2] * inv + y[2] * t,
                        ]
                    })
                    .collect(),
            )),
            (Self::Color3(a), Self::Color3(b)) => Some(Self::Color3(
                a.iter()
                    .zip(b)
                    .map(|(x, y)| {
                        [
                            x[0] * inv + y[0] * t,
                            x[1] * inv + y[1] * t,
                            x[2] * inv + y[2] * t,
                        ]
                    })
                    .collect(),
            )),
            (Self::Vec4(a), Self::Vec4(b)) => Some(Self::Vec4(
                a.iter()
                    .zip(b)
                    .map(|(x, y)| {
                        [
                            x[0] * inv + y[0] * t,
                            x[1] * inv + y[1] * t,
                            x[2] * inv + y[2] * t,
                            x[3] * inv + y[3] * t,
                        ]
                    })
                    .collect(),
            )),
            (Self::Color4(a), Self::Color4(b)) => Some(Self::Color4(
                a.iter()
                    .zip(b)
                    .map(|(x, y)| {
                        [
                            x[0] * inv + y[0] * t,
                            x[1] * inv + y[1] * t,
                            x[2] * inv + y[2] * t,
                            x[3] * inv + y[3] * t,
                        ]
                    })
                    .collect(),
            )),
            _ => None,
        }
    }

    fn index_expand(&self, indices: &[i32]) -> Option<Self> {
        let len = self.len();
        if len == 0 {
            return None;
        }
        let get_idx = |&i: &i32| usize::try_from(i).ok().filter(|&u| u < len);
        match self {
            Self::Bool(v) => Some(Self::Bool(
                indices
                    .iter()
                    .map(|i| get_idx(i).map(|u| v[u]))
                    .collect::<Option<Vec<_>>>()?,
            )),
            Self::Int(v) => Some(Self::Int(
                indices
                    .iter()
                    .map(|i| get_idx(i).map(|u| v[u]))
                    .collect::<Option<Vec<_>>>()?,
            )),
            Self::Float(v) => Some(Self::Float(
                indices
                    .iter()
                    .map(|i| get_idx(i).map(|u| v[u]))
                    .collect::<Option<Vec<_>>>()?,
            )),
            Self::Vec2(v) => Some(Self::Vec2(
                indices
                    .iter()
                    .map(|i| get_idx(i).map(|u| v[u]))
                    .collect::<Option<Vec<_>>>()?,
            )),
            Self::TexCoord2(v) => Some(Self::TexCoord2(
                indices
                    .iter()
                    .map(|i| get_idx(i).map(|u| v[u]))
                    .collect::<Option<Vec<_>>>()?,
            )),
            Self::Vec3(v) => Some(Self::Vec3(
                indices
                    .iter()
                    .map(|i| get_idx(i).map(|u| v[u]))
                    .collect::<Option<Vec<_>>>()?,
            )),
            Self::Color3(v) => Some(Self::Color3(
                indices
                    .iter()
                    .map(|i| get_idx(i).map(|u| v[u]))
                    .collect::<Option<Vec<_>>>()?,
            )),
            Self::Vec4(v) => Some(Self::Vec4(
                indices
                    .iter()
                    .map(|i| get_idx(i).map(|u| v[u]))
                    .collect::<Option<Vec<_>>>()?,
            )),
            Self::Color4(v) => Some(Self::Color4(
                indices
                    .iter()
                    .map(|i| get_idx(i).map(|u| v[u]))
                    .collect::<Option<Vec<_>>>()?,
            )),
        }
    }

    fn broadcast(&self, count: usize) -> Self {
        match self {
            Self::Bool(v) => Self::Bool(vec![v.first().copied().unwrap_or(false); count]),
            Self::Int(v) => Self::Int(vec![v.first().copied().unwrap_or(0); count]),
            Self::Float(v) => Self::Float(vec![v.first().copied().unwrap_or(0.0); count]),
            Self::Vec2(v) => Self::Vec2(vec![v.first().copied().unwrap_or([0.0; 2]); count]),
            Self::TexCoord2(v) => {
                Self::TexCoord2(vec![v.first().copied().unwrap_or([0.0; 2]); count])
            }
            Self::Vec3(v) => Self::Vec3(vec![v.first().copied().unwrap_or([0.0; 3]); count]),
            Self::Color3(v) => Self::Color3(vec![v.first().copied().unwrap_or([0.0; 3]); count]),
            Self::Vec4(v) => Self::Vec4(vec![v.first().copied().unwrap_or([0.0; 4]); count]),
            Self::Color4(v) => Self::Color4(vec![v.first().copied().unwrap_or([0.0; 4]); count]),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct UsdAttr {
    default: Option<UsdValue>,
    time_samples: Vec<(f64, UsdValue)>,
    interpolation: Option<UsdInterpolation>,
}

impl UsdAttr {
    fn sample(&self, time: f64, interpolate: bool) -> Option<UsdValue> {
        if self.time_samples.is_empty() {
            return self.default.clone();
        }
        let samples = &self.time_samples;
        if samples.len() == 1 || time <= samples[0].0 + 1e-5 {
            return Some(samples[0].1.clone());
        }
        let last = samples.len() - 1;
        if time >= samples[last].0 - 1e-5 {
            return Some(samples[last].1.clone());
        }
        let pos = samples.partition_point(|(t, _)| *t <= time + 1e-5);
        let i0 = pos.saturating_sub(1);
        let (t0, v0) = &samples[i0];
        if (time - *t0).abs() <= 1e-5 || !interpolate || i0 + 1 >= samples.len() {
            return Some(v0.clone());
        }
        let (t1, v1) = &samples[i0 + 1];
        let span = t1 - t0;
        if span <= 1e-7 {
            return Some(v0.clone());
        }
        let frac = ((time - t0) / span).clamp(0.0, 1.0) as f32;
        v0.lerp(v1, frac).or_else(|| Some(v0.clone()))
    }
}

#[derive(Clone, Debug, Default)]
struct UsdMeshPrim {
    path: String,
    attrs: HashMap<String, UsdAttr>,
}

#[derive(Clone, Debug, Default)]
struct UsdStage {
    up_axis: Option<String>,
    meshes: Vec<UsdMeshPrim>,
}

/// One evaluated frame of a USD `UsdGeomMesh` primitive: the Blender-compatible
/// polygon [`Mesh`] (including UVs and color primvars) plus any non-color
/// generic primvars (`float`, `int`, `bool`, `float3`).
#[derive(Clone, Debug)]
pub struct UsdMeshFrame {
    pub mesh: Mesh,
    pub generic_attributes: Vec<GenericAttribute>,
}

/// Read a USD (`.usd`, `.usda`, or `.usdc`) mesh primitive at `time` into a
/// complete [`UsdMeshFrame`], including topology-changing frames and custom
/// `primvars:*` attributes.
pub fn read_usd_mesh(
    data: &[u8],
    object_path: &str,
    time: f64,
    interpolate: bool,
    scale: f32,
) -> std::result::Result<UsdMeshFrame, String> {
    let stage = if data.starts_with(b"PXR-USDC") {
        usdc::parse_usdc(data)?
    } else if data.starts_with(b"#usda")
        || data
            .iter()
            .take(64)
            .position(|&b| !b.is_ascii_whitespace())
            .is_some_and(|i| data[i..].starts_with(b"#usda"))
    {
        let text = std::str::from_utf8(data).map_err(|_| "USD ASCII file is not valid UTF-8")?;
        usda::parse_usda(text)?
    } else {
        return Err("unrecognized USD file header (expected #usda or PXR-USDC)".to_owned());
    };

    if stage.meshes.is_empty() {
        return Err("USD archive contains no Mesh primitives".to_owned());
    }

    let prim = select_prim(&stage.meshes, object_path).ok_or_else(|| {
        let available: Vec<&str> = stage.meshes.iter().map(|m| m.path.as_str()).collect();
        format!(
            "object_path '{object_path}' not found in USD archive (available meshes: {})",
            available.join(", ")
        )
    })?;

    build_mesh(prim, stage.up_axis.as_deref(), time, interpolate, scale)
}

fn normalize_path(path: &str) -> String {
    let trimmed = path.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.starts_with('/') {
        trimmed.to_owned()
    } else {
        format!("/{trimmed}")
    }
}

fn select_prim<'a>(meshes: &'a [UsdMeshPrim], object_path: &str) -> Option<&'a UsdMeshPrim> {
    let wanted = normalize_path(object_path);
    if wanted.is_empty() {
        return (meshes.len() == 1).then_some(&meshes[0]);
    }
    // 1. Exact path match.
    if let Some(m) = meshes.iter().find(|m| m.path == wanted) {
        return Some(m);
    }
    // 2. Suffix match (e.g., object_path "/Cube/Cube" vs "/root/Cube/Cube").
    if let Some(m) = meshes.iter().find(|m| m.path.ends_with(&wanted)) {
        return Some(m);
    }
    // 3. Parent Xform match (e.g., object_path "/root/Cube" with child "/root/Cube/Cube").
    let prefix = format!("{wanted}/");
    let children: Vec<&UsdMeshPrim> = meshes
        .iter()
        .filter(|m| m.path.starts_with(&prefix) || m.path.contains(&prefix))
        .collect();
    if children.len() == 1 {
        return Some(children[0]);
    }
    // 4. Leaf name match if unique.
    let leaf = wanted.rsplit('/').next().unwrap_or("");
    if !leaf.is_empty() {
        let by_leaf: Vec<&UsdMeshPrim> = meshes
            .iter()
            .filter(|m| m.path.rsplit('/').next() == Some(leaf))
            .collect();
        if by_leaf.len() == 1 {
            return Some(by_leaf[0]);
        }
    }
    None
}

fn build_mesh(
    prim: &UsdMeshPrim,
    up_axis: Option<&str>,
    time: f64,
    interpolate: bool,
    scale: f32,
) -> std::result::Result<UsdMeshFrame, String> {
    // Topology is never interpolated between frames (step/hold at floor sample).
    let counts = match prim
        .attrs
        .get("faceVertexCounts")
        .and_then(|a| a.sample(time, false))
    {
        Some(UsdValue::Int(v)) => v,
        _ => return Err(format!("USD Mesh '{}' missing faceVertexCounts", prim.path)),
    };
    let indices = match prim
        .attrs
        .get("faceVertexIndices")
        .and_then(|a| a.sample(time, false))
    {
        Some(UsdValue::Int(v)) => v,
        _ => return Err(format!("USD Mesh '{}' missing faceVertexIndices", prim.path)),
    };

    // Only interpolate positions/attributes if topology did not change across the
    // surrounding time samples.
    let allow_interp = interpolate && topology_static_at(prim, time);
    let mut positions = match prim
        .attrs
        .get("points")
        .and_then(|a| a.sample(time, allow_interp))
    {
        Some(UsdValue::Vec3(v)) => v,
        _ => return Err(format!("USD Mesh '{}' missing points", prim.path)),
    };

    if positions.is_empty() {
        return Err(format!("USD Mesh '{}' has empty points", prim.path));
    }

    let y_up = up_axis.is_some_and(|a| a.eq_ignore_ascii_case("Y"));
    let s = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    for p in &mut positions {
        if !p.iter().all(|c| c.is_finite()) {
            return Err(format!("USD Mesh '{}' has non-finite point", prim.path));
        }
        if y_up {
            *p = [p[0] * s, -p[2] * s, p[1] * s];
        } else if (s - 1.0).abs() > 1e-7 {
            *p = [p[0] * s, p[1] * s, p[2] * s];
        }
    }

    // Build face_offsets (CSR) and validate corner_verts.
    let nverts = positions.len();
    let mut face_offsets = Vec::with_capacity(counts.len() + 1);
    face_offsets.push(0i32);
    let mut running = 0i32;
    for &c in &counts {
        if c < 3 {
            return Err(format!(
                "USD Mesh '{}' has face with fewer than 3 vertices ({c})",
                prim.path
            ));
        }
        running = running
            .checked_add(c)
            .ok_or_else(|| "USD Mesh face corner count overflow".to_owned())?;
        face_offsets.push(running);
    }
    if running as usize != indices.len() {
        return Err(format!(
            "USD Mesh '{}' faceVertexCounts sum ({running}) != faceVertexIndices length ({})",
            prim.path,
            indices.len()
        ));
    }
    for &vi in &indices {
        if vi < 0 || vi as usize >= nverts {
            return Err(format!(
                "USD Mesh '{}' vertex index {vi} out of range (verts={nverts})",
                prim.path
            ));
        }
    }

    // Build explicit undirected edges and corner_edges from polygons.
    let mut edge_map: HashMap<(i32, i32), i32> = HashMap::new();
    let mut edges: Vec<[i32; 2]> = Vec::new();
    let mut corner_edges: Vec<i32> = Vec::with_capacity(indices.len());
    for pair in face_offsets.windows(2) {
        let start = pair[0] as usize;
        let end = pair[1] as usize;
        let face = &indices[start..end];
        let flen = face.len();
        for k in 0..flen {
            let a = face[k];
            let b = face[(k + 1) % flen];
            let key = if a < b { (a, b) } else { (b, a) };
            let edge_idx = *edge_map.entry(key).or_insert_with(|| {
                let idx = edges.len() as i32;
                edges.push([a, b]);
                idx
            });
            corner_edges.push(edge_idx);
        }
    }

    let face_count = counts.len();
    let corner_count = indices.len();
    let material_indices = vec![0i32; face_count];

    // Normals: detect smooth vs flat shading from uniform normals or presence of smooth normals.
    let mut sharp_face = Vec::new();
    if let Some(norm_attr) = prim.attrs.get("normals")
        && norm_attr.interpolation == Some(UsdInterpolation::Uniform)
    {
        sharp_face = vec![true; face_count];
    }

    // Process custom primvars:* attributes.
    let mut uv_maps: Vec<Float2Attribute> = Vec::new();
    let mut float2_attributes: Vec<Float2Attribute> = Vec::new();
    let mut colors: Vec<ColorAttribute> = Vec::new();
    let mut generic_attributes: Vec<GenericAttribute> = Vec::new();

    // Collect primvar names in deterministic order (skipping :indices companions).
    let mut primvar_names: Vec<&str> = prim
        .attrs
        .keys()
        .filter_map(|k| k.strip_prefix("primvars:"))
        .filter(|name| !name.ends_with(":indices") && !name.is_empty())
        .collect();
    primvar_names.sort_unstable();

    for raw_name in primvar_names {
        let attr_key = format!("primvars:{raw_name}");
        let Some(attr) = prim.attrs.get(&attr_key) else {
            continue;
        };
        let Some(mut val) = attr.sample(time, allow_interp) else {
            continue;
        };
        let interp = attr.interpolation.unwrap_or(UsdInterpolation::Vertex);
        // Apply indexed primvar expansion if primvars:<name>:indices exists.
        let idx_key = format!("primvars:{raw_name}:indices");
        if let Some(UsdValue::Int(pv_indices)) = prim
            .attrs
            .get(&idx_key)
            .and_then(|a| a.sample(time, false))
        {
            if let Some(expanded) = val.index_expand(&pv_indices) {
                val = expanded;
            } else {
                continue;
            }
        }

        let domain = interp.to_domain();
        let expected_len = match domain {
            MeshDomain::Point => nverts,
            MeshDomain::Face => face_count,
            MeshDomain::Corner => corner_count,
            _ => continue,
        };
        if interp == UsdInterpolation::Constant && val.len() == 1 {
            val = val.broadcast(expected_len);
        }
        // Fallback: if interpolation was omitted and array length matches face/corner count.
        let (domain, expected_len) = if attr.interpolation.is_none() && val.len() != expected_len {
            if val.len() == corner_count {
                (MeshDomain::Corner, corner_count)
            } else if val.len() == face_count {
                (MeshDomain::Face, face_count)
            } else if val.len() == nverts {
                (MeshDomain::Point, nverts)
            } else {
                (domain, expected_len)
            }
        } else {
            (domain, expected_len)
        };
        if val.len() != expected_len {
            continue;
        }

        match val {
            UsdValue::TexCoord2(v) | UsdValue::Vec2(v) => {
                let layer = Float2Attribute {
                    name: raw_name.to_owned(),
                    domain,
                    values: Arc::from(v),
                };
                if domain == MeshDomain::Corner {
                    uv_maps.push(layer.clone());
                }
                float2_attributes.push(layer);
            }
            UsdValue::Color3(v) => {
                colors.push(ColorAttribute {
                    name: raw_name.to_owned(),
                    domain,
                    values: v.into_iter().map(|[r, g, b]| [r, g, b, 1.0]).collect(),
                });
            }
            UsdValue::Color4(v) | UsdValue::Vec4(v) => {
                colors.push(ColorAttribute {
                    name: raw_name.to_owned(),
                    domain,
                    values: v,
                });
            }
            UsdValue::Float(v) => {
                generic_attributes.push(GenericAttribute {
                    name: raw_name.to_owned(),
                    domain,
                    values: AttributeValues::Float(v),
                    single: false,
                });
            }
            UsdValue::Int(v) => {
                generic_attributes.push(GenericAttribute {
                    name: raw_name.to_owned(),
                    domain,
                    values: AttributeValues::Int(v),
                    single: false,
                });
            }
            UsdValue::Bool(v) => {
                generic_attributes.push(GenericAttribute {
                    name: raw_name.to_owned(),
                    domain,
                    values: AttributeValues::Bool(v),
                    single: false,
                });
            }
            UsdValue::Vec3(v) => {
                // Expose `Cd` / `displayColor` Vec3 as ColorAttribute as well as generic vector.
                if raw_name == "Cd" || raw_name == "displayColor" {
                    colors.push(ColorAttribute {
                        name: raw_name.to_owned(),
                        domain,
                        values: v.iter().map(|&[r, g, b]| [r, g, b, 1.0]).collect(),
                    });
                }
                generic_attributes.push(GenericAttribute {
                    name: raw_name.to_owned(),
                    domain,
                    values: AttributeValues::Vector(v),
                    single: false,
                });
            }
        }
    }

    let uvs = uv_maps
        .iter()
        .find(|m| m.name == "st" || m.name == "UVMap")
        .or_else(|| uv_maps.first())
        .map(|m| Arc::clone(&m.values))
        .unwrap_or_else(|| Arc::from([]));

    let name = prim
        .path
        .rsplit('/')
        .next()
        .unwrap_or("UsdMesh")
        .to_owned();

    let mesh = Mesh {
        old: 0,
        name,
        positions,
        edges,
        corner_verts: indices,
        corner_edges,
        face_offsets,
        uvs,
        uv_maps,
        float2_attributes,
        material_indices,
        sharp_face,
        sharp_edge: Vec::new(),
        normals: Vec::new(),
        custom_normals: None,
        colors,
        vertex_groups: Vec::new(),
        weights: Vec::new(),
    };
    Ok(UsdMeshFrame {
        mesh,
        generic_attributes,
    })
}

fn topology_static_at(prim: &UsdMeshPrim, time: f64) -> bool {
    for key in ["faceVertexCounts", "faceVertexIndices"] {
        let Some(attr) = prim.attrs.get(key) else {
            continue;
        };
        if attr.time_samples.len() <= 1 {
            continue;
        }
        let samples = &attr.time_samples;
        let pos = samples.partition_point(|(t, _)| *t <= time + 1e-5);
        let i0 = pos.saturating_sub(1);
        if i0 + 1 < samples.len() {
            match (&samples[i0].1, &samples[i0 + 1].1) {
                (UsdValue::Int(a), UsdValue::Int(b)) if a != b => return false,
                _ => {}
            }
        }
    }
    true
}

// =========================================================================
// USDA (USD ASCII) parser
// =========================================================================
mod usda {
    use super::*;

    struct Cursor<'a> {
        src: &'a [u8],
        pos: usize,
    }

    impl<'a> Cursor<'a> {
        fn new(s: &'a str) -> Self {
            Self {
                src: s.as_bytes(),
                pos: 0,
            }
        }

        fn eof(&self) -> bool {
            self.pos >= self.src.len()
        }

        fn peek(&self) -> Option<u8> {
            self.src.get(self.pos).copied()
        }

        fn skip_ws(&mut self) {
            while let Some(b) = self.peek() {
                if b.is_ascii_whitespace() {
                    self.pos += 1;
                } else if b == b'#'
                    || (b == b'/' && self.src.get(self.pos + 1) == Some(&b'/'))
                {
                    while let Some(c) = self.peek() {
                        self.pos += 1;
                        if c == b'\n' {
                            break;
                        }
                    }
                } else if b == b'/' && self.src.get(self.pos + 1) == Some(&b'*') {
                    self.pos += 2;
                    while self.pos + 1 < self.src.len() {
                        if self.src[self.pos] == b'*' && self.src[self.pos + 1] == b'/' {
                            self.pos += 2;
                            break;
                        }
                        self.pos += 1;
                    }
                } else {
                    break;
                }
            }
        }

        fn consume(&mut self, ch: u8) -> bool {
            self.skip_ws();
            if self.peek() == Some(ch) {
                self.pos += 1;
                true
            } else {
                false
            }
        }

        fn read_ident(&mut self) -> Option<String> {
            self.skip_ws();
            let start = self.pos;
            while let Some(b) = self.peek() {
                if b.is_ascii_alphanumeric() || matches!(b, b'_' | b':' | b'.' | b'-') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos > start {
                Some(String::from_utf8_lossy(&self.src[start..self.pos]).into_owned())
            } else {
                None
            }
        }

        fn read_string(&mut self) -> Option<String> {
            self.skip_ws();
            let quote = self.peek()?;
            if quote != b'"' && quote != b'\'' {
                return None;
            }
            self.pos += 1;
            let mut out = String::new();
            while let Some(b) = self.peek() {
                self.pos += 1;
                if b == b'\\' {
                    if let Some(esc) = self.peek() {
                        self.pos += 1;
                        out.push(esc as char);
                    }
                } else if b == quote {
                    return Some(out);
                } else {
                    out.push(b as char);
                }
            }
            None
        }

        fn read_f64(&mut self) -> Option<f64> {
            self.skip_ws();
            let start = self.pos;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos == start {
                return None;
            }
            std::str::from_utf8(&self.src[start..self.pos])
                .ok()?
                .parse::<f64>()
                .ok()
        }

        fn read_i32(&mut self) -> Option<i32> {
            self.read_f64().map(|v| v as i32)
        }

        fn skip_balanced(&mut self, open: u8, close: u8) {
            self.skip_ws();
            if self.peek() != Some(open) {
                return;
            }
            self.pos += 1;
            let mut depth = 1usize;
            while let Some(b) = self.peek() {
                if b == b'"' || b == b'\'' {
                    let _ = self.read_string();
                    continue;
                }
                if b == b'#' {
                    self.skip_ws();
                    continue;
                }
                self.pos += 1;
                if b == open {
                    depth += 1;
                } else if b == close {
                    depth -= 1;
                    if depth == 0 {
                        return;
                    }
                }
            }
        }

        fn skip_value(&mut self) {
            self.skip_ws();
            match self.peek() {
                Some(b'[') => self.skip_balanced(b'[', b']'),
                Some(b'{') => self.skip_balanced(b'{', b'}'),
                Some(b'(') => self.skip_balanced(b'(', b')'),
                Some(b'<') => self.skip_balanced(b'<', b'>'),
                Some(b'"' | b'\'') => {
                    let _ = self.read_string();
                }
                Some(b'@') => {
                    self.pos += 1;
                    while let Some(b) = self.peek() {
                        self.pos += 1;
                        if b == b'@' {
                            break;
                        }
                    }
                }
                _ => {
                    let _ = self.read_ident();
                }
            }
        }

        fn read_interpolation_meta(&mut self) -> Option<UsdInterpolation> {
            self.skip_ws();
            if self.peek() != Some(b'(') {
                return None;
            }
            self.pos += 1;
            let mut interp = None;
            while !self.eof() {
                self.skip_ws();
                if self.peek() == Some(b')') {
                    self.pos += 1;
                    break;
                }
                let key = match self.read_ident() {
                    Some(k) => k,
                    None => {
                        self.pos += 1;
                        continue;
                    }
                };
                if self.consume(b'=') {
                    if key == "interpolation" {
                        if let Some(s) = self.read_string() {
                            interp = Some(UsdInterpolation::from_str(&s));
                        }
                    } else {
                        self.skip_value();
                    }
                }
                self.consume(b';');
            }
            interp
        }

        fn read_array_value(&mut self, ty: &str) -> Option<UsdValue> {
            self.skip_ws();
            if !self.consume(b'[') {
                return None;
            }
            match ty {
                "int[]" => {
                    let mut out = Vec::new();
                    while !self.eof() {
                        self.skip_ws();
                        if self.consume(b']') {
                            break;
                        }
                        out.push(self.read_i32()?);
                        self.consume(b',');
                    }
                    Some(UsdValue::Int(out))
                }
                "bool[]" => {
                    let mut out = Vec::new();
                    while !self.eof() {
                        self.skip_ws();
                        if self.consume(b']') {
                            break;
                        }
                        let tok = self.read_ident()?;
                        out.push(tok == "true" || tok == "1");
                        self.consume(b',');
                    }
                    Some(UsdValue::Bool(out))
                }
                "float[]" | "double[]" | "half[]" => {
                    let mut out = Vec::new();
                    while !self.eof() {
                        self.skip_ws();
                        if self.consume(b']') {
                            break;
                        }
                        out.push(self.read_f64()? as f32);
                        self.consume(b',');
                    }
                    Some(UsdValue::Float(out))
                }
                "float2[]" | "double2[]" | "half2[]" | "texCoord2f[]" | "texCoord2d[]"
                | "texCoord2h[]" => {
                    let mut out = Vec::new();
                    while !self.eof() {
                        self.skip_ws();
                        if self.consume(b']') {
                            break;
                        }
                        if !self.consume(b'(') {
                            return None;
                        }
                        let a = self.read_f64()? as f32;
                        self.consume(b',');
                        let b = self.read_f64()? as f32;
                        if !self.consume(b')') {
                            return None;
                        }
                        out.push([a, b]);
                        self.consume(b',');
                    }
                    if ty.starts_with("texCoord") {
                        Some(UsdValue::TexCoord2(out))
                    } else {
                        Some(UsdValue::Vec2(out))
                    }
                }
                "point3f[]" | "point3d[]" | "point3h[]" | "float3[]" | "double3[]" | "half3[]"
                | "vector3f[]" | "vector3d[]" | "vector3h[]" | "normal3f[]" | "normal3d[]"
                | "normal3h[]" | "color3f[]" | "color3d[]" | "color3h[]" => {
                    let mut out = Vec::new();
                    while !self.eof() {
                        self.skip_ws();
                        if self.consume(b']') {
                            break;
                        }
                        if !self.consume(b'(') {
                            return None;
                        }
                        let x = self.read_f64()? as f32;
                        self.consume(b',');
                        let y = self.read_f64()? as f32;
                        self.consume(b',');
                        let z = self.read_f64()? as f32;
                        if !self.consume(b')') {
                            return None;
                        }
                        out.push([x, y, z]);
                        self.consume(b',');
                    }
                    if ty.starts_with("color3") {
                        Some(UsdValue::Color3(out))
                    } else {
                        Some(UsdValue::Vec3(out))
                    }
                }
                "color4f[]" | "color4d[]" | "color4h[]" | "float4[]" | "double4[]" | "half4[]" => {
                    let mut out = Vec::new();
                    while !self.eof() {
                        self.skip_ws();
                        if self.consume(b']') {
                            break;
                        }
                        if !self.consume(b'(') {
                            return None;
                        }
                        let r = self.read_f64()? as f32;
                        self.consume(b',');
                        let g = self.read_f64()? as f32;
                        self.consume(b',');
                        let b = self.read_f64()? as f32;
                        self.consume(b',');
                        let a = self.read_f64()? as f32;
                        if !self.consume(b')') {
                            return None;
                        }
                        out.push([r, g, b, a]);
                        self.consume(b',');
                    }
                    if ty.starts_with("color4") {
                        Some(UsdValue::Color4(out))
                    } else {
                        Some(UsdValue::Vec4(out))
                    }
                }
                _ => {
                    // Already consumed '['; skip until matching ']'.
                    let mut depth = 1usize;
                    while let Some(b) = self.peek() {
                        if b == b'"' || b == b'\'' {
                            let _ = self.read_string();
                            continue;
                        }
                        self.pos += 1;
                        if b == b'[' {
                            depth += 1;
                        } else if b == b']' {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                    }
                    None
                }
            }
        }

        fn read_scalar_value(&mut self, ty: &str) -> Option<UsdValue> {
            match ty {
                "float" | "double" | "half" => Some(UsdValue::Float(vec![self.read_f64()? as f32])),
                "int" => Some(UsdValue::Int(vec![self.read_i32()?])),
                "bool" => {
                    let tok = self.read_ident()?;
                    Some(UsdValue::Bool(vec![tok == "true" || tok == "1"]))
                }
                "color3f" | "float3" | "vector3f" | "point3f" => {
                    if !self.consume(b'(') {
                        return None;
                    }
                    let x = self.read_f64()? as f32;
                    self.consume(b',');
                    let y = self.read_f64()? as f32;
                    self.consume(b',');
                    let z = self.read_f64()? as f32;
                    if !self.consume(b')') {
                        return None;
                    }
                    if ty.starts_with("color3") {
                        Some(UsdValue::Color3(vec![[x, y, z]]))
                    } else {
                        Some(UsdValue::Vec3(vec![[x, y, z]]))
                    }
                }
                "color4f" | "float4" => {
                    if !self.consume(b'(') {
                        return None;
                    }
                    let r = self.read_f64()? as f32;
                    self.consume(b',');
                    let g = self.read_f64()? as f32;
                    self.consume(b',');
                    let b = self.read_f64()? as f32;
                    self.consume(b',');
                    let a = self.read_f64()? as f32;
                    if !self.consume(b')') {
                        return None;
                    }
                    if ty.starts_with("color4") {
                        Some(UsdValue::Color4(vec![[r, g, b, a]]))
                    } else {
                        Some(UsdValue::Vec4(vec![[r, g, b, a]]))
                    }
                }
                _ => {
                    self.skip_value();
                    None
                }
            }
        }

        fn read_typed_value(&mut self, ty: &str) -> Option<UsdValue> {
            if ty.ends_with("[]") {
                self.read_array_value(ty)
            } else {
                self.read_scalar_value(ty)
            }
        }

        fn read_time_samples(&mut self, ty: &str) -> Vec<(f64, UsdValue)> {
            let mut out = Vec::new();
            if !self.consume(b'{') {
                return out;
            }
            while !self.eof() {
                self.skip_ws();
                if self.consume(b'}') {
                    break;
                }
                let Some(t) = self.read_f64() else {
                    self.pos += 1;
                    continue;
                };
                if !self.consume(b':') {
                    break;
                }
                if let Some(val) = self.read_typed_value(ty) {
                    out.push((t, val));
                } else {
                    self.skip_value();
                }
                self.consume(b',');
            }
            out.sort_by(|a, b| a.0.total_cmp(&b.0));
            out
        }
    }

    pub(super) fn parse_usda(src: &str) -> std::result::Result<UsdStage, String> {
        let mut cur = Cursor::new(src);
        let mut stage = UsdStage::default();
        cur.skip_ws();
        // Optional stage metadata header `(...)`.
        if cur.peek() == Some(b'(') {
            cur.pos += 1;
            while !cur.eof() {
                cur.skip_ws();
                if cur.consume(b')') {
                    break;
                }
                let Some(key) = cur.read_ident() else {
                    cur.pos += 1;
                    continue;
                };
                if cur.consume(b'=') {
                    if key == "upAxis" {
                        stage.up_axis = cur.read_string();
                    } else {
                        cur.skip_value();
                    }
                }
                cur.consume(b';');
            }
        }

        parse_prim_list(&mut cur, "", &mut stage);
        Ok(stage)
    }

    fn parse_prim_list(cur: &mut Cursor<'_>, parent_path: &str, stage: &mut UsdStage) {
        while !cur.eof() {
            cur.skip_ws();
            if cur.peek() == Some(b'}') {
                return;
            }
            let Some(word) = cur.read_ident() else {
                cur.pos += 1;
                continue;
            };
            if matches!(word.as_str(), "def" | "over" | "class") {
                cur.skip_ws();
                let (prim_type, prim_name) = if cur.peek() == Some(b'"') || cur.peek() == Some(b'\'')
                {
                    (String::new(), cur.read_string().unwrap_or_default())
                } else {
                    let ty = cur.read_ident().unwrap_or_default();
                    let name = cur.read_string().unwrap_or_default();
                    (ty, name)
                };
                cur.skip_ws();
                if cur.peek() == Some(b'(') {
                    cur.skip_balanced(b'(', b')');
                }
                let path = if parent_path.is_empty() {
                    format!("/{prim_name}")
                } else {
                    format!("{parent_path}/{prim_name}")
                };
                if cur.consume(b'{') {
                    if prim_type == "Mesh" {
                        let mut mesh = UsdMeshPrim {
                            path: path.clone(),
                            attrs: HashMap::new(),
                        };
                        parse_mesh_body(cur, &path, &mut mesh, stage);
                        stage.meshes.push(mesh);
                    } else {
                        parse_prim_list(cur, &path, stage);
                    }
                    cur.consume(b'}');
                }
            } else {
                // Skip unknown top-level / non-Mesh statements cleanly.
                skip_statement(cur);
            }
        }
    }

    fn skip_statement(cur: &mut Cursor<'_>) {
        while !cur.eof() {
            cur.skip_ws();
            match cur.peek() {
                None | Some(b'}') => return,
                Some(b';') => {
                    cur.pos += 1;
                    return;
                }
                Some(b'{') => {
                    cur.skip_balanced(b'{', b'}');
                    return;
                }
                Some(b'(') => cur.skip_balanced(b'(', b')'),
                Some(b'[') => cur.skip_balanced(b'[', b']'),
                Some(b'<') => cur.skip_balanced(b'<', b'>'),
                Some(b'"' | b'\'') => {
                    let _ = cur.read_string();
                }
                Some(b'=') => {
                    cur.pos += 1;
                    cur.skip_value();
                    if cur.peek() == Some(b'(') {
                        cur.skip_balanced(b'(', b')');
                    }
                    return;
                }
                _ => {
                    if cur.read_ident().is_none() {
                        cur.pos += 1;
                    }
                }
            }
        }
    }

    fn parse_mesh_body(
        cur: &mut Cursor<'_>,
        mesh_path: &str,
        mesh: &mut UsdMeshPrim,
        stage: &mut UsdStage,
    ) {
        while !cur.eof() {
            cur.skip_ws();
            if cur.peek() == Some(b'}') {
                return;
            }
            let Some(mut first) = cur.read_ident() else {
                cur.pos += 1;
                continue;
            };
            if matches!(first.as_str(), "def" | "over" | "class") {
                cur.skip_ws();
                let (prim_type, prim_name) = if cur.peek() == Some(b'"') || cur.peek() == Some(b'\'')
                {
                    (String::new(), cur.read_string().unwrap_or_default())
                } else {
                    let ty = cur.read_ident().unwrap_or_default();
                    let name = cur.read_string().unwrap_or_default();
                    (ty, name)
                };
                cur.skip_ws();
                if cur.peek() == Some(b'(') {
                    cur.skip_balanced(b'(', b')');
                }
                let child_path = format!("{mesh_path}/{prim_name}");
                if cur.consume(b'{') {
                    if prim_type == "Mesh" {
                        let mut child = UsdMeshPrim {
                            path: child_path.clone(),
                            attrs: HashMap::new(),
                        };
                        parse_mesh_body(cur, &child_path, &mut child, stage);
                        stage.meshes.push(child);
                    } else {
                        parse_prim_list(cur, &child_path, stage);
                    }
                    cur.consume(b'}');
                }
                continue;
            }
            // Strip optional qualifiers: custom, uniform, varying, prepend, append, delete.
            while matches!(
                first.as_str(),
                "custom" | "uniform" | "varying" | "prepend" | "append" | "delete" | "add"
            ) {
                if let Some(next) = cur.read_ident() {
                    first = next;
                } else {
                    break;
                }
            }
            if first == "rel" {
                skip_statement(cur);
                continue;
            }
            // Read optional `[]` on type token.
            let mut ty = first;
            cur.skip_ws();
            if cur.src.get(cur.pos..cur.pos + 2) == Some(b"[]") {
                ty.push_str("[]");
                cur.pos += 2;
            }
            let Some(raw_name) = cur.read_ident() else {
                skip_statement(cur);
                continue;
            };
            let (attr_name, is_time_samples) =
                if let Some(base) = raw_name.strip_suffix(".timeSamples") {
                    (base.to_owned(), true)
                } else {
                    (raw_name, false)
                };

            let relevant = matches!(
                attr_name.as_str(),
                "points" | "faceVertexCounts" | "faceVertexIndices" | "normals"
            ) || attr_name.starts_with("primvars:");

            let mut interp = None;
            if cur.consume(b'=') {
                if relevant {
                    if is_time_samples {
                        let samples = cur.read_time_samples(&ty);
                        let entry = mesh.attrs.entry(attr_name.clone()).or_default();
                        entry.time_samples = samples;
                    } else if let Some(val) = cur.read_typed_value(&ty) {
                        let entry = mesh.attrs.entry(attr_name.clone()).or_default();
                        entry.default = Some(val);
                    } else {
                        cur.skip_value();
                    }
                } else {
                    cur.skip_value();
                }
            }
            if cur.peek() == Some(b'(') || {
                cur.skip_ws();
                cur.peek() == Some(b'(')
            } {
                if relevant {
                    interp = cur.read_interpolation_meta();
                } else {
                    cur.skip_balanced(b'(', b')');
                }
            }
            if let Some(i) = interp {
                mesh.attrs.entry(attr_name).or_default().interpolation = Some(i);
            }
            cur.consume(b';');
        }
    }
}

// =========================================================================
// USDC (OpenUSD Crate binary) parser
// =========================================================================
mod usdc {
    use super::*;

    const MAGIC: &[u8; 8] = b"PXR-USDC";
    const IS_ARRAY_BIT: u64 = 1 << 63;
    const IS_INLINED_BIT: u64 = 1 << 62;
    const IS_COMPRESSED_BIT: u64 = 1 << 61;
    const PAYLOAD_MASK: u64 = (1u64 << 48) - 1;

    // OpenUSD Crate TypeEnum values (pxr/usd/usd/crateDataTypes.h)
    const TY_BOOL: u8 = 1;
    const TY_INT: u8 = 3;
    const TY_HALF: u8 = 7;
    const TY_FLOAT: u8 = 8;
    const TY_DOUBLE: u8 = 9;
    const TY_STRING: u8 = 10;
    const TY_TOKEN: u8 = 11;
    const TY_VEC2D: u8 = 19;
    const TY_VEC2F: u8 = 20;
    const TY_VEC2H: u8 = 21;
    const TY_VEC3D: u8 = 23;
    const TY_VEC3F: u8 = 24;
    const TY_VEC3H: u8 = 25;
    const TY_VEC4D: u8 = 27;
    const TY_VEC4F: u8 = 28;
    const TY_VEC4H: u8 = 29;
    const TY_TIME_SAMPLES: u8 = 46;
    const TY_DOUBLE_VECTOR: u8 = 48;

    const SPEC_TYPE_ATTRIBUTE: u32 = 1;
    const SPEC_TYPE_PRIM: u32 = 6;
    const SPEC_TYPE_PSEUDO_ROOT: u32 = 7;

    fn read_u16(b: &[u8], o: usize) -> Option<u16> {
        Some(u16::from_le_bytes(b.get(o..o + 2)?.try_into().ok()?))
    }
    fn read_u32(b: &[u8], o: usize) -> Option<u32> {
        Some(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?))
    }
    fn read_i32(b: &[u8], o: usize) -> Option<i32> {
        Some(i32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?))
    }
    fn read_u64(b: &[u8], o: usize) -> Option<u64> {
        Some(u64::from_le_bytes(b.get(o..o + 8)?.try_into().ok()?))
    }
    fn read_f32(b: &[u8], o: usize) -> Option<f32> {
        Some(f32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?))
    }
    fn read_f64(b: &[u8], o: usize) -> Option<f64> {
        Some(f64::from_le_bytes(b.get(o..o + 8)?.try_into().ok()?))
    }

    fn f16_to_f32(bits: u16) -> f32 {
        let sign = ((bits >> 15) as u32) << 31;
        let exp = ((bits >> 10) & 0x1f) as u32;
        let frac = (bits & 0x03ff) as u32;
        if exp == 0 {
            if frac == 0 {
                f32::from_bits(sign)
            } else {
                let mut f = frac;
                let mut e = 127 - 14;
                while (f & 0x0400) == 0 {
                    f <<= 1;
                    e -= 1;
                }
                f &= 0x03ff;
                f32::from_bits(sign | (e << 23) | (f << 13))
            }
        } else if exp == 31 {
            f32::from_bits(sign | (0xff << 23) | (frac << 13))
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
        }
    }

    /// Pure-Rust LZ4 block decompression (used by OpenUSD TfFastCompression).
    fn lz4_decompress_block(src: &[u8], expected_len: usize) -> std::result::Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(expected_len);
        let mut ip = 0usize;
        while ip < src.len() {
            let token = src[ip];
            ip += 1;
            let mut lit_len = (token >> 4) as usize;
            if lit_len == 15 {
                loop {
                    let b = *src.get(ip).ok_or("truncated LZ4 literal length")? as usize;
                    ip += 1;
                    lit_len += b;
                    if b != 255 {
                        break;
                    }
                }
            }
            let lit_end = ip.checked_add(lit_len).ok_or("LZ4 literal overflow")?;
            let lits = src.get(ip..lit_end).ok_or("truncated LZ4 literals")?;
            out.extend_from_slice(lits);
            ip = lit_end;
            if ip >= src.len() {
                break;
            }
            let offset = read_u16(src, ip).ok_or("truncated LZ4 match offset")? as usize;
            ip += 2;
            if offset == 0 || offset > out.len() {
                return Err(format!("invalid LZ4 match offset {offset}"));
            }
            let mut match_len = (token & 0x0f) as usize + 4;
            if (token & 0x0f) == 15 {
                loop {
                    let b = *src.get(ip).ok_or("truncated LZ4 match length")? as usize;
                    ip += 1;
                    match_len += b;
                    if b != 255 {
                        break;
                    }
                }
            }
            let start_pos = out.len() - offset;
            for match_pos in start_pos..start_pos + match_len {
                let byte = out[match_pos];
                out.push(byte);
            }
        }
        Ok(out)
    }

    /// OpenUSD `TfFastCompression::DecompressFromBuffer`: supports both single-chunk
    /// (first byte == 0) and multi-chunk (first byte == chunk_count) framing.
    fn usd_decompress(src: &[u8], uncompressed_size: usize) -> std::result::Result<Vec<u8>, String> {
        if src.is_empty() {
            return Ok(Vec::new());
        }
        let n_chunks = src[0] as usize;
        if n_chunks == 0 {
            return lz4_decompress_block(&src[1..], uncompressed_size);
        }
        let mut out = Vec::with_capacity(uncompressed_size);
        let mut pos = 1usize;
        for _ in 0..n_chunks {
            let chunk_size = read_i32(src, pos).ok_or("truncated USD compressed chunk size")? as usize;
            pos += 4;
            let chunk = src
                .get(pos..pos + chunk_size)
                .ok_or("truncated USD compressed chunk")?;
            pos += chunk_size;
            let remaining = uncompressed_size.saturating_sub(out.len());
            let decoded = lz4_decompress_block(chunk, remaining)?;
            out.extend_from_slice(&decoded);
        }
        Ok(out)
    }

    /// Decode OpenUSD `Usd_IntegerCompression::DecompressFromBuffer` for 32-bit ints.
    fn decode_ints_i32(
        compressed: &[u8],
        num_ints: usize,
    ) -> std::result::Result<Vec<i32>, String> {
        if num_ints == 0 {
            return Ok(Vec::new());
        }
        let encoded_size = 4 + num_ints.div_ceil(4) + num_ints * 4;
        let raw = usd_decompress(compressed, encoded_size)?;
        let common = read_i32(&raw, 0).ok_or("truncated int compression header")?;
        let code_bytes = num_ints.div_ceil(4);
        let codes = raw
            .get(4..4 + code_bytes)
            .ok_or("truncated int compression codes")?;
        let mut vpos = 4 + code_bytes;
        let mut out = Vec::with_capacity(num_ints);
        let mut prev = 0i32;
        for i in 0..num_ints {
            let code = (codes[i / 4] >> ((i % 4) * 2)) & 0x03;
            let delta = match code {
                0 => common,
                1 => {
                    let b = *raw.get(vpos).ok_or("truncated i8 delta")? as i8;
                    vpos += 1;
                    i32::from(b)
                }
                2 => {
                    let v = read_u16(&raw, vpos).ok_or("truncated i16 delta")? as i16;
                    vpos += 2;
                    i32::from(v)
                }
                _ => {
                    let v = read_i32(&raw, vpos).ok_or("truncated i32 delta")?;
                    vpos += 4;
                    v
                }
            };
            prev = prev.wrapping_add(delta);
            out.push(prev);
        }
        Ok(out)
    }

    fn decode_ints_u32(
        compressed: &[u8],
        num_ints: usize,
    ) -> std::result::Result<Vec<u32>, String> {
        Ok(decode_ints_i32(compressed, num_ints)?
            .into_iter()
            .map(|v| v as u32)
            .collect())
    }

    fn decode_compressed_ints_u32(
        data: &[u8],
        pos: &mut usize,
        num_ints: usize,
    ) -> std::result::Result<Vec<u32>, String> {
        let comp_size = read_u64(data, *pos).ok_or("truncated compressed int size")? as usize;
        *pos += 8;
        let slice = data
            .get(*pos..*pos + comp_size)
            .ok_or("truncated compressed int payload")?;
        *pos += comp_size;
        decode_ints_u32(slice, num_ints)
    }

    fn decode_compressed_ints_i32(
        data: &[u8],
        pos: &mut usize,
        num_ints: usize,
    ) -> std::result::Result<Vec<i32>, String> {
        let comp_size = read_u64(data, *pos).ok_or("truncated compressed int size")? as usize;
        *pos += 8;
        let slice = data
            .get(*pos..*pos + comp_size)
            .ok_or("truncated compressed int payload")?;
        *pos += comp_size;
        decode_ints_i32(slice, num_ints)
    }

    fn decode_compressed_floats(
        data: &[u8],
        pos: &mut usize,
        count: usize,
    ) -> std::result::Result<Vec<f32>, String> {
        let code = *data.get(*pos).ok_or("truncated float compression code")?;
        *pos += 1;
        match code {
            b'i' => {
                // Compressed as signed 32-bit integers.
                let ints = decode_compressed_ints_i32(data, pos, count)?;
                Ok(ints.into_iter().map(|v| v as f32).collect())
            }
            b't' => {
                // Lookup table + compressed indices.
                let lut_len = read_u32(data, *pos).ok_or("truncated float LUT length")? as usize;
                *pos += 4;
                let mut lut = Vec::with_capacity(lut_len);
                for _ in 0..lut_len {
                    lut.push(read_f32(data, *pos).ok_or("truncated float LUT")?);
                    *pos += 4;
                }
                let indices = decode_compressed_ints_u32(data, pos, count)?;
                indices
                    .into_iter()
                    .map(|idx| lut.get(idx as usize).copied().ok_or_else(|| "float LUT OOB".to_owned()))
                    .collect()
            }
            _ => Err(format!("unsupported USDC float compression code '{code}'")),
        }
    }

    fn decode_compressed_doubles(
        data: &[u8],
        pos: &mut usize,
        count: usize,
    ) -> std::result::Result<Vec<f64>, String> {
        let code = *data.get(*pos).ok_or("truncated double compression code")?;
        *pos += 1;
        match code {
            b'i' => {
                let ints = decode_compressed_ints_i32(data, pos, count)?;
                Ok(ints.into_iter().map(f64::from).collect())
            }
            b't' => {
                let lut_len = read_u32(data, *pos).ok_or("truncated double LUT length")? as usize;
                *pos += 4;
                let mut lut = Vec::with_capacity(lut_len);
                for _ in 0..lut_len {
                    lut.push(read_f64(data, *pos).ok_or("truncated double LUT")?);
                    *pos += 8;
                }
                let indices = decode_compressed_ints_u32(data, pos, count)?;
                indices
                    .into_iter()
                    .map(|idx| lut.get(idx as usize).copied().ok_or_else(|| "double LUT OOB".to_owned()))
                    .collect()
            }
            _ => Err(format!("unsupported USDC double compression code '{code}'")),
        }
    }

    fn decode_compressed_halves(
        data: &[u8],
        pos: &mut usize,
        count: usize,
    ) -> std::result::Result<Vec<f32>, String> {
        let code = *data.get(*pos).ok_or("truncated half compression code")?;
        *pos += 1;
        match code {
            b'i' => {
                let ints = decode_compressed_ints_i32(data, pos, count)?;
                Ok(ints.into_iter().map(|v| v as f32).collect())
            }
            b't' => {
                let lut_len = read_u32(data, *pos).ok_or("truncated half LUT length")? as usize;
                *pos += 4;
                let mut lut = Vec::with_capacity(lut_len);
                for _ in 0..lut_len {
                    lut.push(f16_to_f32(read_u16(data, *pos).ok_or("truncated half LUT")?));
                    *pos += 2;
                }
                let indices = decode_compressed_ints_u32(data, pos, count)?;
                indices
                    .into_iter()
                    .map(|idx| lut.get(idx as usize).copied().ok_or_else(|| "half LUT OOB".to_owned()))
                    .collect()
            }
            _ => Err(format!("unsupported USDC half compression code '{code}'")),
        }
    }

    struct Crate<'a> {
        data: &'a [u8],
        minor_version: u8,
        tokens: Vec<String>,
        strings: Vec<u32>,
        fields: Vec<(u32, u64)>,
        fieldsets: Vec<u32>,
    }

    impl<'a> Crate<'a> {
        fn token(&self, idx: u32) -> Option<&str> {
            self.tokens.get(idx as usize).map(String::as_str)
        }

        fn string(&self, idx: u32) -> Option<&str> {
            let tok = *self.strings.get(idx as usize)?;
            self.token(tok)
        }

        fn read_fieldset(&self, start: usize) -> Vec<(&str, u64)> {
            let mut out = Vec::new();
            let mut i = start;
            while let Some(&fi) = self.fieldsets.get(i) {
                if fi == u32::MAX {
                    break;
                }
                if let Some(&(tok, rep)) = self.fields.get(fi as usize)
                    && let Some(name) = self.token(tok)
                {
                    out.push((name, rep));
                }
                i += 1;
            }
            out
        }

        fn read_token_or_string(&self, rep: u64) -> Option<String> {
            let ty = ((rep >> 48) & 0xff) as u8;
            let inlined = (rep & IS_INLINED_BIT) != 0;
            let payload = rep & PAYLOAD_MASK;
            match ty {
                TY_TOKEN if inlined => self.token(payload as u32).map(ToOwned::to_owned),
                TY_STRING if inlined => self.string(payload as u32).map(ToOwned::to_owned),
                _ => None,
            }
        }

        fn read_value(&self, rep: u64, type_hint: Option<&str>) -> std::result::Result<Option<UsdValue>, String> {
            let is_array = (rep & IS_ARRAY_BIT) != 0;
            let is_inlined = (rep & IS_INLINED_BIT) != 0;
            let is_compressed = (rep & IS_COMPRESSED_BIT) != 0;
            let ty = ((rep >> 48) & 0xff) as u8;
            let payload = rep & PAYLOAD_MASK;

            if is_inlined {
                return Ok(match ty {
                    TY_BOOL => Some(UsdValue::Bool(vec![(payload & 1) != 0])),
                    TY_INT => Some(UsdValue::Int(vec![payload as i32])),
                    TY_FLOAT => Some(UsdValue::Float(vec![f32::from_bits(payload as u32)])),
                    TY_HALF => Some(UsdValue::Float(vec![f16_to_f32(payload as u16)])),
                    TY_VEC2F => {
                        let a = (payload as u8) as i8 as f32;
                        let b = ((payload >> 8) as u8) as i8 as f32;
                        Some(if type_hint.is_some_and(|h| h.starts_with("texCoord")) {
                            UsdValue::TexCoord2(vec![[a, b]])
                        } else {
                            UsdValue::Vec2(vec![[a, b]])
                        })
                    }
                    TY_VEC3F => {
                        let a = (payload as u8) as i8 as f32;
                        let b = ((payload >> 8) as u8) as i8 as f32;
                        let c = ((payload >> 16) as u8) as i8 as f32;
                        Some(if type_hint.is_some_and(|h| h.starts_with("color3")) {
                            UsdValue::Color3(vec![[a, b, c]])
                        } else {
                            UsdValue::Vec3(vec![[a, b, c]])
                        })
                    }
                    TY_VEC4F => {
                        let a = (payload as u8) as i8 as f32;
                        let b = ((payload >> 8) as u8) as i8 as f32;
                        let c = ((payload >> 16) as u8) as i8 as f32;
                        let d = ((payload >> 24) as u8) as i8 as f32;
                        Some(if type_hint.is_some_and(|h| h.starts_with("color4")) {
                            UsdValue::Color4(vec![[a, b, c, d]])
                        } else {
                            UsdValue::Vec4(vec![[a, b, c, d]])
                        })
                    }
                    _ => None,
                });
            }

            let mut pos = payload as usize;
            if !is_array {
                return Ok(match ty {
                    TY_DOUBLE => Some(UsdValue::Float(vec![
                        read_f64(self.data, pos).ok_or("truncated double")? as f32,
                    ])),
                    TY_VEC2F => {
                        let v = [
                            read_f32(self.data, pos).ok_or("truncated vec2f")?,
                            read_f32(self.data, pos + 4).ok_or("truncated vec2f")?,
                        ];
                        Some(if type_hint.is_some_and(|h| h.starts_with("texCoord")) {
                            UsdValue::TexCoord2(vec![v])
                        } else {
                            UsdValue::Vec2(vec![v])
                        })
                    }
                    TY_VEC3F => {
                        let v = [
                            read_f32(self.data, pos).ok_or("truncated vec3f")?,
                            read_f32(self.data, pos + 4).ok_or("truncated vec3f")?,
                            read_f32(self.data, pos + 8).ok_or("truncated vec3f")?,
                        ];
                        Some(if type_hint.is_some_and(|h| h.starts_with("color3")) {
                            UsdValue::Color3(vec![v])
                        } else {
                            UsdValue::Vec3(vec![v])
                        })
                    }
                    TY_VEC4F => {
                        let v = [
                            read_f32(self.data, pos).ok_or("truncated vec4f")?,
                            read_f32(self.data, pos + 4).ok_or("truncated vec4f")?,
                            read_f32(self.data, pos + 8).ok_or("truncated vec4f")?,
                            read_f32(self.data, pos + 12).ok_or("truncated vec4f")?,
                        ];
                        Some(if type_hint.is_some_and(|h| h.starts_with("color4")) {
                            UsdValue::Color4(vec![v])
                        } else {
                            UsdValue::Vec4(vec![v])
                        })
                    }
                    _ => None,
                });
            }

            // Array payload: length prefix (u64 for Crate >= 0.7, u32 for < 0.7).
            let count = if self.minor_version >= 7 {
                let n = read_u64(self.data, pos).ok_or("truncated array count")? as usize;
                pos += 8;
                n
            } else {
                let n = read_u32(self.data, pos).ok_or("truncated array count")? as usize;
                pos += 4;
                n
            };

            match ty {
                TY_BOOL => {
                    let bytes = self.data.get(pos..pos + count).ok_or("truncated bool[]")?;
                    Ok(Some(UsdValue::Bool(bytes.iter().map(|&b| b != 0).collect())))
                }
                TY_INT => {
                    let ints = if is_compressed {
                        decode_compressed_ints_i32(self.data, &mut pos, count)?
                    } else {
                        let mut v = Vec::with_capacity(count);
                        for i in 0..count {
                            v.push(read_i32(self.data, pos + i * 4).ok_or("truncated int[]")?);
                        }
                        v
                    };
                    Ok(Some(UsdValue::Int(ints)))
                }
                TY_FLOAT => {
                    let vals = if is_compressed {
                        decode_compressed_floats(self.data, &mut pos, count)?
                    } else {
                        let mut v = Vec::with_capacity(count);
                        for i in 0..count {
                            v.push(read_f32(self.data, pos + i * 4).ok_or("truncated float[]")?);
                        }
                        v
                    };
                    Ok(Some(UsdValue::Float(vals)))
                }
                TY_DOUBLE => {
                    let vals = if is_compressed {
                        decode_compressed_doubles(self.data, &mut pos, count)?
                            .into_iter()
                            .map(|d| d as f32)
                            .collect()
                    } else {
                        let mut v = Vec::with_capacity(count);
                        for i in 0..count {
                            v.push(read_f64(self.data, pos + i * 8).ok_or("truncated double[]")? as f32);
                        }
                        v
                    };
                    Ok(Some(UsdValue::Float(vals)))
                }
                TY_HALF => {
                    let vals = if is_compressed {
                        decode_compressed_halves(self.data, &mut pos, count)?
                    } else {
                        let mut v = Vec::with_capacity(count);
                        for i in 0..count {
                            v.push(f16_to_f32(
                                read_u16(self.data, pos + i * 2).ok_or("truncated half[]")?,
                            ));
                        }
                        v
                    };
                    Ok(Some(UsdValue::Float(vals)))
                }
                TY_VEC2F | TY_VEC2D | TY_VEC2H => {
                    let mut v = Vec::with_capacity(count);
                    for i in 0..count {
                        let pair = match ty {
                            TY_VEC2F => [
                                read_f32(self.data, pos + i * 8).ok_or("truncated vec2f[]")?,
                                read_f32(self.data, pos + i * 8 + 4).ok_or("truncated vec2f[]")?,
                            ],
                            TY_VEC2D => [
                                read_f64(self.data, pos + i * 16).ok_or("truncated vec2d[]")? as f32,
                                read_f64(self.data, pos + i * 16 + 8).ok_or("truncated vec2d[]")? as f32,
                            ],
                            _ => [
                                f16_to_f32(read_u16(self.data, pos + i * 4).ok_or("truncated vec2h[]")?),
                                f16_to_f32(read_u16(self.data, pos + i * 4 + 2).ok_or("truncated vec2h[]")?),
                            ],
                        };
                        v.push(pair);
                    }
                    Ok(Some(if type_hint.is_some_and(|h| h.starts_with("texCoord")) {
                        UsdValue::TexCoord2(v)
                    } else {
                        UsdValue::Vec2(v)
                    }))
                }
                TY_VEC3F | TY_VEC3D | TY_VEC3H => {
                    let mut v = Vec::with_capacity(count);
                    for i in 0..count {
                        let triple = match ty {
                            TY_VEC3F => [
                                read_f32(self.data, pos + i * 12).ok_or("truncated vec3f[]")?,
                                read_f32(self.data, pos + i * 12 + 4).ok_or("truncated vec3f[]")?,
                                read_f32(self.data, pos + i * 12 + 8).ok_or("truncated vec3f[]")?,
                            ],
                            TY_VEC3D => [
                                read_f64(self.data, pos + i * 24).ok_or("truncated vec3d[]")? as f32,
                                read_f64(self.data, pos + i * 24 + 8).ok_or("truncated vec3d[]")? as f32,
                                read_f64(self.data, pos + i * 24 + 16).ok_or("truncated vec3d[]")? as f32,
                            ],
                            _ => [
                                f16_to_f32(read_u16(self.data, pos + i * 6).ok_or("truncated vec3h[]")?),
                                f16_to_f32(read_u16(self.data, pos + i * 6 + 2).ok_or("truncated vec3h[]")?),
                                f16_to_f32(read_u16(self.data, pos + i * 6 + 4).ok_or("truncated vec3h[]")?),
                            ],
                        };
                        v.push(triple);
                    }
                    Ok(Some(if type_hint.is_some_and(|h| h.starts_with("color3")) {
                        UsdValue::Color3(v)
                    } else {
                        UsdValue::Vec3(v)
                    }))
                }
                TY_VEC4F | TY_VEC4D | TY_VEC4H => {
                    let mut v = Vec::with_capacity(count);
                    for i in 0..count {
                        let quad = match ty {
                            TY_VEC4F => [
                                read_f32(self.data, pos + i * 16).ok_or("truncated vec4f[]")?,
                                read_f32(self.data, pos + i * 16 + 4).ok_or("truncated vec4f[]")?,
                                read_f32(self.data, pos + i * 16 + 8).ok_or("truncated vec4f[]")?,
                                read_f32(self.data, pos + i * 16 + 12).ok_or("truncated vec4f[]")?,
                            ],
                            TY_VEC4D => [
                                read_f64(self.data, pos + i * 32).ok_or("truncated vec4d[]")? as f32,
                                read_f64(self.data, pos + i * 32 + 8).ok_or("truncated vec4d[]")? as f32,
                                read_f64(self.data, pos + i * 32 + 16).ok_or("truncated vec4d[]")? as f32,
                                read_f64(self.data, pos + i * 32 + 24).ok_or("truncated vec4d[]")? as f32,
                            ],
                            _ => [
                                f16_to_f32(read_u16(self.data, pos + i * 8).ok_or("truncated vec4h[]")?),
                                f16_to_f32(read_u16(self.data, pos + i * 8 + 2).ok_or("truncated vec4h[]")?),
                                f16_to_f32(read_u16(self.data, pos + i * 8 + 4).ok_or("truncated vec4h[]")?),
                                f16_to_f32(read_u16(self.data, pos + i * 8 + 6).ok_or("truncated vec4h[]")?),
                            ],
                        };
                        v.push(quad);
                    }
                    Ok(Some(if type_hint.is_some_and(|h| h.starts_with("color4")) {
                        UsdValue::Color4(v)
                    } else {
                        UsdValue::Vec4(v)
                    }))
                }
                _ => Ok(None),
            }
        }

        fn read_time_samples(
            &self,
            rep: u64,
            type_hint: Option<&str>,
        ) -> std::result::Result<Vec<(f64, UsdValue)>, String> {
            let ty = ((rep >> 48) & 0xff) as u8;
            if ty != TY_TIME_SAMPLES {
                return Ok(Vec::new());
            }
            let base = (rep & PAYLOAD_MASK) as usize;
            let times_rel = read_i64(self.data, base).ok_or("truncated TimeSamples times offset")?;
            let times_pos = base
                .checked_add_signed(times_rel as isize)
                .ok_or("invalid TimeSamples times offset")?;
            let times_rep = read_u64(self.data, times_pos).ok_or("truncated times ValueRep")?;
            let times = self.read_doubles_from_rep(times_rep)?;
            let vals_rel_pos = times_pos + 8;
            let vals_rel =
                read_i64(self.data, vals_rel_pos).ok_or("truncated TimeSamples vals offset")?;
            let vals_pos = vals_rel_pos
                .checked_add_signed(vals_rel as isize)
                .ok_or("invalid TimeSamples vals offset")?;
            let n_vals = read_u64(self.data, vals_pos)
                .ok_or("truncated TimeSamples value count")? as usize;
            let count = times.len().min(n_vals);
            let mut out = Vec::with_capacity(count);
            for (i, &t) in times.iter().enumerate().take(count) {
                let vrep = read_u64(self.data, vals_pos + 8 + i * 8)
                    .ok_or("truncated TimeSamples ValueRep")?;
                if let Some(val) = self.read_value(vrep, type_hint)? {
                    out.push((t, val));
                }
            }
            out.sort_by(|a, b| a.0.total_cmp(&b.0));
            Ok(out)
        }

        fn read_doubles_from_rep(&self, rep: u64) -> std::result::Result<Vec<f64>, String> {
            let is_compressed = (rep & IS_COMPRESSED_BIT) != 0;
            let ty = ((rep >> 48) & 0xff) as u8;
            let mut pos = (rep & PAYLOAD_MASK) as usize;
            let count = if self.minor_version >= 7 {
                let n = read_u64(self.data, pos).ok_or("truncated times count")? as usize;
                pos += 8;
                n
            } else {
                let n = read_u32(self.data, pos).ok_or("truncated times count")? as usize;
                pos += 4;
                n
            };
            if ty != TY_DOUBLE && ty != TY_DOUBLE_VECTOR {
                return Err(format!("unexpected TimeSamples times type {ty}"));
            }
            if is_compressed {
                decode_compressed_doubles(self.data, &mut pos, count)
            } else {
                let mut out = Vec::with_capacity(count);
                for i in 0..count {
                    out.push(read_f64(self.data, pos + i * 8).ok_or("truncated times double[]")?);
                }
                Ok(out)
            }
        }
    }

    fn read_i64(b: &[u8], o: usize) -> Option<i64> {
        Some(i64::from_le_bytes(b.get(o..o + 8)?.try_into().ok()?))
    }

    pub(super) fn parse_usdc(data: &[u8]) -> std::result::Result<UsdStage, String> {
        if data.len() < 88 || &data[0..8] != MAGIC {
            return Err("invalid USDC header".to_owned());
        }
        let minor = data[9];
        let toc_offset = read_u64(data, 16).ok_or("truncated USDC TOC offset")? as usize;
        let num_sections = read_u64(data, toc_offset).ok_or("truncated USDC TOC")? as usize;
        let mut sections: HashMap<String, (usize, usize)> = HashMap::new();
        for i in 0..num_sections {
            let off = toc_offset + 8 + i * 32;
            let name_bytes = data.get(off..off + 16).ok_or("truncated TOC section")?;
            let end = name_bytes.iter().position(|&b| b == 0).unwrap_or(16);
            let name = String::from_utf8_lossy(&name_bytes[..end]).into_owned();
            let start = read_u64(data, off + 16).ok_or("truncated section start")? as usize;
            let size = read_u64(data, off + 24).ok_or("truncated section size")? as usize;
            sections.insert(name, (start, size));
        }

        // 1. TOKENS
        let (tok_start, _) = *sections.get("TOKENS").ok_or("USDC missing TOKENS section")?;
        let num_tokens = read_u64(data, tok_start).ok_or("truncated TOKENS count")? as usize;
        let tok_uncomp = read_u64(data, tok_start + 8).ok_or("truncated TOKENS uncomp")? as usize;
        let tok_comp = read_u64(data, tok_start + 16).ok_or("truncated TOKENS comp")? as usize;
        let tok_raw = usd_decompress(
            data.get(tok_start + 24..tok_start + 24 + tok_comp)
                .ok_or("truncated TOKENS payload")?,
            tok_uncomp,
        )?;
        let mut tokens = Vec::with_capacity(num_tokens);
        for part in tok_raw.split(|&b| b == 0).take(num_tokens) {
            tokens.push(String::from_utf8_lossy(part).into_owned());
        }

        // 2. STRINGS
        let mut strings = Vec::new();
        if let Some(&(str_start, _)) = sections.get("STRINGS") {
            let num_strings = read_u64(data, str_start).ok_or("truncated STRINGS")? as usize;
            strings.reserve(num_strings);
            for i in 0..num_strings {
                strings.push(read_u32(data, str_start + 8 + i * 4).ok_or("truncated STRINGS")?);
            }
        }

        // 3. FIELDS
        let (fld_start, _) = *sections.get("FIELDS").ok_or("USDC missing FIELDS section")?;
        let mut fpos = fld_start;
        let num_fields = read_u64(data, fpos).ok_or("truncated FIELDS count")? as usize;
        fpos += 8;
        let field_tokens = decode_compressed_ints_u32(data, &mut fpos, num_fields)?;
        let reps_comp_size = read_u64(data, fpos).ok_or("truncated FIELD reps size")? as usize;
        fpos += 8;
        let reps_raw = usd_decompress(
            data.get(fpos..fpos + reps_comp_size)
                .ok_or("truncated FIELD reps payload")?,
            num_fields * 8,
        )?;
        let mut fields = Vec::with_capacity(num_fields);
        for (i, &tok) in field_tokens.iter().enumerate().take(num_fields) {
            let rep = read_u64(&reps_raw, i * 8).ok_or("truncated FIELD rep")?;
            fields.push((tok, rep));
        }

        // 4. FIELDSETS
        let (fs_start, _) = *sections.get("FIELDSETS").ok_or("USDC missing FIELDSETS")?;
        let mut fspos = fs_start;
        let num_fs = read_u64(data, fspos).ok_or("truncated FIELDSETS count")? as usize;
        fspos += 8;
        let fieldsets = decode_compressed_ints_u32(data, &mut fspos, num_fs)?;

        // 5. PATHS (compressed tree)
        let (p_start, _) = *sections.get("PATHS").ok_or("USDC missing PATHS section")?;
        let mut ppos = p_start;
        let num_paths = read_u64(data, ppos).ok_or("truncated PATHS count")? as usize;
        ppos += 8;
        let num_encoded_paths = read_u64(data, ppos).ok_or("truncated PATHS encoded count")? as usize;
        ppos += 8;
        let path_indexes = decode_compressed_ints_u32(data, &mut ppos, num_encoded_paths)?;
        let elem_tokens = decode_compressed_ints_i32(data, &mut ppos, num_encoded_paths)?;
        let jumps = decode_compressed_ints_i32(data, &mut ppos, num_encoded_paths)?;

        let mut paths = vec![String::new(); num_paths];
        if num_encoded_paths > 0 {
            // Reconstruct the path tree iteratively using an explicit stack.
            let mut stack: Vec<(usize, String)> = vec![(0, String::new())];
            while let Some((idx, parent)) = stack.pop() {
                if idx >= num_encoded_paths {
                    continue;
                }
                let p_idx = path_indexes[idx] as usize;
                let etok = elem_tokens[idx];
                let is_prop = etok < 0;
                let tok_idx = etok.unsigned_abs();
                let elem = tokens.get(tok_idx as usize).map(String::as_str).unwrap_or("");
                let full = if idx == 0 {
                    "/".to_owned()
                } else if is_prop {
                    if parent == "/" {
                        format!("/.{elem}")
                    } else {
                        format!("{parent}.{elem}")
                    }
                } else if parent == "/" {
                    format!("/{elem}")
                } else {
                    format!("{parent}/{elem}")
                };
                if p_idx < paths.len() {
                    paths[p_idx] = full.clone();
                }
                let jump = jumps[idx];
                // jump == -1: child only (idx + 1)
                // jump == 0: sibling only (idx + 1)
                // jump > 0: both child (idx + 1) and sibling (idx + jump)
                // jump == -2: neither
                if jump == -1 {
                    stack.push((idx + 1, full));
                } else if jump == 0 {
                    stack.push((idx + 1, parent));
                } else if jump > 0 {
                    stack.push((idx + jump as usize, parent));
                    stack.push((idx + 1, full));
                }
            }
        }

        // 6. SPECS
        let (sp_start, _) = *sections.get("SPECS").ok_or("USDC missing SPECS section")?;
        let mut sppos = sp_start;
        let num_specs = read_u64(data, sppos).ok_or("truncated SPECS count")? as usize;
        sppos += 8;
        let spec_paths = decode_compressed_ints_u32(data, &mut sppos, num_specs)?;
        let spec_fieldsets = decode_compressed_ints_u32(data, &mut sppos, num_specs)?;
        let spec_types = decode_compressed_ints_u32(data, &mut sppos, num_specs)?;

        let crate_file = Crate {
            data,
            minor_version: minor,
            tokens,
            strings,
            fields,
            fieldsets,
        };

        let mut stage = UsdStage::default();
        let mut mesh_map: BTreeMap<String, UsdMeshPrim> = BTreeMap::new();

        // First pass: find PseudoRoot metadata (upAxis) and Mesh prim paths.
        for i in 0..num_specs {
            let p_idx = spec_paths[i] as usize;
            let Some(path) = paths.get(p_idx) else {
                continue;
            };
            let fs_idx = spec_fieldsets[i] as usize;
            let s_ty = spec_types[i];
            if s_ty == SPEC_TYPE_PSEUDO_ROOT {
                for (fname, rep) in crate_file.read_fieldset(fs_idx) {
                    if fname == "upAxis" {
                        stage.up_axis = crate_file.read_token_or_string(rep);
                    }
                }
            } else if s_ty == SPEC_TYPE_PRIM {
                let mut is_mesh = false;
                for (fname, rep) in crate_file.read_fieldset(fs_idx) {
                    if fname == "typeName"
                        && crate_file.read_token_or_string(rep).as_deref() == Some("Mesh")
                    {
                        is_mesh = true;
                        break;
                    }
                }
                if is_mesh {
                    mesh_map.insert(
                        path.clone(),
                        UsdMeshPrim {
                            path: path.clone(),
                            attrs: HashMap::new(),
                        },
                    );
                }
            }
        }

        // Second pass: populate attributes belonging to each Mesh prim.
        for i in 0..num_specs {
            if spec_types[i] != SPEC_TYPE_ATTRIBUTE {
                continue;
            }
            let p_idx = spec_paths[i] as usize;
            let Some(full_path) = paths.get(p_idx) else {
                continue;
            };
            let Some((prim_path, attr_name)) = full_path.rsplit_once('.') else {
                continue;
            };
            let Some(mesh) = mesh_map.get_mut(prim_path) else {
                continue;
            };
            let relevant = matches!(
                attr_name,
                "points" | "faceVertexCounts" | "faceVertexIndices" | "normals"
            ) || attr_name.starts_with("primvars:");
            if !relevant {
                continue;
            }
            let entries = crate_file.read_fieldset(spec_fieldsets[i] as usize);
            let mut type_name: Option<String> = None;
            let mut interp: Option<UsdInterpolation> = None;
            let mut default_rep: Option<u64> = None;
            let mut ts_rep: Option<u64> = None;
            for (fname, rep) in entries {
                match fname {
                    "typeName" => type_name = crate_file.read_token_or_string(rep),
                    "interpolation" => {
                        if let Some(s) = crate_file.read_token_or_string(rep) {
                            interp = Some(UsdInterpolation::from_str(&s));
                        }
                    }
                    "default" => default_rep = Some(rep),
                    "timeSamples" => ts_rep = Some(rep),
                    _ => {}
                }
            }
            let hint = type_name.as_deref();
            let entry = mesh.attrs.entry(attr_name.to_owned()).or_default();
            if let Some(i) = interp {
                entry.interpolation = Some(i);
            }
            if let Some(rep) = default_rep
                && let Some(val) = crate_file.read_value(rep, hint)?
            {
                entry.default = Some(val);
            }
            if let Some(rep) = ts_rep {
                let samples = crate_file.read_time_samples(rep, hint)?;
                if !samples.is_empty() {
                    entry.time_samples = samples;
                }
            }
        }

        stage.meshes = mesh_map.into_values().collect();
        Ok(stage)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOPOLOGY_CHANGING_USDA: &str = r#"#usda 1.0
(
    upAxis = "Z"
    framesPerSecond = 24
    timeCodesPerSecond = 24
)

def Xform "root"
{
    def Mesh "Sim"
    {
        int[] faceVertexCounts.timeSamples = {
            1: [3],
            2: [4],
        }
        int[] faceVertexIndices.timeSamples = {
            1: [0, 1, 2],
            2: [0, 1, 2, 3],
        }
        point3f[] points.timeSamples = {
            1: [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
            2: [(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)],
        }
        color3f[] primvars:Cd.timeSamples = {
            1: [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
            2: [(0.2, 0.4, 0.8), (0.2, 0.4, 0.8), (0.2, 0.4, 0.8), (0.2, 0.4, 0.8)],
        } (
            interpolation = "vertex"
        )
        float[] primvars:vein_glow.timeSamples = {
            1: [0.1, 0.2, 0.3],
            2: [0.9, 0.9, 0.9, 0.9],
        } (
            interpolation = "vertex"
        )
    }
}
"#;

    #[test]
    fn usda_reads_topology_changing_frames_and_custom_primvars() {
        let f1 = read_usd_mesh(TOPOLOGY_CHANGING_USDA.as_bytes(), "/root/Sim", 1.0, true, 1.0)
            .expect("frame 1");
        assert_eq!(f1.mesh.positions.len(), 3);
        assert_eq!(f1.mesh.face_offsets, vec![0, 3]);
        assert_eq!(f1.mesh.corner_verts, vec![0, 1, 2]);
        assert_eq!(f1.mesh.colors.len(), 1);
        assert_eq!(f1.mesh.colors[0].name, "Cd");
        assert_eq!(f1.mesh.colors[0].values[0], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(f1.generic_attributes.len(), 1);
        assert_eq!(f1.generic_attributes[0].name, "vein_glow");
        assert_eq!(
            f1.generic_attributes[0].values,
            AttributeValues::Float(vec![0.1, 0.2, 0.3])
        );

        let f2 = read_usd_mesh(TOPOLOGY_CHANGING_USDA.as_bytes(), "/root/Sim", 2.0, true, 1.0)
            .expect("frame 2");
        assert_eq!(f2.mesh.positions.len(), 4);
        assert_eq!(f2.mesh.face_offsets, vec![0, 4]);
        assert_eq!(f2.mesh.corner_verts, vec![0, 1, 2, 3]);
        assert_eq!(f2.mesh.colors[0].values.len(), 4);
        assert!((f2.mesh.colors[0].values[0][2] - 0.8).abs() < 1e-6);
        assert_eq!(
            f2.generic_attributes[0].values,
            AttributeValues::Float(vec![0.9, 0.9, 0.9, 0.9])
        );
    }


}