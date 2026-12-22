//! Cold-session `bulk`: typed-array mesh columns without a daemon.
//!
//! Each call validates its single object argument before touching the draft;
//! reads return the program's own copies. Polygon columns that the compact
//! document geometry only stores as triangles live in the studio record's
//! `__bulk` sidecar so a cold script round trips them exactly.

use crate::{Document, Draft, Geometry, Object, Transform};
use anyhow::{Context, Result, bail};
use psychoscript::{HostValue, TypedArray, TypedKind};
use serde_json::{Value, json};
use std::collections::HashMap;

fn invalid(message: impl Into<String>) -> anyhow::Error {
    anyhow::anyhow!("{}", message.into())
}

fn argument<'a>(name: &str, arg: Option<&'a HostValue>, keys: &[&str]) -> Result<&'a HostValue> {
    let Some(arg @ HostValue::Object(fields)) = arg else {
        bail!(invalid(format!("{name}({{...}}) takes one object argument")));
    };
    for (key, _) in fields {
        let key = key.to_string_lossy();
        if !keys.contains(&key.as_ref()) {
            bail!(invalid(format!(
                "unexpected argument '{key}'; parameters: {}",
                keys.join(", ")
            )));
        }
    }
    Ok(arg)
}

fn object_name(_name: &str, arg: &HostValue) -> Result<String> {
    match arg.get("object") {
        Some(HostValue::String(s)) if s != "" => Ok(s.to_string_lossy().into_owned()),
        _ => bail!(invalid("object: expected a mesh object name")),
    }
}

fn floats(_name: &str, key: &str, value: Option<&HostValue>) -> Result<Vec<f32>> {
    match value {
        Some(HostValue::TypedArray(array)) if array.kind() == TypedKind::F32 => Ok(array
            .with_bytes(|bytes| {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect()
            })),
        _ => bail!(invalid(format!("{key}: expected a Float32Array"))),
    }
}

fn ints(_name: &str, key: &str, value: Option<&HostValue>) -> Result<Vec<i32>> {
    match value {
        Some(HostValue::TypedArray(array))
            if matches!(array.kind(), TypedKind::I32 | TypedKind::U32) =>
        {
            Ok(array.with_bytes(|bytes| {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| i32::from_le_bytes(*b))
                    .collect()
            }))
        }
        _ => bail!(invalid(format!(
            "{key}: expected an Int32Array or Uint32Array"
        ))),
    }
}

fn present(value: Option<&HostValue>) -> bool {
    !matches!(value, None | Some(HostValue::Undefined | HostValue::Null))
}

fn string_or(_name: &str, arg: &HostValue, key: &str, default: &str) -> Result<String> {
    match arg.get(key) {
        None | Some(HostValue::Undefined) => Ok(default.to_owned()),
        Some(HostValue::String(s)) if s != "" => Ok(s.to_string_lossy().into_owned()),
        _ => bail!(invalid(format!("{key}: expected a non-empty string"))),
    }
}

fn f32_array(values: &[f32]) -> HostValue {
    HostValue::TypedArray(TypedArray::from_f32(values))
}

fn i32_array(values: &[i32]) -> HostValue {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    HostValue::TypedArray(TypedArray::new(TypedKind::I32, bytes).expect("whole elements"))
}

fn default_studio() -> Value {
    json!({
        "active": null,
        "objects": [],
        "meshes": [],
        "fonts": [],
        "materials": [],
        "worlds": [],
        "lights": [],
        "cameras": [],
        "images": [],
        "curves": [],
        "poses": {},
        "collections": [{"name": "Collection", "children": []}],
        "scene": {
            "frame_current": 1,
            "frame_start": 1,
            "frame_end": 250,
            "camera": null,
            "world": null,
            "render": {
                "engine": "CYCLES",
                "resolution_x": 1920,
                "resolution_y": 1080,
                "resolution_percentage": 100,
                "fps": 24,
                "fps_base": 1,
                "filepath": "",
                "film_transparent": false,
                "dither_intensity": 1,
                "image_settings": {"file_format": "PNG", "color_mode": "RGBA"}
            },
            "cycles": {
                "samples": 4096,
                "device": "CPU",
                "use_denoising": true,
                "max_bounces": 12,
                "use_adaptive_sampling": true,
                "adaptive_threshold": 0.01,
                "adaptive_min_samples": 0
            },
            "view_settings": {
                "view_transform": "Standard",
                "look": "None",
                "exposure": 0,
                "gamma": 1
            }
        }
    })
}

fn ensure_studio(doc: &mut Document) {
    let valid = doc
        .studio
        .get("objects")
        .is_some_and(Value::is_array)
        && doc.studio.get("scene").is_some_and(Value::is_object);
    if !valid {
        let bulk = doc.studio.get("__bulk").cloned();
        doc.studio = default_studio();
        if let Some(bulk) = bulk {
            doc.studio["__bulk"] = bulk;
        }
    }
    if !doc.studio.get("__bulk").is_some_and(Value::is_object) {
        doc.studio["__bulk"] = json!({});
    }
    if !doc.studio.get("__bulk_groups").is_some_and(Value::is_object) {
        doc.studio["__bulk_groups"] = json!({});
    }
}

fn bulk_entry<'a>(doc: &'a Document, object: &str) -> Option<&'a Value> {
    doc.studio
        .get("__bulk")
        .and_then(|bulk| bulk.get(object))
        .filter(|entry| entry.is_object() && entry.get("positions").is_some())
}

fn set_bulk_entry(doc: &mut Document, object: &str, entry: Value) {
    ensure_studio(doc);
    if let Some(bulk) = doc.studio.get_mut("__bulk").and_then(Value::as_object_mut) {
        bulk.insert(object.to_owned(), entry);
    }
}

fn mesh_index(doc: &Document, object: &str) -> Result<usize> {
    doc.meshes
        .iter()
        .position(|mesh| mesh.name == object)
        .with_context(|| invalid(format!("No object named '{object}'")))
}

fn triangle_geometry(positions: &[f32], face_vertices: &[i32], face_sizes: &[i32]) -> Result<Geometry> {
    let points = positions
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| [p[0], p[1], p[2]])
        .collect::<Vec<_>>();
    let mut indices = Vec::new();
    let mut cursor = 0usize;
    for &size in face_sizes {
        let size = usize::try_from(size)?;
        let face = &face_vertices[cursor..cursor + size];
        for corner in 1..size.saturating_sub(1) {
            indices.push([
                u32::try_from(face[0])?,
                u32::try_from(face[corner])?,
                u32::try_from(face[corner + 1])?,
            ]);
        }
        cursor += size;
    }
    Ok(Geometry {
        positions: points,
        indices,
    })
}

fn unique_object_name(doc: &Document, name: &str) -> String {
    let mut candidate = name.to_owned();
    let mut suffix = 1;
    while matches!(candidate.as_str(), "Camera" | "Light")
        || doc.meshes.iter().any(|mesh| mesh.name == candidate)
    {
        candidate = format!("{name}.{suffix:03}");
        suffix += 1;
    }
    candidate
}

fn mesh_upload(draft: &mut Draft, arg: Option<&HostValue>) -> Result<HostValue> {
    const NAME: &str = "bulk.mesh_upload";
    let arg = argument(
        NAME,
        arg,
        &[
            "object",
            "positions",
            "face_vertices",
            "face_sizes",
            "material_indices",
            "uvs",
            "uv_name",
            "colors",
            "color_domain",
            "color_name",
            "smooth",
        ],
    )?;
    let requested = object_name(NAME, arg)?;
    let positions = floats(NAME, "positions", arg.get("positions"))?;
    let face_vertices = ints(NAME, "face_vertices", arg.get("face_vertices"))?;
    let face_sizes = ints(NAME, "face_sizes", arg.get("face_sizes"))?;
    let smooth = matches!(arg.get("smooth"), Some(HostValue::Bool(true)));
    if !positions.len().is_multiple_of(3) {
        bail!(invalid("positions length must be a multiple of 3"));
    }
    if positions.iter().any(|v| !v.is_finite()) {
        bail!(invalid("positions must be finite"));
    }
    let corners: i64 = face_sizes.iter().map(|size| i64::from(*size)).sum();
    if face_sizes.iter().any(|size| *size < 3) || corners != face_vertices.len() as i64 {
        bail!(invalid(
            "face_sizes must be at least 3 each and sum to face_vertices' length"
        ));
    }
    let vertices = (positions.len() / 3) as i64;
    if face_vertices
        .iter()
        .any(|index| i64::from(*index) >= vertices || *index < 0)
    {
        bail!(invalid("face_vertices holds an index outside positions"));
    }
    let material_indices = present(arg.get("material_indices"))
        .then(|| ints(NAME, "material_indices", arg.get("material_indices")))
        .transpose()?;
    if let Some(indices) = &material_indices {
        if indices.len() != face_sizes.len() {
            bail!(invalid("material_indices requires one index per face"));
        }
        if indices.iter().any(|index| *index < 0) {
            bail!(invalid("material_indices must be non-negative"));
        }
    }
    let uvs = present(arg.get("uvs"))
        .then(|| floats(NAME, "uvs", arg.get("uvs")))
        .transpose()?;
    let uv_name = string_or(NAME, arg, "uv_name", "UVMap")?;
    if let Some(uvs) = &uvs {
        if uvs.len() != 2 * face_vertices.len() {
            bail!(invalid("uvs requires two floats per face corner"));
        }
        if uvs.iter().any(|v| !v.is_finite()) {
            bail!(invalid("uvs must be finite"));
        }
    }
    let colors = present(arg.get("colors"))
        .then(|| floats(NAME, "colors", arg.get("colors")))
        .transpose()?;
    let color_name = string_or(NAME, arg, "color_name", "Color")?;
    let color_domain = string_or(NAME, arg, "color_domain", "CORNER")?;
    if !matches!(color_domain.as_str(), "CORNER" | "POINT") {
        bail!(invalid("color_domain is CORNER or POINT"));
    }
    if let Some(colors) = &colors {
        let count = if color_domain == "POINT" {
            positions.len() / 3
        } else {
            face_vertices.len()
        };
        if colors.len() != 4 * count {
            bail!(invalid(
                "colors requires four floats per vertex (POINT) or face corner (CORNER)"
            ));
        }
        if colors.iter().any(|v| !v.is_finite()) {
            bail!(invalid("colors must be finite"));
        }
        if uvs.is_some() && color_name == uv_name {
            bail!(invalid("uv_name and color_name must differ"));
        }
        if matches!(
            color_name.as_str(),
            "position" | ".edge_verts" | ".corner_vert" | ".corner_edge" | "material_index"
        ) {
            bail!(invalid(format!(
                "colors: the mesh's attribute '{color_name}' is not a color attribute; pass another color_name"
            )));
        }
    }
    let geometry = triangle_geometry(&positions, &face_vertices, &face_sizes)?;
    let object = match draft.doc.meshes.iter().position(|mesh| mesh.name == requested) {
        Some(index) => {
            draft.doc.meshes[index].geometry = geometry;
            requested
        }
        None => {
            let object = unique_object_name(&draft.doc, &requested);
            draft.doc.meshes.push(Object {
                name: object.clone(),
                transform: Transform::default(),
                geometry,
                material: None,
            });
            object
        }
    };
    draft.doc.active = Some(object.clone());
    draft.dirty = true;
    let entry = json!({
        "positions": positions,
        "face_vertices": face_vertices,
        "face_sizes": face_sizes,
        "material_indices": material_indices.unwrap_or_else(|| vec![0; face_sizes.len()]),
        "uvs": uvs,
        "uv_name": uv_name,
        "colors": colors,
        "color_name": color_name,
        "color_domain": color_domain,
        "smooth": smooth,
    });
    set_bulk_entry(&mut draft.doc, &object, entry);
    Ok(HostValue::from_json(&json!({
        "object": object,
        "vertices": vertices,
        "polygons": face_sizes.len(),
    })))
}

fn normals_for(positions: &[f32], face_vertices: &[i32], face_sizes: &[i32]) -> Vec<f32> {
    let count = positions.len() / 3;
    let mut out = vec![[0.0f32; 3]; count];
    let mut cursor = 0usize;
    for &size in face_sizes {
        let size = usize::try_from(size).unwrap_or(0);
        if size < 3 {
            cursor += size;
            continue;
        }
        let face = &face_vertices[cursor..cursor + size];
        for corner in 1..size - 1 {
            let ids = [face[0], face[corner], face[corner + 1]];
            let p = ids.map(|id| {
                let id = id as usize;
                [
                    positions[3 * id],
                    positions[3 * id + 1],
                    positions[3 * id + 2],
                ]
            });
            let ab = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
            let ac = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
            let n = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            for id in ids {
                let id = id as usize;
                if id < count {
                    for axis in 0..3 {
                        out[id][axis] += n[axis];
                    }
                }
            }
        }
        cursor += size;
    }
    let mut flat = Vec::with_capacity(count * 3);
    for n in out {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let n = if len > 1e-12 {
            [n[0] / len, n[1] / len, n[2] / len]
        } else {
            [0.0, 0.0, 1.0]
        };
        flat.extend_from_slice(&n);
    }
    flat
}

fn mesh_read(draft: &Draft, arg: Option<&HostValue>) -> Result<HostValue> {
    const NAME: &str = "bulk.mesh_read";
    let arg = argument(NAME, arg, &["object", "evaluated", "normals"])?;
    let object = object_name(NAME, arg)?;
    let normals_enabled = !matches!(arg.get("normals"), Some(HostValue::Bool(false)));
    let evaluated_enabled = !matches!(arg.get("evaluated"), Some(HostValue::Bool(false)));
    let index = mesh_index(&draft.doc, &object)?;
    let has_modifiers = draft.doc.studio["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|record| record["name"] == object)
        .and_then(|record| record["modifiers"].as_array())
        .is_some_and(|modifiers| !modifiers.is_empty());
    let evaluated_geometry = if evaluated_enabled && has_modifiers {
        let evaluated = crate::studio::evaluated(&draft.doc)?;
        Some(
            evaluated
                .meshes
                .iter()
                .find(|mesh| mesh.name == object)
                .with_context(|| format!("missing mesh '{object}'"))?
                .geometry
                .clone(),
        )
    } else {
        None
    };
    let mesh = &draft.doc.meshes[index];
    let entry = bulk_entry(&draft.doc, &object);
    let (positions, face_vertices, face_sizes, material_indices, uvs, uv_name, colors, color_name, color_domain) =
        if let Some(geometry) = evaluated_geometry {
            let positions = geometry.positions.iter().flatten().copied().collect::<Vec<f32>>();
            let mut face_vertices = Vec::with_capacity(geometry.indices.len() * 3);
            let mut face_sizes = Vec::with_capacity(geometry.indices.len());
            for triangle in &geometry.indices {
                face_vertices.extend(triangle.iter().map(|v| *v as i32));
                face_sizes.push(3);
            }
            (
                positions,
                face_vertices,
                face_sizes,
                vec![0; geometry.indices.len()],
                None,
                "UVMap".to_owned(),
                None,
                "Color".to_owned(),
                "CORNER".to_owned(),
            )
        } else if let Some(entry) = entry {
            (
                serde_json::from_value::<Vec<f32>>(entry["positions"].clone())?,
                serde_json::from_value::<Vec<i32>>(entry["face_vertices"].clone())?,
                serde_json::from_value::<Vec<i32>>(entry["face_sizes"].clone())?,
                serde_json::from_value::<Vec<i32>>(entry["material_indices"].clone())?,
                serde_json::from_value::<Option<Vec<f32>>>(entry["uvs"].clone())?,
                entry["uv_name"].as_str().unwrap_or("UVMap").to_owned(),
                serde_json::from_value::<Option<Vec<f32>>>(entry["colors"].clone())?,
                entry["color_name"].as_str().unwrap_or("Color").to_owned(),
                entry["color_domain"].as_str().unwrap_or("CORNER").to_owned(),
            )
        } else {
            let positions = mesh.geometry.positions.iter().flatten().copied().collect::<Vec<f32>>();
            let mut face_vertices = Vec::with_capacity(mesh.geometry.indices.len() * 3);
            let mut face_sizes = Vec::with_capacity(mesh.geometry.indices.len());
            for triangle in &mesh.geometry.indices {
                face_vertices.extend(triangle.iter().map(|v| *v as i32));
                face_sizes.push(3);
            }
            (
                positions,
                face_vertices,
                face_sizes,
                vec![0; mesh.geometry.indices.len()],
                None,
                "UVMap".to_owned(),
                None,
                "Color".to_owned(),
                "CORNER".to_owned(),
            )
        };
    let mut fields: Vec<(psychoscript::HostString, HostValue)> = vec![
        ("positions".into(), f32_array(&positions)),
        ("face_vertices".into(), i32_array(&face_vertices)),
        ("face_sizes".into(), i32_array(&face_sizes)),
        ("material_indices".into(), i32_array(&material_indices)),
    ];
    if normals_enabled {
        let normals = normals_for(&positions, &face_vertices, &face_sizes);
        fields.push(("normals".into(), f32_array(&normals)));
    }
    if let Some(uvs) = uvs.filter(|uvs| uvs.len() == 2 * face_vertices.len()) {
        fields.push(("uv_name".into(), HostValue::from(uv_name.as_str())));
        fields.push(("uvs".into(), f32_array(&uvs)));
    }
    if let Some(colors) = colors {
        fields.push(("color_name".into(), HostValue::from(color_name.as_str())));
        fields.push(("color_domain".into(), HostValue::from(color_domain.as_str())));
        fields.push(("colors".into(), f32_array(&colors)));
    }
    Ok(HostValue::Object(fields))
}

type Vec3 = [f32; 3];

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn triangle_distance_squared(p: Vec3, [a, b, c]: [Vec3; 3]) -> f32 {
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    let closest = 'found: {
        if d1 <= 0. && d2 <= 0. {
            break 'found a;
        }
        let bp = sub(p, b);
        let (d3, d4) = (dot(ab, bp), dot(ac, bp));
        if d3 >= 0. && d4 <= d3 {
            break 'found b;
        }
        let along = |from: Vec3, edge: Vec3, t: f32| {
            [from[0] + edge[0] * t, from[1] + edge[1] * t, from[2] + edge[2] * t]
        };
        let vc = d1 * d4 - d3 * d2;
        if vc <= 0. && d1 >= 0. && d3 <= 0. {
            break 'found along(a, ab, d1 / (d1 - d3));
        }
        let cp = sub(p, c);
        let (d5, d6) = (dot(ab, cp), dot(ac, cp));
        if d6 >= 0. && d5 <= d6 {
            break 'found c;
        }
        let vb = d5 * d2 - d1 * d6;
        if vb <= 0. && d2 >= 0. && d6 <= 0. {
            break 'found along(a, ac, d2 / (d2 - d6));
        }
        let va = d3 * d6 - d5 * d4;
        if va <= 0. && (d4 - d3) >= 0. && (d5 - d6) >= 0. {
            break 'found along(b, sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6)));
        }
        let denom = 1. / (va + vb + vc);
        let (v, w) = (vb * denom, vc * denom);
        [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w]
    };
    let d = sub(p, closest);
    dot(d, d)
}

fn solid_angle(p: Vec3, [a, b, c]: [Vec3; 3]) -> f64 {
    let wide = |v: Vec3| v.map(f64::from);
    let (a, b, c) = (wide(sub(a, p)), wide(sub(b, p)), wide(sub(c, p)));
    let length = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let (la, lb, lc) = (length(a), length(b), length(c));
    let triple = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0]);
    let denominator = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb;
    2. * triple.atan2(denominator)
}

fn closed_manifold(triangles: &[[u32; 3]]) -> bool {
    let mut edges = HashMap::<(u32, u32), (i32, u32)>::new();
    for triangle in triangles {
        for i in 0..3 {
            let (a, b) = (triangle[i], triangle[(i + 1) % 3]);
            if a == b {
                return false;
            }
            let edge = edges.entry((a.min(b), a.max(b))).or_default();
            edge.0 += if a < b { 1 } else { -1 };
            edge.1 += 1;
        }
    }
    !triangles.is_empty()
        && edges
            .values()
            .all(|(balance, count)| *balance == 0 && *count == 2)
}

fn world_mesh(doc: &Document, object: &str) -> Result<Vec<[f32; 3]>> {
    let index = mesh_index(doc, object)?;
    let mesh = &doc.meshes[index];
    let m = mesh.transform.matrix();
    Ok(mesh
        .geometry
        .positions
        .iter()
        .map(|p| m.transform_point3(glam::Vec3::from_array(*p)).to_array())
        .collect())
}

fn measure(doc: &Document, object: &str, points: &[Vec3]) -> Result<Vec<f32>> {
    let index = mesh_index(doc, object)?;
    let mesh = &doc.meshes[index];
    if mesh.geometry.indices.is_empty() {
        bail!(invalid(format!(
            "'{object}' has no triangle to measure against"
        )));
    }
    let world = world_mesh(doc, object)?;
    let corners = |triangle: &[u32; 3]| triangle.map(|v| world[v as usize]);
    let mut ids = HashMap::<[u32; 3], u32>::new();
    let welded: Vec<[u32; 3]> = mesh
        .geometry
        .indices
        .iter()
        .map(|triangle| {
            triangle.map(|vertex| {
                let key = world[vertex as usize].map(|c| (c + 0.).to_bits());
                let next = ids.len() as u32;
                *ids.entry(key).or_insert(next)
            })
        })
        .collect();
    let closed = closed_manifold(&welded);
    let mut distances = Vec::with_capacity(points.len());
    for point in points {
        let mut nearest = f32::INFINITY;
        let mut angle = 0f64;
        for triangle in &mesh.geometry.indices {
            let corners = corners(triangle);
            nearest = nearest.min(triangle_distance_squared(*point, corners));
            angle += solid_angle(*point, corners);
        }
        let nearest = nearest.sqrt();
        let winding = angle / (4. * std::f64::consts::PI);
        if closed && winding.abs() > 0.5 && nearest > 0. {
            distances.push(-nearest);
        } else {
            distances.push(nearest);
        }
    }
    Ok(distances)
}

fn mesh_distance(draft: &Draft, arg: Option<&HostValue>) -> Result<HostValue> {
    const NAME: &str = "bulk.mesh_distance";
    let arg = argument(NAME, arg, &["object", "positions", "from", "to"])?;
    let (object, raw_positions): (String, Vec<f32>) = if present(arg.get("object")) {
        let object = object_name(NAME, arg)?;
        (object, floats(NAME, "positions", arg.get("positions"))?)
    } else {
        let from = match arg.get("from") {
            Some(HostValue::String(s)) => s.to_string_lossy().into_owned(),
            _ => bail!(invalid("from: expected a mesh object name")),
        };
        let to = match arg.get("to") {
            Some(HostValue::String(s)) => s.to_string_lossy().into_owned(),
            _ => bail!(invalid("to: expected a mesh object name")),
        };
        let points = world_mesh(&draft.doc, &from)?;
        (to, points.into_iter().flatten().collect())
    };
    let (points, remainder) = raw_positions.as_chunks::<3>();
    if !remainder.is_empty() || raw_positions.iter().any(|v| !v.is_finite()) {
        bail!(invalid("positions must contain finite XYZ triples"));
    }
    let distances = measure(&draft.doc, &object, points)?;
    Ok(HostValue::object([("distances", f32_array(&distances))]))
}

fn string_list(_name: &str, key: &str, value: Option<&HostValue>) -> Result<Vec<String>> {
    match value {
        None | Some(HostValue::Undefined | HostValue::Null) => Ok(Vec::new()),
        Some(HostValue::Array(items)) => items
            .iter()
            .map(|item| match item.as_ref().and_then(HostValue::as_str) {
                Some(text) => Ok(text.to_string()),
                None => bail!(invalid(format!("{key}: expected an array of names"))),
            })
            .collect(),
        Some(_) => bail!(invalid(format!("{key}: expected an array of names"))),
    }
}

fn vertex_groups(draft: &mut Draft, arg: Option<&HostValue>) -> Result<HostValue> {
    const NAME: &str = "bulk.vertex_groups";
    let arg = argument(NAME, arg, &["object", "groups", "mode", "remove", "clear"])?;
    let object = object_name(NAME, arg)?;
    let index = mesh_index(&draft.doc, &object)?;
    let vertices = draft.doc.meshes[index].geometry.positions.len();
    let mode_of = |value: Option<&HostValue>| -> Result<Option<i32>> {
        match value {
            None | Some(HostValue::Undefined) => Ok(None),
            Some(HostValue::String(s)) if s == "REPLACE" => Ok(Some(0)),
            Some(HostValue::String(s)) if s == "ADD" => Ok(Some(1)),
            Some(HostValue::String(s)) if s == "SUBTRACT" => Ok(Some(2)),
            _ => bail!(invalid("mode is REPLACE, ADD or SUBTRACT")),
        }
    };
    let default_mode = mode_of(arg.get("mode"))?.unwrap_or(0);
    let remove = string_list(NAME, "remove", arg.get("remove"))?;
    let clear = match arg.get("clear") {
        None | Some(HostValue::Undefined | HostValue::Null) => false,
        Some(HostValue::Bool(clear)) => *clear,
        Some(_) => bail!(invalid("clear: expected true or false")),
    };
    ensure_studio(&mut draft.doc);
    let groups = draft.doc.studio["__bulk_groups"]
        .get(&object)
        .cloned()
        .unwrap_or_else(|| json!([]));
    let mut groups: Vec<Value> = serde_json::from_value(groups)?;
    let find = |groups: &mut Vec<Value>, name: &str| -> Option<usize> {
        groups
            .iter()
            .position(|group| group["name"].as_str() == Some(name))
    };
    if clear {
        groups.clear();
    }
    for name in &remove {
        groups.retain(|group| group["name"].as_str() != Some(name));
    }
    if let Some(HostValue::Array(items)) = arg.get("groups") {
        for item in items.iter().flatten() {
            let HostValue::Object(fields) = item else {
                bail!(invalid("groups: expected an array of {name, weights | indices, mode}"));
            };
            for (key, _) in fields {
                let key = key.to_string_lossy();
                if !["name", "weights", "indices", "mode"].contains(&key.as_ref()) {
                    bail!(invalid(format!(
                        "unexpected argument '{key}'; parameters: name, weights, indices, mode"
                    )));
                }
            }
            let name = match item.get("name") {
                Some(HostValue::String(s)) if s != "" => s.to_string_lossy().into_owned(),
                _ => bail!(invalid("Every vertex group needs a name")),
            };
            let indices = if present(item.get("indices")) {
                ints(NAME, "groups.indices", item.get("indices"))?
            } else {
                Vec::new()
            };
            let weights = match item.get("weights") {
                Some(HostValue::Number(_)) if indices.is_empty() => bail!(invalid(
                    "weights: one number needs indices (an Int32Array of at least one vertex)"
                )),
                Some(HostValue::Number(n)) => vec![*n as f32; indices.len()],
                value => floats(NAME, "groups.weights", value)?,
            };
            let mode = mode_of(item.get("mode"))?.unwrap_or(default_mode);
            let slot = find(&mut groups, &name).unwrap_or_else(|| {
                groups.push(json!({"name": name.clone(), "weights": vec![0.0f32; vertices]}));
                groups.len() - 1
            });
            let mut current: Vec<f32> = serde_json::from_value(groups[slot]["weights"].clone())?;
            current.resize(vertices, 0.0);
            if indices.is_empty() {
                if weights.len() != vertices {
                    bail!(invalid("weights requires one weight per vertex"));
                }
                for (i, weight) in weights.into_iter().enumerate() {
                    apply_weight(&mut current[i], weight, mode);
                }
            } else {
                if weights.len() != indices.len() {
                    bail!(invalid("weights requires one weight per index"));
                }
                for (index, weight) in indices.into_iter().zip(weights) {
                    if index < 0 || index as usize >= vertices {
                        bail!(invalid("weights holds an index outside positions"));
                    }
                    apply_weight(&mut current[index as usize], weight, mode);
                }
            }
            groups[slot]["weights"] = json!(current);
        }
    }
    ensure_studio(&mut draft.doc);
    if let Some(map) = draft.doc.studio["__bulk_groups"].as_object_mut() {
        map.insert(object.clone(), json!(groups));
    }
    draft.dirty = true;
    let listed: Vec<Value> = groups
        .iter()
        .enumerate()
        .map(|(index, group)| {
            let weights: Vec<f32> =
                serde_json::from_value(group["weights"].clone()).unwrap_or_default();
            json!({
                "name": group["name"].as_str().unwrap_or(""),
                "index": index,
                "assigned": weights.iter().filter(|w| **w != 0.0).count(),
            })
        })
        .collect();
    Ok(HostValue::from_json(&json!({
        "object": object,
        "vertices": vertices,
        "groups": listed,
        "removed": remove,
    })))
}

fn apply_weight(current: &mut f32, weight: f32, mode: i32) {
    match mode {
        1 => *current += weight,
        2 => *current = (*current - weight).max(0.0),
        _ => *current = weight,
    }
}

fn vertex_group_weights(draft: &Draft, arg: Option<&HostValue>) -> Result<HostValue> {
    const NAME: &str = "bulk.vertex_group_weights";
    let arg = argument(NAME, arg, &["object", "groups"])?;
    let object = object_name(NAME, arg)?;
    let index = mesh_index(&draft.doc, &object)?;
    let vertices = draft.doc.meshes[index].geometry.positions.len();
    let groups = draft.doc.studio["__bulk_groups"]
        .get(&object)
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let only = match arg.get("groups") {
        Some(value) if present(Some(value)) => Some(string_list(NAME, "groups", Some(value))?),
        _ => None,
    };
    let present_names: Vec<String> = groups
        .iter()
        .filter_map(|group| group["name"].as_str().map(str::to_owned))
        .collect();
    let names = match only {
        None => present_names,
        Some(names) => {
            if let Some(name) = names.iter().find(|name| !present_names.contains(name)) {
                bail!(invalid(format!(
                    "'{object}' has no vertex group named '{name}'"
                )));
            }
            names
        }
    };
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let group = groups
            .iter()
            .find(|group| group["name"].as_str() == Some(name.as_str()))
            .context("missing vertex group")?;
        let mut weights: Vec<f32> =
            serde_json::from_value(group["weights"].clone()).unwrap_or_default();
        weights.resize(vertices, 0.0);
        out.push((name, weights));
    }
    Ok(HostValue::object([
        ("vertices", HostValue::Number(vertices as f64)),
        (
            "groups",
            HostValue::array(out.into_iter().map(|(name, weights)| {
                HostValue::object([
                    ("name", HostValue::from(name)),
                    ("weights", f32_array(&weights)),
                ])
            })),
        ),
    ]))
}

pub(crate) fn call(draft: &mut Draft, cmd: &str, arg: Option<&HostValue>) -> Result<HostValue> {
    match cmd {
        "bulk.mesh_upload" => mesh_upload(draft, arg),
        "bulk.mesh_read" => mesh_read(draft, arg),
        "bulk.mesh_distance" => mesh_distance(draft, arg),
        "bulk.vertex_groups" => vertex_groups(draft, arg),
        "bulk.vertex_group_weights" => vertex_group_weights(draft, arg),
        other => bail!("unsupported bulk operation: {other}"),
    }
}
