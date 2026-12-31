//! Native OpenUSD ASCII (.usda / .usd) scene reader and writer.
//! Supports meshes (polygons, normals, UVs, displayColor, multi-material GeomSubsets),
//! UsdPreviewSurface materials, cameras, punctual/distant lights, and Z/Y upAxis conversion.

use super::model::{
    Camera, Light, LightKind, Material, Mesh, Model, Projection, matrix, y_up_to_z_up,
};
use glam::{DMat4, Mat4};
use std::collections::HashMap;
use std::fmt::Write as _;

fn usd_ident(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for (i, ch) in name.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if i == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "Prim".into()
    } else {
        out
    }
}

/// Write a [`Model`] as a valid `#usda 1.0` OpenUSD ASCII stage (Z-up, metres).
pub fn write(model: &Model) -> Result<Vec<u8>, String> {
    let mut out = String::from(
        "#usda 1.0\n(\n    defaultPrim = \"World\"\n    metersPerUnit = 1\n    upAxis = \"Z\"\n)\n\ndef Xform \"World\"\n{\n",
    );

    // Materials under /World/Materials
    let mut mat_paths: Vec<String> = Vec::with_capacity(model.materials.len());
    if !model.materials.is_empty() {
        out.push_str("    def Scope \"Materials\"\n    {\n");
        let mut used_names: HashMap<String, usize> = HashMap::new();
        for mat in &model.materials {
            let base = usd_ident(&mat.name);
            let count = used_names.entry(base.clone()).or_insert(0);
            let mname = if *count == 0 {
                base
            } else {
                format!("{base}_{count}")
            };
            *count += 1;
            let mpath = format!("/World/Materials/{mname}");
            mat_paths.push(mpath.clone());
            let [r, g, b, a] = mat.base_color;
            let [er, eg, eb] = mat.emissive;
            let _ = write!(
                out,
                "        def Material \"{mname}\"\n        {{\n            token outputs:surface.connect = <{mpath}/PreviewSurface.outputs:surface>\n            def Shader \"PreviewSurface\"\n            {{\n                uniform token info:id = \"UsdPreviewSurface\"\n                color3f inputs:diffuseColor = ({r}, {g}, {b})\n                color3f inputs:emissiveColor = ({er}, {eg}, {eb})\n                float inputs:metallic = {}\n                float inputs:roughness = {}\n                float inputs:opacity = {a}\n                token outputs:surface\n            }}\n        }}\n",
                mat.metallic, mat.roughness
            );
        }
        out.push_str("    }\n");
    }

    let mut used_prims: HashMap<String, usize> = HashMap::new();
    let mut unique_name = |raw: &str| {
        let base = usd_ident(raw);
        let c = used_prims.entry(base.clone()).or_insert(0);
        let res = if *c == 0 {
            base
        } else {
            format!("{base}_{c}")
        };
        *c += 1;
        res
    };

    // Meshes
    for source in &model.meshes {
        let mut mesh = source.clone();
        mesh.bake();
        if mesh.positions.is_empty() {
            continue;
        }
        let pname = unique_name(&mesh.name);
        let _ = writeln!(out, "    def Mesh \"{pname}\"");
        out.push_str("    {\n");
        let counts: Vec<String> = mesh
            .faces()
            .map(|f| f.len().to_string())
            .collect();
        let _ = writeln!(out, "        int[] faceVertexCounts = [{}]", counts.join(", "));
        let indices: Vec<String> = mesh.corners.iter().map(u32::to_string).collect();
        let _ = writeln!(out, "        int[] faceVertexIndices = [{}]", indices.join(", "));
        let pts: Vec<String> = mesh
            .positions
            .iter()
            .map(|p| format!("({}, {}, {})", p[0], p[1], p[2]))
            .collect();
        let _ = writeln!(out, "        point3f[] points = [{}]", pts.join(", "));
        if !mesh.normals.is_empty() {
            let ns: Vec<String> = mesh
                .normals
                .iter()
                .map(|n| format!("({}, {}, {})", n[0], n[1], n[2]))
                .collect();
            let _ = writeln!(
                out,
                "        normal3f[] normals = [{}] (\n            interpolation = \"faceVarying\"\n        )",
                ns.join(", ")
            );
        }
        if !mesh.uvs.is_empty() {
            let st: Vec<String> = mesh
                .uvs
                .iter()
                .map(|uv| format!("({}, {})", uv[0], uv[1]))
                .collect();
            let _ = writeln!(
                out,
                "        texCoord2f[] primvars:st = [{}] (\n            interpolation = \"faceVarying\"\n        )",
                st.join(", ")
            );
        }
        if let Some((_, cols)) = mesh.colors.first()
            && !cols.is_empty()
        {
            let cs: Vec<String> = cols
                .iter()
                .map(|c| format!("({}, {}, {})", c[0], c[1], c[2]))
                .collect();
            let _ = writeln!(
                out,
                "        color3f[] primvars:displayColor = [{}] (\n            interpolation = \"faceVarying\"\n        )",
                cs.join(", ")
            );
        }
        if let Some(Some(m_idx)) = mesh.slots.first()
            && let Some(mp) = mat_paths.get(*m_idx)
        {
            let _ = writeln!(out, "        rel material:binding = <{mp}>");
        }
        out.push_str("    }\n");
    }

    // Cameras
    for cam in &model.cameras {
        let cname = unique_name(&cam.name);
        let m = matrix(&cam.transform).as_dmat4();
        let r = m.to_cols_array();
        let _ = writeln!(out, "    def Camera \"{cname}\"");
        out.push_str("    {\n");
        let _ = writeln!(
            out,
            "        matrix4d xformOp:transform = ( ({}, {}, {}, {}), ({}, {}, {}, {}), ({}, {}, {}, {}), ({}, {}, {}, {}) )",
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15]
        );
        out.push_str("        uniform token[] xformOpOrder = [\"xformOp:transform\"]\n");
        match cam.projection {
            Projection::Perspective { yfov } => {
                let fl = (24.0 / (2.0 * (f64::from(yfov) * 0.5).tan())).max(1.0);
                out.push_str("        token projection = \"perspective\"\n");
                let _ = writeln!(out, "        float focalLength = {fl}");
                out.push_str("        float verticalAperture = 24\n");
                out.push_str("        float horizontalAperture = 36\n");
            }
            Projection::Orthographic { xmag, ymag } => {
                out.push_str("        token projection = \"orthographic\"\n");
                let _ = writeln!(out, "        float horizontalAperture = {}", xmag * 20.0);
                let _ = writeln!(out, "        float verticalAperture = {}", ymag * 20.0);
            }
        }
        let _ = writeln!(
            out,
            "        float2 clippingRange = ({}, {})",
            cam.near,
            cam.far.unwrap_or(1000.0)
        );
        out.push_str("    }\n");
    }

    // Lights
    for light in &model.lights {
        let lname = unique_name(&light.name);
        let ty = match light.kind {
            LightKind::Sun => "DistantLight",
            LightKind::Area => "RectLight",
            LightKind::Point | LightKind::Spot { .. } => "SphereLight",
        };
        let m = matrix(&light.transform).as_dmat4();
        let r = m.to_cols_array();
        let [cr, cg, cb] = light.color;
        let _ = writeln!(out, "    def {ty} \"{lname}\"");
        out.push_str("    {\n");
        let _ = writeln!(
            out,
            "        matrix4d xformOp:transform = ( ({}, {}, {}, {}), ({}, {}, {}, {}), ({}, {}, {}, {}), ({}, {}, {}, {}) )",
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15]
        );
        out.push_str("        uniform token[] xformOpOrder = [\"xformOp:transform\"]\n");
        let _ = writeln!(out, "        color3f inputs:color = ({cr}, {cg}, {cb})");
        let _ = writeln!(out, "        float inputs:intensity = {}", light.intensity);
        out.push_str("    }\n");
    }

    out.push_str("}\n");
    Ok(out.into_bytes())
}

fn parse_floats(s: &str) -> Vec<f64> {
    s.split(|c: char| !matches!(c, '0'..='9' | '.' | '-' | '+' | 'e' | 'E'))
        .filter(|tok| !tok.is_empty())
        .filter_map(|tok| tok.parse::<f64>().ok())
        .collect()
}

fn parse_ints(s: &str) -> Vec<i64> {
    s.split(|c: char| !matches!(c, '0'..='9' | '-'))
        .filter(|tok| !tok.is_empty())
        .filter_map(|tok| tok.parse::<i64>().ok())
        .collect()
}

fn extract_quoted(s: &str) -> Option<&str> {
    let start = s.find('"')? + 1;
    let end = s[start..].find('"')?;
    Some(&s[start..start + end])
}

fn extract_bracket_value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let idx = text.find(key)?;
    let rest = &text[idx + key.len()..];
    let eq = rest.find('=')?;
    let after = rest[eq + 1..].trim_start();
    if let Some(stripped) = after.strip_prefix('[') {
        let end = stripped.find(']')?;
        Some(&stripped[..end])
    } else if let Some(stripped) = after.strip_prefix('(') {
        let mut depth = 1usize;
        for (i, ch) in stripped.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(&stripped[..i]);
                    }
                }
                _ => {}
            }
        }
        None
    } else {
        let end = after.find('\n').unwrap_or(after.len());
        Some(after[..end].trim())
    }
}

/// The prim body without the contents of nested child prim blocks, keeping
/// line breaks so single-line properties still end at the right place.
fn top_level_body(body: &str) -> String {
    let mut out = String::with_capacity(body.len());
    let mut depth = 0usize;
    for ch in body.chars() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            '\n' => out.push('\n'),
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out
}

/// The prim's local `xformOp:transform` matrix, or identity when absent/unusable.
fn xform_of(attributes: &str) -> Mat4 {
    let Some(xform_s) = extract_bracket_value(attributes, "xformOp:transform") else {
        return Mat4::IDENTITY;
    };
    let f = parse_floats(xform_s);
    if f.len() != 16 {
        return Mat4::IDENTITY;
    }
    let Ok(arr) = <[f64; 16]>::try_from(f) else {
        return Mat4::IDENTITY;
    };
    DMat4::from_cols_array(&arr).as_mat4()
}

/// The target prim path from a relationship value such as `<...>`.
fn binding_target(value: &str) -> Option<&str> {
    let start = value.find('<')?;
    let end = value[start + 1..].find('>')?;
    Some(&value[start + 1..start + 1 + end])
}

/// Bodies of each direct child prim of type `prim_type` in a prim body.
fn child_blocks<'a>(body: &'a str, prim_type: &str) -> Vec<&'a str> {
    let mut blocks = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = body[cursor..].find("def ") {
        let start = cursor + rel;
        let line_end = body[start..].find('\n').map_or(body.len(), |i| start + i);
        let kind = body[start..line_end].split_whitespace().nth(1);
        let Some(open_rel) = body[start..].find('{') else {
            break;
        };
        let open = start + open_rel;
        let mut depth = 0usize;
        let mut close = body.len();
        for (i, ch) in body[open..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        close = open + i;
                        break;
                    }
                }
                _ => {}
            }
        }
        if close >= body.len() {
            break;
        }
        if kind == Some(prim_type) {
            blocks.push(&body[open + 1..close]);
        }
        cursor = close + 1;
    }
    blocks
}

fn slot_for_material(slots: &mut Vec<Option<usize>>, material: usize) -> u32 {
    if let Some(index) = slots.iter().position(|slot| *slot == Some(material)) {
        return index as u32;
    }
    slots.push(Some(material));
    slots.len() as u32 - 1
}

fn trimmed_token(s: &str) -> &str {
    s.trim().trim_matches(|c| c == '"' || c == '\'')
}

fn extract_token<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let value = extract_bracket_value(text, key)?;
    Some(extract_quoted(value).unwrap_or_else(|| trimmed_token(value)))
}

/// Read a `#usda 1.0` ASCII USD file into a [`Model`].
pub fn read(bytes: &[u8]) -> Result<Model, String> {
    if bytes.starts_with(b"PXR-USDC") {
        return Err(
            "binary USDC crate files are not supported by the native reader; convert to ASCII .usda or .glb"
                .into(),
        );
    }
    if bytes.starts_with(b"PK\x03\x04") {
        return Err(
            "USDZ package archives are not supported by the native reader; unpack or convert to .usda or .glb"
                .into(),
        );
    }
    let text = std::str::from_utf8(bytes).map_err(|_| "USD file is not valid UTF-8 ASCII (.usda)")?;
    if !text.trim_start().starts_with("#usda") {
        return Err("not a valid USDA file (missing '#usda' header)".into());
    }

    // OpenUSD and Blender 5.3 default missing upAxis to "Y" and metersPerUnit to 0.01 (cm).
    let header_meta = {
        let trimmed = text.trim_start();
        let after_first = trimmed.split_once('\n').map_or("", |(_, rest)| rest.trim_start());
        if let Some(inner) = after_first.strip_prefix('(') {
            inner.split_once(')').map_or("", |(meta, _)| meta)
        } else {
            ""
        }
    };
    let mut up_y = true;
    let mut mpu = 0.01_f64;
    for raw_line in header_meta.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            if key == "upAxis" {
                let axis = val.trim_matches(|c| c == '"' || c == '\'');
                up_y = !axis.eq_ignore_ascii_case("Z");
            } else if key == "metersPerUnit"
                && let Ok(parsed) = val.parse::<f64>()
                && parsed.is_finite()
                && parsed > 0.0
            {
                mpu = parsed;
            }
        }
    }
    let unit_scale = Mat4::from_scale(glam::Vec3::splat(mpu as f32));
    let unit_inverse = Mat4::from_scale(glam::Vec3::splat(1.0 / (mpu as f32)));
    let axis_mat = if up_y { y_up_to_z_up() } else { Mat4::IDENTITY };
    let world_fix = axis_mat * unit_scale;
    let world_back = unit_inverse * axis_mat.transpose();

    let mut model = Model::default();
    let mut mat_by_path: HashMap<String, usize> = HashMap::new();

    // Parse prim blocks cleanly by scanning `def <Type> "<Name>" { ... }`
    let bytes_str = text.as_bytes();
    let mut cursor = 0usize;
    let mut path_stack: Vec<(String, usize, Mat4)> = Vec::new();
    let mut brace_depth = 0usize;

    while cursor < text.len() {
        let rest = &text[cursor..];
        let Some(def_rel) = rest.find("def ") else {
            break;
        };
        // Update brace_depth between cursor and def_rel
        for &b in &bytes_str[cursor..cursor + def_rel] {
            if b == b'{' {
                brace_depth += 1;
            } else if b == b'}' {
                brace_depth = brace_depth.saturating_sub(1);
                while path_stack.last().is_some_and(|(_, d, _)| *d >= brace_depth) {
                    path_stack.pop();
                }
            }
        }
        let def_start = cursor + def_rel;
        let line_end = text[def_start..]
            .find('\n')
            .map_or(text.len(), |i| def_start + i);
        let header_line = text[def_start..line_end].trim();
        let Some(open_brace_rel) = text[def_start..].find('{') else {
            break;
        };
        let open_brace = def_start + open_brace_rel;
        // Find matching closing brace for this prim
        let mut depth = 0usize;
        let mut close_brace = text.len();
        for (i, ch) in text[open_brace..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        close_brace = open_brace + i;
                        break;
                    }
                }
                _ => {}
            }
        }
        let tokens: Vec<&str> = header_line.split_whitespace().collect();
        let prim_type = tokens.get(1).copied().unwrap_or("");
        let prim_name = extract_quoted(header_line).unwrap_or("Prim");
        let full_path = if path_stack.is_empty() {
            format!("/{prim_name}")
        } else {
            let prefix: String = path_stack
                .iter()
                .map(|(n, _, _)| format!("/{n}"))
                .collect();
            format!("{prefix}/{prim_name}")
        };
        let body = &text[open_brace + 1..close_brace];
        let parent_xform = path_stack.last().map_or(Mat4::IDENTITY, |(_, _, m)| *m);

        match prim_type {
            "Material" => {
                let mut mat = Material::named(prim_name);
                if let Some(v) = extract_bracket_value(body, "inputs:diffuseColor") {
                    let f = parse_floats(v);
                    if f.len() >= 3 {
                        mat.base_color[0] = f[0] as f32;
                        mat.base_color[1] = f[1] as f32;
                        mat.base_color[2] = f[2] as f32;
                    }
                }
                if let Some(v) = extract_bracket_value(body, "inputs:emissiveColor") {
                    let f = parse_floats(v);
                    if f.len() >= 3 {
                        mat.emissive = [f[0] as f32, f[1] as f32, f[2] as f32];
                    }
                }
                if let Some(v) = extract_bracket_value(body, "inputs:metallic")
                    && let Some(f) = parse_floats(v).first().copied()
                {
                    mat.metallic = f as f32;
                }
                if let Some(v) = extract_bracket_value(body, "inputs:roughness")
                    && let Some(f) = parse_floats(v).first().copied()
                {
                    mat.roughness = f as f32;
                }
                if let Some(v) = extract_bracket_value(body, "inputs:opacity")
                    && let Some(f) = parse_floats(v).first().copied()
                {
                    mat.base_color[3] = f as f32;
                }
                let idx = model.materials.len();
                model.materials.push(mat);
                mat_by_path.insert(full_path.clone(), idx);
                cursor = close_brace + 1;
                continue;
            }
            "Mesh" => {
                let top = top_level_body(body);
                let mut mesh = Mesh::named(prim_name);
                if let Some(pts_s) = extract_bracket_value(&top, "points") {
                    let floats = parse_floats(pts_s);
                    for c in floats.as_chunks::<3>().0 {
                        mesh.positions.push([c[0] as f32, c[1] as f32, c[2] as f32]);
                    }
                }
                if let (Some(cnt_s), Some(idx_s)) = (
                    extract_bracket_value(&top, "faceVertexCounts"),
                    extract_bracket_value(&top, "faceVertexIndices"),
                ) {
                    let counts = parse_ints(cnt_s);
                    let indices = parse_ints(idx_s);
                    let mut widths = Vec::with_capacity(counts.len());
                    let mut total = 0usize;
                    for cnt in counts {
                        if cnt < 3 {
                            return Err(format!(
                                "USD Mesh '{prim_name}' has faceVertexCount {cnt} (at least 3 required)"
                            ));
                        }
                        let width = usize::try_from(cnt).map_err(|_| {
                            format!("USD Mesh '{prim_name}' faceVertexCount {cnt} is too large")
                        })?;
                        total = total.checked_add(width).ok_or_else(|| {
                            format!("USD Mesh '{prim_name}' faceVertexCounts sum overflows")
                        })?;
                        widths.push(width);
                    }
                    if total != indices.len() {
                        return Err(format!(
                            "USD Mesh '{prim_name}' faceVertexCounts sum ({total}) != faceVertexIndices length ({})",
                            indices.len()
                        ));
                    }
                    let nverts = mesh.positions.len();
                    let mut off = 0usize;
                    for width in widths {
                        let mut ring = Vec::with_capacity(width);
                        for &raw in &indices[off..off + width] {
                            let v = usize::try_from(raw)
                                .ok()
                                .filter(|&v| v < nverts)
                                .and_then(|v| u32::try_from(v).ok())
                                .ok_or_else(|| {
                                    format!(
                                        "USD Mesh '{prim_name}' vertex index {raw} out of range (verts={nverts})"
                                    )
                                })?;
                            ring.push(v);
                        }
                        mesh.push_face(&ring);
                        off += width;
                    }
                }
                if let Some(n_s) = extract_bracket_value(&top, "normals") {
                    let floats = parse_floats(n_s);
                    let ns: Vec<[f32; 3]> = floats
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
                        .collect();
                    if ns.len() == mesh.corners.len() {
                        mesh.normals = ns;
                    } else if ns.len() == mesh.positions.len() {
                        mesh.normals = mesh.corners.iter().map(|&v| ns[v as usize]).collect();
                    }
                }
                if let Some(uv_s) = extract_bracket_value(&top, "primvars:st") {
                    let floats = parse_floats(uv_s);
                    let uvs: Vec<[f32; 2]> = floats
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| [c[0] as f32, c[1] as f32])
                        .collect();
                    if uvs.len() == mesh.corners.len() {
                        mesh.uvs = uvs;
                    } else if uvs.len() == mesh.positions.len() {
                        mesh.uvs = mesh.corners.iter().map(|&v| uvs[v as usize]).collect();
                    }
                }
                if let Some(col_s) = extract_bracket_value(&top, "primvars:displayColor") {
                    let floats = parse_floats(col_s);
                    let cols: Vec<[f32; 4]> = floats
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, 1.0])
                        .collect();
                    if cols.len() == mesh.corners.len() {
                        mesh.colors.push(("displayColor".into(), cols));
                    } else if cols.len() == mesh.positions.len() {
                        let exp = mesh.corners.iter().map(|&v| cols[v as usize]).collect();
                        mesh.colors.push(("displayColor".into(), exp));
                    }
                }
                let mesh_slot = extract_bracket_value(&top, "material:binding")
                    .and_then(binding_target)
                    .and_then(|target| mat_by_path.get(target).copied());
                let face_count = mesh.face_count();
                let mut slots: Vec<Option<usize>> = Vec::new();
                let mut face_slots: Vec<Option<u32>> = Vec::new();
                if let Some(material) = mesh_slot {
                    let slot = slot_for_material(&mut slots, material);
                    face_slots = vec![Some(slot); face_count];
                }
                for subset in child_blocks(body, "GeomSubset") {
                    let element = extract_token(subset, "elementType").unwrap_or("face");
                    if element != "face" {
                        continue;
                    }
                    let family = extract_token(subset, "familyName").unwrap_or("materialBind");
                    if family != "materialBind" {
                        continue;
                    }
                    let Some(target) = extract_bracket_value(subset, "material:binding")
                        .and_then(binding_target)
                    else {
                        continue;
                    };
                    let Some(&material) = mat_by_path.get(target) else {
                        continue;
                    };
                    let Some(indices) = extract_bracket_value(subset, "indices") else {
                        continue;
                    };
                    let faces: Vec<usize> = parse_ints(indices)
                        .into_iter()
                        .filter_map(|raw| usize::try_from(raw).ok())
                        .filter(|&i| i < face_count)
                        .collect();
                    if faces.is_empty() {
                        continue;
                    }
                    let slot = slot_for_material(&mut slots, material);
                    if face_slots.is_empty() {
                        face_slots.resize(face_count, None);
                    }
                    for face in faces {
                        if let Some(entry) = face_slots.get_mut(face) {
                            *entry = Some(slot);
                        }
                    }
                }
                if !slots.is_empty() && face_count > 0 && !face_slots.is_empty() {
                    let blank_slot = if face_slots.iter().any(|slot| slot.is_none()) {
                        slots.push(None);
                        (slots.len() - 1) as u32
                    } else {
                        0
                    };
                    mesh.slots = slots;
                    mesh.face_slots = face_slots
                        .into_iter()
                        .map(|slot| slot.unwrap_or(blank_slot))
                        .collect();
                }
                let stage = parent_xform * xform_of(&top);
                mesh.apply(world_fix);
                let transform = if stage == Mat4::IDENTITY {
                    Mat4::IDENTITY
                } else {
                    world_fix * stage * world_back
                };
                mesh.set_matrix(transform);
                if !mesh.positions.is_empty() && mesh.face_count() > 0 {
                    model.meshes.push(mesh);
                }
                cursor = close_brace + 1;
                continue;
            }
            "Camera" => {
                let top = top_level_body(body);
                let stage = parent_xform * xform_of(&top);
                let fl = extract_bracket_value(&top, "focalLength")
                    .and_then(|s| parse_floats(s).first().copied())
                    .unwrap_or(50.0);
                let vap = extract_bracket_value(&top, "verticalAperture")
                    .and_then(|s| parse_floats(s).first().copied())
                    .unwrap_or(24.0);
                let yfov = (2.0 * (vap / (2.0 * fl.max(1.0))).atan()) as f32;
                let (near, far) = extract_bracket_value(&top, "clippingRange")
                    .map(|s| {
                        let f = parse_floats(s);
                        (
                            f.first().copied().unwrap_or(0.1) as f32,
                            f.get(1).copied().map(|v| v as f32),
                        )
                    })
                    .unwrap_or((0.1, Some(1000.0)));
                model.cameras.push(Camera {
                    name: prim_name.to_owned(),
                    transform: super::model::rows(world_fix * stage * unit_inverse),
                    projection: Projection::Perspective { yfov },
                    near,
                    far,
                });
                cursor = close_brace + 1;
                continue;
            }
            "DistantLight" | "SphereLight" | "RectLight" => {
                let top = top_level_body(body);
                let stage = parent_xform * xform_of(&top);
                let color = extract_bracket_value(&top, "inputs:color")
                    .map(parse_floats)
                    .filter(|f| f.len() >= 3)
                    .map(|f| [f[0] as f32, f[1] as f32, f[2] as f32])
                    .unwrap_or([1.0; 3]);
                let intensity = extract_bracket_value(&top, "inputs:intensity")
                    .and_then(|s| parse_floats(s).first().copied())
                    .unwrap_or(1.0) as f32;
                model.lights.push(Light {
                    name: prim_name.to_owned(),
                    transform: super::model::rows(world_fix * stage * unit_inverse),
                    kind: match prim_type {
                        "DistantLight" => LightKind::Sun,
                        "RectLight" => LightKind::Area,
                        _ => LightKind::Point,
                    },
                    color,
                    intensity,
                    range: None,
                });
                cursor = close_brace + 1;
                continue;
            }
            _ => {
                // Container prim (Xform, Scope, etc.): accumulate its transform and descend inside.
                let top = top_level_body(body);
                let transform = parent_xform * xform_of(&top);
                path_stack.push((prim_name.to_owned(), brace_depth, transform));
                brace_depth += 1;
                cursor = open_brace + 1;
            }
        }
    }

    model.sanitize()?;
    if model.meshes.is_empty() && model.cameras.is_empty() && model.lights.is_empty() {
        return Err("the USDA file contains no meshes, cameras or lights".into());
    }
    Ok(model)
}