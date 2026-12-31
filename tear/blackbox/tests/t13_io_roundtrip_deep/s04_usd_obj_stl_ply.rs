//! Wave 2 deep black-box tests for USD/USDA (Track 48) and OBJ/MTL/STL/PLY
//! (Track 49) round-trips. Every test drives real ba RPC/Blood execution and
//! checks geometry with independent Rust parsers.

use crate::common::{
    arg_f, arg_s, assert_closed_inspect, bounds_near_inspect, dist3, euler_characteristic,
    fmt_f64, inspect_mesh, json_num, json_vec3, near, reset_scene, rpc_err_code, rpc_ok,
    run_blood, scene_names, vec3_near,
};
use ba_tear_bb::oracles::TriMesh;
use ba_tear_bb::{Sandbox, bb_property};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use tear_pbt::prelude::*;

// ---------------------------------------------------------------------------
// Small vector and bounds helpers
// ---------------------------------------------------------------------------

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn unit3(a: [f64; 3]) -> [f64; 3] {
    let l = len3(a);
    if l > 0.0 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0; 3]
    }
}

fn bounds3(positions: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in positions {
        for (axis, &value) in p.iter().enumerate() {
            lo[axis] = lo[axis].min(value);
            hi[axis] = hi[axis].max(value);
        }
    }
    (lo, hi)
}

fn face_normal(positions: &[[f64; 3]], ring: &[u32]) -> [f64; 3] {
    let a = positions[ring[0] as usize];
    let b = positions[ring[1] as usize];
    let c = positions[ring[2] as usize];
    unit3(cross3(sub3(b, a), sub3(c, a)))
}

// ---------------------------------------------------------------------------
// Shared cube/box geometry
// ---------------------------------------------------------------------------

const CUBE_FACES: [[u32; 4]; 6] = [
    [0, 3, 2, 1],
    [4, 5, 6, 7],
    [0, 1, 5, 4],
    [2, 3, 7, 6],
    [3, 0, 4, 7],
    [1, 2, 6, 5],
];

const CUBE_FACE_NORMALS: [[f64; 3]; 6] = [
    [0.0, 0.0, -1.0],
    [0.0, 0.0, 1.0],
    [0.0, -1.0, 0.0],
    [0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
];

fn cube_corners(half: [f64; 3]) -> [[f64; 3]; 8] {
    let [hx, hy, hz] = half;
    [
        [-hx, -hy, -hz],
        [hx, -hy, -hz],
        [hx, hy, -hz],
        [-hx, hy, -hz],
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [hx, hy, hz],
        [-hx, hy, hz],
    ]
}

fn box_indices() -> Vec<[u32; 3]> {
    let mut out = Vec::with_capacity(12);
    for f in CUBE_FACES {
        out.push([f[0], f[1], f[2]]);
        out.push([f[0], f[2], f[3]]);
    }
    out
}

fn assert_box_trimesh(
    prop: &str,
    what: &str,
    mesh: &TriMesh,
    center: [f64; 3],
    size: [f64; 3],
    tol: f64,
) {
    assert!(mesh.all_finite(), "{prop}: {what}: non-finite geometry");
    let (mn, mx) = mesh
        .bounds()
        .unwrap_or_else(|| panic!("{prop}: {what}: empty mesh"));
    let half = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
    vec3_near(
        prop,
        &format!("{what}.min"),
        mn,
        [
            center[0] - half[0],
            center[1] - half[1],
            center[2] - half[2],
        ],
        tol,
    );
    vec3_near(
        prop,
        &format!("{what}.max"),
        mx,
        [
            center[0] + half[0],
            center[1] + half[1],
            center[2] + half[2],
        ],
        tol,
    );
    let want_vol = size[0] * size[1] * size[2];
    near(
        prop,
        &format!("{what}.signed_volume"),
        mesh.signed_volume(),
        want_vol,
        tol * want_vol.max(1.0),
    );
    let want_area = 2.0 * (size[0] * size[1] + size[1] * size[2] + size[0] * size[2]);
    near(
        prop,
        &format!("{what}.surface_area"),
        mesh.surface_area(),
        want_area,
        tol * want_area.max(1.0),
    );
    let welded = mesh.welded(1e-5);
    assert!(
        welded.is_watertight_closed(),
        "{prop}: {what}: mesh not watertight after welding"
    );
    let (v, e, f, chi) = euler_characteristic(&welded);
    assert_eq!(
        (v, e, f, chi),
        (8, 18, 12, 2),
        "{prop}: {what}: unexpected cube topology"
    );
    for &[i0, i1, i2] in &mesh.indices {
        let a = mesh.positions[i0 as usize];
        let b = mesh.positions[i1 as usize];
        let c = mesh.positions[i2 as usize];
        let area2 = len3(cross3(sub3(b, a), sub3(c, a)));
        assert!(
            area2 > 1e-9,
            "{prop}: {what}: degenerate triangle {a:?} {b:?} {c:?}"
        );
    }
}

fn assert_inspect_box(
    prop: &str,
    what: &str,
    v: &Value,
    center: [f64; 3],
    size: [f64; 3],
    tol: f64,
) {
    assert_closed_inspect(prop, what, v);
    assert_eq!(
        v["triangles"].as_u64(),
        Some(12),
        "{prop}: {what}: triangles: {v}"
    );
    assert_eq!(
        v["genus"].as_i64(),
        Some(0),
        "{prop}: {what}: genus: {v}"
    );
    assert_eq!(
        v["connected_components"].as_u64(),
        Some(1),
        "{prop}: {what}: connected components: {v}"
    );
    let half = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
    bounds_near_inspect(
        prop,
        what,
        v,
        [
            center[0] - half[0],
            center[1] - half[1],
            center[2] - half[2],
        ],
        [
            center[0] + half[0],
            center[1] + half[1],
            center[2] + half[2],
        ],
        tol,
    );
    let want_vol = size[0] * size[1] * size[2];
    near(
        prop,
        &format!("{what}.signed_volume"),
        json_num(&v["signed_volume"]),
        want_vol,
        tol * want_vol.max(1.0),
    );
}

fn export_cli(
    sb: &Sandbox,
    session: &str,
    rel_path: &str,
    extra: Value,
    prop: &str,
) -> (std::path::PathBuf, Value) {
    let path = sb.path(rel_path);
    let mut params = match extra {
        Value::Object(map) => map,
        _ => serde_json::Map::new(),
    };
    params.insert("path".to_owned(), json!(path.to_string_lossy()));
    let result = rpc_ok(sb, session, "asset.export", Value::Object(params), prop);
    let len = fs::metadata(&path)
        .unwrap_or_else(|e| panic!("{prop}: metadata {}: {e}", path.display()))
        .len();
    assert_eq!(
        result["bytes"].as_u64(),
        Some(len),
        "{prop}: export bytes mismatch for {}",
        path.display()
    );
    (path, result)
}

fn import_cli(sb: &Sandbox, session: &str, path: &Path, prop: &str) -> Value {
    rpc_ok(
        sb,
        session,
        "asset.import",
        json!({ "path": path.to_string_lossy() }),
        prop,
    )
}

fn scene_materials_has(sb: &Sandbox, session: &str, name: &str, prop: &str) -> bool {
    let scene = rpc_ok(sb, session, "scene.inspect", json!({ "detail": true }), prop);
    scene["materials"].as_array().is_some_and(|list| {
        list.iter().any(|m| {
            m.as_str() == Some(name) || m.get("name").and_then(Value::as_str) == Some(name)
        })
    })
}

// ---------------------------------------------------------------------------
// Independent USDA parser
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
struct UsdaMaterial {
    name: String,
    diffuse: [f64; 3],
    emissive: [f64; 3],
    metallic: f64,
    roughness: f64,
    opacity: f64,
}

#[derive(Default)]
struct UsdaDoc {
    up_axis: String,
    meters_per_unit: f64,
    points: Vec<[f64; 3]>,
    face_counts: Vec<usize>,
    face_indices: Vec<u32>,
    normals: Vec<[f64; 3]>,
    st: Vec<[f64; 2]>,
    display_color: Vec<[f64; 3]>,
    mesh_binding: String,
    materials: Vec<UsdaMaterial>,
    camera_matrix: Option<[f64; 16]>,
    camera_focal: Option<f64>,
    camera_clip: Option<(f64, f64)>,
    light_type: String,
    light_matrix: Option<[f64; 16]>,
    light_color: Option<[f64; 3]>,
    light_intensity: Option<f64>,
}

fn parse_floats(text: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_digit() || matches!(ch, '.' | '-' | '+' | 'e' | 'E') {
            cur.push(ch);
        } else if !cur.is_empty() {
            if let Ok(v) = cur.parse::<f64>() {
                out.push(v);
            }
            cur.clear();
        }
    }
    if !cur.is_empty()
        && let Ok(v) = cur.parse::<f64>()
    {
        out.push(v);
    }
    out
}

fn parse_ints(text: &str) -> Vec<i64> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_digit() || ch == '-' {
            cur.push(ch);
        } else if !cur.is_empty() {
            if let Ok(v) = cur.parse::<i64>() {
                out.push(v);
            }
            cur.clear();
        }
    }
    if !cur.is_empty()
        && let Ok(v) = cur.parse::<i64>()
    {
        out.push(v);
    }
    out
}

fn floats3(text: &str) -> Vec<[f64; 3]> {
    parse_floats(text)
        .as_chunks::<3>().0.iter()
        .map(|c| [c[0], c[1], c[2]])
        .collect()
}

fn floats2(text: &str) -> Vec<[f64; 2]> {
    parse_floats(text)
        .as_chunks::<2>().0.iter()
        .map(|c| [c[0], c[1]])
        .collect()
}

fn array_after(text: &str, key: &str) -> Option<String> {
    let pos = text.find(key)?;
    let rest = &text[pos + key.len()..];
    let open = rest.find('[')?;
    let mut depth = 0usize;
    for (i, ch) in rest[open..].char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(rest[open + 1..open + i].to_owned());
                }
            }
            _ => {}
        }
    }
    None
}

fn scalar_after(text: &str, key: &str) -> Option<String> {
    let pos = text.find(key)?;
    let rest = text[pos + key.len()..].trim_start();
    let rest = rest.strip_prefix('=')?.trim_start();
    if let Some(after) = rest.strip_prefix('(') {
        let mut depth = 1usize;
        let mut out = String::new();
        for ch in after.chars() {
            match ch {
                '(' => {
                    depth += 1;
                    out.push(ch);
                }
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                    out.push(ch);
                }
                _ => out.push(ch),
            }
        }
        Some(out)
    } else {
        Some(rest.lines().next().unwrap_or("").trim().to_owned())
    }
}

fn find_named_block<'a>(text: &'a str, marker: &str) -> Option<(usize, &'a str, usize)> {
    let pos = text.find(marker)?;
    let rest = &text[pos..];
    let open = rest.find('{')?;
    let bytes = rest.as_bytes();
    let mut depth = 0usize;
    for (i, &b) in bytes[open..].iter().enumerate() {
        if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some((pos, &rest[open + 1..open + i], pos + open + i + 1));
            }
        }
    }
    None
}

fn block_after<'a>(text: &'a str, marker: &str) -> Option<&'a str> {
    find_named_block(text, marker).map(|(_, body, _)| body)
}

fn parse_usda(text: &str) -> UsdaDoc {
    let mut doc = UsdaDoc {
        up_axis: "Y".to_owned(),
        meters_per_unit: 0.01,
        ..UsdaDoc::default()
    };
    let trimmed = text.trim_start();
    let after_first = trimmed
        .split_once('\n')
        .map_or("", |(_, rest)| rest.trim_start());
    if let Some(inner) = after_first.strip_prefix('(')
        && let Some((meta, _)) = inner.split_once(')')
    {
        for raw in meta.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if let Some((k, v)) = line.split_once('=') {
                let key = k.trim();
                let val = v.trim();
                if key == "upAxis" {
                    doc.up_axis = val.trim_matches(|c| c == '"' || c == '\'').to_owned();
                } else if key == "metersPerUnit"
                    && let Ok(v) = val.parse::<f64>()
                {
                    doc.meters_per_unit = v;
                }
            }
        }
    }
    if let Some(s) = array_after(text, "points") {
        doc.points = floats3(&s);
    }
    if let Some(s) = array_after(text, "faceVertexCounts") {
        doc.face_counts = parse_ints(&s)
            .into_iter()
            .filter_map(|v| usize::try_from(v).ok())
            .collect();
    }
    if let Some(s) = array_after(text, "faceVertexIndices") {
        doc.face_indices = parse_ints(&s)
            .into_iter()
            .filter_map(|v| u32::try_from(v).ok())
            .collect();
    }
    if let Some(s) = array_after(text, "normals") {
        doc.normals = floats3(&s);
    }
    if let Some(s) = array_after(text, "primvars:st") {
        doc.st = floats2(&s);
    }
    if let Some(s) = array_after(text, "primvars:displayColor") {
        doc.display_color = floats3(&s);
    }
    if let Some(line) = scalar_after(text, "material:binding")
        && let Some(start) = line.find('<')
        && let Some(end) = line[start + 1..].find('>')
    {
        doc.mesh_binding = line[start + 1..start + 1 + end].to_owned();
    }
    let mut cursor = 0usize;
    while cursor < text.len() {
        let Some((pos, body, end)) = find_named_block(&text[cursor..], "def Material \"") else {
            break;
        };
        let name_start = cursor + pos + "def Material \"".len();
        let name = text[name_start..].split('"').next().unwrap_or("").to_owned();
        let mut mat = UsdaMaterial {
            name,
            diffuse: [0.8; 3],
            emissive: [0.0; 3],
            metallic: 0.0,
            roughness: 0.5,
            opacity: 1.0,
        };
        if let Some(s) = scalar_after(body, "inputs:diffuseColor")
            && let Some(v) = floats3(&s).first()
        {
            mat.diffuse = *v;
        }
        if let Some(s) = scalar_after(body, "inputs:emissiveColor")
            && let Some(v) = floats3(&s).first()
        {
            mat.emissive = *v;
        }
        if let Some(s) = scalar_after(body, "inputs:metallic")
            && let Some(v) = parse_floats(&s).first()
        {
            mat.metallic = *v;
        }
        if let Some(s) = scalar_after(body, "inputs:roughness")
            && let Some(v) = parse_floats(&s).first()
        {
            mat.roughness = *v;
        }
        if let Some(s) = scalar_after(body, "inputs:opacity")
            && let Some(v) = parse_floats(&s).first()
        {
            mat.opacity = *v;
        }
        doc.materials.push(mat);
        cursor += end;
    }
    if let Some(body) = block_after(text, "def Camera") {
        if let Some(s) = scalar_after(body, "xformOp:transform") {
            let f = parse_floats(&s);
            if f.len() == 16
                && let Ok(arr) = <[f64; 16]>::try_from(f)
            {
                doc.camera_matrix = Some(arr);
            }
        }
        doc.camera_focal = scalar_after(body, "focalLength")
            .and_then(|s| parse_floats(&s).first().copied());
        if let Some(s) = scalar_after(body, "clippingRange") {
            let f = parse_floats(&s);
            if f.len() >= 2 {
                doc.camera_clip = Some((f[0], f[1]));
            }
        }
    }
    let mut best_light: Option<(usize, &str, &str)> = None;
    for marker in ["def SphereLight", "def DistantLight", "def RectLight"] {
        if let Some((pos, body, _)) = find_named_block(text, marker)
            && best_light
                .as_ref()
                .is_none_or(|(best_pos, _, _)| pos < *best_pos)
        {
            best_light = Some((pos, marker, body));
        }
    }
    if let Some((_, marker, body)) = best_light {
        doc.light_type = marker.split_whitespace().nth(1).unwrap_or("").to_owned();
        if let Some(s) = scalar_after(body, "xformOp:transform") {
            let f = parse_floats(&s);
            if f.len() == 16
                && let Ok(arr) = <[f64; 16]>::try_from(f)
            {
                doc.light_matrix = Some(arr);
            }
        }
        if let Some(s) = scalar_after(body, "inputs:color") {
            doc.light_color = floats3(&s).first().copied();
        }
        doc.light_intensity = scalar_after(body, "inputs:intensity")
            .and_then(|s| parse_floats(&s).first().copied());
    }
    doc
}

fn usda_trimesh(doc: &UsdaDoc) -> TriMesh {
    let mut indices = Vec::new();
    let mut off = 0usize;
    for &cnt in &doc.face_counts {
        if cnt >= 3 && off + cnt <= doc.face_indices.len() {
            let ring = &doc.face_indices[off..off + cnt];
            for i in 1..cnt - 1 {
                indices.push([ring[0], ring[i], ring[i + 1]]);
            }
        }
        off += cnt;
    }
    TriMesh {
        positions: doc.points.clone(),
        normals: doc.normals.clone(),
        indices,
    }
}

fn assert_usda_normals(prop: &str, what: &str, doc: &UsdaDoc, min_dot: f64) {
    let corners: usize = doc.face_counts.iter().sum();
    assert_eq!(
        doc.normals.len(),
        corners,
        "{prop}: {what}: normals {} != corners {}",
        doc.normals.len(),
        corners
    );
    for (i, n) in doc.normals.iter().enumerate() {
        assert!(
            n.iter().all(|v| v.is_finite()),
            "{prop}: {what}: normal {i} non-finite"
        );
        near(prop, &format!("{what}.normal[{i}].len"), len3(*n), 1.0, 1e-3);
    }
    let mut corner = 0usize;
    for &cnt in &doc.face_counts {
        let ring = &doc.face_indices[corner..corner + cnt];
        let geom = face_normal(&doc.points, ring);
        for &n in &doc.normals[corner..corner + cnt] {
            let d = dot3(n, geom);
            assert!(
                d >= min_dot,
                "{prop}: {what}: normal not outward enough: dot {d} < {min_dot}"
            );
        }
        corner += cnt;
    }
}

fn assert_matrix_orthonormal(prop: &str, what: &str, flat: [f64; 16], tol: f64) {
    for (i, v) in flat.iter().enumerate() {
        assert!(v.is_finite(), "{prop}: {what}: matrix[{i}] non-finite");
    }
    let r0 = [flat[0], flat[1], flat[2]];
    let r1 = [flat[4], flat[5], flat[6]];
    let r2 = [flat[8], flat[9], flat[10]];
    for (name, row) in [("r0", r0), ("r1", r1), ("r2", r2)] {
        near(prop, &format!("{what}.{name}.len"), len3(row), 1.0, tol);
    }
    near(prop, &format!("{what}.r0.r1"), dot3(r0, r1), 0.0, tol);
    near(prop, &format!("{what}.r0.r2"), dot3(r0, r2), 0.0, tol);
    near(prop, &format!("{what}.r1.r2"), dot3(r1, r2), 0.0, tol);
    let det = dot3(r0, cross3(r1, r2));
    near(prop, &format!("{what}.det"), det, 1.0, tol);
}

// ---------------------------------------------------------------------------
// USDA fixture generator
// ---------------------------------------------------------------------------

fn usda_box_fixture(
    header_meta: &str,
    half: [f64; 3],
    translation: Option<[f64; 3]>,
    per_vertex: bool,
    with_material: bool,
    extra_prims: &str,
) -> String {
    let pts = cube_corners(half);
    let mut out = String::new();
    out.push_str("#usda 1.0\n(\n");
    out.push_str(header_meta);
    out.push_str(")\n\ndef Xform \"World\"\n{\n");
    if with_material {
        out.push_str(
            "    def Scope \"Materials\"\n    {\n        def Material \"Red\"\n        {\n            token outputs:surface.connect = </World/Materials/Red/PreviewSurface.outputs:surface>\n            def Shader \"PreviewSurface\"\n            {\n                uniform token info:id = \"UsdPreviewSurface\"\n                color3f inputs:diffuseColor = (0.25, 0.5, 0.75)\n                color3f inputs:emissiveColor = (0.1, 0.05, 0.01)\n                float inputs:metallic = 0.4\n                float inputs:roughness = 0.3\n                float inputs:opacity = 1\n                token outputs:surface\n            }\n        }\n    }\n",
        );
    }
    out.push_str("    def Mesh \"Crate\"\n    {\n");
    let counts: Vec<String> = CUBE_FACES.iter().map(|_| "4".to_owned()).collect();
    out.push_str(&format!(
        "        int[] faceVertexCounts = [{}]\n",
        counts.join(", ")
    ));
    let indices: Vec<String> = CUBE_FACES
        .iter()
        .flat_map(|f| f.iter().map(u32::to_string))
        .collect();
    out.push_str(&format!(
        "        int[] faceVertexIndices = [{}]\n",
        indices.join(", ")
    ));
    let pts_s: Vec<String> = pts
        .iter()
        .map(|p| {
            format!(
                "({}, {}, {})",
                fmt_f64(p[0]),
                fmt_f64(p[1]),
                fmt_f64(p[2])
            )
        })
        .collect();
    out.push_str(&format!(
        "        point3f[] points = [{}]\n",
        pts_s.join(", ")
    ));
    if per_vertex {
        let inv_sqrt3 = 1.0_f64 / 3.0_f64.sqrt();
        let ns: Vec<String> = pts
            .iter()
            .map(|p| {
                let sx = if p[0] >= 0.0 { 1.0 } else { -1.0 };
                let sy = if p[1] >= 0.0 { 1.0 } else { -1.0 };
                let sz = if p[2] >= 0.0 { 1.0 } else { -1.0 };
                format!(
                    "({}, {}, {})",
                    fmt_f64(sx * inv_sqrt3),
                    fmt_f64(sy * inv_sqrt3),
                    fmt_f64(sz * inv_sqrt3)
                )
            })
            .collect();
        out.push_str(&format!(
            "        normal3f[] normals = [{}] (\n            interpolation = \"vertex\"\n        )\n",
            ns.join(", ")
        ));
        let st: Vec<String> = pts
            .iter()
            .map(|p| {
                let u = if p[0] >= 0.0 { 1.0 } else { 0.0 };
                let v = if p[1] >= 0.0 { 1.0 } else { 0.0 };
                format!("({}, {})", fmt_f64(u), fmt_f64(v))
            })
            .collect();
        out.push_str(&format!(
            "        texCoord2f[] primvars:st = [{}] (\n            interpolation = \"vertex\"\n        )\n",
            st.join(", ")
        ));
        let cols: Vec<String> = pts
            .iter()
            .map(|_| "(0.25, 0.5, 0.75)".to_owned())
            .collect();
        out.push_str(&format!(
            "        color3f[] primvars:displayColor = [{}] (\n            interpolation = \"vertex\"\n        )\n",
            cols.join(", ")
        ));
    } else {
        let mut ns = Vec::new();
        let mut st = Vec::new();
        let mut cols = Vec::new();
        let uv_quad = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for (fi, f) in CUBE_FACES.iter().enumerate() {
            let n = CUBE_FACE_NORMALS[fi];
            for (ci, _) in f.iter().enumerate() {
                ns.push(format!(
                    "({}, {}, {})",
                    fmt_f64(n[0]),
                    fmt_f64(n[1]),
                    fmt_f64(n[2])
                ));
                st.push(format!(
                    "({}, {})",
                    fmt_f64(uv_quad[ci][0]),
                    fmt_f64(uv_quad[ci][1])
                ));
                cols.push("(0.25, 0.5, 0.75)".to_owned());
            }
        }
        out.push_str(&format!(
            "        normal3f[] normals = [{}] (\n            interpolation = \"faceVarying\"\n        )\n",
            ns.join(", ")
        ));
        out.push_str(&format!(
            "        texCoord2f[] primvars:st = [{}] (\n            interpolation = \"faceVarying\"\n        )\n",
            st.join(", ")
        ));
        out.push_str(&format!(
            "        color3f[] primvars:displayColor = [{}] (\n            interpolation = \"faceVarying\"\n        )\n",
            cols.join(", ")
        ));
    }
    if let Some(t) = translation {
        out.push_str(&format!(
            "        matrix4d xformOp:transform = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), ({}, {}, {}, 1) )\n",
            fmt_f64(t[0]),
            fmt_f64(t[1]),
            fmt_f64(t[2])
        ));
        out.push_str("        uniform token[] xformOpOrder = [\"xformOp:transform\"]\n");
    }
    if with_material {
        out.push_str("        rel material:binding = </World/Materials/Red>\n");
    }
    out.push_str("    }\n");
    out.push_str(extra_prims);
    out.push_str("}\n");
    out
}

// ---------------------------------------------------------------------------
// Blood scripts (constant: args passed via baku.arg_*)
// ---------------------------------------------------------------------------

const SIMPLE_BOX_SCRIPT: &str = r#"
use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 1.0, 1.0, 1.0)?
}
"#;

const RICH_USD_SCRIPT: &str = r#"
use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let red = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35).emit(0.1, 0.2, 0.3, 1.0))?
    let _ = s.box("Box", 2.0, 2.0, 2.0)?.at(1.0, -2.0, 0.5)?.mat(red)?.uv([
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0
    ])?
    let _ = s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5) })?
}
"#;

const USD_PBT_SCRIPT: &str = r#"
use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let sx = baku.arg_f32("sx", 2.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 0.5)
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let hx = sx * 0.5
    let hy = sy * 0.5
    let hz = sz * 0.5
    let n = 0.57735026f32
    let xyz = [
        -hx, -hy, -hz,  hx, -hy, -hz,  hx, hy, -hz,  -hx, hy, -hz,
        -hx, -hy,  hz,  hx, -hy,  hz,  hx, hy,  hz,  -hx, hy,  hz
    ]
    let norms = [
        -n, -n, -n,  n, -n, -n,  n, n, -n,  -n, n, -n,
        -n, -n,  n,  n, -n,  n,  n, n,  n,  -n, n,  n
    ]
    let idx = [
        0u32, 3u32, 2u32,  0u32, 2u32, 1u32,
        4u32, 5u32, 6u32,  4u32, 6u32, 7u32,
        0u32, 1u32, 5u32,  0u32, 5u32, 4u32,
        2u32, 3u32, 7u32,  2u32, 7u32, 6u32,
        3u32, 0u32, 4u32,  3u32, 4u32, 7u32,
        1u32, 2u32, 6u32,  1u32, 6u32, 5u32
    ]
    let red = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35))?
    let o0 = s.mesh("Box", xyz, idx)?
    let o1 = o0.update_mesh(xyz, norms, idx)?
    let _ = o1.at(x, y, z)?.mat(red)?
}
"#;

const OBJ_SCENE_SCRIPT: &str = r#"
use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let red = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35))?
    let blue = s.material("Blue", baku.pbr(0.1, 0.2, 0.8, 0.5, 0.6).emit(0.2, 0.3, 0.4, 2.0))?
    let _ = s.box("Alpha", 2.0, 1.0, 0.5)?.mat(red)?.uv([
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0
    ])?
    let xyz = [-0.5f32, -0.5, 1.0,  0.5, -0.5, 1.0,  0.5, 0.5, 1.0,  -0.5, 0.5, 1.0]
    let norms = [0.0f32, 0.0, 1.0,  0.0, 0.0, 1.0,  0.0, 0.0, 1.0,  0.0, 0.0, 1.0]
    let idx = [0u32, 1u32, 2u32,  0u32, 2u32, 3u32]
    let b0 = s.mesh("Beta", xyz, idx)?
    let b1 = b0.update_mesh(xyz, norms, idx)?
    let _ = b1.uv([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0])?.mat(blue)?
}
"#;

const ANIM_OBJ_SCRIPT: &str = r#"
use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let red = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35))?
    let _ = s.box("Mover", 1.0, 1.0, 1.0)?.mat(red)?.key_loc(0u32, 0.0, 0.0, 0.0)?.key_loc(4u32, 2.0, 0.0, 0.0)?
}
"#;

const MOD_SCRIPT: &str = r#"
use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let red = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35))?
    let _ = s.box("ModBox", 1.0, 1.0, 1.0)?.mat(red)?.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 2u32 })?
}
"#;

const SDK_OBJ_SCRIPT: &str = r#"
use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let red = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35))?
    let _ = s.box("Box", 2.0, 1.0, 0.5)?.at(0.25, -0.5, 0.75)?.mat(red)?
    let path = baku.arg_str("path", "out/sdk.obj")
    s.export_asset(0u32, path)?
}
"#;

const USD_BOX_SCRIPT: &str = r#"
use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let sx = baku.arg_f32("sx", 2.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 0.5)
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let red = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35))?
    let _ = s.box("Box", sx, sy, sz)?.at(x, y, z)?.mat(red)?
}
"#;

const STL_BOX_SCRIPT: &str = r#"
use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 2.0, 3.0, 0.5)?.at(0.3, -0.7, 1.1)?
}
"#;

// ---------------------------------------------------------------------------
// Track 48: USD / USDA
// ---------------------------------------------------------------------------

/// P-BB-13D-S04-1: Rich CLI USDA/USD export parsed by an independent Rust
/// numeric parser (points/faces/UVs/material/camera matrix/light), re-imported
/// into a fresh session with matching geometry and materials.
#[test]
fn t13d_s04_usda_rich_scene_numeric_oracle_and_reimport() {
    const P: &str = "P-BB-13D-S04-1";
    let sb = Sandbox::new("t13-s04-1").unwrap();
    fs::create_dir_all(sb.path("out")).unwrap();
    let _ = run_blood(&sb, "usd1", RICH_USD_SCRIPT, true, &[], P);

    let (usda_path, usda_resp) = export_cli(&sb, "usd1", "out/scene.usda", json!({}), P);
    assert_eq!(usda_resp["format"].as_str(), Some("usd"));
    let (usd_path, usd_resp) = export_cli(&sb, "usd1", "out/scene.usd", json!({}), P);
    assert_eq!(usd_resp["format"].as_str(), Some("usd"));
    let usda_bytes = fs::read(&usda_path).unwrap();
    let usd_bytes = fs::read(&usd_path).unwrap();
    assert_eq!(usda_bytes, usd_bytes, "{P}: .usd and .usda export differ");

    let text = String::from_utf8(usda_bytes).unwrap();
    assert!(text.starts_with("#usda 1.0\n"), "{P}: bad USDA header");
    let doc = parse_usda(&text);
    assert_eq!(doc.up_axis, "Z", "{P}: upAxis");
    near(P, "metersPerUnit", doc.meters_per_unit, 1.0, 1e-12);
    assert_eq!(doc.points.len(), 8, "{P}: box points");
    assert!(doc.points.iter().flatten().all(|v| v.is_finite()));
    assert!(!doc.face_counts.is_empty(), "{P}: no faces");
    assert!(
        doc.face_counts.iter().all(|&c| c >= 3),
        "{P}: invalid faceVertexCounts"
    );
    assert_eq!(
        doc.face_counts.iter().sum::<usize>(),
        doc.face_indices.len(),
        "{P}: face counts/indices mismatch"
    );
    assert!(
        doc.face_indices
            .iter()
            .all(|&i| (i as usize) < doc.points.len()),
        "{P}: face index out of range"
    );
    let mesh = usda_trimesh(&doc);
    assert_box_trimesh(P, "usda_box", &mesh, [1.0, -2.0, 0.5], [2.0, 2.0, 2.0], 1e-4);

    if !doc.normals.is_empty() {
        assert_usda_normals(P, "usda_box", &doc, 0.99);
    }
    assert_eq!(
        doc.st.len(),
        doc.face_indices.len(),
        "{P}: primvars:st length {} != corners {}",
        doc.st.len(),
        doc.face_indices.len()
    );
    assert!(
        doc.st
            .iter()
            .flatten()
            .all(|v| *v >= -1e-4 && *v <= 1.0 + 1e-4),
        "{P}: st out of [0,1]"
    );
    assert!(
        doc.st.iter().any(|uv| uv[0].abs() < 1e-4)
            && doc.st.iter().any(|uv| (uv[0] - 1.0).abs() < 1e-4)
            && doc.st.iter().any(|uv| uv[1].abs() < 1e-4)
            && doc.st.iter().any(|uv| (uv[1] - 1.0).abs() < 1e-4),
        "{P}: st does not cover 0 and 1"
    );
    assert_eq!(
        doc.mesh_binding, "/World/Materials/Red",
        "{P}: material binding"
    );
    let red = doc
        .materials
        .iter()
        .find(|m| m.name == "Red")
        .unwrap_or_else(|| panic!("{P}: Red material missing"));
    vec3_near(P, "Red.diffuse", red.diffuse, [0.8, 0.1, 0.1], 1e-4);
    assert!(
        red.emissive.iter().all(|v| v.is_finite()),
        "{P}: emissive non-finite"
    );
    near(P, "Red.metallic", red.metallic, 0.2, 1e-4);
    near(P, "Red.roughness", red.roughness, 0.35, 1e-4);
    near(P, "Red.opacity", red.opacity, 1.0, 1e-4);

    let cam_mat = doc.camera_matrix.expect("camera matrix missing");
    assert_matrix_orthonormal(P, "camera", cam_mat, 1e-3);
    vec3_near(
        P,
        "camera.translation",
        [cam_mat[12], cam_mat[13], cam_mat[14]],
        [3.0, -3.0, 2.5],
        1e-3,
    );
    // A 50 mm lens on a 36 mm sensor at 16:9 has a 20.25 mm sensor height,
    // while the USDA exporter writes a 24 mm vertical aperture; the optically
    // equivalent focalLength is therefore 50 * 24 / 20.25.
    let want_focal = 50.0 * 24.0 / (36.0 * 9.0 / 16.0);
    near(
        P,
        "camera.focalLength",
        doc.camera_focal.expect("camera focalLength missing"),
        want_focal,
        5e-2,
    );
    let (cn, cf) = doc.camera_clip.expect("camera clippingRange missing");
    near(P, "camera.clip.near", cn, 0.1, 1e-3);
    near(P, "camera.clip.far", cf, 1000.0, 1e-3);

    assert_eq!(doc.light_type, "SphereLight", "{P}: light type");
    let lmat = doc.light_matrix.expect("light matrix missing");
    assert_matrix_orthonormal(P, "light", lmat, 1e-3);
    vec3_near(
        P,
        "light.translation",
        [lmat[12], lmat[13], lmat[14]],
        [2.0, -2.0, 3.0],
        1e-3,
    );
    let lcol = doc.light_color.expect("light color missing");
    vec3_near(P, "light.color", lcol, [1.0, 1.0, 1.0], 1e-3);
    let li = doc.light_intensity.expect("light intensity missing");
    assert!(li.is_finite() && li > 0.0, "{P}: light intensity {li}");

    let _ = run_blood(&sb, "usd2", SIMPLE_BOX_SCRIPT, true, &[], P);
    reset_scene(&sb, "usd2", P);
    let imported = import_cli(&sb, "usd2", &usda_path, P);
    assert!(
        imported["loaded_count"].as_u64().unwrap_or(0) >= 2,
        "{P}: {imported}"
    );
    let inspected = inspect_mesh(&sb, "usd2", "Box", P);
    assert_inspect_box(
        P,
        "reimport_box",
        &inspected,
        [1.0, -2.0, 0.5],
        [2.0, 2.0, 2.0],
        1e-3,
    );
    assert!(
        scene_materials_has(&sb, "usd2", "Red", P),
        "{P}: imported Red material missing"
    );
}

fn json_bounds(v: &Value) -> ([f64; 3], [f64; 3]) {
    (
        json_vec3(&v["bbox"]["min"]),
        json_vec3(&v["bbox"]["max"]),
    )
}

/// P-BB-13D-S04-2: Handcrafted USDA fixtures test OpenUSD header defaults
/// (Y-up, cm) vs explicit Z-up/m, per-vertex vs faceVarying attribute
/// expansion, material/camera/lights import, re-export parity, and refusals.
#[test]
fn t13d_s04_usda_fixture_axis_unit_normals_and_refusals() {
    const P: &str = "P-BB-13D-S04-2";
    let sb = Sandbox::new("t13-s04-2").unwrap();
    fs::create_dir_all(sb.path("out")).unwrap();
    fs::create_dir_all(sb.path("in")).unwrap();

    // Default Y-up/cm fixture, per-vertex normals/uv/colors, asymmetric box.
    let yup_text = usda_box_fixture(
        "    defaultPrim = \"World\"\n",
        [30.0, 20.0, 10.0],
        None,
        true,
        false,
        "",
    );
    sb.write_file("in/yup_cm.usda", yup_text.as_bytes()).expect("write fixture");
    let _ = run_blood(&sb, "y", SIMPLE_BOX_SCRIPT, true, &[], P);
    reset_scene(&sb, "y", P);
    let res = import_cli(&sb, "y", &sb.path("in/yup_cm.usda"), P);
    assert!(
        res["loaded_count"].as_u64().unwrap_or(0) >= 1,
        "{P}: {res}"
    );
    let names = scene_names(&sb, "y", P);
    let yname = names.first().cloned().expect("Y-up mesh missing");
    let v = inspect_mesh(&sb, "y", &yname, P);
    assert_closed_inspect(P, "yup_cm", &v);
    assert_eq!(v["triangles"].as_u64(), Some(12), "{P}: yup triangles");
    let (mn, mx) = json_bounds(&v);
    vec3_near(P, "yup_cm.min", mn, [-0.3, -0.1, -0.2], 1e-3);
    vec3_near(P, "yup_cm.max", mx, [0.3, 0.1, 0.2], 1e-3);
    near(
        P,
        "yup_cm.volume",
        json_num(&v["signed_volume"]),
        0.048,
        1e-4,
    );
    let (ryup, _) = export_cli(&sb, "y", "out/yup_reexport.usda", json!({}), P);
    let yreedoc = parse_usda(&fs::read_to_string(&ryup).unwrap());
    assert_eq!(yreedoc.up_axis, "Z", "{P}: re-export upAxis");
    near(P, "re-export mpu", yreedoc.meters_per_unit, 1.0, 1e-12);
    assert_eq!(
        yreedoc.normals.len(),
        yreedoc.face_indices.len(),
        "{P}: per-vertex normals not expanded to corners"
    );
    assert_usda_normals(P, "yup_reexport", &yreedoc, 0.5);
    assert_eq!(
        yreedoc.st.len(),
        yreedoc.face_indices.len(),
        "{P}: per-vertex st not expanded"
    );
    assert_eq!(
        yreedoc.display_color.len(),
        yreedoc.face_indices.len(),
        "{P}: per-vertex displayColor not expanded"
    );

    // Z-up/metres fixture with faceVarying normals/uv/color, material, camera,
    // and three light primitives + translation xformOp.
    let extra = "    def Camera \"Cam\"\n    {\n        matrix4d xformOp:transform = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (5, 0, 0, 1) )\n        uniform token[] xformOpOrder = [\"xformOp:transform\"]\n        token projection = \"perspective\"\n        float focalLength = 50\n        float verticalAperture = 24\n        float horizontalAperture = 36\n        float2 clippingRange = (0.2, 500)\n    }\n    def SphereLight \"Key\"\n    {\n        matrix4d xformOp:transform = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (2, 3, 4, 1) )\n        uniform token[] xformOpOrder = [\"xformOp:transform\"]\n        color3f inputs:color = (1, 0.8, 0.6)\n        float inputs:intensity = 250\n    }\n    def DistantLight \"Sun\"\n    {\n        matrix4d xformOp:transform = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 5, 1) )\n        uniform token[] xformOpOrder = [\"xformOp:transform\"]\n        color3f inputs:color = (1, 1, 1)\n        float inputs:intensity = 3\n    }\n    def RectLight \"Panel\"\n    {\n        matrix4d xformOp:transform = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (-2, 0, 2, 1) )\n        uniform token[] xformOpOrder = [\"xformOp:transform\"]\n        color3f inputs:color = (0.5, 0.5, 1)\n        float inputs:intensity = 100\n    }\n";
    let zup_text = usda_box_fixture(
        "    defaultPrim = \"World\"\n    metersPerUnit = 1\n    upAxis = \"Z\"\n",
        [1.0, 1.0, 1.0],
        Some([2.0, 3.0, 4.0]),
        false,
        true,
        extra,
    );
    sb.write_file("in/zup_m.usda", zup_text.as_bytes()).expect("write fixture");
    let _ = run_blood(&sb, "z", SIMPLE_BOX_SCRIPT, true, &[], P);
    reset_scene(&sb, "z", P);
    let res = import_cli(&sb, "z", &sb.path("in/zup_m.usda"), P);
    assert_eq!(
        res["datablocks"]["lights"].as_array().map_or(0, Vec::len),
        3,
        "{P}: light datablocks: {res}"
    );
    assert!(
        res["datablocks"]["cameras"]
            .as_array()
            .is_some_and(|c| !c.is_empty()),
        "{P}: camera datablock missing: {res}"
    );
    let zname = scene_names(&sb, "z", P)
        .into_iter()
        .next()
        .expect("Z-up mesh missing");
    let zv = inspect_mesh(&sb, "z", &zname, P);
    assert_inspect_box(P, "zup_m", &zv, [2.0, 3.0, 4.0], [2.0, 2.0, 2.0], 1e-3);
    assert!(
        scene_materials_has(&sb, "z", "Red", P),
        "{P}: imported Red material missing"
    );
    let (rz, _) = export_cli(&sb, "z", "out/zup_reexport.usda", json!({}), P);
    let zdoc = parse_usda(&fs::read_to_string(&rz).unwrap());
    assert_eq!(zdoc.up_axis, "Z", "{P}: zup re-export header");
    assert_usda_normals(P, "zup_reexport", &zdoc, 0.99);
    assert_eq!(
        zdoc.st.len(),
        zdoc.face_indices.len(),
        "{P}: faceVarying st count"
    );
    assert_eq!(
        zdoc.display_color.len(),
        zdoc.face_indices.len(),
        "{P}: faceVarying displayColor count"
    );
    let red = zdoc
        .materials
        .iter()
        .find(|m| m.name == "Red")
        .expect("Red material not re-exported");
    vec3_near(P, "Red.diffuse", red.diffuse, [0.25, 0.5, 0.75], 1e-4);
    near(P, "Red.metallic", red.metallic, 0.4, 1e-4);
    near(P, "Red.roughness", red.roughness, 0.3, 1e-4);
    assert_eq!(
        zdoc.mesh_binding, "/World/Materials/Red",
        "{P}: re-export material binding"
    );
    let cf = zdoc
        .camera_focal
        .expect("camera focal missing after re-export");
    near(P, "camera.focal", cf, 50.0, 1e-3);
    let (cn, cfar) = zdoc.camera_clip.expect("camera clip missing");
    near(P, "camera.near", cn, 0.2, 1e-3);
    near(P, "camera.far", cfar, 500.0, 1e-3);
    assert_eq!(
        zdoc.light_type, "SphereLight",
        "{P}: light type after re-export"
    );
    let lc = zdoc.light_color.expect("light color missing");
    vec3_near(P, "light.color", lc, [1.0, 0.8, 0.6], 1e-3);
    let li = zdoc.light_intensity.expect("light intensity missing");
    assert!(
        li.is_finite() && li > 0.0,
        "{P}: light intensity after re-export {li}"
    );

    // Refusals: malformed/no-prim USDA is BLENDER_ERROR, binary containers are
    // INVALID_STATE, and the existing scene remains unchanged.
    let _ = run_blood(&sb, "refu", SIMPLE_BOX_SCRIPT, true, &[], P);
    let before = rpc_ok(&sb, "refu", "scene.inspect", json!({"detail": true}), P);
    sb.write_file("in/bad.usda", b"#usda 1.0\nnot valid\n").expect("write fixture");
    sb.write_file(
        "in/empty.usda",
        b"#usda 1.0\n(\n    defaultPrim = \"World\"\n)\n",
    ).expect("write fixture");
    sb.write_file("in/noheader.usda", b"hello\n").expect("write fixture");
    sb.write_file("in/bad.usdc", b"PXR-USDC\n").expect("write fixture");
    sb.write_file("in/bad.usdz", b"PK\x03\x04\n").expect("write fixture");
    for (rel, code) in [
        ("in/bad.usda", "BLENDER_ERROR"),
        ("in/empty.usda", "BLENDER_ERROR"),
        ("in/noheader.usda", "BLENDER_ERROR"),
        ("in/bad.usdc", "INVALID_STATE"),
        ("in/bad.usdz", "INVALID_STATE"),
    ] {
        let _ = rpc_err_code(
            &sb,
            "refu",
            "asset.import",
            json!({"path": sb.path(rel).to_string_lossy()}),
            code,
            P,
        );
        let after = rpc_ok(&sb, "refu", "scene.inspect", json!({"detail": true}), P);
        assert_eq!(before, after, "{P}: failed import mutated scene for {rel}");
    }
}

/// P-BB-13D-S04-3: Suspected mesh transform-order bug (usd.rs:492-499).
/// A Y-up/cm mesh with local xformOp translation must be placed by
/// world_fix * xform, not xform * world_fix. Assert the true invariant.
#[test]
#[ignore = "known-bug: crates/ba-commands/src/native_assets_ops/usd.rs:499 — local xformOp is stored via set_matrix then world_fix applied to vertices, so translation is not scaled (xform * world_fix instead of world_fix * xform)"]
fn t13d_s04_suspected_usda_mesh_transform_order() {
    const P: &str = "P-BB-13D-S04-3";
    let sb = Sandbox::new("t13-s04-3").unwrap();
    fs::create_dir_all(sb.path("in")).unwrap();
    let text = usda_box_fixture(
        "    defaultPrim = \"World\"\n",
        [50.0, 50.0, 50.0],
        Some([100.0, 0.0, 0.0]),
        false,
        false,
        "",
    );
    sb.write_file("in/translated_cm.usda", text.as_bytes()).expect("write fixture");
    let _ = run_blood(&sb, "tr", SIMPLE_BOX_SCRIPT, true, &[], P);
    reset_scene(&sb, "tr", P);
    let _ = import_cli(&sb, "tr", &sb.path("in/translated_cm.usda"), P);
    let name = scene_names(&sb, "tr", P)
        .into_iter()
        .next()
        .expect("mesh missing");
    let v = inspect_mesh(&sb, "tr", &name, P);
    // 100 cm cube translated +100 cm in stage X -> 1 m cube at world (1,0,0).
    assert_inspect_box(
        P,
        "transformed_cm",
        &v,
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        1e-3,
    );
}

/// P-BB-13D-S04-4: Suspected multi-material GeomSubset gap (usd.rs describes
/// GeomSubsets but ignores them). A mesh with Red/Blue face subsets must keep
/// both per-face material assignments on OBJ re-export.
#[test]
fn t13d_s04_usda_multi_material_geomsubset_geometry() {
    const P: &str = "P-BB-13D-S04-4";
    let sb = Sandbox::new("t13-s04-4").unwrap();
    fs::create_dir_all(sb.path("out")).unwrap();
    fs::create_dir_all(sb.path("in")).unwrap();
    let text = r#"#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{
    def Scope "Materials"
    {
        def Material "Red"
        {
            token outputs:surface.connect = </World/Materials/Red/PreviewSurface.outputs:surface>
            def Shader "PreviewSurface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.8, 0.1, 0.1)
                color3f inputs:emissiveColor = (0, 0, 0)
                float inputs:metallic = 0.2
                float inputs:roughness = 0.35
                float inputs:opacity = 1
                token outputs:surface
            }
        }
        def Material "Blue"
        {
            token outputs:surface.connect = </World/Materials/Blue/PreviewSurface.outputs:surface>
            def Shader "PreviewSurface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.1, 0.2, 0.8)
                color3f inputs:emissiveColor = (0, 0, 0)
                float inputs:metallic = 0.5
                float inputs:roughness = 0.6
                float inputs:opacity = 1
                token outputs:surface
            }
        }
    }
    def Mesh "Split"
    {
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 3, 0, 4, 7, 1, 2, 6, 5]
        point3f[] points = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
        rel material:binding = </World/Materials/Red>
        def GeomSubset "RedFaces"
        {
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices = [0, 1, 2]
            rel material:binding = </World/Materials/Red>
        }
        def GeomSubset "BlueFaces"
        {
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices = [3, 4, 5]
            rel material:binding = </World/Materials/Blue>
        }
    }
}
"#;
    sb.write_file("in/split.usda", text.as_bytes()).expect("write fixture");
    let _ = run_blood(&sb, "mm", SIMPLE_BOX_SCRIPT, true, &[], P);
    reset_scene(&sb, "mm", P);
    let _ = import_cli(&sb, "mm", &sb.path("in/split.usda"), P);
    let name = scene_names(&sb, "mm", P)
        .into_iter()
        .next()
        .expect("mesh missing");
    let v = inspect_mesh(&sb, "mm", &name, P);
    assert_inspect_box(P, "split", &v, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-3);
}

/// P-BB-13D-S04-4: Per-face GeomSubset material assignments must survive
/// import and OBJ re-export.
#[test]
#[ignore = "known-bug: crates/ba-commands/src/native_assets_ops/usd.rs:482 — nested GeomSubset material:binding subsets are ignored; only the mesh-level binding is read"]
fn t13d_s04_suspected_usda_multi_material_geomsubset() {
    const P: &str = "P-BB-13D-S04-4";
    let sb = Sandbox::new("t13-s04-4b").unwrap();
    fs::create_dir_all(sb.path("out")).unwrap();
    fs::create_dir_all(sb.path("in")).unwrap();
    let text = r#"#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{
    def Scope "Materials"
    {
        def Material "Red"
        {
            token outputs:surface.connect = </World/Materials/Red/PreviewSurface.outputs:surface>
            def Shader "PreviewSurface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.8, 0.1, 0.1)
                color3f inputs:emissiveColor = (0, 0, 0)
                float inputs:metallic = 0.2
                float inputs:roughness = 0.35
                float inputs:opacity = 1
                token outputs:surface
            }
        }
        def Material "Blue"
        {
            token outputs:surface.connect = </World/Materials/Blue/PreviewSurface.outputs:surface>
            def Shader "PreviewSurface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.1, 0.2, 0.8)
                color3f inputs:emissiveColor = (0, 0, 0)
                float inputs:metallic = 0.5
                float inputs:roughness = 0.6
                float inputs:opacity = 1
                token outputs:surface
            }
        }
    }
    def Mesh "Split"
    {
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 3, 0, 4, 7, 1, 2, 6, 5]
        point3f[] points = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
        rel material:binding = </World/Materials/Red>
        def GeomSubset "RedFaces"
        {
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices = [0, 1, 2]
            rel material:binding = </World/Materials/Red>
        }
        def GeomSubset "BlueFaces"
        {
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices = [3, 4, 5]
            rel material:binding = </World/Materials/Blue>
        }
    }
}
"#;
    sb.write_file("in/split.usda", text.as_bytes()).expect("write fixture");
    let _ = run_blood(&sb, "mm", SIMPLE_BOX_SCRIPT, true, &[], P);
    reset_scene(&sb, "mm", P);
    let _ = import_cli(&sb, "mm", &sb.path("in/split.usda"), P);
    let name = scene_names(&sb, "mm", P)
        .into_iter()
        .next()
        .expect("mesh missing");
    let _ = inspect_mesh(&sb, "mm", &name, P);
    let (obj_path, _) = export_cli(&sb, "mm", "out/split.obj", json!({}), P);
    let parsed = parse_obj(&fs::read_to_string(&obj_path).unwrap());
    let used: HashSet<String> = parsed.usemtls.iter().cloned().collect();
    assert!(
        used.contains("Red") && used.contains("Blue"),
        "{P}: per-face GeomSubset materials lost; usemtl = {:?}",
        parsed.usemtls
    );
}


/// P-BB-13D-S04-5: Shrinkable property over anisotropic box dimensions/centres
/// exported to USDA: independent numeric parser checks bounds/volume/topology/
/// normals/material, then fresh-session re-import matches mesh.inspect.
#[test]
fn t13d_s04_usda_export_reimport_property() {
    const P: &str = "P-BB-13D-S04-5";
    let sb = Sandbox::new("t13-s04-5").unwrap();
    fs::create_dir_all(sb.path("out")).unwrap();
    bb_property(
        P,
        5,
        gens::tuple((
            gens::i32_range(1..=4),
            gens::i32_range(1..=4),
            gens::i32_range(1..=4),
            gens::i32_range(-4..=4),
            gens::i32_range(-4..=4),
            gens::i32_range(-4..=4),
        )),
        |_cx, (sxi, syi, szi, xi, yi, zi)| {
            let size = [
                f64::from(sxi) * 0.25,
                f64::from(syi) * 0.25,
                f64::from(szi) * 0.25,
            ];
            let center = [
                f64::from(xi) * 0.25,
                f64::from(yi) * 0.25,
                f64::from(zi) * 0.25,
            ];
            let args = vec![
                arg_f("sx", size[0]),
                arg_f("sy", size[1]),
                arg_f("sz", size[2]),
                arg_f("x", center[0]),
                arg_f("y", center[1]),
                arg_f("z", center[2]),
            ];
            let _ = run_blood(&sb, "usdp", USD_PBT_SCRIPT, true, &args, P);
            let (path, _) = export_cli(&sb, "usdp", "out/pbt_case.usda", json!({}), P);
            let doc = parse_usda(&fs::read_to_string(&path).unwrap());
            assert_eq!(doc.up_axis, "Z", "{P}: upAxis");
            near(P, "mpu", doc.meters_per_unit, 1.0, 1e-12);
            assert_eq!(
                doc.face_counts.iter().sum::<usize>(),
                doc.face_indices.len(),
                "{P}: counts/indices mismatch"
            );
            let mesh = usda_trimesh(&doc);
            assert_box_trimesh(P, "pbt_usda", &mesh, center, size, 1e-4);
            assert_eq!(doc.mesh_binding, "/World/Materials/Red", "{P}: binding");
            let red = doc
                .materials
                .iter()
                .find(|m| m.name == "Red")
                .expect("Red material missing");
            vec3_near(P, "Red.diffuse", red.diffuse, [0.8, 0.1, 0.1], 1e-3);
            near(P, "Red.metallic", red.metallic, 0.2, 1e-3);
            near(P, "Red.roughness", red.roughness, 0.35, 1e-3);
            if !doc.normals.is_empty() {
                assert_usda_normals(P, "pbt_usda", &doc, 0.5);
            }
            let _ = run_blood(&sb, "usdi", SIMPLE_BOX_SCRIPT, true, &[], P);
            reset_scene(&sb, "usdi", P);
            let _ = import_cli(&sb, "usdi", &path, P);
            let name = scene_names(&sb, "usdi", P)
                .into_iter()
                .next()
                .expect("imported pbt mesh missing");
            let inspected = inspect_mesh(&sb, "usdi", &name, P);
            assert_inspect_box(P, "pbt_import", &inspected, center, size, 1e-3);
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// Independent OBJ / MTL parser
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ObjCorner {
    v: u32,
    vt: Option<usize>,
    vn: Option<usize>,
}

struct ObjFace {
    object: String,
    #[allow(dead_code)]
    material: Option<String>,
    corners: Vec<ObjCorner>,
}

#[derive(Default)]
struct ObjParsed {
    positions: Vec<[f64; 3]>,
    uvs: Vec<[f64; 2]>,
    normals: Vec<[f64; 3]>,
    objects: Vec<String>,
    usemtls: Vec<String>,
    mtllib: Option<String>,
    faces: Vec<ObjFace>,
}

fn resolve_obj_index(raw: i64, len: usize, what: &str) -> u32 {
    assert!(raw != 0, "OBJ {what}: zero index");
    let resolved = if raw > 0 {
        raw - 1
    } else {
        i64::try_from(len).unwrap() + raw
    };
    assert!(
        resolved >= 0 && (resolved as usize) < len,
        "OBJ {what}: index {raw} outside 1..={len}"
    );
    resolved as u32
}

fn parse_obj(text: &str) -> ObjParsed {
    let mut out = ObjParsed::default();
    let mut current_object = "default".to_owned();
    let mut current_material: Option<String> = None;
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        let rest = line[key.len()..].trim();
        match key {
            "v" => {
                let nums: Vec<f64> = parts
                    .take(3)
                    .map(|s| s.parse::<f64>().expect("OBJ vertex number"))
                    .collect();
                assert_eq!(nums.len(), 3, "OBJ bad vertex line: {line}");
                out.positions.push([nums[0], nums[1], nums[2]]);
            }
            "vt" => {
                let nums: Vec<f64> = parts
                    .take(2)
                    .map(|s| s.parse::<f64>().expect("OBJ vt number"))
                    .collect();
                assert_eq!(nums.len(), 2, "OBJ bad vt line: {line}");
                out.uvs.push([nums[0], nums[1]]);
            }
            "vn" => {
                let nums: Vec<f64> = parts
                    .take(3)
                    .map(|s| s.parse::<f64>().expect("OBJ vn number"))
                    .collect();
                assert_eq!(nums.len(), 3, "OBJ bad vn line: {line}");
                out.normals.push([nums[0], nums[1], nums[2]]);
            }
            "o" => {
                current_object = rest.to_owned();
                out.objects.push(current_object.clone());
            }
            "usemtl" => {
                let name = rest.to_owned();
                out.usemtls.push(name.clone());
                current_material = Some(name);
            }
            "mtllib" => {
                out.mtllib = Some(rest.to_owned());
            }
            "f" => {
                let mut corners = Vec::new();
                for tok in parts {
                    let mut seg = tok.split('/');
                    let vraw = seg
                        .next()
                        .unwrap_or("")
                        .parse::<i64>()
                        .expect("OBJ face v index");
                    let v = resolve_obj_index(vraw, out.positions.len(), "v");
                    let vt = match seg.next().filter(|s| !s.is_empty()) {
                        Some(s) => Some(resolve_obj_index(
                            s.parse::<i64>().expect("OBJ face vt index"),
                            out.uvs.len(),
                            "vt",
                        ) as usize),
                        None => None,
                    };
                    let vn = match seg.next().filter(|s| !s.is_empty()) {
                        Some(s) => Some(resolve_obj_index(
                            s.parse::<i64>().expect("OBJ face vn index"),
                            out.normals.len(),
                            "vn",
                        ) as usize),
                        None => None,
                    };
                    corners.push(ObjCorner { v, vt, vn });
                }
                out.faces.push(ObjFace {
                    object: current_object.clone(),
                    material: current_material.clone(),
                    corners,
                });
            }
            _ => {}
        }
    }
    out
}

fn obj_to_trimesh(parsed: &ObjParsed, y_up_inverse: bool) -> TriMesh {
    let positions: Vec<[f64; 3]> = parsed
        .positions
        .iter()
        .map(|&p| {
            if y_up_inverse {
                [p[0], -p[2], p[1]]
            } else {
                p
            }
        })
        .collect();
    let mut indices = Vec::new();
    for face in &parsed.faces {
        let ring: Vec<u32> = face.corners.iter().map(|c| c.v).collect();
        for i in 1..ring.len().saturating_sub(1) {
            indices.push([ring[0], ring[i], ring[i + 1]]);
        }
    }
    TriMesh {
        positions,
        normals: Vec::new(),
        indices,
    }
}

fn obj_object_bounds(parsed: &ObjParsed, object: &str) -> Option<([f64; 3], [f64; 3])> {
    let mut verts: HashSet<u32> = HashSet::new();
    for face in &parsed.faces {
        if face.object == object {
            for c in &face.corners {
                verts.insert(c.v);
            }
        }
    }
    if verts.is_empty() {
        return None;
    }
    let selected: Vec<[f64; 3]> = verts
        .iter()
        .map(|&vi| parsed.positions[vi as usize])
        .collect();
    Some(bounds3(&selected))
}

#[derive(Default)]
struct MtlMat {
    kd: [f64; 3],
    d: f64,
    pr: f64,
    pm: f64,
    ke: [f64; 3],
}

fn parse_rgb(fields: &[&str]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for (slot, field) in out.iter_mut().zip(fields) {
        if let Ok(v) = field.parse::<f64>() {
            *slot = v;
        }
    }
    out
}

fn parse_mtl(text: &str) -> HashMap<String, MtlMat> {
    let mut map: HashMap<String, MtlMat> = HashMap::new();
    let mut current = String::new();
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        let rest: Vec<&str> = parts.collect();
        match key {
            "newmtl" => {
                current = rest.join(" ");
                map.insert(
                    current.clone(),
                    MtlMat {
                        d: 1.0,
                        ..MtlMat::default()
                    },
                );
            }
            "Kd" if !current.is_empty() => {
                if let Some(m) = map.get_mut(&current) {
                    m.kd = parse_rgb(&rest);
                }
            }
            "Ke" if !current.is_empty() => {
                if let Some(m) = map.get_mut(&current) {
                    m.ke = parse_rgb(&rest);
                }
            }
            "d" if !current.is_empty() => {
                if let Some(m) = map.get_mut(&current)
                    && let Some(v) = rest.first().and_then(|s| s.parse::<f64>().ok())
                {
                    m.d = v;
                }
            }
            "Pr" if !current.is_empty() => {
                if let Some(m) = map.get_mut(&current)
                    && let Some(v) = rest.first().and_then(|s| s.parse::<f64>().ok())
                {
                    m.pr = v;
                }
            }
            "Pm" if !current.is_empty() => {
                if let Some(m) = map.get_mut(&current)
                    && let Some(v) = rest.first().and_then(|s| s.parse::<f64>().ok())
                {
                    m.pm = v;
                }
            }
            _ => {}
        }
    }
    map
}

/// P-BB-13D-S04-6: Multi-object/multi-material OBJ+MTL roundtrip with real
/// vt/vn parser, Y-up/Z-up conversion, handcrafted negative-index/n-gon
/// fixture import, and multi-frame animated OBJ sequence export.
#[test]
fn t13d_s04_obj_mtl_multi_object_uv_normals_and_roundtrip() {
    const P: &str = "P-BB-13D-S04-6";
    let sb = Sandbox::new("t13-s04-6").unwrap();
    fs::create_dir_all(sb.path("out")).unwrap();
    fs::create_dir_all(sb.path("in")).unwrap();
    let _ = run_blood(&sb, "obj", OBJ_SCENE_SCRIPT, true, &[], P);

    let (obj_path, resp) = export_cli(&sb, "obj", "out/scene.obj", json!({}), P);
    assert_eq!(resp["format"].as_str(), Some("obj"), "{P}: format");
    let mtl_path = sb.path("out/scene.mtl");
    let obj_text = fs::read_to_string(&obj_path).unwrap();
    let mtl_text = fs::read_to_string(&mtl_path).unwrap();
    let parsed = parse_obj(&obj_text);
    let mut parsed_objects = parsed.objects.clone();
    parsed_objects.sort();
    assert_eq!(
        parsed_objects,
        vec!["Alpha".to_owned(), "Beta".to_owned()],
        "{P}: objects"
    );
    assert_eq!(parsed.mtllib.as_deref(), Some("scene.mtl"), "{P}: mtllib");
    let used: HashSet<String> = parsed.usemtls.iter().cloned().collect();
    assert!(
        used.contains("Red") && used.contains("Blue"),
        "{P}: usemtl set {:?}",
        parsed.usemtls
    );
    assert!(obj_text.contains("o Alpha") && obj_text.contains("o Beta"));
    assert_eq!(parsed.uvs.len(), 42, "{P}: vt count 36+6");
    assert!(
        parsed.uvs.iter().any(|uv| uv[0].abs() < 1e-5)
            && parsed.uvs.iter().any(|uv| (uv[0] - 1.0).abs() < 1e-5)
            && parsed.uvs.iter().any(|uv| uv[1].abs() < 1e-5)
            && parsed.uvs.iter().any(|uv| (uv[1] - 1.0).abs() < 1e-5),
        "{P}: vt does not cover 0 and 1"
    );
    assert!(!parsed.normals.is_empty(), "{P}: vn missing");
    for (i, n) in parsed.normals.iter().enumerate() {
        near(P, &format!("vn[{i}].len"), len3(*n), 1.0, 1e-4);
    }
    let mut pos_corners = 0usize;
    for face in &parsed.faces {
        for c in &face.corners {
            pos_corners += 1;
            assert!((c.v as usize) < parsed.positions.len());
            assert!(c.vt.is_some_and(|i| i < parsed.uvs.len()));
            if let Some(vn) = c.vn {
                assert!(vn < parsed.normals.len());
            }
        }
    }
    assert!(pos_corners > 0, "{P}: no OBJ face corners");
    let alpha_raw = obj_object_bounds(&parsed, "Alpha").expect("Alpha faces missing");
    vec3_near(P, "Alpha.yup.min", alpha_raw.0, [-1.0, -0.25, -0.5], 1e-4);
    vec3_near(P, "Alpha.yup.max", alpha_raw.1, [1.0, 0.25, 0.5], 1e-4);
    let beta_raw = obj_object_bounds(&parsed, "Beta").expect("Beta faces missing");
    vec3_near(P, "Beta.yup.min", beta_raw.0, [-0.5, 1.0, -0.5], 1e-4);
    vec3_near(P, "Beta.yup.max", beta_raw.1, [0.5, 1.0, 0.5], 1e-4);

    let mats = parse_mtl(&mtl_text);
    let red = mats.get("Red").expect("Red missing from MTL");
    vec3_near(P, "Red.Kd", red.kd, [0.8, 0.1, 0.1], 1e-5);
    near(P, "Red.Pr", red.pr, 0.35, 1e-5);
    near(P, "Red.Pm", red.pm, 0.2, 1e-5);
    near(P, "Red.d", red.d, 1.0, 1e-5);
    let blue = mats.get("Blue").expect("Blue missing from MTL");
    vec3_near(P, "Blue.Kd", blue.kd, [0.1, 0.2, 0.8], 1e-5);
    near(P, "Blue.Pr", blue.pr, 0.6, 1e-5);
    near(P, "Blue.Pm", blue.pm, 0.5, 1e-5);
    // Baku stores emission as radiance = color * strength (0.2,0.3,0.4)*2.0,
    // and OBJ MTL has no separate strength channel, so Ke carries the radiance.
    vec3_near(P, "Blue.Ke", blue.ke, [0.4, 0.6, 0.8], 1e-5);

    // Fresh-session import: geometry returns to Z-up, materials and UVs persist.
    let _ = run_blood(&sb, "obji", SIMPLE_BOX_SCRIPT, true, &[], P);
    reset_scene(&sb, "obji", P);
    let _ = import_cli(&sb, "obji", &obj_path, P);
    let names = scene_names(&sb, "obji", P);
    assert!(
        names.iter().any(|n| n == "Alpha"),
        "{P}: Alpha missing in {names:?}"
    );
    assert!(
        names.iter().any(|n| n == "Beta"),
        "{P}: Beta missing in {names:?}"
    );
    let alpha = inspect_mesh(&sb, "obji", "Alpha", P);
    assert_inspect_box(P, "Alpha", &alpha, [0.0, 0.0, 0.0], [2.0, 1.0, 0.5], 1e-4);
    let beta = inspect_mesh(&sb, "obji", "Beta", P);
    assert_eq!(beta["triangles"].as_u64(), Some(2), "{P}: Beta triangles");
    assert_eq!(
        beta["watertight"].as_bool(),
        Some(false),
        "{P}: Beta watertight"
    );
    assert_eq!(
        beta["boundary_edges"].as_u64(),
        Some(4),
        "{P}: Beta boundary edges"
    );
    let (bmn, bmx) = json_bounds(&beta);
    vec3_near(P, "Beta.zup.min", bmn, [-0.5, -0.5, 1.0], 1e-4);
    vec3_near(P, "Beta.zup.max", bmx, [0.5, 0.5, 1.0], 1e-4);
    assert!(
        scene_materials_has(&sb, "obji", "Red", P)
            && scene_materials_has(&sb, "obji", "Blue", P),
        "{P}: imported materials missing"
    );

    let (rt_path, _) = export_cli(&sb, "obji", "out/roundtrip.obj", json!({}), P);
    let rt = parse_obj(&fs::read_to_string(&rt_path).unwrap());
    assert!(!rt.uvs.is_empty(), "{P}: roundtrip lost vt");
    assert!(!rt.normals.is_empty(), "{P}: roundtrip lost vn");
    for (i, n) in rt.normals.iter().enumerate() {
        near(P, &format!("roundtrip vn[{i}].len"), len3(*n), 1.0, 1e-4);
    }
    let rt_alpha = obj_object_bounds(&rt, "Alpha").expect("roundtrip Alpha missing");
    vec3_near(P, "roundtrip.Alpha.min", rt_alpha.0, [-1.0, -0.25, -0.5], 1e-4);
    vec3_near(P, "roundtrip.Alpha.max", rt_alpha.1, [1.0, 0.25, 0.5], 1e-4);

    // Handcrafted fixture with two objects, negative indices, n-gon, vt/vn.
    let fixture = r#"mtllib fixture.mtl
o Prism
v 0 0 0
v 1 0 0
v 0 1 0
v 0 0 1
v 1 0 1
v 0 1 1
v 2 0 0
v 3 0 0
v 3 1 0
v 2 1 0
v 2.5 0.5 1
vt 0 0
vt 1 0
vt 0 1
vt 0 0
vt 1 0
vt 0 1
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vt 0.5 0.5
vn 0 0 1
vn 0 0 1
vn 0 0 1
vn 0 0 1
vn 0 0 1
vn 0 0 1
vn 0 0 1
vn 0 0 1
vn 0 0 1
vn 0 0 1
vn 0 0 1
usemtl MatA
f 1/1/1 3/3/1 2/2/1
f 4/4/1 5/5/1 6/6/1
f 1/1/1 2/2/1 5/5/1 4/4/1
f 2/2/1 3/3/1 6/6/1 5/5/1
f 3/3/1 1/1/1 4/4/1 6/6/1
o Pyramid
usemtl MatB
f 7/7/1 8/8/1 11/11/1
f 8/8/1 9/9/1 11/11/1
f 9/9/1 10/10/1 11/11/1
f 10/10/1 7/7/1 11/11/1
f -5/-5/-1 -2/-2/-1 -3/-3/-1 -4/-4/-1
"#;
    let fixture_mtl = r#"newmtl MatA
Kd 0.2 0.3 0.4
d 1
Pr 0.5
Pm 0
Ke 0 0 0
illum 2
newmtl MatB
Kd 0.7 0.6 0.5
d 1
Pr 0.4
Pm 0.1
Ke 0 0 0
illum 2
"#;
    sb.write_file("in/fixture.obj", fixture.as_bytes()).expect("write fixture");
    sb.write_file("in/fixture.mtl", fixture_mtl.as_bytes()).expect("write fixture");
    let _ = run_blood(&sb, "objfix", SIMPLE_BOX_SCRIPT, true, &[], P);
    reset_scene(&sb, "objfix", P);
    let _ = import_cli(&sb, "objfix", &sb.path("in/fixture.obj"), P);
    let fnames = scene_names(&sb, "objfix", P);
    assert!(
        fnames.iter().any(|n| n == "Prism"),
        "{P}: Prism missing in {fnames:?}"
    );
    assert!(
        fnames.iter().any(|n| n == "Pyramid"),
        "{P}: Pyramid missing in {fnames:?}"
    );
    let prism = inspect_mesh(&sb, "objfix", "Prism", P);
    assert_closed_inspect(P, "Prism", &prism);
    near(P, "Prism.volume", json_num(&prism["signed_volume"]), 0.5, 1e-4);
    // OBJ import converts Y-up (x, y, z) -> Z-up (x, -z, y), so z in [0, 1] maps to y in [-1, 0].
    bounds_near_inspect(P, "Prism", &prism, [0.0, -1.0, 0.0], [1.0, 0.0, 1.0], 1e-4);
    let pyr = inspect_mesh(&sb, "objfix", "Pyramid", P);
    assert_closed_inspect(P, "Pyramid", &pyr);
    near(
        P,
        "Pyramid.volume",
        json_num(&pyr["signed_volume"]),
        1.0 / 3.0,
        1e-4,
    );
    bounds_near_inspect(P, "Pyramid", &pyr, [2.0, -1.0, 0.0], [3.0, 0.0, 1.0], 1e-4);
    let (frt_path, _) = export_cli(&sb, "objfix", "out/fixture_rt.obj", json!({}), P);
    let frt = parse_obj(&fs::read_to_string(&frt_path).unwrap());
    assert!(!frt.uvs.is_empty(), "{P}: fixture roundtrip lost vt");
    assert!(!frt.normals.is_empty(), "{P}: fixture roundtrip lost vn");
    for (i, n) in frt.normals.iter().enumerate() {
        near(P, &format!("fixture vn[{i}].len"), len3(*n), 1.0, 1e-4);
    }

    // Multi-frame OBJ sequence: interpolated x motion and sidecar MTLs.
    let _ = run_blood(&sb, "anim", ANIM_OBJ_SCRIPT, true, &[], P);
    let anim_resp = rpc_ok(
        &sb,
        "anim",
        "asset.export",
        json!({
            "path": sb.path("out/anim.obj").to_string_lossy(),
            "frame_start": 0,
            "frame_end": 2,
            "export_animations": true,
        }),
        P,
    );
    let files = anim_resp["files"]
        .as_array()
        .unwrap_or_else(|| panic!("{P}: files array missing: {anim_resp}"));
    assert_eq!(files.len(), 3, "{P}: frame files: {files:?}");
    let mut obj_bytes_sum = 0u64;
    for frame in 0..=2i64 {
        let frame_path = sb.path(format!("out/anim_{frame:04}.obj"));
        assert!(
            frame_path.exists(),
            "{P}: missing {}",
            frame_path.display()
        );
        assert!(
            sb.path(format!("out/anim_{frame:04}.mtl")).exists(),
            "{P}: missing sidecar MTL for frame {frame}"
        );
        obj_bytes_sum += fs::metadata(&frame_path).unwrap().len();
        let fp = parse_obj(&fs::read_to_string(&frame_path).unwrap());
        let sx: f64 = fp.positions.iter().map(|p| p[0]).sum::<f64>() / fp.positions.len() as f64;
        near(
            P,
            &format!("frame {frame} centroid x"),
            sx,
            0.5 * frame as f64,
            1e-3,
        );
        let (mn, mx) = bounds3(&fp.positions);
        vec3_near(
            P,
            &format!("frame {frame} size"),
            [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]],
            [1.0, 1.0, 1.0],
            1e-3,
        );
    }
    assert_eq!(
        anim_resp["bytes"].as_u64(),
        Some(obj_bytes_sum),
        "{P}: sequence bytes sum mismatch"
    );
}

// ---------------------------------------------------------------------------
// Independent STL helpers
// ---------------------------------------------------------------------------

struct BinaryStl {
    normals: Vec<[f64; 3]>,
    positions: Vec<[f64; 3]>,
    indices: Vec<[u32; 3]>,
}

fn parse_stl_binary(bytes: &[u8]) -> BinaryStl {
    assert!(bytes.len() >= 84, "STL shorter than 84 bytes");
    let count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
    assert_eq!(84 + count * 50, bytes.len(), "binary STL length mismatch");
    let mut normals = Vec::with_capacity(count);
    let mut positions = Vec::with_capacity(count * 3);
    let mut indices = Vec::with_capacity(count);
    let f = |off: usize| -> f64 {
        f64::from(f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()))
    };
    for i in 0..count {
        let off = 84 + i * 50;
        normals.push([f(off), f(off + 4), f(off + 8)]);
        let base = positions.len() as u32;
        for v in 0..3usize {
            let vo = off + 12 + v * 12;
            positions.push([f(vo), f(vo + 4), f(vo + 8)]);
        }
        indices.push([base, base + 1, base + 2]);
    }
    BinaryStl {
        normals,
        positions,
        indices,
    }
}

fn stl_ascii_from_mesh(name: &str, positions: &[[f64; 3]], tris: &[[u32; 3]]) -> String {
    let mut out = format!("solid {name}\n");
    for &[i0, i1, i2] in tris {
        let a = positions[i0 as usize];
        let b = positions[i1 as usize];
        let c = positions[i2 as usize];
        let n = unit3(cross3(sub3(b, a), sub3(c, a)));
        out.push_str(&format!(
            "  facet normal {} {} {}\n    outer loop\n",
            fmt_f64(n[0]),
            fmt_f64(n[1]),
            fmt_f64(n[2])
        ));
        for p in [a, b, c] {
            out.push_str(&format!(
                "      vertex {} {} {}\n",
                fmt_f64(p[0]),
                fmt_f64(p[1]),
                fmt_f64(p[2])
            ));
        }
        out.push_str("    endloop\n  endfacet\n");
    }
    out.push_str(&format!("endsolid {name}\n"));
    out
}

fn box_stl_ascii(name: &str, center: [f64; 3], size: [f64; 3]) -> String {
    let half = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
    let positions: Vec<[f64; 3]> = cube_corners(half)
        .iter()
        .map(|p| [p[0] + center[0], p[1] + center[1], p[2] + center[2]])
        .collect();
    stl_ascii_from_mesh(name, &positions, &box_indices())
}

/// P-BB-13D-S04-7: Binary STL export oracle (unit/outward facet normals,
/// volume, surface area), binary/ASCII/multi-solid import, binary header
/// beginning with "solid", plus apply_modifiers parity across OBJ/STL/PLY.
#[test]
fn t13d_s04_stl_binary_ascii_normals_volume_modifiers() {
    const P: &str = "P-BB-13D-S04-7";
    let sb = Sandbox::new("t13-s04-7").unwrap();
    fs::create_dir_all(sb.path("out")).unwrap();
    fs::create_dir_all(sb.path("in")).unwrap();
    let center = [0.3, -0.7, 1.1];
    let size = [2.0, 3.0, 0.5];

    let _ = run_blood(&sb, "stl", STL_BOX_SCRIPT, true, &[], P);
    let (stl_path, resp) = export_cli(&sb, "stl", "out/box.stl", json!({}), P);
    assert_eq!(resp["format"].as_str(), Some("stl"), "{P}: format");
    let bytes = fs::read(&stl_path).unwrap();
    assert!(
        bytes.starts_with(b"Baku binary STL"),
        "{P}: binary STL header"
    );
    let parsed = parse_stl_binary(&bytes);
    assert_eq!(parsed.indices.len(), 12, "{P}: tri count");
    for (i, n) in parsed.normals.iter().enumerate() {
        assert!(
            n.iter().all(|v| v.is_finite()),
            "{P}: normal {i} non-finite"
        );
        near(P, &format!("facet[{i}].normal.len"), len3(*n), 1.0, 1e-5);
        let [i0, i1, i2] = parsed.indices[i];
        let a = parsed.positions[i0 as usize];
        let b = parsed.positions[i1 as usize];
        let c = parsed.positions[i2 as usize];
        let geom = unit3(cross3(sub3(b, a), sub3(c, a)));
        assert!(
            dot3(*n, geom) > 0.999,
            "{P}: facet {i} normal inconsistent with winding: {}",
            dot3(*n, geom)
        );
        let centroid = [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ];
        let outward = dot3(*n, sub3(centroid, center));
        assert!(
            outward > 0.0,
            "{P}: facet {i} normal points inward: dot {outward}"
        );
    }
    let mesh = TriMesh {
        positions: parsed.positions.clone(),
        normals: Vec::new(),
        indices: parsed.indices.clone(),
    };
    assert_box_trimesh(P, "stl_box", &mesh, center, size, 1e-4);
    near(P, "stl_box.volume", mesh.signed_volume(), 3.0, 1e-4);
    near(P, "stl_box.area", mesh.surface_area(), 17.0, 1e-4);

    // Binary STL re-import.
    let _ = run_blood(&sb, "stli", SIMPLE_BOX_SCRIPT, true, &[], P);
    reset_scene(&sb, "stli", P);
    let _ = import_cli(&sb, "stli", &stl_path, P);
    let name = scene_names(&sb, "stli", P)
        .into_iter()
        .next()
        .expect("binary STL object missing");
    let bin_v = inspect_mesh(&sb, "stli", &name, P);
    assert_inspect_box(P, "stl_binary_import", &bin_v, center, size, 1e-4);

    // Equivalent ASCII STL fixture from the parsed binary triangles.
    let ascii = stl_ascii_from_mesh("Equiv", &parsed.positions, &parsed.indices);
    sb.write_file("in/equiv.stl", ascii.as_bytes()).expect("write fixture");
    reset_scene(&sb, "stli", P);
    let _ = import_cli(&sb, "stli", &sb.path("in/equiv.stl"), P);
    let names = scene_names(&sb, "stli", P);
    assert!(
        names.iter().any(|n| n == "Equiv"),
        "{P}: ASCII solid name in {names:?}"
    );
    let ascii_v = inspect_mesh(&sb, "stli", "Equiv", P);
    assert_inspect_box(P, "stl_ascii_import", &ascii_v, center, size, 1e-4);

    // Multi-solid ASCII STL fixture.
    let mut multi = String::new();
    multi.push_str(&box_stl_ascii("Left", [-2.0, 0.0, 0.0], [2.0, 2.0, 2.0]));
    multi.push_str(&box_stl_ascii("Right", [2.0, 0.0, 0.0], [1.0, 1.0, 1.0]));
    sb.write_file("in/multi.stl", multi.as_bytes()).expect("write fixture");
    reset_scene(&sb, "stli", P);
    let _ = import_cli(&sb, "stli", &sb.path("in/multi.stl"), P);
    let mnames = scene_names(&sb, "stli", P);
    assert!(
        mnames.iter().any(|n| n == "Left"),
        "{P}: Left missing in {mnames:?}"
    );
    assert!(
        mnames.iter().any(|n| n == "Right"),
        "{P}: Right missing in {mnames:?}"
    );
    let left = inspect_mesh(&sb, "stli", "Left", P);
    assert_inspect_box(
        P,
        "multi.Left",
        &left,
        [-2.0, 0.0, 0.0],
        [2.0, 2.0, 2.0],
        1e-4,
    );
    let right = inspect_mesh(&sb, "stli", "Right", P);
    assert_inspect_box(
        P,
        "multi.Right",
        &right,
        [2.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        1e-4,
    );

    // Binary STL whose 80-byte header starts with "solid" must still parse as
    // binary by exact file length.
    let mut tricky = bytes.clone();
    let hdr = b"solid tricky binary header";
    tricky[..hdr.len()].copy_from_slice(hdr);
    sb.write_file("in/tricky.stl", &tricky).expect("write fixture");
    reset_scene(&sb, "stli", P);
    let _ = import_cli(&sb, "stli", &sb.path("in/tricky.stl"), P);
    let tname = scene_names(&sb, "stli", P)
        .into_iter()
        .next()
        .expect("tricky STL object missing");
    let tricky_v = inspect_mesh(&sb, "stli", &tname, P);
    assert_inspect_box(
        P,
        "stl_solid_header_binary",
        &tricky_v,
        center,
        size,
        1e-4,
    );

    // apply_modifiers false/true parity across OBJ, STL and PLY.
    let _ = run_blood(&sb, "mods", MOD_SCRIPT, true, &[], P);
    for ext in ["obj", "stl", "ply"] {
        let mut stats = Vec::new();
        for apply in [false, true] {
            let (path, resp) = export_cli(
                &sb,
                "mods",
                &format!("out/mod_{apply}.{ext}"),
                json!({"apply_modifiers": apply}),
                P,
            );
            assert_eq!(
                resp["apply_modifiers"].as_bool(),
                Some(apply),
                "{P}: apply_modifiers echo for {ext}"
            );
            let data = fs::read(&path).unwrap();
            let mesh = match ext {
                "obj" => {
                    let p = parse_obj(&String::from_utf8(data).unwrap());
                    obj_to_trimesh(&p, true)
                }
                "stl" => {
                    let p = parse_stl_binary(&data);
                    TriMesh {
                        positions: p.positions,
                        normals: Vec::new(),
                        indices: p.indices,
                    }
                }
                _ => {
                    let p = parse_ply(&data);
                    ply_to_trimesh(&p.positions, &p.faces)
                }
            };
            stats.push((
                mesh.indices.len(),
                mesh.signed_volume(),
                mesh.welded(1e-5).is_watertight_closed(),
            ));
        }
        let (base_tris, base_vol, base_closed) = stats[0];
        let (eval_tris, eval_vol, eval_closed) = stats[1];
        assert_eq!(base_tris, 12, "{P}: {ext} base triangles");
        near(
            P,
            &format!("{ext}.base.signed_volume"),
            base_vol,
            1.0,
            1e-4,
        );
        assert!(base_closed, "{P}: {ext} base mesh not closed");
        assert!(
            eval_tris > base_tris,
            "{P}: {ext} evaluated triangles {eval_tris} <= base {base_tris}"
        );
        assert!(eval_closed, "{P}: {ext} evaluated mesh not closed");
        assert!(
            (eval_vol - 1.0).abs() > 0.005,
            "{P}: {ext} evaluated volume {eval_vol} did not change from base"
        );
        assert!(eval_vol > 0.0, "{P}: {ext} evaluated volume non-positive");
    }
}

fn ply_to_trimesh(positions: &[[f64; 3]], faces: &[Vec<u32>]) -> TriMesh {
    let mut indices = Vec::new();
    for face in faces {
        for i in 1..face.len().saturating_sub(1) {
            indices.push([face[0], face[i], face[i + 1]]);
        }
    }
    TriMesh {
        positions: positions.to_vec(),
        normals: Vec::new(),
        indices,
    }
}

// ---------------------------------------------------------------------------
// Independent PLY parser and fixture builder
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum PlyScalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl PlyScalar {
    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "char" | "int8" => Self::I8,
            "uchar" | "uint8" => Self::U8,
            "short" | "int16" => Self::I16,
            "ushort" | "uint16" => Self::U16,
            "int" | "int32" => Self::I32,
            "uint" | "uint32" => Self::U32,
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            _ => return None,
        })
    }

    fn read(self, bytes: &[u8], pos: &mut usize, le: bool) -> f64 {
        let take = |n: usize, pos: &mut usize| -> &[u8] {
            assert!(
                *pos + n <= bytes.len(),
                "PLY: unexpected end of binary data"
            );
            let slice = &bytes[*pos..*pos + n];
            *pos += n;
            slice
        };
        match self {
            Self::I8 => f64::from(take(1, pos)[0] as i8),
            Self::U8 => f64::from(take(1, pos)[0]),
            Self::I16 => {
                let a: [u8; 2] = take(2, pos).try_into().unwrap();
                f64::from(if le {
                    i16::from_le_bytes(a)
                } else {
                    i16::from_be_bytes(a)
                })
            }
            Self::U16 => {
                let a: [u8; 2] = take(2, pos).try_into().unwrap();
                f64::from(if le {
                    u16::from_le_bytes(a)
                } else {
                    u16::from_be_bytes(a)
                })
            }
            Self::I32 => {
                let a: [u8; 4] = take(4, pos).try_into().unwrap();
                f64::from(if le {
                    i32::from_le_bytes(a)
                } else {
                    i32::from_be_bytes(a)
                })
            }
            Self::U32 => {
                let a: [u8; 4] = take(4, pos).try_into().unwrap();
                f64::from(if le {
                    u32::from_le_bytes(a)
                } else {
                    u32::from_be_bytes(a)
                })
            }
            Self::F32 => {
                let a: [u8; 4] = take(4, pos).try_into().unwrap();
                f64::from(if le {
                    f32::from_le_bytes(a)
                } else {
                    f32::from_be_bytes(a)
                })
            }
            Self::F64 => {
                let a: [u8; 8] = take(8, pos).try_into().unwrap();
                if le {
                    f64::from_le_bytes(a)
                } else {
                    f64::from_be_bytes(a)
                }
            }
        }
    }
}

struct PlyProp {
    name: String,
    scalar: Option<PlyScalar>,
    list: Option<(PlyScalar, PlyScalar)>,
}

struct PlyElem {
    name: String,
    count: usize,
    props: Vec<PlyProp>,
}

struct PlyParsed {
    format: String,
    vertex_props: Vec<String>,
    positions: Vec<[f64; 3]>,
    uvs: Vec<[f64; 2]>,
    colors: Vec<[u8; 4]>,
    faces: Vec<Vec<u32>>,
}

fn apply_vertex_prop(
    name: &str,
    v: f64,
    pos: &mut [f64; 3],
    uv: &mut [f64; 2],
    col: &mut [u8; 4],
) {
    match name {
        "x" => pos[0] = v,
        "y" => pos[1] = v,
        "z" => pos[2] = v,
        "s" | "u" | "texture_u" => uv[0] = v,
        "t" | "v" | "texture_v" => uv[1] = v,
        "red" | "r" => col[0] = v.round().clamp(0.0, 255.0) as u8,
        "green" | "g" => col[1] = v.round().clamp(0.0, 255.0) as u8,
        "blue" | "b" => col[2] = v.round().clamp(0.0, 255.0) as u8,
        "alpha" | "a" => col[3] = v.round().clamp(0.0, 255.0) as u8,
        _ => {}
    }
}

fn parse_ply(bytes: &[u8]) -> PlyParsed {
    let marker = b"end_header";
    let header_pos = bytes
        .windows(marker.len())
        .position(|w| w == marker)
        .expect("PLY: missing end_header");
    let mut body_start = header_pos + marker.len();
    if bytes.get(body_start) == Some(&b'\r') {
        body_start += 1;
    }
    if bytes.get(body_start) == Some(&b'\n') {
        body_start += 1;
    }
    let header = std::str::from_utf8(&bytes[..header_pos]).expect("PLY header utf8");
    let mut format = String::new();
    let mut elements: Vec<PlyElem> = Vec::new();
    for raw in header.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("comment") || line.starts_with("obj_info") {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["ply"] => {}
            ["format", kind, ..] => format = (*kind).to_owned(),
            ["element", name, count] => elements.push(PlyElem {
                name: (*name).to_owned(),
                count: count.parse().expect("PLY element count"),
                props: Vec::new(),
            }),
            ["property", "list", count_ty, item_ty, name] => {
                let el = elements.last_mut().expect("PLY property before element");
                el.props.push(PlyProp {
                    name: (*name).to_owned(),
                    scalar: None,
                    list: Some((
                        PlyScalar::parse(count_ty).expect("PLY count type"),
                        PlyScalar::parse(item_ty).expect("PLY item type"),
                    )),
                });
            }
            ["property", ty, name] => {
                let el = elements.last_mut().expect("PLY property before element");
                el.props.push(PlyProp {
                    name: (*name).to_owned(),
                    scalar: Some(PlyScalar::parse(ty).expect("PLY scalar type")),
                    list: None,
                });
            }
            _ => {}
        }
    }
    assert!(!format.is_empty(), "PLY: missing format");
    let vertex_el = elements
        .iter()
        .find(|e| e.name == "vertex")
        .expect("PLY: no vertex element");
    let vertex_props: Vec<String> = vertex_el.props.iter().map(|p| p.name.clone()).collect();
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut colors = Vec::new();
    let mut faces = Vec::new();
    match format.as_str() {
        "ascii" => {
            let body = String::from_utf8_lossy(&bytes[body_start..]);
            let toks: Vec<&str> = body.split_whitespace().collect();
            let mut ti = 0usize;
            for el in &elements {
                for _ in 0..el.count {
                    if el.name == "vertex" {
                        let mut pos = [0.0f64; 3];
                        let mut uv = [0.0f64; 2];
                        let mut col = [255u8; 4];
                        for prop in &el.props {
                            if prop.list.is_some() {
                                let cnt: usize = toks[ti].parse().expect("PLY list count");
                                ti += 1 + cnt;
                            } else {
                                let v: f64 = toks[ti].parse().expect("PLY number");
                                ti += 1;
                                apply_vertex_prop(&prop.name, v, &mut pos, &mut uv, &mut col);
                            }
                        }
                        positions.push(pos);
                        uvs.push(uv);
                        colors.push(col);
                    } else if el.name == "face" {
                        for prop in &el.props {
                            if prop.list.is_some() {
                                let cnt: usize = toks[ti].parse().expect("PLY face count");
                                ti += 1;
                                if matches!(
                                    prop.name.as_str(),
                                    "vertex_indices" | "vertex_index"
                                ) {
                                    let mut ring = Vec::with_capacity(cnt);
                                    for tok in toks.iter().skip(ti).take(cnt) {
                                        ring.push(tok.parse::<u32>().expect("PLY face index"));
                                    }
                                    faces.push(ring);
                                }
                                ti += cnt;
                            } else {
                                ti += 1;
                            }
                        }
                    } else {
                        for prop in &el.props {
                            if prop.list.is_some() {
                                let cnt: usize = toks[ti].parse().expect("PLY list count");
                                ti += 1 + cnt;
                            } else {
                                ti += 1;
                            }
                        }
                    }
                }
            }
        }
        "binary_little_endian" | "binary_big_endian" => {
            let le = format == "binary_little_endian";
            let body = &bytes[body_start..];
            let mut pos = 0usize;
            for el in &elements {
                for _ in 0..el.count {
                    if el.name == "vertex" {
                        let mut p = [0.0f64; 3];
                        let mut uv = [0.0f64; 2];
                        let mut col = [255u8; 4];
                        for prop in &el.props {
                            if let Some((cnt_ty, item_ty)) = prop.list {
                                let cnt = cnt_ty.read(body, &mut pos, le) as usize;
                                for _ in 0..cnt {
                                    let _ = item_ty.read(body, &mut pos, le);
                                }
                            } else if let Some(ty) = prop.scalar {
                                let v = ty.read(body, &mut pos, le);
                                apply_vertex_prop(&prop.name, v, &mut p, &mut uv, &mut col);
                            }
                        }
                        positions.push(p);
                        uvs.push(uv);
                        colors.push(col);
                    } else if el.name == "face" {
                        for prop in &el.props {
                            if let Some((cnt_ty, item_ty)) = prop.list {
                                let cnt = cnt_ty.read(body, &mut pos, le) as usize;
                                let is_verts = matches!(
                                    prop.name.as_str(),
                                    "vertex_indices" | "vertex_index"
                                );
                                let mut ring = Vec::new();
                                for _ in 0..cnt {
                                    let v = item_ty.read(body, &mut pos, le);
                                    if is_verts {
                                        ring.push(v as u32);
                                    }
                                }
                                if is_verts && ring.len() >= 3 {
                                    faces.push(ring);
                                }
                            } else if let Some(ty) = prop.scalar {
                                let _ = ty.read(body, &mut pos, le);
                            }
                        }
                    } else {
                        for prop in &el.props {
                            if let Some((cnt_ty, item_ty)) = prop.list {
                                let cnt = cnt_ty.read(body, &mut pos, le) as usize;
                                for _ in 0..cnt {
                                    let _ = item_ty.read(body, &mut pos, le);
                                }
                            } else if let Some(ty) = prop.scalar {
                                let _ = ty.read(body, &mut pos, le);
                            }
                        }
                    }
                }
            }
        }
        other => panic!("PLY: unsupported format {other}"),
    }
    PlyParsed {
        format,
        vertex_props,
        positions,
        uvs,
        colors,
        faces,
    }
}

const PLY_FIXTURE_COLORS: [[u8; 4]; 8] = [
    [255, 128, 64, 255],
    [64, 128, 255, 200],
    [10, 20, 30, 255],
    [200, 100, 50, 128],
    [255, 0, 0, 255],
    [0, 255, 0, 255],
    [0, 0, 255, 255],
    [128, 128, 128, 255],
];

const PLY_FIXTURE_UVS: [[f64; 2]; 8] = [
    [0.0, 0.0],
    [1.0, 0.0],
    [1.0, 1.0],
    [0.0, 1.0],
    [0.0, 0.0],
    [1.0, 0.0],
    [1.0, 1.0],
    [0.0, 1.0],
];

#[derive(Clone, Copy)]
enum PlyKind {
    Ascii,
    BinaryLe,
    BinaryBe,
}

fn push_ply_scalar(out: &mut Vec<u8>, ty: PlyScalar, v: f64, le: bool) {
    match ty {
        PlyScalar::I8 | PlyScalar::U8 => out.push(v.round() as u8),
        PlyScalar::I16 => {
            let x = v.round() as i16;
            out.extend_from_slice(&if le {
                x.to_le_bytes()
            } else {
                x.to_be_bytes()
            });
        }
        PlyScalar::U16 => {
            let x = v.round() as u16;
            out.extend_from_slice(&if le {
                x.to_le_bytes()
            } else {
                x.to_be_bytes()
            });
        }
        PlyScalar::I32 => {
            let x = v.round() as i32;
            out.extend_from_slice(&if le {
                x.to_le_bytes()
            } else {
                x.to_be_bytes()
            });
        }
        PlyScalar::U32 => {
            let x = v.round() as u32;
            out.extend_from_slice(&if le {
                x.to_le_bytes()
            } else {
                x.to_be_bytes()
            });
        }
        PlyScalar::F32 => {
            let x = v as f32;
            out.extend_from_slice(&if le {
                x.to_le_bytes()
            } else {
                x.to_be_bytes()
            });
        }
        PlyScalar::F64 => {
            out.extend_from_slice(&if le {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            });
        }
    }
}

fn build_ply_fixture(kind: PlyKind, with_normals: bool, extra_quality: bool) -> Vec<u8> {
    let pts = cube_corners([1.0, 1.0, 1.0]);
    let mut out = Vec::new();
    out.extend_from_slice(b"ply\n");
    match kind {
        PlyKind::Ascii => out.extend_from_slice(b"format ascii 1.0\n"),
        PlyKind::BinaryLe => out.extend_from_slice(b"format binary_little_endian 1.0\n"),
        PlyKind::BinaryBe => out.extend_from_slice(b"format binary_big_endian 1.0\n"),
    }
    out.extend_from_slice(b"comment t13 s04 fixture\n");
    out.extend_from_slice(b"element vertex 8\n");
    for name in ["x", "y", "z"] {
        out.extend_from_slice(format!("property float {name}\n").as_bytes());
    }
    if with_normals {
        for name in ["nx", "ny", "nz"] {
            out.extend_from_slice(format!("property float {name}\n").as_bytes());
        }
    }
    out.extend_from_slice(b"property float s\nproperty float t\n");
    for name in ["red", "green", "blue", "alpha"] {
        out.extend_from_slice(format!("property uchar {name}\n").as_bytes());
    }
    if extra_quality {
        out.extend_from_slice(b"property int quality\n");
    }
    out.extend_from_slice(b"element face 6\n");
    out.extend_from_slice(b"property list uchar int vertex_indices\n");
    out.extend_from_slice(b"end_header\n");
    let inv_sqrt3 = 1.0_f64 / 3.0_f64.sqrt();
    let mut body = Vec::new();
    match kind {
        PlyKind::Ascii => {
            let mut text = String::new();
            for (i, p) in pts.iter().enumerate() {
                text.push_str(&format!(
                    "{} {} {}",
                    fmt_f64(p[0]),
                    fmt_f64(p[1]),
                    fmt_f64(p[2])
                ));
                if with_normals {
                    let sx = if p[0] >= 0.0 { 1.0 } else { -1.0 };
                    let sy = if p[1] >= 0.0 { 1.0 } else { -1.0 };
                    let sz = if p[2] >= 0.0 { 1.0 } else { -1.0 };
                    text.push_str(&format!(
                        " {} {} {}",
                        fmt_f64(sx * inv_sqrt3),
                        fmt_f64(sy * inv_sqrt3),
                        fmt_f64(sz * inv_sqrt3)
                    ));
                }
                let uv = PLY_FIXTURE_UVS[i];
                let col = PLY_FIXTURE_COLORS[i];
                text.push_str(&format!(
                    " {} {} {} {} {} {}",
                    fmt_f64(uv[0]),
                    fmt_f64(uv[1]),
                    col[0],
                    col[1],
                    col[2],
                    col[3]
                ));
                if extra_quality {
                    text.push_str(&format!(" {}", i as i32 * 3));
                }
                text.push('\n');
            }
            for face in CUBE_FACES {
                text.push_str(&format!(
                    "4 {} {} {} {}\n",
                    face[0], face[1], face[2], face[3]
                ));
            }
            body.extend_from_slice(text.as_bytes());
        }
        PlyKind::BinaryLe | PlyKind::BinaryBe => {
            let le = matches!(kind, PlyKind::BinaryLe);
            for (i, p) in pts.iter().enumerate() {
                for value in *p {
                    push_ply_scalar(&mut body, PlyScalar::F32, value, le);
                }
                if with_normals {
                    let sx = if p[0] >= 0.0 { 1.0 } else { -1.0 };
                    let sy = if p[1] >= 0.0 { 1.0 } else { -1.0 };
                    let sz = if p[2] >= 0.0 { 1.0 } else { -1.0 };
                    for value in [sx * inv_sqrt3, sy * inv_sqrt3, sz * inv_sqrt3] {
                        push_ply_scalar(&mut body, PlyScalar::F32, value, le);
                    }
                }
                let uv = PLY_FIXTURE_UVS[i];
                for value in uv {
                    push_ply_scalar(&mut body, PlyScalar::F32, value, le);
                }
                for &c in &PLY_FIXTURE_COLORS[i] {
                    push_ply_scalar(&mut body, PlyScalar::U8, f64::from(c), le);
                }
                if extra_quality {
                    push_ply_scalar(&mut body, PlyScalar::I32, f64::from(i as i32 * 3), le);
                }
            }
            for face in CUBE_FACES {
                push_ply_scalar(&mut body, PlyScalar::U8, 4.0, le);
                for v in face {
                    push_ply_scalar(&mut body, PlyScalar::I32, f64::from(v), le);
                }
            }
        }
    }
    out.extend_from_slice(&body);
    out
}

fn pts_expected() -> Vec<[f64; 3]> {
    cube_corners([1.0, 1.0, 1.0]).to_vec()
}

/// P-BB-13D-S04-8: PLY ASCII / binary LE / binary BE import equivalence,
/// vertex-color sRGB/linear and UV roundtrip, rich binary export header/body
/// parsing, and geometry/bounds/volume parity.
#[test]
fn t13d_s04_ply_ascii_binary_le_be_colors_uvs_and_roundtrip() {
    const P: &str = "P-BB-13D-S04-8";
    let sb = Sandbox::new("t13-s04-8").unwrap();
    fs::create_dir_all(sb.path("out")).unwrap();
    fs::create_dir_all(sb.path("in")).unwrap();
    let _ = run_blood(&sb, "ply", SIMPLE_BOX_SCRIPT, true, &[], P);
    let cases = [
        ("ascii", PlyKind::Ascii, false, true),
        ("le", PlyKind::BinaryLe, false, true),
        ("be", PlyKind::BinaryBe, true, false),
    ];
    let mut reexport_bytes = Vec::new();
    for (stem, kind, with_normals, extra_quality) in cases {
        let bytes = build_ply_fixture(kind, with_normals, extra_quality);
        let rel = format!("in/{stem}.ply");
        sb.write_file(&rel, &bytes).expect("write fixture");
        reset_scene(&sb, "ply", P);
        let _ = import_cli(&sb, "ply", &sb.path(&rel), P);
        let name = scene_names(&sb, "ply", P)
            .into_iter()
            .next()
            .expect("PLY object missing");
        let v = inspect_mesh(&sb, "ply", &name, P);
        assert_inspect_box(P, "ply_import", &v, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], 1e-4);
        let (out_path, resp) = export_cli(
            &sb,
            "ply",
            &format!("out/{stem}_reexport.ply"),
            json!({}),
            P,
        );
        assert_eq!(resp["format"].as_str(), Some("ply"), "{P}: format");
        let out_bytes = fs::read(&out_path).unwrap();
        assert!(
            out_bytes.starts_with(b"ply\nformat binary_little_endian 1.0\n"),
            "{P}: rich PLY export header: {}",
            String::from_utf8_lossy(&out_bytes[..60.min(out_bytes.len())])
        );
        let parsed = parse_ply(&out_bytes);
        assert_eq!(parsed.format, "binary_little_endian", "{P}: format token");
        for prop in ["x", "y", "z", "s", "t", "red", "green", "blue", "alpha"] {
            assert!(
                parsed.vertex_props.iter().any(|p| p == prop),
                "{P}: missing PLY property {prop} in {:?}",
                parsed.vertex_props
            );
        }
        assert_eq!(parsed.positions.len(), 8, "{P}: exported vertex count");
        let mesh = ply_to_trimesh(&parsed.positions, &parsed.faces);
        assert_box_trimesh(
            P,
            "ply_reexport",
            &mesh,
            [0.0, 0.0, 0.0],
            [2.0, 2.0, 2.0],
            1e-4,
        );
        for (i, expected) in pts_expected().iter().enumerate() {
            let (j, pos) = parsed
                .positions
                .iter()
                .enumerate()
                .min_by(|a, b| {
                    dist3(*a.1, *expected)
                        .partial_cmp(&dist3(*b.1, *expected))
                        .unwrap()
                })
                .expect("exported PLY empty");
            assert!(
                dist3(*pos, *expected) < 1e-5,
                "{P}: PLY vertex {i} position not preserved"
            );
            let uv = parsed.uvs[j];
            near(
                P,
                &format!("PLY vertex {i} s"),
                uv[0],
                PLY_FIXTURE_UVS[i][0],
                1e-5,
            );
            near(
                P,
                &format!("PLY vertex {i} t"),
                uv[1],
                PLY_FIXTURE_UVS[i][1],
                1e-5,
            );
            let col = parsed.colors[j];
            let exp = PLY_FIXTURE_COLORS[i];
            for (k, (&got, &want)) in col.iter().zip(exp.iter()).enumerate() {
                let diff = i32::from(got) - i32::from(want);
                assert!(
                    diff.abs() <= 1,
                    "{P}: vertex {i} color[{k}] {got} != {want} (diff {diff})"
                );
            }
        }
        reexport_bytes.push(out_bytes);
    }
    assert_eq!(
        reexport_bytes[0], reexport_bytes[1],
        "{P}: ASCII vs LE source re-export differs"
    );
    assert_eq!(
        reexport_bytes[0], reexport_bytes[2],
        "{P}: ASCII vs BE-source re-export differs"
    );
}

// ---------------------------------------------------------------------------
// P-BB-13D-S04-9: anisotropic box format PBT
// ---------------------------------------------------------------------------

fn fmt_extension(idx: u32) -> &'static str {
    match idx {
        0 => "obj",
        1 => "stl",
        _ => "ply",
    }
}

/// P-BB-13D-S04-9: Shrinkable property over anisotropic box sizes/centres and
/// formats OBJ/STL/PLY: independent parsers check exact bbox/volume/area,
/// watertight Euler topology, OBJ Y-up inversion and STL facet normals, then
/// fresh-session asset.import matches mesh.inspect in Z-up space.
#[test]
fn t13d_s04_anisotropic_box_formats_property() {
    const P: &str = "P-BB-13D-S04-9";
    let sb = Sandbox::new("t13-s04-9").unwrap();
    fs::create_dir_all(sb.path("out")).unwrap();
    bb_property(
        P,
        6,
        gens::tuple((
            gens::u32_range(0..=2),
            gens::i32_range(1..=4),
            gens::i32_range(1..=4),
            gens::i32_range(1..=4),
            gens::i32_range(-4..=4),
            gens::i32_range(-4..=4),
            gens::i32_range(-4..=4),
        )),
        |_cx, (fmt_idx, sxi, syi, szi, xi, yi, zi)| {
            let ext = fmt_extension(fmt_idx);
            let size = [
                f64::from(sxi) * 0.25,
                f64::from(syi) * 0.25,
                f64::from(szi) * 0.25,
            ];
            let center = [
                f64::from(xi) * 0.25,
                f64::from(yi) * 0.25,
                f64::from(zi) * 0.25,
            ];
            let args = vec![
                arg_f("sx", size[0]),
                arg_f("sy", size[1]),
                arg_f("sz", size[2]),
                arg_f("x", center[0]),
                arg_f("y", center[1]),
                arg_f("z", center[2]),
            ];
            let _ = run_blood(&sb, "fmtp", USD_BOX_SCRIPT, true, &args, P);
            let rel = format!("out/pbt_box.{ext}");
            let (path, resp) = export_cli(&sb, "fmtp", &rel, json!({}), P);
            assert_eq!(resp["format"].as_str(), Some(ext), "{P}: format echo");
            let data = fs::read(&path).unwrap();
            let mesh = match ext {
                "obj" => {
                    let parsed = parse_obj(&String::from_utf8(data).unwrap());
                    let half = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
                    let raw_mn = [
                        center[0] - half[0],
                        center[2] - half[2],
                        -center[1] - half[1],
                    ];
                    let raw_mx = [
                        center[0] + half[0],
                        center[2] + half[2],
                        -center[1] + half[1],
                    ];
                    let (raw_min, raw_max) = bounds3(&parsed.positions);
                    vec3_near(P, "obj.yup.min", raw_min, raw_mn, 1e-4);
                    vec3_near(P, "obj.yup.max", raw_max, raw_mx, 1e-4);
                    obj_to_trimesh(&parsed, true)
                }
                "stl" => {
                    let parsed = parse_stl_binary(&data);
                    for (i, n) in parsed.normals.iter().enumerate() {
                        near(P, &format!("stl.facet[{i}].len"), len3(*n), 1.0, 1e-5);
                        let [i0, i1, i2] = parsed.indices[i];
                        let a = parsed.positions[i0 as usize];
                        let b = parsed.positions[i1 as usize];
                        let c = parsed.positions[i2 as usize];
                        let geom = unit3(cross3(sub3(b, a), sub3(c, a)));
                        assert!(
                            dot3(*n, geom) > 0.999,
                            "{P}: STL facet {i} normal inconsistent with winding"
                        );
                        let centroid = [
                            (a[0] + b[0] + c[0]) / 3.0,
                            (a[1] + b[1] + c[1]) / 3.0,
                            (a[2] + b[2] + c[2]) / 3.0,
                        ];
                        assert!(
                            dot3(*n, sub3(centroid, center)) > 0.0,
                            "{P}: STL facet {i} normal inward"
                        );
                    }
                    TriMesh {
                        positions: parsed.positions,
                        normals: Vec::new(),
                        indices: parsed.indices,
                    }
                }
                _ => {
                    let parsed = parse_ply(&data);
                    ply_to_trimesh(&parsed.positions, &parsed.faces)
                }
            };
            assert_box_trimesh(P, &format!("{ext}_pbt"), &mesh, center, size, 1e-4);
            let _ = run_blood(&sb, "fmti", SIMPLE_BOX_SCRIPT, true, &[], P);
            reset_scene(&sb, "fmti", P);
            let _ = import_cli(&sb, "fmti", &path, P);
            let name = scene_names(&sb, "fmti", P)
                .into_iter()
                .next()
                .expect("imported formatted mesh missing");
            let inspected = inspect_mesh(&sb, "fmti", &name, P);
            assert_inspect_box(
                P,
                &format!("{ext}_import"),
                &inspected,
                center,
                size,
                1e-3,
            );
        },
    )
    .check();
}

/// P-BB-13D-S04-10: Suspected Blood-SDK OBJ Z-up export asymmetry. SDK
/// s.export_asset writes world Z-up OBJ while rich asset.import expects Y-up,
/// so a true roundtrip must preserve the box bounds. Assert that invariant.
#[test]
fn t13d_s04_sdk_obj_raw_bounds() {
    const P: &str = "P-BB-13D-S04-10";
    let sb = Sandbox::new("t13-s04-10").unwrap();
    fs::create_dir_all(sb.path("out")).unwrap();
    let _ = run_blood(
        &sb,
        "sdk",
        SDK_OBJ_SCRIPT,
        true,
        &[arg_s("path", "out/sdk.obj")],
        P,
    );
    let path = sb.path("out/sdk.obj");
    let text = fs::read_to_string(&path).unwrap();
    let parsed = parse_obj(&text);
    let (raw_mn, raw_mx) = bounds3(&parsed.positions);
    vec3_near(P, "sdk_raw.min", raw_mn, [-0.75, -1.0, 0.5], 1e-4);
    vec3_near(P, "sdk_raw.max", raw_mx, [1.25, 0.0, 1.0], 1e-4);
}

/// P-BB-13D-S04-10: A true SDK OBJ export/import roundtrip must preserve the
/// source box bounds in world Z-up space.
#[test]
#[ignore = "known-bug: crates/ba-ffi/src/asset/formats.rs:213-226 — export_obj writes world Z-up positions without z_up_to_y_up, while asset.import treats OBJ as Y-up and rotates them again"]
fn t13d_s04_suspected_sdk_obj_zup_asymmetry() {
    const P: &str = "P-BB-13D-S04-10";
    let sb = Sandbox::new("t13-s04-10b").unwrap();
    fs::create_dir_all(sb.path("out")).unwrap();
    let _ = run_blood(
        &sb,
        "sdk",
        SDK_OBJ_SCRIPT,
        true,
        &[arg_s("path", "out/sdk.obj")],
        P,
    );
    let path = sb.path("out/sdk.obj");
    let _ = run_blood(&sb, "sdki", SIMPLE_BOX_SCRIPT, true, &[], P);
    reset_scene(&sb, "sdki", P);
    let _ = import_cli(&sb, "sdki", &path, P);
    let name = scene_names(&sb, "sdki", P)
        .into_iter()
        .next()
        .expect("imported SDK OBJ missing");
    let v = inspect_mesh(&sb, "sdki", &name, P);
    assert_inspect_box(
        P,
        "sdk_roundtrip",
        &v,
        [0.25, -0.5, 0.75],
        [2.0, 1.0, 0.5],
        1e-3,
    );
}
