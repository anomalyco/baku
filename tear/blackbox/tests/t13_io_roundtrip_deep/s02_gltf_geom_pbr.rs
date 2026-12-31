//! Wave 2 deep tests for glTF 2.0 (.glb / split .gltf + .bin) geometry, hierarchy,
//! UV/normal/color accessors, PBR materials, embedded textures and export receipts.

use std::f64::consts::FRAC_PI_2;
use std::fs;
use std::path::PathBuf;

use ba_tear_bb::oracles::{GlbInfo, TriMesh, read_glb};
use ba_tear_bb::{Sandbox, bb_property};
use glam::{DMat4, DQuat, DVec3};
use serde_json::{Value, json};
use tear_pbt::prelude::*;

use crate::common::{
    arg_f, assert_closed_inspect, bounds_near_inspect, inspect_mesh, json_vec3, local_trs_dmat4,
    near, reset_scene, rpc_err_code, rpc_ok, run_blood, vec3_near, world_aabb_dmat4,
    write_rgba_png,
};

// ---------------------------------------------------------------------------
// Local helpers
// ---------------------------------------------------------------------------

fn write_json_file(sb: &Sandbox, rel: &str, doc: &Value) {
    fs::write(sb.path(rel), serde_json::to_vec(doc).unwrap()).unwrap();
}

fn export_asset(
    sb: &Sandbox,
    session: &str,
    rel: &str,
    extra: Value,
    prop: &str,
) -> (Value, PathBuf) {
    let path = sb.path(rel);
    let mut params = json!({"path": path.to_string_lossy().into_owned()});
    if let Some(extra_obj) = extra.as_object() {
        for (k, v) in extra_obj {
            params[k.as_str()] = v.clone();
        }
    }
    let res = rpc_ok(sb, session, "asset.export", params, prop);
    (res, path)
}

fn read_vec_f32(glb: &GlbInfo, idx: usize, comps: usize) -> Vec<Vec<f64>> {
    let acc = &glb.json["accessors"][idx];
    assert_eq!(
        acc["componentType"].as_u64(),
        Some(5126),
        "accessor {idx} is not FLOAT"
    );
    let count = acc["count"].as_u64().expect("accessor count") as usize;
    let bv_idx = acc["bufferView"].as_u64().expect("accessor bufferView") as usize;
    let bv = &glb.json["bufferViews"][bv_idx];
    let bv_off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
    let acc_off = acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let elem = comps * 4;
    let stride = bv["byteStride"].as_u64().map_or(elem, |v| v as usize);
    let start = bv_off + acc_off;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = start + i * stride;
        assert!(
            base + elem <= glb.bin.len(),
            "GLB accessor {idx} overruns BIN chunk"
        );
        let mut row = Vec::with_capacity(comps);
        for c in 0..comps {
            let off = base + c * 4;
            let v = f32::from_le_bytes(glb.bin[off..off + 4].try_into().unwrap());
            row.push(f64::from(v));
        }
        out.push(row);
    }
    out
}

fn face_normal(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let n = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    assert!(len > 1e-12, "degenerate triangle in exported GLB");
    [n[0] / len, n[1] / len, n[2] / len]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn assert_unit_normals_and_alignment(prop: &str, what: &str, mesh: &TriMesh) {
    assert!(
        !mesh.normals.is_empty(),
        "{prop}: {what}: exported GLB has no NORMAL attribute"
    );
    assert_eq!(
        mesh.normals.len(),
        mesh.positions.len(),
        "{prop}: {what}: NORMAL count must equal POSITION count"
    );
    for (i, n) in mesh.normals.iter().enumerate() {
        let len = dot3(*n, *n).sqrt();
        near(
            prop,
            &format!("{what}.normal[{i}].length"),
            len,
            1.0,
            1e-4,
        );
    }
    for tri in &mesh.indices {
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        let f = face_normal(p0, p1, p2);
        for &vi in tri {
            let vn = mesh.normals[vi as usize];
            let d = dot3(f, vn);
            assert!(
                d > 0.99,
                "{prop}: {what}: vertex normal not aligned with winding face normal (dot={d})"
            );
        }
    }
}

fn assert_outward_normals(prop: &str, what: &str, mesh: &TriMesh, center: [f64; 3]) {
    assert_unit_normals_and_alignment(prop, what, mesh);
    for tri in &mesh.indices {
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        let f = face_normal(p0, p1, p2);
        let centroid = [
            (p0[0] + p1[0] + p2[0]) / 3.0,
            (p0[1] + p1[1] + p2[1]) / 3.0,
            (p0[2] + p1[2] + p2[2]) / 3.0,
        ];
        let out = [
            centroid[0] - center[0],
            centroid[1] - center[1],
            centroid[2] - center[2],
        ];
        let d = dot3(f, out);
        assert!(
            d > 0.0,
            "{prop}: {what}: face normal points inward (dot={d})"
        );
    }
}

fn mesh_bounds(positions: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for p in positions {
        for (i, &c) in p.iter().enumerate() {
            if c < min[i] {
                min[i] = c;
            }
            if c > max[i] {
                max[i] = c;
            }
        }
    }
    (min, max)
}

fn assert_bounds_near(
    prop: &str,
    what: &str,
    got_min: [f64; 3],
    got_max: [f64; 3],
    want_min: [f64; 3],
    want_max: [f64; 3],
    tol: f64,
) {
    vec3_near(prop, &format!("{what}.min"), got_min, want_min, tol);
    vec3_near(prop, &format!("{what}.max"), got_max, want_max, tol);
}

fn assert_vec_f64(prop: &str, what: &str, got: &Value, want: &[f64], tol: f64) {
    let arr = got
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: expected array, got {got}"));
    assert_eq!(arr.len(), want.len(), "{prop}: {what}: array length");
    for (i, w) in want.iter().enumerate() {
        let v = arr[i]
            .as_f64()
            .unwrap_or_else(|| panic!("{prop}: {what}[{i}]: not a number"));
        near(prop, &format!("{what}[{i}]"), v, *w, tol);
    }
}

fn material_by_name<'a>(json: &'a Value, name: &str) -> &'a Value {
    json["materials"]
        .as_array()
        .and_then(|arr| arr.iter().find(|m| m["name"].as_str() == Some(name)))
        .unwrap_or_else(|| panic!("material {name} missing from GLB"))
}

fn glb_node_names(glb: &GlbInfo) -> Vec<String> {
    glb.json["nodes"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|n| n["name"].as_str().unwrap_or("").to_owned())
                .collect()
        })
        .unwrap_or_default()
}

fn glb_material_names(glb: &GlbInfo) -> Vec<String> {
    glb.json["materials"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|m| m["name"].as_str().unwrap_or("").to_owned())
                .collect()
        })
        .unwrap_or_default()
}

fn prim_attr_count(json: &Value, prim: &Value, attr: &str) -> usize {
    let idx = prim["attributes"][attr]
        .as_u64()
        .unwrap_or_else(|| panic!("primitive missing attribute {attr}")) as usize;
    json["accessors"][idx]["count"].as_u64().expect("count") as usize
}

fn glb_image_bytes(glb: &GlbInfo, idx: usize) -> Vec<u8> {
    let img = &glb.json["images"][idx];
    assert_eq!(img["mimeType"].as_str(), Some("image/png"), "image mime");
    let bv_idx = img["bufferView"].as_u64().expect("image bufferView") as usize;
    let bv = &glb.json["bufferViews"][bv_idx];
    let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
    let len = bv["byteLength"].as_u64().expect("byteLength") as usize;
    assert!(off + len <= glb.bin.len(), "image bufferView out of bounds");
    glb.bin[off..off + len].to_vec()
}

fn gltf_image_bytes(json: &Value, bin: &[u8], idx: usize) -> Vec<u8> {
    let img = &json["images"][idx];
    let bv_idx = img["bufferView"].as_u64().expect("image bufferView") as usize;
    let bv = &json["bufferViews"][bv_idx];
    let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
    let len = bv["byteLength"].as_u64().expect("byteLength") as usize;
    assert!(off + len <= bin.len(), "image bufferView out of bounds");
    bin[off..off + len].to_vec()
}

fn assert_png_solid_4x4(prop: &str, what: &str, bytes: &[u8]) {
    let img = image::load_from_memory(bytes)
        .unwrap_or_else(|e| panic!("{prop}: {what}: decode PNG: {e}"))
        .to_rgba8();
    assert_eq!(img.dimensions(), (4, 4), "{prop}: {what}: dimensions");
    for p in img.pixels() {
        assert_eq!(p.0, [200, 30, 40, 255], "{prop}: {what}: pixel mismatch");
    }
}

fn sorted_positions(mesh: &TriMesh) -> Vec<[f64; 3]> {
    let mut v = mesh.positions.clone();
    v.sort_by(|a, b| {
        a[0].total_cmp(&b[0])
            .then_with(|| a[1].total_cmp(&b[1]))
            .then_with(|| a[2].total_cmp(&b[2]))
    });
    v
}

fn assert_same_geometry(prop: &str, what: &str, a: &TriMesh, b: &TriMesh, tol: f64) {
    assert_eq!(a.indices.len(), b.indices.len(), "{prop}: {what}: triangle count");
    let pa = sorted_positions(a);
    let pb = sorted_positions(b);
    assert_eq!(pa.len(), pb.len(), "{prop}: {what}: vertex count");
    for (i, (x, y)) in pa.iter().zip(pb.iter()).enumerate() {
        vec3_near(prop, &format!("{what}.vertex[{i}]"), *x, *y, tol);
    }
}

fn check_pbr_materials(prop: &str, json: &Value) {
    let a = material_by_name(json, "MatA");
    let pa = &a["pbrMetallicRoughness"];
    assert_vec_f64(
        prop,
        "MatA.baseColorFactor",
        &pa["baseColorFactor"],
        &[0.2, 0.4, 0.6, 1.0],
        1e-4,
    );
    near(
        prop,
        "MatA.metallicFactor",
        pa["metallicFactor"].as_f64().unwrap_or(1.0),
        0.7,
        1e-4,
    );
    near(
        prop,
        "MatA.roughnessFactor",
        pa["roughnessFactor"].as_f64().unwrap_or(1.0),
        0.3,
        1e-4,
    );
    assert!(
        !a["doubleSided"].as_bool().unwrap_or(false),
        "{prop}: MatA doubleSided"
    );
    assert_eq!(
        a["alphaMode"].as_str().unwrap_or("OPAQUE"),
        "OPAQUE",
        "{prop}: MatA alphaMode"
    );

    let b = material_by_name(json, "MatB");
    let pb = &b["pbrMetallicRoughness"];
    assert_vec_f64(
        prop,
        "MatB.baseColorFactor",
        &pb["baseColorFactor"],
        &[0.8, 0.1, 0.25, 0.5],
        1e-4,
    );
    near(
        prop,
        "MatB.metallicFactor",
        pb["metallicFactor"].as_f64().unwrap_or(1.0),
        0.0,
        1e-4,
    );
    near(
        prop,
        "MatB.roughnessFactor",
        pb["roughnessFactor"].as_f64().unwrap_or(1.0),
        1.0,
        1e-4,
    );
    assert_eq!(
        b["alphaMode"].as_str(),
        Some("MASK"),
        "{prop}: MatB alphaMode"
    );
    near(
        prop,
        "MatB.alphaCutoff",
        b["alphaCutoff"].as_f64().unwrap_or(0.5),
        0.35,
        1e-4,
    );
    assert!(
        b["doubleSided"].as_bool().unwrap_or(false),
        "{prop}: MatB doubleSided"
    );
    assert_vec_f64(
        prop,
        "MatB.emissiveFactor",
        &b["emissiveFactor"],
        &[1.0, 0.5, 0.25],
        1e-4,
    );
    near(
        prop,
        "MatB.emissiveStrength",
        b["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"]
            .as_f64()
            .unwrap_or(1.0),
        2.5,
        1e-4,
    );
}

// ---------------------------------------------------------------------------
// P-BB-13D-S02-1: UV / normal / vertex color accessors and V-flip
// ---------------------------------------------------------------------------

#[test]
fn t13d_s02_gltf_accessors_uv_normals_colors_roundtrip() {
    const PROP: &str = "P-BB-13D-S02-1";
    let sb = Sandbox::new("t13-s02-1").unwrap();

    // Craft a glTF quad with NORMAL, TEXCOORD_0, TEXCOORD_1 and COLOR_0.
    let positions: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ];
    let normals: [[f32; 3]; 4] = [[0.0, 1.0, 0.0]; 4];
    let uvs0: [[f32; 2]; 4] = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]];
    let uvs1: [[f32; 2]; 4] = [[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4]];
    let colors: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 0.5, 0.25, 0.75],
        [0.2, 0.4, 0.6, 0.8],
        [0.1, 0.9, 0.3, 1.0],
    ];
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];

    let mut bin: Vec<u8> = Vec::new();
    for p in positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pos_end = bin.len();
    for n in normals {
        for c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let nrm_end = bin.len();
    for uv in uvs0 {
        for c in uv {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let uv0_end = bin.len();
    for uv in uvs1 {
        for c in uv {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let uv1_end = bin.len();
    for col in colors {
        for c in col {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let col_end = bin.len();
    for idx in indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    let bin_len = bin.len() as u64;
    fs::write(sb.path("uv.bin"), &bin).unwrap();

    let doc = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "Quad", "mesh": 0}],
        "meshes": [{
            "name": "Quad",
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "TEXCOORD_0": 2,
                    "TEXCOORD_1": 3,
                    "COLOR_0": 4
                },
                "indices": 5,
                "material": 0,
                "mode": 4
            }]
        }],
        "materials": [{
            "name": "MatQuad",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.2, 0.3, 0.4, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.5
            }
        }],
        "buffers": [{"uri": "uv.bin", "byteLength": bin_len}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": pos_end, "target": 34962},
            {"buffer": 0, "byteOffset": pos_end, "byteLength": nrm_end - pos_end, "target": 34962},
            {"buffer": 0, "byteOffset": nrm_end, "byteLength": uv0_end - nrm_end, "target": 34962},
            {"buffer": 0, "byteOffset": uv0_end, "byteLength": uv1_end - uv0_end, "target": 34962},
            {"buffer": 0, "byteOffset": uv1_end, "byteLength": col_end - uv1_end, "target": 34962},
            {"buffer": 0, "byteOffset": col_end, "byteLength": bin_len - col_end as u64, "target": 34963}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 0.0, 1.0]},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 4, "componentType": 5126, "count": 4, "type": "VEC4"},
            {"bufferView": 5, "componentType": 5123, "count": 6, "type": "SCALAR"}
        ]
    });
    write_json_file(&sb, "uv.gltf", &doc);

    let imp = rpc_ok(
        &sb,
        "s",
        "asset.import",
        json!({"path": sb.path("uv.gltf").to_string_lossy().into_owned()}),
        PROP,
    );
    assert!(
        imp["loaded_count"].as_u64().unwrap_or(0) >= 1,
        "{PROP}: asset.import loaded_count"
    );

    let (res, out_path) = export_asset(&sb, "s", "uv_out.glb", json!({}), PROP);
    let out_len = fs::metadata(&out_path).unwrap().len();
    assert_eq!(res["bytes"].as_u64(), Some(out_len), "{PROP}: receipt bytes");
    assert_eq!(res["gltf"]["triangles"].as_u64(), Some(2), "{PROP}: receipt triangles");
    assert_eq!(res["gltf"]["primitives"].as_u64(), Some(1), "{PROP}: receipt primitives");
    assert_eq!(res["gltf"]["total_bytes"].as_u64(), Some(out_len), "{PROP}: total_bytes");

    let glb = read_glb(&out_path).unwrap();
    assert_eq!(glb.mesh_count(), 1, "{PROP}: GLB mesh count");
    let prim = &glb.json["meshes"][0]["primitives"][0];
    let pos_acc = prim["attributes"]["POSITION"].as_u64().unwrap() as usize;
    let nrm_acc = prim["attributes"]["NORMAL"].as_u64().unwrap() as usize;
    let uv0_acc = prim["attributes"]["TEXCOORD_0"].as_u64().unwrap() as usize;
    let uv1_acc = prim["attributes"]["TEXCOORD_1"].as_u64().unwrap() as usize;
    let col_acc = prim["attributes"]["COLOR_0"].as_u64().unwrap() as usize;
    let idx_acc = prim["indices"].as_u64().unwrap() as usize;

    let epos = read_vec_f32(&glb, pos_acc, 3);
    let enrm = read_vec_f32(&glb, nrm_acc, 3);
    let euv0 = read_vec_f32(&glb, uv0_acc, 2);
    let euv1 = read_vec_f32(&glb, uv1_acc, 2);
    let ecol = read_vec_f32(&glb, col_acc, 4);
    let idxs = glb.read_indices(idx_acc).unwrap();
    assert_eq!(idxs.len(), 6, "{PROP}: indices count");
    assert_eq!(epos.len(), 4, "{PROP}: POSITION count");
    assert_eq!(enrm.len(), 4, "{PROP}: NORMAL count");
    assert_eq!(euv0.len(), 4, "{PROP}: TEXCOORD_0 count");
    assert_eq!(euv1.len(), 4, "{PROP}: TEXCOORD_1 count");
    assert_eq!(ecol.len(), 4, "{PROP}: COLOR_0 count");

    let dsq = |a: [f64; 3], b: [f64; 3]| -> f64 {
        let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    };
    let mut seen = [false; 4];
    for i in 0..4 {
        let p = [epos[i][0], epos[i][1], epos[i][2]];
        let j = (0..4)
            .find(|&k| {
                let ap = [
                    f64::from(positions[k][0]),
                    f64::from(positions[k][1]),
                    f64::from(positions[k][2]),
                ];
                dsq(p, ap) < 1e-10
            })
            .unwrap_or_else(|| panic!("{PROP}: exported vertex {i} at {p:?} not authored"));
        assert!(!seen[j], "{PROP}: duplicate exported vertex for authored {j}");
        seen[j] = true;
        let want_n = [0.0, 1.0, 0.0];
        vec3_near(PROP, "exported normal", [enrm[i][0], enrm[i][1], enrm[i][2]], want_n, 1e-5);
        near(PROP, "uv0.u", euv0[i][0], f64::from(uvs0[j][0]), 1e-5);
        near(PROP, "uv0.v", euv0[i][1], f64::from(uvs0[j][1]), 1e-5);
        near(PROP, "uv1.u", euv1[i][0], f64::from(uvs1[j][0]), 1e-5);
        near(PROP, "uv1.v", euv1[i][1], f64::from(uvs1[j][1]), 1e-5);
        for c in 0..4 {
            near(
                PROP,
                &format!("color[{c}]"),
                ecol[i][c],
                f64::from(colors[j][c]),
                1e-5,
            );
        }
    }
    assert!(seen.iter().all(|&b| b), "{PROP}: not all authored vertices paired");

    let mesh = glb.extract_mesh(0).unwrap();
    assert_eq!(mesh.indices.len(), 2, "{PROP}: extracted triangles");
    assert_unit_normals_and_alignment(PROP, "uv quad", &mesh);

    // Baku-authored UVs must flip V on export: glTF v = 1 - blender v.
    reset_scene(&sb, "s", PROP);
    let _ = rpc_ok(
        &sb,
        "s",
        "mesh.from_buffers",
        json!({
            "name": "Tri",
            "positions": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "uvs": [0.25, 0.25, 0.75, 0.25, 0.75, 0.75]
        }),
        PROP,
    );
    let (flip_res, flip_path) = export_asset(&sb, "s", "flip.glb", json!({}), PROP);
    assert_eq!(flip_res["gltf"]["triangles"].as_u64(), Some(1), "{PROP}: flip triangles");
    assert_eq!(flip_res["gltf"]["primitives"].as_u64(), Some(1), "{PROP}: flip primitives");
    let flip_glb = read_glb(&flip_path).unwrap();
    let fprim = &flip_glb.json["meshes"][0]["primitives"][0];
    let fpos_acc = fprim["attributes"]["POSITION"].as_u64().unwrap() as usize;
    let fuv_acc = fprim["attributes"]["TEXCOORD_0"].as_u64().unwrap() as usize;
    let fpos = read_vec_f32(&flip_glb, fpos_acc, 3);
    let fuv = read_vec_f32(&flip_glb, fuv_acc, 2);
    assert_eq!(fpos.len(), 3, "{PROP}: flip POSITION count");
    assert_eq!(fuv.len(), 3, "{PROP}: flip TEXCOORD_0 count");
    let expected_pos: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
    let expected_uv: [[f64; 2]; 3] = [[0.25, 0.75], [0.75, 0.75], [0.75, 0.25]];
    let mut fseen = [false; 3];
    for i in 0..3 {
        let p = [fpos[i][0], fpos[i][1], fpos[i][2]];
        let j = (0..3)
            .find(|&k| dsq(p, expected_pos[k]) < 1e-10)
            .unwrap_or_else(|| panic!("{PROP}: flip vertex {i} at {p:?} not expected Z-up->Y-up"));
        assert!(!fseen[j], "{PROP}: duplicate flip vertex");
        fseen[j] = true;
        near(PROP, "flip uv.u", fuv[i][0], expected_uv[j][0], 1e-5);
        near(PROP, "flip uv.v", fuv[i][1], expected_uv[j][1], 1e-5);
    }
    assert!(fseen.iter().all(|&b| b), "{PROP}: flip vertices not all matched");
}

// ---------------------------------------------------------------------------
// P-BB-13D-S02-2: hierarchy transforms and negative-scale mirror winding
// ---------------------------------------------------------------------------

const MIRROR_SCRIPT: &str = r#"use baku
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("Red", baku.pbr(0.8, 0.2, 0.2, 0.1, 0.4))?
    let _ = s.box("Mirror", 1.0, 1.0, 1.0)?.at(1.0, 0.0, 0.0)?.scale(-1.0, 1.0, 1.0)?.mat(m)?
}
"#;

#[test]
fn t13d_s02_gltf_hierarchy_and_mirror_winding() {
    const PROP: &str = "P-BB-13D-S02-2";
    let sb = Sandbox::new("t13-s02-2").unwrap();

    let cube_pos: [[f32; 3]; 8] = [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ];
    let cube_idx: [u16; 36] = [
        0, 3, 2, 0, 2, 1, // -Z
        4, 5, 6, 4, 6, 7, // +Z
        0, 1, 5, 0, 5, 4, // -Y
        3, 7, 6, 3, 6, 2, // +Y
        0, 4, 7, 0, 7, 3, // -X
        1, 2, 6, 1, 6, 5, // +X
    ];
    let mut bin: Vec<u8> = Vec::new();
    for p in cube_pos {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    assert_eq!(bin.len(), 96);
    for i in cube_idx {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    assert_eq!(bin.len(), 168);
    fs::write(sb.path("hier.bin"), &bin).unwrap();

    let s45 = std::f64::consts::FRAC_1_SQRT_2;
    let doc = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {
                "name": "Parent",
                "translation": [1.0, 2.0, 3.0],
                "rotation": [0.0, s45, 0.0, s45],
                "scale": [2.0, 1.0, 0.5],
                "children": [1]
            },
            {
                "name": "Child",
                "mesh": 0,
                "translation": [1.0, 0.0, 0.0],
                "scale": [1.0, 0.5, 1.0]
            }
        ],
        "meshes": [{
            "name": "CubeMesh",
            "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]
        }],
        "buffers": [{"uri": "hier.bin", "byteLength": 168}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 96, "target": 34962},
            {"buffer": 0, "byteOffset": 96, "byteLength": 72, "target": 34963}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3",
             "min": [-0.5, -0.5, -0.5], "max": [0.5, 0.5, 0.5]},
            {"bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR"}
        ]
    });
    write_json_file(&sb, "hier.gltf", &doc);

    let imp = rpc_ok(
        &sb,
        "s",
        "asset.import",
        json!({"path": sb.path("hier.gltf").to_string_lossy().into_owned()}),
        PROP,
    );
    assert!(imp["loaded_count"].as_u64().unwrap_or(0) >= 1, "{PROP}: import loaded");

    let parent = DMat4::from_scale_rotation_translation(
        DVec3::new(2.0, 1.0, 0.5),
        DQuat::from_axis_angle(DVec3::Y, FRAC_PI_2),
        DVec3::new(1.0, 2.0, 3.0),
    );
    let child = DMat4::from_scale_rotation_translation(
        DVec3::new(1.0, 0.5, 1.0),
        DQuat::IDENTITY,
        DVec3::new(1.0, 0.0, 0.0),
    );
    let world = parent * child;
    near(PROP, "hierarchy determinant", world.determinant().abs(), 0.5, 1e-9);

    let mut gmin = [f64::INFINITY; 3];
    let mut gmax = [f64::NEG_INFINITY; 3];
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for &x in &[-0.5_f64, 0.5] {
        for &y in &[-0.5_f64, 0.5] {
            for &z in &[-0.5_f64, 0.5] {
                let p = world.transform_point3(DVec3::new(x, y, z));
                let gp = [p.x, p.y, p.z];
                let bp = [p.x, -p.z, p.y];
                for i in 0..3 {
                    gmin[i] = gmin[i].min(gp[i]);
                    gmax[i] = gmax[i].max(gp[i]);
                    bmin[i] = bmin[i].min(bp[i]);
                    bmax[i] = bmax[i].max(bp[i]);
                }
            }
        }
    }

    let insp = inspect_mesh(&sb, "s", "Child", PROP);
    assert_eq!(insp["triangles"].as_u64(), Some(12), "{PROP}: imported triangles");
    assert_closed_inspect(PROP, "imported Child", &insp);
    near(PROP, "imported child volume", insp["signed_volume"].as_f64().unwrap(), 0.5, 1e-3);
    bounds_near_inspect(PROP, "imported Child bbox", &insp, bmin, bmax, 1e-3);

    let (res, out_path) = export_asset(&sb, "s", "hier_out.glb", json!({}), PROP);
    assert_eq!(res["gltf"]["triangles"].as_u64(), Some(12), "{PROP}: export triangles");
    assert_eq!(res["gltf"]["primitives"].as_u64(), Some(1), "{PROP}: export primitives");
    assert_eq!(res["gltf"]["total_bytes"].as_u64(), res["bytes"].as_u64(), "{PROP}: total_bytes");
    let glb = read_glb(&out_path).unwrap();
    let mesh = glb.extract_mesh(0).unwrap();
    assert_eq!(mesh.indices.len(), 12, "{PROP}: exported triangles");
    let (em, ex) = mesh_bounds(&mesh.positions);
    assert_bounds_near(PROP, "hierarchy GLB bounds", em, ex, gmin, gmax, 1e-3);
    let vol = mesh.signed_volume();
    assert!(vol > 0.0, "{PROP}: hierarchy volume must be positive, got {vol}");
    near(PROP, "hierarchy GLB volume", vol, 0.5, 2e-3);
    let c = world.transform_point3(DVec3::ZERO);
    assert_outward_normals(PROP, "hierarchy GLB", &mesh, [c.x, c.y, c.z]);

    // Mirror export: negative X scale must flip winding to keep outward normals.
    run_blood(&sb, "s", MIRROR_SCRIPT, true, &[], PROP);
    let (mres, mpath) = export_asset(&sb, "s", "mirror.glb", json!({}), PROP);
    assert_eq!(mres["gltf"]["triangles"].as_u64(), Some(12), "{PROP}: mirror triangles");
    let mglb = read_glb(&mpath).unwrap();
    let mmesh = mglb.extract_mesh(0).unwrap();
    assert_eq!(mmesh.indices.len(), 12, "{PROP}: mirror mesh triangles");
    let mm = local_trs_dmat4([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 1.0, 1.0]);
    let (mbmin, mbmax) = world_aabb_dmat4([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], &mm);
    let want_min = [mbmin[0], mbmin[2], -mbmax[1]];
    let want_max = [mbmax[0], mbmax[2], -mbmin[1]];
    let (got_min, got_max) = mesh_bounds(&mmesh.positions);
    assert_bounds_near(PROP, "mirror GLB bounds", got_min, got_max, want_min, want_max, 1e-4);
    let mvol = mmesh.signed_volume();
    assert!(mvol > 0.0, "{PROP}: mirrored mesh signed volume must be positive, got {mvol}");
    near(PROP, "mirror GLB volume", mvol, 1.0, 1e-3);
    assert_outward_normals(PROP, "mirror GLB", &mmesh, [1.0, 0.0, 0.0]);
}

// ---------------------------------------------------------------------------
// P-BB-13D-S02-3: PBR materials and multi-primitive round-trip
// ---------------------------------------------------------------------------

#[test]
fn t13d_s02_gltf_pbr_multi_primitive_roundtrip() {
    const PROP: &str = "P-BB-13D-S02-3";
    let sb = Sandbox::new("t13-s02-3").unwrap();

    let tris: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [2.0, 0.0, 0.0],
        [2.0, 0.0, 1.0],
        [3.0, 0.0, 1.0],
    ];
    let mut bin: Vec<u8> = Vec::new();
    for p in tris {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    assert_eq!(bin.len(), 72);
    fs::write(sb.path("pbr.bin"), &bin).unwrap();

    let doc = json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_materials_emissive_strength"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "TwoPrims", "mesh": 0}],
        "meshes": [{
            "name": "TwoPrims",
            "primitives": [
                {"attributes": {"POSITION": 0}, "material": 0, "mode": 4},
                {"attributes": {"POSITION": 1}, "material": 1, "mode": 4}
            ]
        }],
        "materials": [
            {
                "name": "MatA",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.2, 0.4, 0.6, 1.0],
                    "metallicFactor": 0.7,
                    "roughnessFactor": 0.3
                },
                "doubleSided": false,
                "alphaMode": "OPAQUE"
            },
            {
                "name": "MatB",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.8, 0.1, 0.25, 0.5],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0
                },
                "emissiveFactor": [1.0, 0.5, 0.25],
                "extensions": {
                    "KHR_materials_emissive_strength": {"emissiveStrength": 2.5}
                },
                "doubleSided": true,
                "alphaMode": "MASK",
                "alphaCutoff": 0.35
            }
        ],
        "buffers": [{"uri": "pbr.bin", "byteLength": 72}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962},
            {"buffer": 0, "byteOffset": 36, "byteLength": 36, "target": 34962}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 0.0, 1.0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [2.0, 0.0, 0.0], "max": [3.0, 0.0, 1.0]}
        ]
    });
    write_json_file(&sb, "pbr.gltf", &doc);

    let imp = rpc_ok(
        &sb,
        "s",
        "asset.import",
        json!({"path": sb.path("pbr.gltf").to_string_lossy().into_owned()}),
        PROP,
    );
    assert!(imp["loaded_count"].as_u64().unwrap_or(0) >= 1, "{PROP}: import loaded");

    let (res, out_path) = export_asset(&sb, "s", "pbr_out.glb", json!({}), PROP);
    assert_eq!(res["gltf"]["triangles"].as_u64(), Some(2), "{PROP}: receipt triangles");
    assert_eq!(res["gltf"]["materials"].as_u64(), Some(2), "{PROP}: receipt materials");

    let glb = read_glb(&out_path).unwrap();
    check_pbr_materials(PROP, &glb.json);
    let ext_used = glb.json["extensionsUsed"]
        .as_array()
        .map(|a| a.iter().any(|v| v.as_str() == Some("KHR_materials_emissive_strength")))
        .unwrap_or(false);
    assert!(ext_used, "{PROP}: extensionsUsed must include emissive strength");
    let prims = glb.json["meshes"][0]["primitives"]
        .as_array()
        .expect("primitives array");
    assert_eq!(prims.len(), 2, "{PROP}: exported primitive count");
    let mut mats = Vec::new();
    for prim in prims {
        assert_eq!(prim["mode"].as_u64().unwrap_or(4), 4, "{PROP}: primitive mode");
        let idx = prim["indices"].as_u64().expect("primitive indices") as usize;
        let count = glb.json["accessors"][idx]["count"].as_u64().unwrap();
        assert_eq!(count, 3, "{PROP}: primitive index count");
        mats.push(prim["material"].as_u64().expect("primitive material"));
    }
    mats.sort_unstable();
    assert_eq!(mats, vec![0, 1], "{PROP}: primitives must use distinct material indices");
    assert_eq!(
        material_by_name(&glb.json, "MatA")["name"].as_str(),
        Some("MatA")
    );
    assert_eq!(
        material_by_name(&glb.json, "MatB")["name"].as_str(),
        Some("MatB")
    );
    let req = res["gltf"]["extensions_required"]
        .as_array()
        .expect("extensions_required array");
    for v in req {
        assert_eq!(
            v.as_str(),
            Some("KHR_materials_emissive_strength"),
            "{PROP}: unexpected required extension"
        );
    }

    // Re-import exported GLB and verify the material data survives a second pass.
    let imp2 = rpc_ok(
        &sb,
        "s2",
        "asset.import",
        json!({"path": out_path.to_string_lossy().into_owned()}),
        PROP,
    );
    assert!(imp2["loaded_count"].as_u64().unwrap_or(0) >= 1, "{PROP}: reimport loaded");
    let (res2, out_path2) = export_asset(&sb, "s2", "pbr_out2.glb", json!({}), PROP);
    assert_eq!(res2["gltf"]["triangles"].as_u64(), Some(2), "{PROP}: reexport triangles");
    let glb2 = read_glb(&out_path2).unwrap();
    check_pbr_materials(PROP, &glb2.json);
    assert_eq!(
        glb2.json["meshes"][0]["primitives"].as_array().map(Vec::len),
        Some(2),
        "{PROP}: reexport primitive count"
    );
}

// ---------------------------------------------------------------------------
// P-BB-13D-S02-4: embedded texture, split .gltf + .bin, import merge options
// ---------------------------------------------------------------------------

#[test]
fn t13d_s02_gltf_split_texture_and_merge_options() {
    const PROP: &str = "P-BB-13D-S02-4";
    let sb = Sandbox::new("t13-s02-4").unwrap();

    let pixels = vec![[200u8, 30, 40, 255]; 16];
    let png_path = sb.path("tex.png");
    write_rgba_png(&png_path, 4, 4, &pixels);

    // Two triangles with 6 duplicate vertex records (4 unique positions).
    let tex_pos: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ];
    let tex_uv: [[f32; 2]; 6] = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [1.0, 0.0],
    ];
    let mut tbin: Vec<u8> = Vec::new();
    for p in tex_pos {
        for c in p {
            tbin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pos_len = tbin.len();
    for uv in tex_uv {
        for c in uv {
            tbin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let tbin_len = tbin.len() as u64;
    fs::write(sb.path("tex.bin"), &tbin).unwrap();

    let tex_doc = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "TexQuad", "mesh": 0}],
        "meshes": [{
            "name": "TexQuad",
            "primitives": [{
                "attributes": {"POSITION": 0, "TEXCOORD_0": 1},
                "material": 0,
                "mode": 4
            }]
        }],
        "materials": [{
            "name": "MatTex",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": 0, "texCoord": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 0.8
            }
        }],
        "textures": [{"source": 0}],
        "images": [{"uri": "tex.png"}],
        "buffers": [{"uri": "tex.bin", "byteLength": tbin_len}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": pos_len, "target": 34962},
            {"buffer": 0, "byteOffset": pos_len, "byteLength": tbin_len - pos_len as u64, "target": 34962}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 0.0, 1.0]},
            {"bufferView": 1, "componentType": 5126, "count": 6, "type": "VEC2"}
        ]
    });
    write_json_file(&sb, "tex.gltf", &tex_doc);

    let imp = rpc_ok(
        &sb,
        "s",
        "asset.import",
        json!({"path": sb.path("tex.gltf").to_string_lossy().into_owned()}),
        PROP,
    );
    assert!(imp["loaded_count"].as_u64().unwrap_or(0) >= 1, "{PROP}: texture import loaded");

    // GLB export embeds the PNG and preserves the texture binding.
    let (res, glb_path) = export_asset(&sb, "s", "tex_out.glb", json!({}), PROP);
    assert_eq!(res["format"].as_str(), Some("glb"), "{PROP}: glb format");
    assert_eq!(res["gltf"]["textures"].as_u64(), Some(1), "{PROP}: receipt textures");
    let glb = read_glb(&glb_path).unwrap();
    let glb_png = glb_image_bytes(&glb, 0);
    assert_png_solid_4x4(PROP, "GLB embedded image", &glb_png);
    let mat = material_by_name(&glb.json, "MatTex");
    let tex_idx = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        .as_u64()
        .expect("baseColorTexture index") as usize;
    let source = glb.json["textures"][tex_idx]["source"]
        .as_u64()
        .expect("texture source") as usize;
    assert_eq!(source, 0, "{PROP}: texture must reference image 0");
    let gprim = &glb.json["meshes"][0]["primitives"][0];
    assert!(gprim["attributes"]["TEXCOORD_0"].as_u64().is_some(), "{PROP}: TEXCOORD_0 missing");
    assert_eq!(prim_attr_count(&glb.json, gprim, "POSITION"), 6, "{PROP}: default POSITION count");
    let gidx = gprim["indices"].as_u64().expect("indices") as usize;
    assert_eq!(glb.read_indices(gidx).unwrap().len(), 6, "{PROP}: default index count");
    let base_mesh = glb.extract_mesh(0).unwrap();
    let base_bounds = mesh_bounds(&base_mesh.positions);

    // Split .gltf + .bin export.
    let (gres, gltf_path) = export_asset(&sb, "s", "scene.gltf", json!({}), PROP);
    assert_eq!(gres["format"].as_str(), Some("gltf"), "{PROP}: gltf format");
    let gltf_len = fs::metadata(&gltf_path).unwrap().len();
    let bin_path = sb.path("scene.bin");
    let bin_len = fs::metadata(&bin_path).unwrap().len();
    assert_eq!(gres["bytes"].as_u64(), Some(gltf_len), "{PROP}: gltf bytes");
    assert_eq!(
        gres["gltf"]["total_bytes"].as_u64(),
        Some(gltf_len + bin_len),
        "{PROP}: total_bytes must equal gltf + bin"
    );
    let gdoc: Value = serde_json::from_slice(&fs::read(&gltf_path).unwrap()).unwrap();
    assert_eq!(
        gdoc["buffers"][0]["uri"].as_str(),
        Some("scene.bin"),
        "{PROP}: sidecar buffer uri"
    );
    assert_eq!(
        gdoc["buffers"][0]["byteLength"].as_u64(),
        Some(bin_len),
        "{PROP}: sidecar byteLength"
    );
    let gbin = fs::read(&bin_path).unwrap();
    let sidecar_png = gltf_image_bytes(&gdoc, &gbin, 0);
    assert_png_solid_4x4(PROP, "gltf sidecar image", &sidecar_png);

    // merge_vertices: true welds the 4 unique positions while keeping 6 indices.
    let imp_m = rpc_ok(
        &sb,
        "sm",
        "asset.import",
        json!({
            "path": sb.path("tex.gltf").to_string_lossy().into_owned(),
            "merge_vertices": true
        }),
        PROP,
    );
    assert!(imp_m["loaded_count"].as_u64().unwrap_or(0) >= 1, "{PROP}: merge import loaded");
    let (mres, mpath) = export_asset(&sb, "sm", "merged.glb", json!({}), PROP);
    assert_eq!(mres["gltf"]["triangles"].as_u64(), Some(2), "{PROP}: merged triangles");
    let mglb = read_glb(&mpath).unwrap();
    let mprim = &mglb.json["meshes"][0]["primitives"][0];
    assert_eq!(prim_attr_count(&mglb.json, mprim, "POSITION"), 4, "{PROP}: merged POSITION count");
    let midx = mprim["indices"].as_u64().expect("merged indices") as usize;
    assert_eq!(mglb.read_indices(midx).unwrap().len(), 6, "{PROP}: merged index count");
    let mmesh = mglb.extract_mesh(0).unwrap();
    let mbounds = mesh_bounds(&mmesh.positions);
    assert_bounds_near(
        PROP,
        "merged bounds",
        mbounds.0,
        mbounds.1,
        base_bounds.0,
        base_bounds.1,
        1e-4,
    );

    // Two primitives sharing one material: merge slots by default, or keep both.
    let same_pos: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [2.0, 0.0, 0.0],
        [2.0, 0.0, 1.0],
        [3.0, 0.0, 1.0],
    ];
    let mut sbin: Vec<u8> = Vec::new();
    for p in same_pos {
        for c in p {
            sbin.extend_from_slice(&c.to_le_bytes());
        }
    }
    fs::write(sb.path("same.bin"), &sbin).unwrap();
    let same_doc = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "SameMat", "mesh": 0}],
        "meshes": [{
            "name": "SameMat",
            "primitives": [
                {"attributes": {"POSITION": 0}, "material": 0, "mode": 4},
                {"attributes": {"POSITION": 1}, "material": 0, "mode": 4}
            ]
        }],
        "materials": [{
            "name": "MatPlain",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.3, 0.6, 0.9, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.5
            }
        }],
        "buffers": [{"uri": "same.bin", "byteLength": 72}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962},
            {"buffer": 0, "byteOffset": 36, "byteLength": 36, "target": 34962}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [1.0, 0.0, 1.0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [2.0, 0.0, 0.0], "max": [3.0, 0.0, 1.0]}
        ]
    });
    write_json_file(&sb, "same.gltf", &same_doc);

    let _ = rpc_ok(
        &sb,
        "sa",
        "asset.import",
        json!({"path": sb.path("same.gltf").to_string_lossy().into_owned()}),
        PROP,
    );
    let (sares, sapath) = export_asset(&sb, "sa", "same_merged.glb", json!({}), PROP);
    assert_eq!(sares["gltf"]["primitives"].as_u64(), Some(1), "{PROP}: merged slot receipt primitives");
    let saglb = read_glb(&sapath).unwrap();
    let saprims = saglb.json["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(saprims.len(), 1, "{PROP}: default merge_material_slots should yield 1 primitive");
    let sapidx = saprims[0]["indices"].as_u64().expect("indices") as usize;
    assert_eq!(saglb.read_indices(sapidx).unwrap().len(), 6, "{PROP}: merged slot index count");

    let _ = rpc_ok(
        &sb,
        "sb",
        "asset.import",
        json!({
            "path": sb.path("same.gltf").to_string_lossy().into_owned(),
            "import_merge_material_slots": false
        }),
        PROP,
    );
    let (sbres, sbpath) = export_asset(&sb, "sb", "same_split.glb", json!({}), PROP);
    assert_eq!(sbres["gltf"]["primitives"].as_u64(), Some(2), "{PROP}: split slot receipt primitives");
    let sbglb = read_glb(&sbpath).unwrap();
    let sbprims = sbglb.json["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(sbprims.len(), 2, "{PROP}: import_merge_material_slots=false should keep 2 primitives");
    for prim in sbprims {
        assert_eq!(prim["material"].as_u64(), Some(0), "{PROP}: split primitive material");
        let pidx = prim["indices"].as_u64().expect("indices") as usize;
        assert_eq!(sbglb.read_indices(pidx).unwrap().len(), 3, "{PROP}: split primitive index count");
    }
}

// ---------------------------------------------------------------------------
// P-BB-13D-S02-5: subset export, selected_only, modifiers and receipt parity
// ---------------------------------------------------------------------------

const TWO_BOXES_SCRIPT: &str = r#"use baku
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35))?
    let b = s.material("Blue", baku.pbr(0.1, 0.2, 0.8, 0.4, 0.25))?
    let a = s.box("Box", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?.mat(r)?
    let _ = s.box("Far", 2.0, 1.0, 1.0)?.at(3.0, 0.0, 0.0)?.mat(b)?
    let _ = s.select([a], Option.Some(a))?
}
"#;

const MODIFIER_SCRIPT: &str = r#"use baku
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("Red", baku.pbr(0.5, 0.5, 0.5, 0.0, 0.5))?
    let _ = s.box("Box", 1.0, 1.0, 1.0)?.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?.mat(m)?
}
"#;

#[test]
fn t13d_s02_export_subset_modifiers_receipt_equivalence() {
    const PROP: &str = "P-BB-13D-S02-5";
    let sb = Sandbox::new("t13-s02-5").unwrap();
    run_blood(&sb, "s", TWO_BOXES_SCRIPT, true, &[], PROP);

    let before = rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), PROP);
    let info_before = rpc_ok(&sb, "s", "session.info", json!({}), PROP);

    // objects subset export.
    let (only_res, only_path) = export_asset(&sb, "s", "only.glb", json!({"objects": ["Box"]}), PROP);
    let only_len = fs::metadata(&only_path).unwrap().len();
    assert_eq!(only_res["format"].as_str(), Some("glb"), "{PROP}: only format");
    assert_eq!(only_res["bytes"].as_u64(), Some(only_len), "{PROP}: only bytes");
    assert_eq!(only_res["objects"], json!(["Box"]), "{PROP}: only objects receipt");
    assert_eq!(only_res["apply_modifiers"].as_bool(), Some(true), "{PROP}: apply_modifiers default");
    assert_eq!(only_res["gltf"]["triangles"].as_u64(), Some(12), "{PROP}: only triangles");
    assert_eq!(only_res["gltf"]["unique_triangles"].as_u64(), Some(12), "{PROP}: only unique_triangles");
    assert_eq!(only_res["gltf"]["primitives"].as_u64(), Some(1), "{PROP}: only primitives");
    assert_eq!(only_res["gltf"]["materials"].as_u64(), Some(1), "{PROP}: only materials");
    assert_eq!(only_res["gltf"]["textures"].as_u64(), Some(0), "{PROP}: only textures");
    assert_eq!(only_res["gltf"]["total_bytes"].as_u64(), Some(only_len), "{PROP}: only total_bytes");
    assert_eq!(only_res["gltf"]["extensions_required"], json!([]), "{PROP}: only required extensions");
    let only_glb = read_glb(&only_path).unwrap();
    assert_eq!(glb_node_names(&only_glb), vec!["Box".to_owned()], "{PROP}: only node names");
    assert_eq!(glb_material_names(&only_glb), vec!["Red".to_owned()], "{PROP}: only material names");
    let only_mesh = only_glb.extract_mesh(0).unwrap();
    assert_eq!(only_mesh.indices.len(), 12, "{PROP}: only mesh triangles");
    let (omin, omax) = mesh_bounds(&only_mesh.positions);
    assert_bounds_near(PROP, "only bounds", omin, omax, [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], 1e-4);
    near(PROP, "only volume", only_mesh.signed_volume(), 1.0, 1e-3);
    assert_outward_normals(PROP, "only mesh", &only_mesh, [0.0, 0.0, 0.0]);

    // selected_only export uses the Blood selection.
    let (sel_res, sel_path) = export_asset(&sb, "s", "sel.glb", json!({"selected_only": true}), PROP);
    assert_eq!(sel_res["objects"], json!(["Box"]), "{PROP}: selected_only objects receipt");
    let sel_glb = read_glb(&sel_path).unwrap();
    assert_eq!(glb_node_names(&sel_glb), vec!["Box".to_owned()], "{PROP}: sel node names");
    assert_eq!(glb_material_names(&sel_glb), vec!["Red".to_owned()], "{PROP}: sel material names");
    let sel_mesh = sel_glb.extract_mesh(0).unwrap();
    assert_same_geometry(PROP, "selected_only vs objects subset", &sel_mesh, &only_mesh, 1e-6);
    near(PROP, "sel volume", sel_mesh.signed_volume(), only_mesh.signed_volume(), 1e-6);
    assert_eq!(sel_res["gltf"]["triangles"].as_u64(), Some(12), "{PROP}: sel triangles");

    // Full-scene export includes both boxes and both materials.
    let (both_res, both_path) = export_asset(&sb, "s", "both.glb", json!({}), PROP);
    assert_eq!(both_res["gltf"]["triangles"].as_u64(), Some(24), "{PROP}: both triangles");
    assert_eq!(both_res["gltf"]["materials"].as_u64(), Some(2), "{PROP}: both materials");
    let both_glb = read_glb(&both_path).unwrap();
    let mut both_nodes = glb_node_names(&both_glb);
    both_nodes.sort();
    assert_eq!(both_nodes, vec!["Box".to_owned(), "Far".to_owned()], "{PROP}: both node names");
    let mut both_mats = glb_material_names(&both_glb);
    both_mats.sort();
    assert_eq!(both_mats, vec!["Blue".to_owned(), "Red".to_owned()], "{PROP}: both material names");
    assert_eq!(both_glb.mesh_count(), 2, "{PROP}: both GLB mesh count");
    let mut both_mesh = TriMesh::default();
    for mi in 0..both_glb.mesh_count() {
        let m = both_glb.extract_mesh(mi).unwrap();
        let base = both_mesh.positions.len() as u32;
        both_mesh.positions.extend(m.positions);
        both_mesh.normals.extend(m.normals);
        for t in m.indices {
            both_mesh.indices.push([base + t[0], base + t[1], base + t[2]]);
        }
    }
    assert_eq!(both_mesh.indices.len(), 24, "{PROP}: both mesh triangles");
    let (bmin, bmax) = mesh_bounds(&both_mesh.positions);
    assert_bounds_near(
        PROP,
        "both bounds",
        bmin,
        bmax,
        [-0.5, -0.5, -0.5],
        [4.0, 0.5, 0.5],
        1e-3,
    );
    near(PROP, "both volume", both_mesh.signed_volume(), 3.0, 1e-3);

    // export.glb QA command on the same subset.
    let qa_path = sb.path("qa.glb");
    let qa_res = rpc_ok(
        &sb,
        "s",
        "export.glb",
        json!({"path": qa_path.to_string_lossy().into_owned(), "objects": ["Box"]}),
        PROP,
    );
    let qa_len = fs::metadata(&qa_path).unwrap().len();
    assert_eq!(qa_res["bytes"].as_u64(), Some(qa_len), "{PROP}: qa bytes");
    assert_eq!(qa_res["objects"].as_u64(), Some(1), "{PROP}: qa objects count");
    assert_eq!(qa_res["vertices"].as_u64(), Some(24), "{PROP}: qa vertices");
    assert_eq!(qa_res["triangles"].as_u64(), Some(12), "{PROP}: qa triangles");
    assert_eq!(qa_res["degenerate_tris"].as_u64(), Some(0), "{PROP}: qa degenerate_tris");
    assert_eq!(qa_res["non_manifold_edges"].as_u64(), Some(0), "{PROP}: qa non_manifold_edges");
    assert!(qa_res.get("gltf").is_none(), "{PROP}: export.glb must not emit gltf receipt");
    let qb = &qa_res["bounds_yup"];
    vec3_near(PROP, "qa bounds min", json_vec3(&qb["min"]), [-0.5, -0.5, -0.5], 1e-4);
    vec3_near(PROP, "qa bounds max", json_vec3(&qb["max"]), [0.5, 0.5, 0.5], 1e-4);
    let qa_glb = read_glb(&qa_path).unwrap();
    assert_eq!(glb_node_names(&qa_glb), vec!["Box".to_owned()], "{PROP}: qa node names");
    assert_eq!(glb_material_names(&qa_glb), vec!["Red".to_owned()], "{PROP}: qa material names");
    let qa_mesh = qa_glb.extract_mesh(0).unwrap();
    assert_same_geometry(PROP, "export.glb vs asset.export", &qa_mesh, &only_mesh, 1e-6);
    near(PROP, "qa volume", qa_mesh.signed_volume(), only_mesh.signed_volume(), 1e-6);

    // Scene immutability across all successful exports and a failed subset export.
    let after = rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), PROP);
    assert_eq!(before, after, "{PROP}: exports mutated scene.inspect");
    let info_after = rpc_ok(&sb, "s", "session.info", json!({}), PROP);
    assert_eq!(
        info_before.get("producer_generation"),
        info_after.get("producer_generation"),
        "{PROP}: producer_generation changed"
    );
    assert_eq!(
        info_before.get("dirty"),
        info_after.get("dirty"),
        "{PROP}: dirty flag changed"
    );
    let nope = sb.path("nope.glb");
    let _ = rpc_err_code(
        &sb,
        "s",
        "asset.export",
        json!({
            "path": nope.to_string_lossy().into_owned(),
            "objects": ["Nope"]
        }),
        "NOT_FOUND",
        PROP,
    );
    assert!(!nope.exists(), "{PROP}: failed export must not write a file");
    let after_fail = rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), PROP);
    assert_eq!(before, after_fail, "{PROP}: failed export mutated scene");

    // apply_modifiers false vs true on a Subsurf-modified box.
    run_blood(&sb, "s", MODIFIER_SCRIPT, true, &[], PROP);
    let (off_res, off_path) = export_asset(
        &sb,
        "s",
        "mod_off.glb",
        json!({"objects": ["Box"], "apply_modifiers": false}),
        PROP,
    );
    assert_eq!(off_res["apply_modifiers"].as_bool(), Some(false), "{PROP}: mod_off flag");
    assert_eq!(off_res["gltf"]["triangles"].as_u64(), Some(12), "{PROP}: mod_off triangles");
    let off_glb = read_glb(&off_path).unwrap();
    let off_mesh = off_glb.extract_mesh(0).unwrap();
    assert_eq!(off_mesh.indices.len(), 12, "{PROP}: mod_off mesh triangles");

    let (on_res, on_path) = export_asset(&sb, "s", "mod_on.glb", json!({"objects": ["Box"]}), PROP);
    assert_eq!(on_res["apply_modifiers"].as_bool(), Some(true), "{PROP}: mod_on flag");
    let on_tris = on_res["gltf"]["triangles"].as_u64().expect("mod_on triangles");
    assert!(on_tris > 12, "{PROP}: Subsurf must increase triangles, got {on_tris}");
    let on_glb = read_glb(&on_path).unwrap();
    let on_mesh = on_glb.extract_mesh(0).unwrap();
    assert_eq!(on_mesh.indices.len() as u64, on_tris, "{PROP}: mod_on mesh/receipt parity");

    let qa_off = sb.path("qa_mod_off.glb");
    let qa_off_res = rpc_ok(
        &sb,
        "s",
        "export.glb",
        json!({
            "path": qa_off.to_string_lossy().into_owned(),
            "objects": ["Box"],
            "apply_modifiers": false
        }),
        PROP,
    );
    assert_eq!(qa_off_res["triangles"].as_u64(), Some(12), "{PROP}: qa mod_off triangles");
    let qa_on = sb.path("qa_mod_on.glb");
    let qa_on_res = rpc_ok(
        &sb,
        "s",
        "export.glb",
        json!({"path": qa_on.to_string_lossy().into_owned(), "objects": ["Box"]}),
        PROP,
    );
    assert_eq!(qa_on_res["triangles"].as_u64(), Some(on_tris), "{PROP}: qa mod_on triangles");
}

// ---------------------------------------------------------------------------
// P-BB-13D-S02-6: transform + PBR round-trip property
// ---------------------------------------------------------------------------

const PBT_SCRIPT: &str = r#"use baku
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let rx = baku.arg_f32("rx", 0.0)
    let ry = baku.arg_f32("ry", 0.0)
    let rz = baku.arg_f32("rz", 0.0)
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let tx = baku.arg_f32("tx", 0.0)
    let ty = baku.arg_f32("ty", 0.0)
    let tz = baku.arg_f32("tz", 0.0)
    let r = baku.arg_f32("r", 0.8)
    let g = baku.arg_f32("g", 0.5)
    let b = baku.arg_f32("b", 0.2)
    let metal = baku.arg_f32("metal", 0.3)
    let rough = baku.arg_f32("rough", 0.6)
    let m = s.material("Red", baku.pbr(r, g, b, metal, rough))?
    let _ = s.box("Box", 1.0, 1.0, 1.0)?.at(tx, ty, tz)?.rot(rx, ry, rz)?.scale(sx, sy, sz)?.mat(m)?
}
"#;

#[test]
fn t13d_s02_transform_pbr_roundtrip_property() {
    const PROP: &str = "P-BB-13D-S02-6";
    let sb = Sandbox::new("t13-s02-6").unwrap();
    let q4 = |v: f32| -> f64 { (f64::from(v) * 1e4).round() / 1e4 };

    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::tuple((
                gens::f32_range(-1.5..=1.5),
                gens::f32_range(-1.5..=1.5),
                gens::f32_range(-1.5..=1.5),
            )),
            gens::tuple((
                gens::f32_range(0.25..=2.0),
                gens::f32_range(0.25..=2.0),
                gens::f32_range(0.25..=2.0),
            )),
            gens::tuple((
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
                gens::f32_range(-2.0..=2.0),
            )),
            gens::tuple((
                gens::f32_range(0.0..=1.0),
                gens::f32_range(0.0..=1.0),
                gens::f32_range(0.0..=1.0),
                gens::f32_range(0.0..=1.0),
                gens::f32_range(0.0..=1.0),
            )),
        )),
        |_cx, ((rx, ry, rz), (sx, sy, sz), (tx, ty, tz), (r, g, b, metal, rough))| {
            let rx = q4(rx);
            let ry = q4(ry);
            let rz = q4(rz);
            let sx = q4(sx);
            let sy = q4(sy);
            let sz = q4(sz);
            let tx = q4(tx);
            let ty = q4(ty);
            let tz = q4(tz);
            let r = q4(r);
            let g = q4(g);
            let b = q4(b);
            let metal = q4(metal);
            let rough = q4(rough);
            let args = vec![
                arg_f("rx", rx),
                arg_f("ry", ry),
                arg_f("rz", rz),
                arg_f("sx", sx),
                arg_f("sy", sy),
                arg_f("sz", sz),
                arg_f("tx", tx),
                arg_f("ty", ty),
                arg_f("tz", tz),
                arg_f("r", r),
                arg_f("g", g),
                arg_f("b", b),
                arg_f("metal", metal),
                arg_f("rough", rough),
            ];
            run_blood(&sb, "s", PBT_SCRIPT, true, &args, PROP);
            let (res, path) = export_asset(&sb, "s", "case.glb", json!({}), PROP);
            let file_len = fs::metadata(&path).unwrap().len();
            assert_eq!(res["format"].as_str(), Some("glb"), "{PROP}: format");
            assert_eq!(res["bytes"].as_u64(), Some(file_len), "{PROP}: bytes");
            assert_eq!(res["gltf"]["triangles"].as_u64(), Some(12), "{PROP}: receipt triangles");
            assert_eq!(res["gltf"]["unique_triangles"].as_u64(), Some(12), "{PROP}: receipt unique_triangles");
            assert_eq!(res["gltf"]["primitives"].as_u64(), Some(1), "{PROP}: receipt primitives");
            assert_eq!(res["gltf"]["materials"].as_u64(), Some(1), "{PROP}: receipt materials");
            assert_eq!(res["gltf"]["textures"].as_u64(), Some(0), "{PROP}: receipt textures");
            assert_eq!(res["gltf"]["total_bytes"].as_u64(), Some(file_len), "{PROP}: receipt total_bytes");

            let glb = read_glb(&path).unwrap();
            assert_eq!(glb.mesh_count(), 1, "{PROP}: GLB mesh count");
            let mat = material_by_name(&glb.json, "Red");
            let pmr = &mat["pbrMetallicRoughness"];
            assert_vec_f64(PROP, "baseColorFactor", &pmr["baseColorFactor"], &[r, g, b, 1.0], 1e-4);
            near(PROP, "metallicFactor", pmr["metallicFactor"].as_f64().unwrap_or(1.0), metal, 1e-4);
            near(PROP, "roughnessFactor", pmr["roughnessFactor"].as_f64().unwrap_or(1.0), rough, 1e-4);

            let mesh = glb.extract_mesh(0).unwrap();
            assert_eq!(mesh.indices.len(), 12, "{PROP}: mesh triangles");
            assert_eq!(mesh.positions.len(), 24, "{PROP}: mesh vertices");
            assert_eq!(mesh.normals.len(), 24, "{PROP}: mesh normals");
            for p in &mesh.positions {
                assert!(p.iter().all(|c| c.is_finite()), "{PROP}: non-finite position");
            }
            let m = local_trs_dmat4([tx, ty, tz], [rx, ry, rz], [sx, sy, sz]);
            let (bmin, bmax) = world_aabb_dmat4([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], &m);
            let want_min = [bmin[0], bmin[2], -bmax[1]];
            let want_max = [bmax[0], bmax[2], -bmin[1]];
            let (got_min, got_max) = mesh_bounds(&mesh.positions);
            for i in 0..3 {
                let tol_min = (1e-3_f64).max(1e-3 * want_min[i].abs());
                let tol_max = (1e-3_f64).max(1e-3 * want_max[i].abs());
                near(PROP, &format!("bbox_min[{i}]"), got_min[i], want_min[i], tol_min);
                near(PROP, &format!("bbox_max[{i}]"), got_max[i], want_max[i], tol_max);
            }
            let want_vol = sx * sy * sz;
            let vol = mesh.signed_volume();
            assert!(vol > 0.0, "{PROP}: signed volume must be positive, got {vol}");
            near(PROP, "signed_volume", vol, want_vol, (2e-3_f64).max(2e-3 * want_vol));
            assert_outward_normals(PROP, "pbt box", &mesh, [tx, tz, -ty]);
        },
    )
    .check();
}
