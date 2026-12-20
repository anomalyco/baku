//! P-PB-3 and P-PB-4: randomized GLB export parity through the real scene writer.
//!
//! The scene is authored with `writer::Scene`, encoded to Blend bytes, parsed
//! and exported with `ba_blend::glb::export(&blend, None)`. Checks are made
//! against an independent parser, matrix evaluation and geometry calculation.

use ba_blend::{
    Blend, Compression,
    writer::{Geometry, MeshObject, Scene, Shader, Transform},
};
use serde_json::Value;
use std::{env, f32::consts::PI};

struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Self(if seed == 0 { 0x9e37_79b9 } else { seed })
    }

    fn next_u32(&mut self) -> u32 {
        let mut state = self.0;
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        self.0 = state;
        state
    }

    fn unit(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_215.0
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

fn seed() -> u32 {
    env::var("BLEND_CASE")
        .unwrap_or_default()
        .parse::<u32>()
        .unwrap_or(42)
}

/// glTF Y-up conversion used by the exporter root node, in column-major order.
const ROOT_MATRIX: [f64; 16] = [
    1., 0., 0., 0., 0., 0., -1., 0., 0., 1., 0., 0., 0., 0., 0., 1.,
];

struct Glb {
    json: Value,
    bin: Vec<u8>,
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("u32 bytes"))
}

fn array<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value
        .get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_else(|| panic!("missing array {key}"))
}

fn object<'a>(value: &'a Value, key: &str) -> &'a Value {
    value
        .get(key)
        .unwrap_or_else(|| panic!("missing object {key}"))
}

fn index(value: &Value) -> usize {
    usize::try_from(value.as_u64().expect("non-negative index")).expect("index fits usize")
}

fn number(value: &Value) -> f64 {
    value.as_f64().expect("finite number")
}

fn parse_glb(bytes: &[u8]) -> Glb {
    assert!(bytes.len() >= 20, "GLB header and JSON chunk");
    assert_eq!(&bytes[..4], b"glTF");
    assert_eq!(read_u32(bytes, 4), 2, "glTF version");
    assert_eq!(read_u32(bytes, 8) as usize, bytes.len(), "GLB length");
    let json_len = read_u32(bytes, 12) as usize;
    assert_eq!(&bytes[16..20], b"JSON");
    assert_eq!(json_len % 4, 0, "JSON chunk alignment");
    let json_end = 20 + json_len;
    assert!(json_end <= bytes.len(), "JSON chunk inside file");
    let json: Value = serde_json::from_slice(&bytes[20..json_end]).expect("GLB JSON");
    let (bin, consumed) = if json_end == bytes.len() {
        (Vec::new(), json_end)
    } else {
        assert!(bytes.len() >= json_end + 8, "BIN chunk header");
        let bin_len = read_u32(bytes, json_end) as usize;
        assert_eq!(&bytes[json_end + 4..json_end + 8], b"BIN\0");
        assert_eq!(bin_len % 4, 0, "BIN chunk alignment");
        let start = json_end + 8;
        assert!(start + bin_len <= bytes.len(), "BIN chunk inside file");
        (bytes[start..start + bin_len].to_vec(), start + bin_len)
    };
    assert_eq!(consumed, bytes.len(), "trailing bytes after GLB chunks");
    let glb = Glb { json, bin };
    validate_glb(&glb);
    glb
}

fn matrix(node: &Value) -> Vec<f64> {
    let values = node
        .get("matrix")
        .and_then(Value::as_array)
        .expect("node matrix");
    assert_eq!(values.len(), 16, "matrix is 4x4");
    values.iter().map(number).collect()
}

fn assert_accessor<'a>(
    accessors: &'a [Value],
    id: usize,
    component_type: usize,
    ty: &str,
) -> &'a Value {
    let accessor = accessors
        .get(id)
        .unwrap_or_else(|| panic!("missing accessor {id}"));
    assert_eq!(index(&accessor["componentType"]), component_type);
    assert_eq!(accessor["type"].as_str(), Some(ty));
    accessor
}

fn validate_glb(glb: &Glb) {
    let json = &glb.json;
    assert_eq!(json["asset"]["version"], "2.0");
    assert_eq!(index(&json["scene"]), 0);
    let scenes = array(json, "scenes");
    assert_eq!(scenes.len(), 1);
    let scene_nodes = scenes[0]["nodes"].as_array().expect("scene nodes");
    assert_eq!(scene_nodes.len(), 1, "one scene root");
    let root = index(&scene_nodes[0]);
    let nodes = array(json, "nodes");
    let root_matrix = matrix(
        nodes
            .get(root)
            .unwrap_or_else(|| panic!("missing root node {root}")),
    );
    for (axis, (got, want)) in root_matrix.iter().zip(ROOT_MATRIX).enumerate() {
        assert!(
            (got - want).abs() < 1e-9,
            "root matrix[{axis}] = {got}, expected {want}"
        );
    }

    if glb.bin.is_empty() {
        assert!(
            json.get("buffers")
                .and_then(Value::as_array)
                .is_none_or(Vec::is_empty)
        );
    } else {
        let buffers = array(json, "buffers");
        assert_eq!(buffers.len(), 1);
        assert_eq!(index(&buffers[0]["byteLength"]), glb.bin.len());
    }

    let views = array(json, "bufferViews");
    for (i, view) in views.iter().enumerate() {
        assert_eq!(index(&view["buffer"]), 0, "view {i} buffer");
        let offset = view.get("byteOffset").map_or(0, index);
        let length = index(&view["byteLength"]);
        assert!(length > 0, "view {i} non-empty");
        assert_eq!(offset % 4, 0, "view {i} offset alignment");
        assert!(offset + length <= glb.bin.len(), "view {i} in BIN chunk");
        if let Some(target) = view.get("target") {
            assert!(matches!(index(target), 34962 | 34963), "view {i} target");
        }
        if let Some(stride) = view.get("byteStride") {
            let stride = index(stride);
            assert!(stride >= 4 && stride.is_multiple_of(4), "view {i} stride");
        }
    }

    let accessors = array(json, "accessors");
    for (i, accessor) in accessors.iter().enumerate() {
        let component_type = index(&accessor["componentType"]);
        let count = index(&accessor["count"]);
        assert!(count > 0, "accessor {i} count");
        let components = match accessor["type"].as_str().expect("accessor type") {
            "SCALAR" => 1usize,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            other => panic!("accessor {i} unsupported type {other}"),
        };
        let component_size = match component_type {
            5120 | 5121 => 1usize,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            other => panic!("accessor {i} component type {other}"),
        };
        let view_id = index(&accessor["bufferView"]);
        let view = views
            .get(view_id)
            .unwrap_or_else(|| panic!("accessor {i} missing view {view_id}"));
        let view_offset = view.get("byteOffset").map_or(0, index);
        let view_length = index(&view["byteLength"]);
        let accessor_offset = accessor.get("byteOffset").map_or(0, index);
        let element_size = component_size * components;
        let stride = view.get("byteStride").map_or(element_size, index);
        assert!(stride >= element_size, "accessor {i} stride too small");
        assert!(
            stride.is_multiple_of(component_size),
            "accessor {i} stride alignment"
        );
        assert!(
            (view_offset + accessor_offset).is_multiple_of(component_size),
            "accessor {i} offset alignment"
        );
        let needed = accessor_offset + (count - 1) * stride + element_size;
        assert!(needed <= view_length, "accessor {i} fits view");
        for key in ["min", "max"] {
            if let Some(bounds) = accessor.get(key) {
                let bounds = bounds.as_array().expect("accessor bounds");
                assert_eq!(bounds.len(), components, "accessor {i} {key} length");
                for value in bounds {
                    assert!(number(value).is_finite(), "accessor {i} {key} finite");
                }
            }
        }
        if let (Some(min), Some(max)) = (
            accessor.get("min").and_then(Value::as_array),
            accessor.get("max").and_then(Value::as_array),
        ) {
            for (low, high) in min.iter().zip(max) {
                assert!(number(low) <= number(high), "accessor {i} min <= max");
            }
        }
    }

    let materials = json.get("materials").and_then(Value::as_array);
    let material_count = materials.map_or(0, Vec::len);
    let meshes = array(json, "meshes");
    for (mesh_index, mesh) in meshes.iter().enumerate() {
        let primitives = array(mesh, "primitives");
        assert!(!primitives.is_empty(), "mesh {mesh_index} has primitives");
        let first_attributes = object(&primitives[0], "attributes");
        for (primitive_index, primitive) in primitives.iter().enumerate() {
            assert_eq!(index(&primitive["mode"]), 4, "triangles primitive");
            let attributes = object(primitive, "attributes");
            assert_eq!(
                attributes, first_attributes,
                "mesh {mesh_index} primitive {primitive_index} shares attributes"
            );
            let position = index(object(attributes, "POSITION"));
            let normal = index(object(attributes, "NORMAL"));
            let uv = index(object(attributes, "TEXCOORD_0"));
            let position_accessor = assert_accessor(accessors, position, 5126, "VEC3");
            assert_accessor(accessors, normal, 5126, "VEC3");
            assert_accessor(accessors, uv, 5126, "VEC2");
            assert_eq!(
                position_accessor
                    .get("min")
                    .and_then(Value::as_array)
                    .map(Vec::len),
                Some(3),
                "POSITION min"
            );
            assert_eq!(
                position_accessor
                    .get("max")
                    .and_then(Value::as_array)
                    .map(Vec::len),
                Some(3),
                "POSITION max"
            );
            let material = index(object(primitive, "material"));
            assert!(material < material_count, "primitive material slot");
            let indices = index(object(primitive, "indices"));
            let index_accessor = assert_accessor(accessors, indices, 5125, "SCALAR");
            assert_eq!(
                index(&index_accessor["count"]) % 3,
                0,
                "triangle index count"
            );
            let position_count = index(&position_accessor["count"]);
            for value in accessor_indices(glb, indices) {
                assert!(
                    (value as usize) < position_count,
                    "index {value} outside POSITION count {position_count}"
                );
            }
        }
    }

    let mut stack = vec![root];
    let mut seen = vec![false; nodes.len()];
    while let Some(node_index) = stack.pop() {
        assert!(node_index < nodes.len(), "node index in range");
        assert!(!seen[node_index], "node hierarchy has a cycle");
        seen[node_index] = true;
        let node = &nodes[node_index];
        let m = matrix(node);
        assert!(m.iter().all(|value| value.is_finite()));
        for &bottom in &[m[3], m[7], m[11]] {
            assert!(bottom.abs() < 1e-6, "affine matrix bottom row");
        }
        assert!((m[15] - 1.).abs() < 1e-6, "affine matrix scale 1");
        if let Some(mesh) = node.get("mesh") {
            assert!(index(mesh) < meshes.len(), "node mesh index in range");
        }
        if let Some(children) = node.get("children") {
            for child in children.as_array().expect("node children") {
                stack.push(index(child));
            }
        }
    }
    assert!(seen.iter().all(|&visited| visited), "all nodes reachable");
}

fn accessor_floats(glb: &Glb, accessor_id: usize, components: usize) -> Vec<Vec<f32>> {
    let accessors = array(&glb.json, "accessors");
    let accessor = accessors
        .get(accessor_id)
        .unwrap_or_else(|| panic!("missing accessor {accessor_id}"));
    assert_eq!(index(&accessor["componentType"]), 5126);
    let ty = match components {
        2 => "VEC2",
        3 => "VEC3",
        other => panic!("unsupported float components {other}"),
    };
    assert_eq!(accessor["type"].as_str(), Some(ty));
    let view = &array(&glb.json, "bufferViews")[index(&accessor["bufferView"])];
    let count = index(&accessor["count"]);
    let element_size = components * 4;
    let stride = view.get("byteStride").map_or(element_size, index);
    let base =
        view.get("byteOffset").map_or(0, index) + accessor.get("byteOffset").map_or(0, index);
    (0..count)
        .map(|i| {
            let row = base + i * stride;
            (0..components)
                .map(|component| {
                    let offset = row + component * 4;
                    f32::from_le_bytes(glb.bin[offset..offset + 4].try_into().expect("f32 bytes"))
                })
                .collect()
        })
        .collect()
}

fn accessor_indices(glb: &Glb, accessor_id: usize) -> Vec<u32> {
    let accessors = array(&glb.json, "accessors");
    let accessor = accessors
        .get(accessor_id)
        .unwrap_or_else(|| panic!("missing accessor {accessor_id}"));
    let component_type = index(&accessor["componentType"]);
    assert_eq!(accessor["type"].as_str(), Some("SCALAR"));
    let component_size = match component_type {
        5121 => 1usize,
        5123 => 2,
        5125 => 4,
        other => panic!("unsupported index component type {other}"),
    };
    let view = &array(&glb.json, "bufferViews")[index(&accessor["bufferView"])];
    let count = index(&accessor["count"]);
    let stride = view.get("byteStride").map_or(component_size, index);
    let base =
        view.get("byteOffset").map_or(0, index) + accessor.get("byteOffset").map_or(0, index);
    (0..count)
        .map(|i| {
            let offset = base + i * stride;
            match component_type {
                5121 => u32::from(glb.bin[offset]),
                5123 => u32::from(u16::from_le_bytes(
                    glb.bin[offset..offset + 2]
                        .try_into()
                        .expect("u16 index bytes"),
                )),
                5125 => read_u32(&glb.bin, offset),
                other => unreachable!("unsupported index component type {other}"),
            }
        })
        .collect()
}

fn source_bounds(positions: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for point in positions {
        for (axis, &value) in point.iter().enumerate() {
            assert!(value.is_finite());
            min[axis] = min[axis].min(value);
            max[axis] = max[axis].max(value);
        }
    }
    (min, max)
}

fn check_accessor_bounds(
    glb: &Glb,
    accessor_id: usize,
    positions: &[Vec<f32>],
) -> ([f32; 3], [f32; 3]) {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for position in positions {
        assert_eq!(position.len(), 3);
        for (axis, &value) in position.iter().enumerate() {
            assert!(value.is_finite(), "POSITION finite");
            min[axis] = min[axis].min(value);
            max[axis] = max[axis].max(value);
        }
    }
    let accessor = &array(&glb.json, "accessors")[accessor_id];
    let json_min = accessor
        .get("min")
        .and_then(Value::as_array)
        .expect("POSITION min");
    let json_max = accessor
        .get("max")
        .and_then(Value::as_array)
        .expect("POSITION max");
    assert_eq!(json_min.len(), 3);
    assert_eq!(json_max.len(), 3);
    for axis in 0..3 {
        let expected_min = json_min[axis].as_f64().expect("min number") as f32;
        let expected_max = json_max[axis].as_f64().expect("max number") as f32;
        assert_eq!(
            expected_min, min[axis],
            "POSITION min[{axis}] is the exact f32 minimum"
        );
        assert_eq!(
            expected_max, max[axis],
            "POSITION max[{axis}] is the exact f32 maximum"
        );
    }
    (min, max)
}

/// Independent row-vector Blender transform from XYZ Euler, scale and position.
fn expected_local_matrix(transform: &Transform) -> [[f64; 4]; 4] {
    let [rx, ry, rz] = transform.rotation.map(f64::from);
    let (sin_x, cos_x) = rx.sin_cos();
    let (sin_y, cos_y) = ry.sin_cos();
    let (sin_z, cos_z) = rz.sin_cos();
    let cc = cos_x * cos_z;
    let cs = cos_x * sin_z;
    let sc = sin_x * cos_z;
    let ss = sin_x * sin_z;
    let rotation = [
        [cos_y * cos_z, cos_y * sin_z, -sin_y],
        [sin_y * sc - cs, sin_y * ss + cc, cos_y * sin_x],
        [sin_y * cc + ss, sin_y * cs - sc, cos_y * cos_x],
    ];
    let mut m = [[0.0; 4]; 4];
    for (i, row) in m.iter_mut().take(3).enumerate() {
        for (j, cell) in row.iter_mut().take(3).enumerate() {
            *cell = f64::from(transform.scale[i]) * rotation[i][j];
        }
    }
    for (cell, value) in m[3].iter_mut().take(3).zip(transform.location) {
        *cell = f64::from(value);
    }
    m[3][3] = 1.0;
    m
}

fn gltf_matrix(transform: &Transform) -> [f64; 16] {
    let m = expected_local_matrix(transform);
    let mut flat = [0.0; 16];
    for (row, values) in m.iter().enumerate() {
        for (column, &value) in values.iter().enumerate() {
            flat[row * 4 + column] = value;
        }
    }
    flat
}

fn assert_node_matrix(node: &Value, transform: &Transform) {
    let actual = matrix(node);
    let expected = gltf_matrix(transform);
    for (i, (got, want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() < 1e-5,
            "node matrix[{i}] = {got}, expected {want}"
        );
    }
}

fn transform_row(m: &[[f64; 4]; 4], point: [f64; 3]) -> [f64; 3] {
    [
        point[0] * m[0][0] + point[1] * m[1][0] + point[2] * m[2][0] + m[3][0],
        point[0] * m[0][1] + point[1] * m[1][1] + point[2] * m[2][1] + m[3][1],
        point[0] * m[0][2] + point[1] * m[1][2] + point[2] * m[2][2] + m[3][2],
    ]
}

fn to_y_up(point: [f64; 3]) -> [f64; 3] {
    [point[0], point[2], -point[1]]
}

fn expected_world(transform: &Transform, point: [f32; 3]) -> [f64; 3] {
    let m = expected_local_matrix(transform);
    let local = transform_row(&m, point.map(f64::from));
    to_y_up(local)
}

fn apply_gltf(matrix: &[f64], point: [f64; 3]) -> [f64; 3] {
    [
        matrix[0] * point[0] + matrix[4] * point[1] + matrix[8] * point[2] + matrix[12],
        matrix[1] * point[0] + matrix[5] * point[1] + matrix[9] * point[2] + matrix[13],
        matrix[2] * point[0] + matrix[6] * point[1] + matrix[10] * point[2] + matrix[14],
    ]
}

fn determinant3(matrix: &[f64]) -> f64 {
    let c0 = [matrix[0], matrix[1], matrix[2]];
    let c1 = [matrix[4], matrix[5], matrix[6]];
    let c2 = [matrix[8], matrix[9], matrix[10]];
    c0[0] * (c1[1] * c2[2] - c1[2] * c2[1]) - c1[0] * (c0[1] * c2[2] - c0[2] * c2[1])
        + c2[0] * (c0[1] * c1[2] - c0[2] * c1[1])
}

fn node_by_name<'a>(glb: &'a Glb, name: &str) -> &'a Value {
    array(&glb.json, "nodes")
        .iter()
        .find(|node| node.get("name").and_then(Value::as_str) == Some(name))
        .unwrap_or_else(|| panic!("missing node {name}"))
}

fn check_materials(glb: &Glb, expected: &[Shader]) {
    let exported = array(&glb.json, "materials");
    assert_eq!(exported.len(), expected.len(), "material count");
    for shader in expected {
        let material = exported
            .iter()
            .find(|material| material["name"].as_str() == Some(shader.name.as_str()))
            .unwrap_or_else(|| panic!("missing material {}", shader.name));
        let pbr = object(material, "pbrMetallicRoughness");
        if let Some(factor) = pbr.get("baseColorFactor") {
            let values = factor.as_array().expect("baseColorFactor array");
            assert_eq!(values.len(), 4, "baseColorFactor components");
            // The writer sets the separate Principled Alpha socket to 1.
            assert_eq!(number(&values[3]), 1.0);
            for (value, expected) in values[..3].iter().zip(shader.base_color) {
                assert_eq!(
                    number(value) as f32,
                    expected,
                    "baseColorFactor for {}",
                    shader.name
                );
            }
        } else {
            assert_eq!(shader.base_color, [1.0; 4]);
        }
        let metallic = pbr
            .get("metallicFactor")
            .map_or(1.0, |value| number(value) as f32);
        let roughness = pbr
            .get("roughnessFactor")
            .map_or(1.0, |value| number(value) as f32);
        assert_eq!(metallic, shader.metallic, "metallic factor");
        assert_eq!(roughness, shader.roughness, "roughness factor");
    }
}

fn map_positions(exported: &[Vec<f32>], source: &[[f32; 3]]) -> Vec<usize> {
    assert_eq!(
        exported.len(),
        source.len(),
        "exported vertices are shared per source vertex"
    );
    let mut map = vec![0usize; exported.len()];
    let mut seen = vec![false; source.len()];
    for (i, position) in exported.iter().enumerate() {
        assert_eq!(position.len(), 3);
        let found = source
            .iter()
            .position(|candidate| {
                candidate[0] == position[0]
                    && candidate[1] == position[1]
                    && candidate[2] == position[2]
            })
            .unwrap_or_else(|| panic!("exported POSITION {i} not in source geometry"));
        assert!(!seen[found], "source vertex {found} duplicated");
        seen[found] = true;
        map[i] = found;
    }
    assert!(
        seen.iter().all(|&used| used),
        "all source vertices exported"
    );
    map
}

fn check_uvs(uvs: &[Vec<f32>], source_uvs: &[[f32; 2]], map: &[usize]) {
    assert_eq!(uvs.len(), map.len());
    for (i, &source) in map.iter().enumerate() {
        assert_eq!(uvs[i].len(), 2);
        assert_eq!(uvs[i][0], source_uvs[source][0], "UV u vertex {i}");
        assert_eq!(
            uvs[i][1],
            1.0_f32 - source_uvs[source][1],
            "UV v vertex {i}"
        );
    }
}

fn subtract(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize(v: [f64; 3]) -> [f64; 3] {
    let length = dot(v, v).sqrt();
    if length > 0.0 {
        [v[0] / length, v[1] / length, v[2] / length]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn smooth_normals(geometry: &Geometry) -> Vec<[f64; 3]> {
    let count = geometry.positions.len();
    let mut sums = vec![[0.0; 3]; count];
    let faces = geometry.face_offsets.len() - 1;
    for face in 0..faces {
        let start = index_from_i32(geometry.face_offsets[face]);
        let end = index_from_i32(geometry.face_offsets[face + 1]);
        let vertices = &geometry.corner_verts[start..end];
        let positions: Vec<[f64; 3]> = vertices
            .iter()
            .map(|&i| geometry.positions[index_from_i32(i)].map(f64::from))
            .collect();
        let origin = positions[0];
        let mut normal = [0.0; 3];
        for i in 1..positions.len() - 1 {
            let triangle = cross(
                subtract(positions[i], origin),
                subtract(positions[i + 1], origin),
            );
            for axis in 0..3 {
                normal[axis] += triangle[axis];
            }
        }
        let normal = normalize(normal);
        for (i, &source) in vertices.iter().enumerate() {
            let source = index_from_i32(source);
            let position = positions[i];
            let previous = positions[(i + positions.len() - 1) % positions.len()];
            let next = positions[(i + 1) % positions.len()];
            let angle = dot(
                normalize(subtract(previous, position)),
                normalize(subtract(next, position)),
            )
            .clamp(-1.0, 1.0)
            .acos();
            for axis in 0..3 {
                sums[source][axis] += normal[axis] * angle;
            }
        }
    }
    sums.into_iter().map(normalize).collect()
}

fn index_from_i32(value: i32) -> usize {
    usize::try_from(value).expect("non-negative index")
}

fn check_normals(normals: &[Vec<f32>], map: &[usize], expected: &[[f64; 3]]) {
    assert_eq!(normals.len(), map.len());
    for (i, &source) in map.iter().enumerate() {
        let normal = &normals[i];
        assert_eq!(normal.len(), 3);
        let length = (f64::from(normal[0]).powi(2)
            + f64::from(normal[1]).powi(2)
            + f64::from(normal[2]).powi(2))
        .sqrt();
        assert!((length - 1.0).abs() < 1e-4, "unit normal vertex {i}");
        for axis in 0..3 {
            assert!(
                (f64::from(normal[axis]) - expected[source][axis]).abs() < 1e-4,
                "normal vertex {i} source {source} axis {axis}"
            );
        }
    }
}

fn check_primitive_counts(
    glb: &Glb,
    primitives: &[Value],
    geometry: &Geometry,
    materials: &[Shader],
) {
    let faces = geometry.face_offsets.len() - 1;
    let mut expected = vec![0usize; materials.len()];
    for face in 0..faces {
        let slot = index_from_i32(geometry.material_indices[face]);
        let start = index_from_i32(geometry.face_offsets[face]);
        let end = index_from_i32(geometry.face_offsets[face + 1]);
        expected[slot] += end - start - 2;
    }
    let mut seen = vec![false; materials.len()];
    let exported_materials = array(&glb.json, "materials");
    let mut total_indices = 0usize;
    for primitive in primitives {
        let material_id = index(object(primitive, "material"));
        let name = exported_materials
            .get(material_id)
            .unwrap_or_else(|| panic!("primitive material {material_id} missing"))["name"]
            .as_str()
            .expect("material name");
        let slot = materials
            .iter()
            .position(|material| material.name == name)
            .unwrap_or_else(|| panic!("unknown material {name}"));
        assert!(!seen[slot], "duplicate primitive for material slot {slot}");
        seen[slot] = true;
        let indices = accessor_indices(glb, index(object(primitive, "indices")));
        assert_eq!(
            indices.len(),
            expected[slot] * 3,
            "triangle index count for material slot {slot}"
        );
        total_indices += indices.len();
    }
    for (slot, (&triangles, &used)) in expected.iter().zip(&seen).enumerate() {
        assert_eq!(
            used,
            triangles > 0,
            "primitive presence for material slot {slot}"
        );
    }
    assert_eq!(total_indices, expected.iter().sum::<usize>() * 3);
}

fn material_list(rng: &mut Rng, count: usize) -> Vec<Shader> {
    let names = ["Clay", "Glaze", "Metal", "Wax"];
    names[..count]
        .iter()
        .map(|name| Shader {
            name: (*name).to_owned(),
            base_color: [rng.unit(), rng.unit(), rng.unit(), 0.25 + 0.75 * rng.unit()],
            roughness: rng.unit(),
            metallic: rng.unit(),
            bump_strength: rng.range(0.0, 2.0),
            noise_scale: rng.range(0.1, 25.0),
            ..Default::default()
        })
        .collect()
}

fn check_world_bounds(
    actual_min: [f64; 3],
    actual_max: [f64; 3],
    expected_min: [f64; 3],
    expected_max: [f64; 3],
    what: &str,
) {
    for axis in 0..3 {
        let scale_min = expected_min[axis].abs().max(1.0);
        let scale_max = expected_max[axis].abs().max(1.0);
        assert!(
            (actual_min[axis] - expected_min[axis]).abs() <= 2e-4 * scale_min,
            "{what} min[{axis}] = {}, expected {}",
            actual_min[axis],
            expected_min[axis]
        );
        assert!(
            (actual_max[axis] - expected_max[axis]).abs() <= 2e-4 * scale_max,
            "{what} max[{axis}] = {}, expected {}",
            actual_max[axis],
            expected_max[axis]
        );
    }
}

#[test]
fn materials() {
    let mut rng = Rng::new(seed());
    let slot_count = 2 + (rng.next_u32() as usize % 3);
    let materials = material_list(&mut rng, slot_count);

    let positions = vec![
        [0.0, 0.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let vertex_uvs = [[0.5, 0.5], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let faces: [[i32; 3]; 4] = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]];
    let mut face_offsets = vec![0];
    let mut corner_verts = Vec::new();
    let mut uvs = Vec::new();
    let mut material_indices = Vec::new();
    for (face, vertices) in faces.iter().enumerate() {
        corner_verts.extend_from_slice(vertices);
        for &vertex in vertices {
            uvs.push(vertex_uvs[index_from_i32(vertex)]);
        }
        material_indices.push((face % slot_count) as i32);
        face_offsets.push(corner_verts.len() as i32);
    }
    let geometry = Geometry {
        positions: positions.clone(),
        face_offsets,
        corner_verts,
        uvs,
        material_indices,
        ..Default::default()
    };
    let transform = Transform {
        location: [
            rng.range(-3.0, 3.0),
            rng.range(-3.0, 3.0),
            rng.range(-1.0, 1.0),
        ],
        rotation: [rng.range(-PI, PI), rng.range(-PI, PI), rng.range(-PI, PI)],
        scale: [
            -rng.range(0.5, 2.0),
            rng.range(0.5, 2.0),
            rng.range(0.5, 2.0),
        ],
    };
    let scene = Scene {
        materials,
        meshes: vec![MeshObject {
            name: "Mirror".into(),
            transform: transform.clone(),
            geometry: geometry.clone(),
        }],
        ..Default::default()
    };
    let raw = scene.encode(Compression::Raw).unwrap();
    let blend = Blend::parse(&raw).unwrap();
    let bytes = ba_blend::glb::export(&blend, None).unwrap();
    let glb = parse_glb(&bytes);

    check_materials(&glb, &scene.materials);

    let node = node_by_name(&glb, "Mirror");
    assert_node_matrix(node, &transform);
    let node_matrix = matrix(node);
    assert!(
        determinant3(&node_matrix) < 0.0,
        "negative scale node has negative determinant"
    );

    let mesh_index = index(object(node, "mesh"));
    let mesh = &array(&glb.json, "meshes")[mesh_index];
    let primitives = array(mesh, "primitives");
    assert_eq!(primitives.len(), slot_count);
    let attributes = object(&primitives[0], "attributes");
    let position_accessor = index(object(attributes, "POSITION"));
    let normal_accessor = index(object(attributes, "NORMAL"));
    let uv_accessor = index(object(attributes, "TEXCOORD_0"));
    let exported_positions = accessor_floats(&glb, position_accessor, 3);
    let exported_normals = accessor_floats(&glb, normal_accessor, 3);
    let exported_uvs = accessor_floats(&glb, uv_accessor, 2);
    let map = map_positions(&exported_positions, &positions);
    check_uvs(&exported_uvs, &vertex_uvs, &map);
    check_normals(&exported_normals, &map, &smooth_normals(&geometry));
    check_accessor_bounds(&glb, position_accessor, &exported_positions);
    check_primitive_counts(&glb, primitives, &geometry, &scene.materials);

    for primitive in primitives {
        let material_id = index(object(primitive, "material"));
        let name = array(&glb.json, "materials")[material_id]["name"]
            .as_str()
            .expect("material name");
        let slot = scene
            .materials
            .iter()
            .position(|material| material.name == name)
            .expect("material slot");
        let expected_faces: Vec<_> = faces
            .iter()
            .enumerate()
            .filter(|(face, _)| face % slot_count == slot)
            .map(|(_, vertices)| *vertices)
            .collect();
        let indices = accessor_indices(&glb, index(object(primitive, "indices")));
        assert_eq!(indices.len(), expected_faces.len() * 3);
        for (triangle, expected) in expected_faces.iter().enumerate() {
            let mut points = [[0.0f64; 3]; 3];
            for corner in 0..3 {
                let exported = &exported_positions[indices[triangle * 3 + corner] as usize];
                let expected_point = positions[index_from_i32(expected[corner])];
                assert_eq!(exported[0], expected_point[0]);
                assert_eq!(exported[1], expected_point[1]);
                assert_eq!(exported[2], expected_point[2]);
                points[corner] = [
                    f64::from(exported[0]),
                    f64::from(exported[1]),
                    f64::from(exported[2]),
                ];
            }
            let geometric = cross(
                subtract(points[1], points[0]),
                subtract(points[2], points[0]),
            );
            assert!(
                geometric[2] > 0.0,
                "mirrored node must not flip primitive winding: {geometric:?}"
            );
        }
    }
}

fn box_geometry(rng: &mut Rng, material_slots: usize) -> (Geometry, Vec<[f32; 2]>) {
    let extents = [
        rng.range(0.5, 2.0),
        rng.range(0.5, 2.0),
        rng.range(0.5, 2.0),
    ];
    let center = [
        rng.range(-1.0, 1.0),
        rng.range(-1.0, 1.0),
        rng.range(-1.0, 1.0),
    ];
    let signs = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let positions: Vec<[f32; 3]> = signs
        .iter()
        .map(|sign| {
            [
                center[0] + sign[0] * extents[0],
                center[1] + sign[1] * extents[1],
                center[2] + sign[2] * extents[2],
            ]
        })
        .collect();
    let faces: [[i32; 4]; 6] = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [3, 7, 6, 2],
        [0, 4, 7, 3],
        [1, 2, 6, 5],
    ];
    let vertex_uvs: Vec<[f32; 2]> = (0..positions.len())
        .map(|_| [rng.unit(), rng.unit()])
        .collect();
    let offset = rng.next_u32() as usize % material_slots;
    let mut face_offsets = vec![0];
    let mut corner_verts = Vec::new();
    let mut uvs = Vec::new();
    let mut material_indices = Vec::new();
    for (face, vertices) in faces.iter().enumerate() {
        corner_verts.extend_from_slice(vertices);
        for &vertex in vertices {
            uvs.push(vertex_uvs[index_from_i32(vertex)]);
        }
        material_indices.push(((face + offset) % material_slots) as i32);
        face_offsets.push(corner_verts.len() as i32);
    }
    (
        Geometry {
            positions,
            face_offsets,
            corner_verts,
            uvs,
            material_indices,
            ..Default::default()
        },
        vertex_uvs,
    )
}

fn triangle_geometry(rng: &mut Rng, material_slots: usize) -> (Geometry, Vec<[f32; 2]>) {
    let offset = [
        rng.range(-2.0, 2.0),
        rng.range(-2.0, 2.0),
        rng.range(-1.0, 1.0),
    ];
    let positions = vec![
        [offset[0], offset[1], offset[2]],
        [offset[0] + 1.25, offset[1] + 0.1, offset[2] + 0.25],
        [offset[0] + 0.2, offset[1] + 1.1, offset[2] + 0.5],
    ];
    let vertex_uvs: Vec<[f32; 2]> = (0..3).map(|_| [rng.unit(), rng.unit()]).collect();
    let corners: [i32; 3] = [0, 1, 2];
    (
        Geometry {
            positions,
            face_offsets: vec![0, 3],
            corner_verts: corners.to_vec(),
            uvs: corners
                .iter()
                .map(|&v| vertex_uvs[index_from_i32(v)])
                .collect(),
            material_indices: vec![(rng.next_u32() as usize % material_slots) as i32],
            ..Default::default()
        },
        vertex_uvs,
    )
}

fn random_transform(rng: &mut Rng) -> Transform {
    Transform {
        location: [
            rng.range(-3.0, 3.0),
            rng.range(-3.0, 3.0),
            rng.range(-2.0, 2.0),
        ],
        rotation: [rng.range(-PI, PI), rng.range(-PI, PI), rng.range(-PI, PI)],
        scale: [
            rng.range(0.5, 1.8),
            rng.range(0.5, 1.8),
            rng.range(0.5, 1.8),
        ],
    }
}

#[test]
fn roundtrip() {
    let mut rng = Rng::new(seed());
    let material_count = 2 + (rng.next_u32() as usize % 2);
    let materials = material_list(&mut rng, material_count);

    let (box_mesh, box_uvs) = box_geometry(&mut rng, material_count);
    let (triangle_mesh, triangle_uvs) = triangle_geometry(&mut rng, material_count);
    let objects = [
        ("Box", random_transform(&mut rng), box_mesh, box_uvs),
        (
            "Shard",
            random_transform(&mut rng),
            triangle_mesh,
            triangle_uvs,
        ),
    ];
    let scene = Scene {
        materials: materials.clone(),
        meshes: objects
            .iter()
            .map(|(name, transform, geometry, _)| MeshObject {
                name: (*name).to_owned(),
                transform: transform.clone(),
                geometry: geometry.clone(),
            })
            .collect(),
        ..Default::default()
    };
    let compression = if seed() & 1 == 0 {
        Compression::Raw
    } else {
        Compression::Zstd
    };
    let raw = scene.encode(compression).unwrap();
    let blend = Blend::parse(&raw).unwrap();
    let bytes = ba_blend::glb::export(&blend, None).unwrap();
    let glb = parse_glb(&bytes);

    check_materials(&glb, &scene.materials);
    let root = index(&array(&glb.json, "scenes")[0]["nodes"][0]);
    let nodes = array(&glb.json, "nodes");
    let root_matrix = matrix(&nodes[root]);

    let mut global_actual_min = [f64::INFINITY; 3];
    let mut global_actual_max = [f64::NEG_INFINITY; 3];
    let mut global_expected_min = [f64::INFINITY; 3];
    let mut global_expected_max = [f64::NEG_INFINITY; 3];
    for (name, transform, geometry, vertex_uvs) in &objects {
        let node = node_by_name(&glb, name);
        assert_node_matrix(node, transform);
        let node_matrix = matrix(node);
        let mesh_index = index(object(node, "mesh"));
        let mesh = &array(&glb.json, "meshes")[mesh_index];
        let primitives = array(mesh, "primitives");
        let attributes = object(&primitives[0], "attributes");
        let position_accessor = index(object(attributes, "POSITION"));
        let normal_accessor = index(object(attributes, "NORMAL"));
        let uv_accessor = index(object(attributes, "TEXCOORD_0"));
        let exported_positions = accessor_floats(&glb, position_accessor, 3);
        let exported_normals = accessor_floats(&glb, normal_accessor, 3);
        let exported_uvs = accessor_floats(&glb, uv_accessor, 2);
        let map = map_positions(&exported_positions, &geometry.positions);
        check_uvs(&exported_uvs, vertex_uvs, &map);
        check_normals(&exported_normals, &map, &smooth_normals(geometry));
        let (local_min, local_max) =
            check_accessor_bounds(&glb, position_accessor, &exported_positions);
        let (source_min, source_max) = source_bounds(&geometry.positions);
        assert_eq!(local_min, source_min, "{name} local bbox min");
        assert_eq!(local_max, source_max, "{name} local bbox max");
        check_primitive_counts(&glb, primitives, geometry, &materials);

        let mut actual_min = [f64::INFINITY; 3];
        let mut actual_max = [f64::NEG_INFINITY; 3];
        for position in &exported_positions {
            let point = [
                f64::from(position[0]),
                f64::from(position[1]),
                f64::from(position[2]),
            ];
            let local = apply_gltf(&node_matrix, point);
            let world = apply_gltf(&root_matrix, local);
            for axis in 0..3 {
                actual_min[axis] = actual_min[axis].min(world[axis]);
                actual_max[axis] = actual_max[axis].max(world[axis]);
            }
        }
        let mut expected_min = [f64::INFINITY; 3];
        let mut expected_max = [f64::NEG_INFINITY; 3];
        for &position in &geometry.positions {
            let world = expected_world(transform, position);
            for axis in 0..3 {
                expected_min[axis] = expected_min[axis].min(world[axis]);
                expected_max[axis] = expected_max[axis].max(world[axis]);
            }
        }
        check_world_bounds(actual_min, actual_max, expected_min, expected_max, name);
        for axis in 0..3 {
            global_actual_min[axis] = global_actual_min[axis].min(actual_min[axis]);
            global_actual_max[axis] = global_actual_max[axis].max(actual_max[axis]);
            global_expected_min[axis] = global_expected_min[axis].min(expected_min[axis]);
            global_expected_max[axis] = global_expected_max[axis].max(expected_max[axis]);
        }
    }
    check_world_bounds(
        global_actual_min,
        global_actual_max,
        global_expected_min,
        global_expected_max,
        "scene",
    );
}
