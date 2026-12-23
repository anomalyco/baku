use crate::{Document, Geometry, Object, Transform, commands::only, fallback};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

pub(crate) fn command(doc: &mut Document, cmd: &str, p: &Value) -> Result<Value> {
    match cmd {
        "studio.duplicate" => duplicate(doc, p),
        "studio.transform_apply" => transform_apply(doc, p),
        "studio.stats" => stats(doc, p),
        "studio.vertex" => vertex(doc, p),
        "studio.empty_mesh" => empty_mesh(doc, p),
        "studio.from_pydata" => from_pydata(doc, p),
        _ => Err(fallback(cmd)),
    }
}

fn object_name(p: &Value) -> Result<&str> {
    p["object"].as_str().context("object name required")
}

fn mesh_index(doc: &Document, name: &str) -> Result<usize> {
    doc.meshes
        .iter()
        .position(|object| object.name == name)
        .with_context(|| format!("unknown object: {name}"))
}

fn unique(doc: &Document, name: &str) -> Result<String> {
    ensure!(
        !name.is_empty() && name.len() < 64 && !name.contains('\0'),
        "invalid object name"
    );
    let mut candidate = name.to_owned();
    for i in 1..=doc.meshes.len() + 2 {
        if !matches!(candidate.as_str(), "Camera" | "Light")
            && !doc.meshes.iter().any(|object| object.name == candidate)
        {
            return Ok(candidate);
        }
        candidate = format!("{name}.{i:03}");
    }
    anyhow::bail!("no available name")
}

fn duplicate(doc: &mut Document, p: &Value) -> Result<Value> {
    only(p, &["object", "name"])?;
    let source = object_name(p)?;
    let index = mesh_index(doc, source)?;
    let requested = match p.get("name") {
        None | Some(Value::Null) => source,
        Some(Value::String(name)) => name.as_str(),
        Some(_) => anyhow::bail!("name must be a string"),
    };
    let name = unique(doc, requested)?;
    let copy = doc.meshes[index].clone();
    doc.meshes.push(Object {
        name: name.clone(),
        ..copy
    });
    Ok(json!({"object": name}))
}

fn flag(p: &Value, key: &str) -> Result<bool> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(true),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => anyhow::bail!("{key} must be a boolean"),
    }
}

fn transform_apply(doc: &mut Document, p: &Value) -> Result<Value> {
    only(p, &["object", "location", "rotation", "scale"])?;
    let name = object_name(p)?;
    let apply_location = flag(p, "location")?;
    let apply_rotation = flag(p, "rotation")?;
    let apply_scale = flag(p, "scale")?;
    let index = mesh_index(doc, name)?;
    let object = &mut doc.meshes[index];
    let old = object.transform.clone();
    let next = Transform {
        location: if apply_location {
            [0.; 3]
        } else {
            old.location
        },
        rotation: if apply_rotation {
            [0.; 3]
        } else {
            old.rotation
        },
        scale: if apply_scale { [1.; 3] } else { old.scale },
    };
    let keep = next.matrix();
    if !keep.is_finite() || !keep.determinant().is_normal() {
        return Err(fallback("singular transform apply"));
    }
    let local = keep.inverse() * old.matrix();
    if !local.is_finite() {
        return Err(fallback("non-finite transform apply"));
    }
    let mut positions = Vec::with_capacity(object.geometry.positions.len());
    for &point in &object.geometry.positions {
        let transformed = local.transform_point3(point.into());
        if !transformed.is_finite() {
            return Err(fallback("non-finite transform apply"));
        }
        positions.push(transformed.to_array());
    }
    object.geometry.positions = positions;
    object.transform = next;
    Ok(json!({"object": name}))
}

pub(crate) fn stats(doc: &Document, p: &Value) -> Result<Value> {
    only(p, &["object"])?;
    let name = object_name(p)?;
    let object = &doc.meshes[mesh_index(doc, name)?];
    let positions = &object.geometry.positions;
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for point in positions {
        for (axis, value) in point.iter().enumerate() {
            let value = f64::from(*value);
            min[axis] = min[axis].min(value);
            max[axis] = max[axis].max(value);
        }
    }
    let (min, max) = if positions.is_empty() {
        ([0.; 3], [0.; 3])
    } else {
        (min, max)
    };
    let scale = object.transform.scale;
    let dimensions = [
        (max[0] - min[0]) * f64::from(scale[0].abs()),
        (max[1] - min[1]) * f64::from(scale[1].abs()),
        (max[2] - min[2]) * f64::from(scale[2].abs()),
    ];
    Ok(json!({
        "vertices": positions.len(),
        "polygons": object.geometry.indices.len(),
        "dimensions": dimensions,
        "bounds": [min, max],
    }))
}

pub(crate) fn vertex(doc: &Document, p: &Value) -> Result<Value> {
    only(p, &["object", "index"])?;
    let name = object_name(p)?;
    let object = &doc.meshes[mesh_index(doc, name)?];
    let raw = p.get("index").context("index required")?;
    let value = raw
        .as_f64()
        .context("index must be a non-negative integer")?;
    ensure!(
        value.is_finite() && value.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&value),
        "index must be a non-negative integer"
    );
    let index = value as usize;
    let point = object
        .geometry
        .positions
        .get(index)
        .with_context(|| format!("vertex index out of range: {index}"))?;
    Ok(json!([point[0], point[1], point[2]]))
}

fn empty_mesh(doc: &mut Document, p: &Value) -> Result<Value> {
    only(p, &["name"])?;
    let requested = p["name"].as_str().context("name required")?;
    let name = unique(doc, requested)?;
    doc.meshes.push(Object {
        name: name.clone(),
        transform: Transform::default(),
        geometry: Geometry::default(),
        material: None,
    });
    Ok(json!({"object": name}))
}

fn from_pydata(doc: &mut Document, p: &Value) -> Result<Value> {
    only(p, &["object", "vertices", "edges", "faces"])?;
    let name = object_name(p)?;
    let positions = parse_positions(p.get("vertices"))?;
    parse_edges(p.get("edges"), positions.len())?;
    let indices = parse_faces(p.get("faces"), positions.len())?;
    let index = mesh_index(doc, name)?;
    doc.meshes[index].geometry = Geometry { positions, indices };
    Ok(json!({"object": name}))
}

fn coordinate(value: &Value, key: &str) -> Result<f32> {
    let number = value
        .as_f64()
        .with_context(|| format!("{key} must contain numbers"))?;
    ensure!(
        number.is_finite() && (f64::from(f32::MIN)..=f64::from(f32::MAX)).contains(&number),
        "{key} must contain finite numbers"
    );
    Ok(number as f32)
}

fn parse_positions(value: Option<&Value>) -> Result<Vec<[f32; 3]>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let array = value.as_array().context("vertices must be an array")?;
    ensure!(array.len() <= u32::MAX as usize, "too many vertices");
    array
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let point = item
                .as_array()
                .with_context(|| format!("vertices[{index}] must be an [x, y, z] array"))?;
            ensure!(point.len() == 3, "vertices[{index}] must have 3 components");
            Ok([
                coordinate(&point[0], "vertices")?,
                coordinate(&point[1], "vertices")?,
                coordinate(&point[2], "vertices")?,
            ])
        })
        .collect()
}

fn parse_index(value: &Value, key: &str) -> Result<u32> {
    let number = value
        .as_f64()
        .with_context(|| format!("{key} must contain non-negative integers"))?;
    ensure!(
        number.is_finite()
            && number.fract() == 0.0
            && (0.0..=f64::from(u32::MAX)).contains(&number),
        "{key} must contain non-negative integers"
    );
    Ok(number as u32)
}

fn parse_edges(value: Option<&Value>, vertex_count: usize) -> Result<()> {
    let Some(value) = value else {
        return Ok(());
    };
    if value.is_null() {
        return Ok(());
    }
    let array = value.as_array().context("edges must be an array")?;
    for (index, item) in array.iter().enumerate() {
        let edge = item
            .as_array()
            .with_context(|| format!("edges[{index}] must be a pair of indices"))?;
        ensure!(edge.len() == 2, "edges[{index}] must contain 2 indices");
        for item in edge {
            let vertex = parse_index(item, "edges")?;
            ensure!(
                (vertex as usize) < vertex_count,
                "edges[{index}] index out of bounds"
            );
        }
    }
    Ok(())
}

fn parse_faces(value: Option<&Value>, vertex_count: usize) -> Result<Vec<[u32; 3]>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let array = value.as_array().context("faces must be an array")?;
    let mut triangles = Vec::new();
    for (face_index, item) in array.iter().enumerate() {
        let face = item
            .as_array()
            .with_context(|| format!("faces[{face_index}] must be an array of indices"))?;
        ensure!(
            face.len() >= 3,
            "faces[{face_index}] must have at least 3 indices"
        );
        let mut polygon = Vec::with_capacity(face.len());
        let mut seen = std::collections::HashSet::with_capacity(face.len());
        for item in face {
            let vertex = parse_index(item, "faces")?;
            ensure!(
                (vertex as usize) < vertex_count,
                "faces[{face_index}] index out of bounds"
            );
            let _ = seen.insert(vertex);
            polygon.push(vertex);
        }
        for j in 1..polygon.len() - 1 {
            let (a, b, c) = (polygon[0], polygon[j], polygon[j + 1]);
            if a != b && b != c && a != c {
                triangles.push([a, b, c]);
            }
        }
    }
    Ok(triangles)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn close(actual: &Value, expected: f64) {
        assert!(
            (actual.as_f64().unwrap() - expected).abs() < 1e-4,
            "{actual} != {expected}"
        );
    }

    fn cube_geometry() -> Geometry {
        let positions = vec![
            [-1., -1., -1.],
            [1., -1., -1.],
            [1., 1., -1.],
            [-1., 1., -1.],
            [-1., -1., 1.],
            [1., -1., 1.],
            [1., 1., 1.],
            [-1., 1., 1.],
        ];
        let indices = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ];
        Geometry { positions, indices }
    }

    fn doc_with_cube() -> Document {
        let mut doc = Document::default();
        doc.meshes.push(Object {
            name: "Cube".into(),
            transform: Transform::default(),
            geometry: cube_geometry(),
            material: None,
        });
        doc
    }

    fn world(object: &Object, point: [f32; 3]) -> [f32; 3] {
        object
            .transform
            .matrix()
            .transform_point3(point.into())
            .to_array()
    }

    fn assert_world(before: &[[f32; 3]], object: &Object) {
        for (expected, point) in before.iter().zip(&object.geometry.positions) {
            let actual = world(object, *point);
            for axis in 0..3 {
                assert!((expected[axis] - actual[axis]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn duplicate_copies_mesh_and_uses_unique_name() -> Result<()> {
        let mut doc = doc_with_cube();
        doc.active = Some("Cube".into());
        doc.meshes[0].transform.location = [1., 2., 3.];
        let result = command(
            &mut doc,
            "studio.duplicate",
            &json!({"object": "Cube", "name": "Cube"}),
        )?;
        assert_eq!(result, json!({"object": "Cube.001"}));
        assert_eq!(doc.meshes.len(), 2);
        assert_eq!(doc.meshes[1].name, "Cube.001");
        assert_eq!(doc.meshes[1].transform.location, [1., 2., 3.]);
        assert_eq!(
            doc.meshes[1].geometry.positions,
            doc.meshes[0].geometry.positions
        );
        assert_eq!(
            doc.meshes[1].geometry.indices,
            doc.meshes[0].geometry.indices
        );
        assert_eq!(doc.active.as_deref(), Some("Cube"));
        let auto = command(&mut doc, "studio.duplicate", &json!({"object": "Cube"}))?;
        assert_eq!(auto, json!({"object": "Cube.002"}));
        let error = command(
            &mut doc,
            "studio.duplicate",
            &json!({"object": "Cube", "linked": true}),
        )
        .unwrap_err();
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());
        Ok(())
    }

    #[test]
    fn transform_apply_bakes_flags_and_preserves_world() -> Result<()> {
        let mut doc = doc_with_cube();
        let original = Transform {
            location: [1., 2., 3.],
            rotation: [0.3, 0.2, 0.1],
            scale: [2., 3., 4.],
        };
        doc.meshes[0].transform = original.clone();
        let before: Vec<_> = doc.meshes[0]
            .geometry
            .positions
            .iter()
            .map(|&point| world(&doc.meshes[0], point))
            .collect();
        let result = command(
            &mut doc,
            "studio.transform_apply",
            &json!({
                "object": "Cube",
                "location": false,
                "rotation": false,
                "scale": true
            }),
        )?;
        assert_eq!(result, json!({"object": "Cube"}));
        assert_eq!(doc.meshes[0].transform.location, original.location);
        assert_eq!(doc.meshes[0].transform.rotation, original.rotation);
        assert_eq!(doc.meshes[0].transform.scale, [1., 1., 1.]);
        assert_world(&before, &doc.meshes[0]);
        let result = command(
            &mut doc,
            "studio.transform_apply",
            &json!({
                "object": "Cube",
                "location": true,
                "rotation": true,
                "scale": true
            }),
        )?;
        assert_eq!(result, json!({"object": "Cube"}));
        assert_eq!(doc.meshes[0].transform.location, [0.; 3]);
        assert_eq!(doc.meshes[0].transform.rotation, [0.; 3]);
        assert_eq!(doc.meshes[0].transform.scale, [1.; 3]);
        assert_world(&before, &doc.meshes[0]);
        Ok(())
    }

    #[test]
    fn transform_apply_rotation_preserves_scale_basis() -> Result<()> {
        let mut doc = doc_with_cube();
        let original = Transform {
            location: [1., -2., 0.5],
            rotation: [0.2, 0.4, -0.3],
            scale: [2., 3., 4.],
        };
        doc.meshes[0].transform = original.clone();
        let before: Vec<_> = doc.meshes[0]
            .geometry
            .positions
            .iter()
            .map(|&point| world(&doc.meshes[0], point))
            .collect();
        command(
            &mut doc,
            "studio.transform_apply",
            &json!({
                "object": "Cube",
                "location": false,
                "rotation": true,
                "scale": false
            }),
        )?;
        assert_eq!(doc.meshes[0].transform.location, original.location);
        assert_eq!(doc.meshes[0].transform.rotation, [0.; 3]);
        assert_eq!(doc.meshes[0].transform.scale, original.scale);
        assert_world(&before, &doc.meshes[0]);
        Ok(())
    }

    #[test]
    fn transform_apply_rejects_singular_retained_basis() {
        let mut doc = doc_with_cube();
        doc.meshes[0].transform.scale = [0., 1., 1.];
        let error = command(
            &mut doc,
            "studio.transform_apply",
            &json!({
                "object": "Cube",
                "location": true,
                "rotation": false,
                "scale": false
            }),
        )
        .unwrap_err();
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());
        assert_eq!(doc.meshes[0].transform.location, [0.; 3]);
        assert_eq!(doc.meshes[0].geometry.positions.len(), 8);
    }

    #[test]
    fn stats_and_vertex_report_geometry() -> Result<()> {
        let mut doc = doc_with_cube();
        doc.meshes[0].transform.scale = [2., 3., 4.];
        doc.meshes[0].transform.location = [5., 6., 7.];
        let value = command(&mut doc, "studio.stats", &json!({"object": "Cube"}))?;
        assert_eq!(value["vertices"], json!(8));
        assert_eq!(value["polygons"], json!(12));
        for (axis, expected) in [4., 6., 8.].into_iter().enumerate() {
            close(&value["dimensions"][axis], expected);
        }
        for axis in 0..3 {
            close(&value["bounds"][0][axis], -1.);
            close(&value["bounds"][1][axis], 1.);
        }
        let coords = command(
            &mut doc,
            "studio.vertex",
            &json!({"object": "Cube", "index": 0}),
        )?;
        assert_eq!(coords, json!([-1., -1., -1.]));
        let error = command(
            &mut doc,
            "studio.vertex",
            &json!({"object": "Cube", "index": 8}),
        )
        .unwrap_err();
        assert!(error.to_string().contains("out of range"));
        Ok(())
    }

    #[test]
    fn empty_mesh_creates_empty_object_without_changing_active() -> Result<()> {
        let mut doc = doc_with_cube();
        doc.active = Some("Cube".into());
        let result = command(&mut doc, "studio.empty_mesh", &json!({"name": "Cube"}))?;
        assert_eq!(result, json!({"object": "Cube.001"}));
        assert_eq!(doc.meshes.len(), 2);
        assert!(doc.meshes[1].geometry.positions.is_empty());
        assert!(doc.meshes[1].geometry.indices.is_empty());
        assert_eq!(doc.active.as_deref(), Some("Cube"));
        let stats = command(&mut doc, "studio.stats", &json!({"object": "Cube.001"}))?;
        assert_eq!(stats["dimensions"], json!([0., 0., 0.]));
        let error = command(
            &mut doc,
            "studio.empty_mesh",
            &json!({"name": "X", "type": "FONT"}),
        )
        .unwrap_err();
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());
        Ok(())
    }

    #[test]
    fn from_pydata_triangulates_and_validates() -> Result<()> {
        let mut doc = Document::default();
        doc.meshes.push(Object {
            name: "Quad".into(),
            transform: Transform::default(),
            geometry: Geometry::default(),
            material: None,
        });
        let result = command(
            &mut doc,
            "studio.from_pydata",
            &json!({
                "object": "Quad",
                "vertices": [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
                "edges": [[0, 1], [1, 2]],
                "faces": [[0, 1, 2, 3]]
            }),
        )?;
        assert_eq!(result, json!({"object": "Quad"}));
        assert_eq!(doc.meshes[0].geometry.positions.len(), 4);
        assert_eq!(doc.meshes[0].geometry.indices, vec![[0, 1, 2], [0, 2, 3]]);
        let stats = command(&mut doc, "studio.stats", &json!({"object": "Quad"}))?;
        assert_eq!(stats["vertices"], json!(4));
        assert_eq!(stats["polygons"], json!(2));
        let bounds = command(
            &mut doc,
            "studio.from_pydata",
            &json!({
                "object": "Quad",
                "vertices": [[0., 0., 0.]],
                "edges": [],
                "faces": [[0, 1, 2]]
            }),
        )
        .unwrap_err();
        assert!(bounds.to_string().contains("out of bounds"));
        let nonfinite = command(
            &mut doc,
            "studio.from_pydata",
            &json!({
                "object": "Quad",
                "vertices": [[1e300, 0., 0.]],
                "edges": [],
                "faces": []
            }),
        )
        .unwrap_err();
        assert!(nonfinite.to_string().contains("finite"));
        assert_eq!(doc.meshes[0].geometry.positions.len(), 4);
        let cleared = command(
            &mut doc,
            "studio.from_pydata",
            &json!({"object": "Quad", "vertices": [], "edges": [], "faces": []}),
        )?;
        assert_eq!(cleared, json!({"object": "Quad"}));
        assert!(doc.meshes[0].geometry.positions.is_empty());
        assert!(doc.meshes[0].geometry.indices.is_empty());
        Ok(())
    }

    #[test]
    fn unsupported_command_and_extra_fields_fall_back() {
        let mut doc = doc_with_cube();
        let unknown = command(&mut doc, "studio.unknown", &json!({})).unwrap_err();
        assert!(unknown.downcast_ref::<crate::FallbackRequired>().is_some());
        let extra = command(
            &mut doc,
            "studio.stats",
            &json!({"object": "Cube", "extra": true}),
        )
        .unwrap_err();
        assert!(extra.downcast_ref::<crate::FallbackRequired>().is_some());
    }
}
