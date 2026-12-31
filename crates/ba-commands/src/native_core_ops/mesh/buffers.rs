//! mesh.from_buffers: a triangle mesh object from flat vertex columns.
//!
//! Every column is checked before the scene is touched, and the object appears whole or not
//! at all: the mesh, its layers, its material and its collection link are staged together.
//!
//! A program hands its typed arrays beside the JSON with [`with_columns`]; a column that is
//! not among them is the JSON list at that parameter.

use crate::native_core_ops::geom::author::{self, MeshGeometry};
use crate::native_core_ops::support::{bool_param, elapsed_ms, shim, validation};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_core::dom::{
    Handle, Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine,
    ShimError,
};
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

fn invalid(message: impl std::fmt::Display) -> CommandError {
    validation(format!("mesh.from_buffers: {message}"))
        .with_hint("Check ba describe mesh.from_buffers --full for column types and counts.")
}

/// The contents of a typed array handed beside the request's JSON.
#[derive(Clone, Debug)]
pub enum Column {
    F32(Vec<f32>),
    I32(Vec<i32>),
    U32(Vec<u32>),
    U16(Vec<u16>),
    U8(Vec<u8>),
}

/// Typed columns by where they sit in the parameters: `["positions"]`, `["uvs", "Atlas"]`,
/// `["attributes", "id", "data"]`. The JSON holds an empty list in each one's place.
#[derive(Default)]
pub struct Columns {
    views: BTreeMap<Vec<String>, Column>,
}

impl Columns {
    pub fn insert(&mut self, path: &[&str], column: Column) {
        self.views
            .insert(path.iter().map(|part| part.to_string()).collect(), column);
    }
}

thread_local! {
    static ACTIVE: Cell<Columns> = Cell::default();
}

/// Runs `run` with `columns` handed to the mesh.from_buffers call it makes on this thread.
pub fn with_columns<T>(columns: Columns, run: impl FnOnce() -> T) -> T {
    struct Reset(Columns);
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.set(std::mem::take(&mut self.0))
        }
    }
    let _guard = Reset(ACTIVE.replace(columns));
    run()
}

enum Data {
    Floats(Vec<f32>),
    Ints(Vec<i32>),
}

impl Data {
    fn floats(self) -> Result<Vec<f32>, CommandError> {
        match self {
            Self::Floats(v) => Ok(v),
            Self::Ints(_) => Err(invalid("expected Float32Array")),
        }
    }

    fn ints(self) -> Result<Vec<i32>, CommandError> {
        match self {
            Self::Ints(v) => Ok(v),
            Self::Floats(_) => Err(invalid("expected integer buffer")),
        }
    }
}

impl Columns {
    /// The column at `path`: the typed array handed for it, else the JSON list `value`, read
    /// as integers when `int`.
    fn read(&mut self, path: &[&str], value: &Value, int: bool) -> Result<Data, CommandError> {
        let bad = || invalid(format!("invalid {} buffer", path.join(".")));
        let key: Vec<String> = path.iter().map(|part| part.to_string()).collect();
        let Some(column) = self.views.remove(&key) else {
            let values = value.as_array().ok_or_else(bad)?;
            return if int {
                values
                    .iter()
                    .map(|x| {
                        x.as_f64()
                            .filter(|&x| {
                                x.fract() == 0. && x >= i32::MIN as f64 && x <= i32::MAX as f64
                            })
                            .map(|x| x as i32)
                            .ok_or_else(bad)
                    })
                    .collect::<Result<_, _>>()
                    .map(Data::Ints)
            } else {
                values
                    .iter()
                    .map(|x| {
                        x.as_f64()
                            .map(|x| x as f32)
                            .filter(|x| x.is_finite())
                            .ok_or_else(bad)
                    })
                    .collect::<Result<_, _>>()
                    .map(Data::Floats)
            };
        };
        let indices = path == ["indices"];
        match column {
            Column::F32(v) if !v.is_empty() && v.iter().all(|x| x.is_finite()) => {
                Ok(Data::Floats(v))
            }
            // Indices are unsigned: a signed view of them is refused.
            Column::I32(v) if !v.is_empty() && !indices => Ok(Data::Ints(v)),
            Column::U32(v)
                if !v.is_empty() && (indices || v.iter().all(|&x| x <= i32::MAX as u32)) =>
            {
                Ok(Data::Ints(v.into_iter().map(|x| x as i32).collect()))
            }
            Column::U16(v) if !v.is_empty() => {
                Ok(Data::Ints(v.into_iter().map(i32::from).collect()))
            }
            Column::U8(v) if !v.is_empty() && path == ["colors"] => Ok(Data::Floats(
                v.into_iter().map(|x| f32::from(x) / 255.).collect(),
            )),
            Column::U8(v) if !v.is_empty() && path[0] == "attributes" => {
                Ok(Data::Ints(v.into_iter().map(i32::from).collect()))
            }
            _ => Err(bad()),
        }
    }

    /// XYZ triples of column `key`, turned from Y-up to Z-up when asked.
    fn triples(&mut self, p: &Value, key: &str, y_up: bool) -> Result<Vec<[f32; 3]>, CommandError> {
        let v = self.read(&[key], &p[key], false)?.floats()?;
        if v.is_empty() || !v.len().is_multiple_of(3) || v.len() > i32::MAX as usize {
            return Err(invalid(format!("{key} must contain XYZ triples")));
        }
        Ok(v.as_chunks::<3>()
            .0
            .iter()
            .map(|&[x, y, z]| if y_up { [x, -z, y] } else { [x, y, z] })
            .collect())
    }
}

/// One named layer of the new mesh.
struct Field {
    name: String,
    domain: MeshAttributeDomain,
    ty: MeshAttributeType,
    data: Data,
}

fn check_name(s: &str) -> Result<(), CommandError> {
    if s.trim().is_empty() || s.len() > 63 || s.contains('\0') {
        Err(invalid("expected a name of 1..63 bytes without NUL"))
    } else {
        Ok(())
    }
}

/// The `attributes` map as fields: each entry `{data, domain?, type?}` or a bare column. An
/// untyped integer column of 2 to 4 values per element becomes that many INT layers.
fn attribute_fields(
    columns: &mut Columns,
    map: &serde_json::Map<String, Value>,
    points: usize,
    corners: usize,
) -> Result<Vec<Field>, CommandError> {
    let mut fields = Vec::with_capacity(map.len());
    for (key, v) in map {
        let mut path = vec!["attributes", key.as_str()];
        let data = if let Some(entry) = v.as_object() {
            if entry
                .keys()
                .any(|k| !matches!(k.as_str(), "domain" | "type" | "data"))
            {
                return Err(invalid(format!("unknown field for {key}")));
            }
            path.push("data");
            &v["data"]
        } else {
            v
        };
        let text = |k: &str| {
            v.get(k)
                .map(|s| s.as_str().ok_or_else(|| invalid("expected a string")))
                .transpose()
        };
        let (domain, count) = match text("domain")?.unwrap_or("POINT") {
            "POINT" => (MeshAttributeDomain::Point, points),
            "CORNER" => (MeshAttributeDomain::Corner, corners),
            "FACE" => (MeshAttributeDomain::Face, corners / 3),
            _ => return Err(invalid("unknown attribute domain")),
        };
        let kind = text("type")?;
        let data = columns.read(&path, data, kind == Some("INT"))?;
        let (len, int) = match &data {
            Data::Ints(v) => (v.len(), true),
            Data::Floats(v) => (v.len(), false),
        };
        if !len.is_multiple_of(count) {
            return Err(invalid(format!("wrong {key} length")));
        }
        let width = len / count;
        if int && kind.is_none() && (2..=4).contains(&width) {
            let values = data.ints()?;
            for i in 0..width {
                fields.push(Field {
                    name: format!("{key}_{i}"),
                    domain,
                    ty: MeshAttributeType::Int,
                    data: Data::Ints(values.iter().copied().skip(i).step_by(width).collect()),
                });
            }
            continue;
        }
        let kind = kind.unwrap_or(match (int, width) {
            (true, 1) => "INT",
            (false, 1) => "FLOAT",
            (false, 2) => "FLOAT2",
            (false, 3) => "FLOAT_VECTOR",
            (false, 4) => "FLOAT_COLOR",
            _ => "",
        });
        let ty = match (int, width, kind) {
            (true, 1, "INT") => MeshAttributeType::Int,
            (false, 1, "FLOAT") => MeshAttributeType::Float,
            (false, 2, "FLOAT2") => MeshAttributeType::Float2,
            (false, 3, "FLOAT_VECTOR") => MeshAttributeType::FloatVector,
            (false, 4, "FLOAT_COLOR") => MeshAttributeType::FloatColor,
            (false, 4, "QUATERNION") => MeshAttributeType::Quaternion,
            _ => return Err(invalid(format!("invalid {key} type or stride"))),
        };
        fields.push(Field {
            name: key.clone(),
            domain,
            ty,
            data,
        });
    }
    Ok(fields)
}

/// What the request names in the scene: the object to replace, the collection to link into
/// and the material to assign.
struct Target {
    replaced: Option<Handle>,
    collection: Option<Handle>,
    material: Option<Handle>,
}

fn target(engine: &NativeEngine, p: &Value, name: &str) -> Result<Target, CommandError> {
    let replaced = engine.find(Kind::Object, name).ok();
    if let Some(object) = replaced {
        let value = engine.value(object).map_err(shim)?;
        if !bool_param(p, "replace", false)
            || author::mesh_handle(engine, name).is_err()
            || value.int("mode") != 0
            || value.ptr("id.lib") != 0
            || value.ptr("id.override_library") != 0
        {
            return Err(invalid(
                "name occupied: replace requires a local mesh in object mode",
            ));
        }
    }
    let named = |kind: Kind, key: &str| {
        p[key]
            .as_str()
            .map(|k| {
                engine
                    .find(kind, k)
                    .map_err(|_| invalid(format!("missing {key}")))
            })
            .transpose()
    };
    Ok(Target {
        replaced,
        collection: named(Kind::Collection, "collection")?,
        material: named(Kind::Material, "material")?,
    })
}

/// Creates the mesh with its layers and puts it on the replaced object or on a new one.
/// Returns the mesh datablock's name.
fn publish(
    staged: &mut NativeEngine,
    name: &str,
    target: &Target,
    geometry: &MeshGeometry,
    fields: &[Field],
) -> Result<String, ShimError> {
    let mesh = staged.create(Kind::Mesh, name)?;
    staged.mesh_replace(mesh, geometry)?;
    for field in fields {
        let values = match &field.data {
            Data::Floats(v) => MeshAttributeValues::Floats(v),
            Data::Ints(v) => MeshAttributeValues::Ints(v),
        };
        staged.mesh_attribute_set(mesh, &field.name, field.domain, field.ty, values)?;
    }
    let object = match target.replaced {
        Some(object) => {
            staged.set_ptr(object, "data", Some(mesh))?;
            object
        }
        None => {
            let object = staged.create_object(name, Some(mesh))?;
            if staged.value(object)?.id_name() != name {
                return Err(ShimError::value("object name unavailable"));
            }
            object
        }
    };
    // Once the object uses the mesh: its slots follow the mesh's.
    if let Some(material) = target.material {
        staged.append_material(mesh, material)?;
    }
    if let Some(collection) = target.collection
        && !staged
            .collection_items(collection, "objects")?
            .contains(&object)
    {
        staged.link_object(collection, object)?;
        // A new object belongs to the named collection only, not to the scene's root as well.
        if target.replaced.is_none() {
            let scene = staged.active_scene()?;
            staged.unlink_object(scene, object)?;
        }
    }
    Ok(staged.value(mesh)?.id_name().to_owned())
}

fn handle_from_buffers(
    ctx: &mut NativeCommandContext<'_>,
    p: &Value,
) -> Result<Value, CommandError> {
    let started = Instant::now();
    let mut columns = ACTIVE.take();
    let name = p["name"].as_str().ok_or_else(|| invalid("missing name"))?;
    check_name(name)?;
    let axis = match p.get("up_axis") {
        None => "Z",
        Some(axis) => axis
            .as_str()
            .filter(|axis| matches!(*axis, "Z" | "Y"))
            .ok_or_else(|| invalid("up_axis must be Z or Y"))?,
    };
    let y_up = axis == "Y";
    let positions = columns.triples(p, "positions", y_up)?;
    let n = positions.len();
    let indices = match p.get("indices") {
        Some(v) => columns.read(&["indices"], v, true)?.ints()?,
        None => (0..n as i32).collect(),
    };
    if indices.is_empty()
        || indices.len() > i32::MAX as usize
        || !indices.len().is_multiple_of(3)
        || indices.as_chunks::<3>().0.iter().any(|&[a, b, c]| {
            a as usize >= n || b as usize >= n || c as usize >= n || a == b || b == c || c == a
        })
    {
        return Err(invalid(
            "expected nonempty distinct in-range triples of indices",
        ));
    }
    let faces = indices.len() / 3;
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for v in &positions {
        for i in 0..3 {
            lo[i] = lo[i].min(v[i]);
            hi[i] = hi[i].max(v[i]);
        }
    }
    let mut fields = Vec::new();
    let mut uvs = Vec::new();
    let mut colors = Vec::new();
    let mut attrs = Vec::new();
    let has_normals = p.get("normals").is_some();
    if has_normals {
        let normals = columns.triples(p, "normals", y_up)?;
        if normals.len() != n || normals.contains(&[0.; 3]) {
            return Err(invalid("expected one nonzero normal per vertex"));
        }
        fields.push(Field {
            name: "custom_normal".into(),
            domain: MeshAttributeDomain::Point,
            ty: MeshAttributeType::FloatVector,
            data: Data::Floats(normals.into_flattened()),
        });
    }
    if let Some(v) = p.get("uvs") {
        let mut add = |key: &str, path: &[&str], v: &Value| -> Result<(), CommandError> {
            let values = columns.read(path, v, false)?.floats()?;
            if values.len() != n * 2 {
                return Err(invalid("expected UV pairs per point"));
            }
            let pairs = values.as_chunks::<2>().0;
            fields.push(Field {
                name: key.into(),
                domain: MeshAttributeDomain::Corner,
                ty: MeshAttributeType::Float2,
                data: Data::Floats(indices.iter().flat_map(|&i| pairs[i as usize]).collect()),
            });
            uvs.push(key.to_owned());
            Ok(())
        };
        if let Some(map) = v.as_object() {
            for (k, v) in map {
                add(k, &["uvs", k], v)?
            }
        } else {
            add("UVMap", &["uvs"], v)?
        }
    }
    if let Some(v) = p.get("colors") {
        let mut rgba = columns.read(&["colors"], v, false)?.floats()?;
        if rgba.len() == 3 * n {
            rgba = rgba
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|&[r, g, b]| [r, g, b, 1.])
                .collect();
        }
        if rgba.len() != 4 * n {
            return Err(invalid("expected RGB or RGBA per point"));
        }
        fields.push(Field {
            name: "Color".into(),
            domain: MeshAttributeDomain::Point,
            ty: MeshAttributeType::FloatColor,
            data: Data::Floats(rgba),
        });
        colors.push("Color");
    }
    if let Some(map) = p["attributes"].as_object() {
        let extra = attribute_fields(&mut columns, map, n, indices.len())?;
        attrs.extend(extra.iter().map(|field| field.name.clone()));
        fields.extend(extra);
    }
    let mut names = BTreeSet::new();
    for field in &fields {
        let k = &field.name;
        check_name(k)?;
        if k.starts_with('.')
            || matches!(
                k.as_str(),
                "position" | "material_index" | "sharp_face" | "sharp_edge"
            )
            || (k == "custom_normal" && !has_normals)
            || !names.insert(k)
        {
            return Err(invalid(format!("duplicate or reserved attribute {k}")));
        }
    }
    let target = target(ctx.engine, p, name)?;
    let geometry = MeshGeometry {
        positions,
        face_offsets: (0..=faces).map(|face| (3 * face) as i32).collect(),
        corner_verts: indices,
        sharp_face: vec![false; faces],
        ..MeshGeometry::default()
    };
    let mesh_name = ctx
        .engine
        .transaction(|staged| publish(staged, name, &target, &geometry, &fields))
        .map_err(shim)?;
    Ok(json!({
        "object": name,
        "mesh": mesh_name,
        "vertices": n,
        "triangles": faces,
        "up_axis": axis,
        "has_normals": has_normals,
        "uv_layers": uvs,
        "color_layers": colors,
        "attributes": attrs,
        "bounds_min": lo,
        "bounds_max": hi,
        "elapsed_ms": elapsed_ms(started),
    }))
}

pub fn register(reg: &mut NativeRegistry) {
    reg.register("mesh.from_buffers", handle_from_buffers);
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::geom::capture;
    use crate::native_core_ops::testkit::Harness;
    use ba_core::engine_abi::ErrorCode;

    const TRIANGLE: [f32; 9] = [0., 0., 0., 1., 0., 0., 0., 1., 0.];

    fn bytes(h: &Harness) -> Vec<u8> {
        h.engine.document().as_bytes().to_vec()
    }

    fn mesh_of(h: &Harness, object: &str) -> Handle {
        author::mesh_handle(&h.engine, object).unwrap()
    }

    /// The world-space corners of the evaluated surface, triangle by triangle.
    fn corners(h: &Harness, object: &str) -> Vec<[f64; 3]> {
        let surface = capture::surface(&h.engine, object).unwrap();
        surface
            .triangles
            .iter()
            .flat_map(|triangle| triangle.map(|v| surface.positions[v as usize]))
            .collect()
    }

    #[test]
    fn one_triangle_without_indices() {
        let mut h = Harness::empty();
        let out = h.ok(
            "mesh.from_buffers",
            json!({"name": "Triangle", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0]}),
        );
        assert_eq!(out["object"], "Triangle");
        assert_eq!(out["mesh"], "Triangle");
        assert_eq!(out["vertices"], 3);
        assert_eq!(out["triangles"], 1);
        assert_eq!(out["up_axis"], "Z");
        assert_eq!(out["has_normals"], false);
        assert_eq!(out["uv_layers"], json!([]));
        assert_eq!(out["color_layers"], json!([]));
        assert_eq!(out["attributes"], json!([]));
        assert_eq!(out["bounds_min"], json!([0.0, 0.0, 0.0]));
        assert_eq!(out["bounds_max"], json!([1.0, 1.0, 0.0]));

        let mesh = author::read_mesh(&h.engine, "Triangle").unwrap();
        assert_eq!(mesh.positions.as_flattened(), TRIANGLE);
        assert_eq!(author::polygons(&mesh), [[0, 1, 2]]);
        assert_eq!(mesh.edges.len(), 3);
        assert!(mesh.sharp_face.iter().all(|sharp| !sharp));

        // Linked into the scene and evaluated where its positions say.
        let info = capture::object(&h.engine, "Triangle").unwrap();
        assert_eq!(info.kind, "MESH");
        assert_eq!(info.data.as_deref(), Some("Triangle"));
        assert!(info.in_scene);
        assert_eq!(
            corners(&h, "Triangle"),
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        );
    }

    #[test]
    fn an_indexed_quad_with_normals_and_uvs() {
        let mut h = Harness::empty();
        let out = h.ok(
            "mesh.from_buffers",
            json!({
                "name": "Quad",
                "positions": [0, 0, 0.5, 2, 0, 0.5, 2, 1, 0.5, 0, 1, 0.5],
                "indices": [0, 1, 2, 0, 2, 3],
                "normals": [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 2],
                "uvs": [0, 0, 1, 0, 1, 1, 0, 1],
            }),
        );
        assert_eq!(out["vertices"], 4);
        assert_eq!(out["triangles"], 2);
        assert_eq!(out["has_normals"], true);
        assert_eq!(out["uv_layers"], json!(["UVMap"]));
        assert_eq!(out["bounds_min"], json!([0.0, 0.0, 0.5]));
        assert_eq!(out["bounds_max"], json!([2.0, 1.0, 0.5]));

        let mesh = author::read_mesh(&h.engine, "Quad").unwrap();
        assert_eq!(mesh.positions.len(), 4);
        assert_eq!(author::polygons(&mesh), [[0, 1, 2], [0, 2, 3]]);
        assert_eq!(mesh.edges.len(), 5);
        // One UV per point, expanded to the six corners.
        let expanded = [[0., 0.], [1., 0.], [1., 1.], [0., 0.], [1., 1.], [0., 1.]];
        assert_eq!(mesh.uvs, expanded);
        let handle = mesh_of(&h, "Quad");
        assert_eq!(
            h.engine
                .foreach_get_floats(handle, "uv_layers", "UVMap.uv", 2)
                .unwrap(),
            expanded.as_flattened()
        );
        assert_eq!(
            h.engine
                .foreach_get_floats(handle, "attributes", "custom_normal", 3)
                .unwrap(),
            [0., 0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 2.]
        );

        let surface = capture::surface(&h.engine, "Quad").unwrap();
        assert_eq!(surface.triangles.len(), 2);
        assert!((surface.area() - 2.0).abs() < 1e-9);
        assert_eq!(
            corners(&h, "Quad"),
            [
                [0.0, 0.0, 0.5],
                [2.0, 0.0, 0.5],
                [2.0, 1.0, 0.5],
                [0.0, 0.0, 0.5],
                [2.0, 1.0, 0.5],
                [0.0, 1.0, 0.5]
            ]
        );
        assert_eq!(surface.uvs, expanded.map(|uv: [f32; 2]| uv.map(f64::from)));
    }

    #[test]
    fn named_uv_layers_and_corner_attributes() {
        let mut h = Harness::empty();
        let out = h.ok(
            "mesh.from_buffers",
            json!({
                "name": "Tri",
                "positions": TRIANGLE,
                "indices": [2, 0, 1],
                "uvs": {"Atlas": [0, 0, 1, 0, 0, 1], "Detail.uv": [0.5, 0.5, 0.25, 0, 0, 0.25]},
                "attributes": {
                    "lightmap": {"data": [9, 8, 7, 6, 5, 4], "domain": "CORNER", "type": "FLOAT2"},
                    "bare": {"data": [1, 2, 3, 4, 5, 6], "domain": "CORNER"},
                },
            }),
        );
        assert_eq!(out["uv_layers"], json!(["Atlas", "Detail.uv"]));
        assert_eq!(out["attributes"], json!(["bare", "lightmap"]));
        let handle = mesh_of(&h, "Tri");
        let layer = |name: &str| {
            h.engine
                .foreach_get_floats(handle, "uv_layers", &format!("{name}.uv"), 2)
                .unwrap()
        };
        // Corner order follows the indices: points 2, 0, 1.
        assert_eq!(layer("Atlas"), [0., 1., 0., 0., 1., 0.]);
        assert_eq!(layer("Detail.uv"), [0., 0.25, 0.5, 0.5, 0.25, 0.]);
        assert_eq!(layer("lightmap"), [9., 8., 7., 6., 5., 4.]);
        assert_eq!(layer("bare"), [1., 2., 3., 4., 5., 6.]);
        // The first layer is the one the mesh renders with.
        assert_eq!(
            author::read_mesh(&h.engine, "Tri").unwrap().uvs,
            [[0., 1.], [0., 0.], [1., 0.]]
        );
    }

    #[test]
    fn y_up_turns_positions_and_normals() {
        let mut h = Harness::empty();
        let out = h.ok(
            "mesh.from_buffers",
            json!({
                "name": "Up",
                "positions": [0, 0, 0, 1, 0, 0, 0, 2, 0],
                "normals": [0, 0, 1, 0, 0, 1, 0, 0, 1],
                "up_axis": "Y",
            }),
        );
        assert_eq!(out["up_axis"], "Y");
        assert_eq!(out["bounds_min"], json!([0.0, 0.0, 0.0]));
        assert_eq!(out["bounds_max"], json!([1.0, 0.0, 2.0]));
        let mesh = author::read_mesh(&h.engine, "Up").unwrap();
        assert_eq!(mesh.positions, [[0., 0., 0.], [1., 0., 0.], [0., 0., 2.]]);
        let normals = h
            .engine
            .foreach_get_floats(mesh_of(&h, "Up"), "attributes", "custom_normal", 3)
            .unwrap();
        assert_eq!(normals, [0., -1., 0., 0., -1., 0., 0., -1., 0.]);
        let (min, max) = capture::surface(&h.engine, "Up").unwrap().aabb().unwrap();
        assert_eq!((min, max), ([0.0, 0.0, 0.0], [1.0, 0.0, 2.0]));
    }

    #[test]
    fn replace_swaps_the_mesh_of_an_existing_object() {
        let mut h = Harness::factory();
        author::set_location(&mut h.engine, "Cube", [3.0, 0.0, 0.0]).unwrap();
        let objects = capture::objects(&h.engine).unwrap().len();
        let before = bytes(&h);

        // A taken name needs `replace`, and a mesh to replace.
        for params in [
            json!({"name": "Cube", "positions": TRIANGLE}),
            json!({"name": "Cube", "positions": TRIANGLE, "replace": false}),
            json!({"name": "Camera", "positions": TRIANGLE, "replace": true}),
        ] {
            let error = h.err("mesh.from_buffers", params);
            assert_eq!(error.code, ErrorCode::ValidationError);
            assert_eq!(
                error.message,
                "mesh.from_buffers: name occupied: replace requires a local mesh in object mode"
            );
            assert_eq!(bytes(&h), before);
        }

        let out = h.ok(
            "mesh.from_buffers",
            json!({"name": "Cube", "positions": TRIANGLE, "replace": true}),
        );
        assert_eq!(out["object"], "Cube");
        assert_eq!(out["mesh"], "Cube.001");
        assert_eq!(out["triangles"], 1);
        let info = capture::object(&h.engine, "Cube").unwrap();
        assert_eq!(info.data.as_deref(), Some("Cube.001"));
        assert_eq!(info.location, [3.0, 0.0, 0.0]);
        assert!(info.in_scene);
        assert_eq!(capture::objects(&h.engine).unwrap().len(), objects);
        // The object keeps its place: the new geometry is evaluated there.
        assert_eq!(
            corners(&h, "Cube"),
            [[3.0, 0.0, 0.0], [4.0, 0.0, 0.0], [3.0, 1.0, 0.0]]
        );

        // With nothing to replace, `replace` creates.
        let out = h.ok(
            "mesh.from_buffers",
            json!({"name": "Fresh", "positions": TRIANGLE, "replace": true}),
        );
        assert_eq!(out["mesh"], "Fresh");
        assert_eq!(capture::objects(&h.engine).unwrap().len(), objects + 1);
    }

    #[test]
    fn invalid_buffers_change_nothing() {
        let mut h = Harness::factory();
        let before = bytes(&h);
        let long = "n".repeat(64);
        let cases = [
            (
                json!({"positions": [0, 0, 0, 1, 0, 0, 0, 1]}),
                "positions must contain XYZ triples",
            ),
            (
                json!({"positions": []}),
                "positions must contain XYZ triples",
            ),
            (
                json!({"positions": [0, 0, 0, 1e39, 0, 0, 0, 1, 0]}),
                "invalid positions buffer",
            ),
            (json!({"positions": [0, 0, 0, "x", 0, 0, 0, 1, 0]}), ""),
            (
                json!({"indices": [0, 1, 3]}),
                "expected nonempty distinct in-range triples of indices",
            ),
            (
                json!({"indices": [0, 1]}),
                "expected nonempty distinct in-range triples of indices",
            ),
            (
                json!({"indices": [0, 1, 2, 0]}),
                "expected nonempty distinct in-range triples of indices",
            ),
            (
                json!({"indices": [0, 1, 1]}),
                "expected nonempty distinct in-range triples of indices",
            ),
            (
                json!({"indices": [0, 1, -1]}),
                "expected nonempty distinct in-range triples of indices",
            ),
            (
                json!({"indices": []}),
                "expected nonempty distinct in-range triples of indices",
            ),
            (json!({"indices": [0, 1, 2.5]}), ""),
            (json!({"indices": [0, 1, 3e9]}), "invalid indices buffer"),
            (
                json!({"normals": [0, 0, 1, 0, 0, 1]}),
                "expected one nonzero normal per vertex",
            ),
            (
                json!({"normals": [0, 0, 1, 0, 0, 0, 0, 0, 1]}),
                "expected one nonzero normal per vertex",
            ),
            (
                json!({"normals": [0, 0, 1, 0, 0, 1, 0, 1]}),
                "normals must contain XYZ triples",
            ),
            (json!({"uvs": [0, 0, 1, 0]}), "expected UV pairs per point"),
            (
                json!({"uvs": {"A": [0, 0, 1, 0, 1, 1], "B": [0, 0]}}),
                "expected UV pairs per point",
            ),
            (json!({"uvs": {"A": "x"}}), "invalid uvs.A buffer"),
            (
                json!({"colors": [1, 0, 0, 1, 0]}),
                "expected RGB or RGBA per point",
            ),
            (
                json!({"attributes": {"w": {"data": [1, 2], "domain": "EDGE"}}}),
                "unknown attribute domain",
            ),
            (
                json!({"attributes": {"w": {"data": [1, 2]}}}),
                "wrong w length",
            ),
            (
                json!({"attributes": {"w": {"data": [1, 2, 3], "bogus": 1}}}),
                "unknown field for w",
            ),
            (
                json!({"attributes": {"w": {"data": [1, 2, 3], "type": 3}}}),
                "expected a string",
            ),
            (
                json!({"attributes": {"w": {"data": [1, 2, 3], "type": "FLOAT2"}}}),
                "invalid w type or stride",
            ),
            (
                json!({"attributes": {"w": {"data": [1.5, 2, 3], "type": "INT"}}}),
                "invalid attributes.w.data buffer",
            ),
            (
                json!({"attributes": {"w": {"data": [1, 2, 3, 4, 5, 6], "type": "INT"}}}),
                "invalid w type or stride",
            ),
            (
                json!({"attributes": {"w": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]}}),
                "invalid w type or stride",
            ),
            (
                json!({"colors": [1, 0, 0, 0, 1, 0, 0, 0, 1], "attributes": {"Color": [1, 2, 3]}}),
                "duplicate or reserved attribute Color",
            ),
            (
                json!({"attributes": {"position": [1, 2, 3]}}),
                "duplicate or reserved attribute position",
            ),
            (
                json!({"attributes": {".hidden": [1, 2, 3]}}),
                "duplicate or reserved attribute .hidden",
            ),
            (
                json!({"attributes": {"custom_normal": [1, 2, 3, 4, 5, 6, 7, 8, 9]}}),
                "duplicate or reserved attribute custom_normal",
            ),
            (
                json!({"uvs": {"same": [0, 0, 1, 0, 1, 1]}, "attributes": {"same": [1, 2, 3]}}),
                "duplicate or reserved attribute same",
            ),
            (
                json!({"name": "  "}),
                "expected a name of 1..63 bytes without NUL",
            ),
            (
                json!({"name": long}),
                "expected a name of 1..63 bytes without NUL",
            ),
            (json!({"collection": "Nope"}), "missing collection"),
            (json!({"material": "Nope"}), "missing material"),
            (json!({"up_axis": "X"}), ""),
        ];
        for (overrides, says) in cases {
            let mut params = json!({"name": "Bad", "positions": TRIANGLE});
            for (key, value) in overrides.as_object().unwrap() {
                params[key] = value.clone();
            }
            let error = h.err("mesh.from_buffers", params);
            assert_eq!(error.code, ErrorCode::ValidationError, "{overrides}");
            if !says.is_empty() {
                assert_eq!(
                    error.message,
                    format!("mesh.from_buffers: {says}"),
                    "{overrides}"
                );
            }
            assert_eq!(bytes(&h), before, "{overrides}");
        }
        assert!(author::object_handle(&h.engine, "Bad").is_err());
    }

    fn floats(h: &Harness, object: &str, name: &str, width: usize) -> Vec<f32> {
        h.engine
            .foreach_get_floats(mesh_of(h, object), "attributes", name, width)
            .unwrap()
    }

    fn ints(h: &Harness, object: &str, name: &str) -> Vec<i32> {
        h.engine
            .foreach_get_ints(mesh_of(h, object), "attributes", name, 1)
            .unwrap()
    }

    /// The names of the mesh's active and default color attributes.
    fn active_colors(h: &Harness, object: &str) -> [String; 2] {
        let mesh = h.engine.value(mesh_of(h, object)).unwrap();
        ["active_color_attribute", "default_color_attribute"]
            .map(|field| mesh.string(field).to_string())
    }

    #[test]
    fn colors_become_the_active_color_attribute() {
        let mut h = Harness::empty();
        // RGB is opaque.
        let out = h.ok(
            "mesh.from_buffers",
            json!({"name": "Rgb", "positions": TRIANGLE, "colors": [1, 0, 0, 0, 1, 0, 0, 0, 0.5]}),
        );
        assert_eq!(out["color_layers"], json!(["Color"]));
        assert_eq!(out["attributes"], json!([]));
        assert_eq!(
            floats(&h, "Rgb", "Color", 4),
            [1., 0., 0., 1., 0., 1., 0., 1., 0., 0., 0.5, 1.]
        );
        assert_eq!(active_colors(&h, "Rgb"), ["Color", "Color"]);

        // One RGBA per point, whatever order the triangles use the points in.
        let rgba = [
            1., 0., 0., 1., 0., 1., 0., 0.5, 0., 0., 1., 0.25, 1., 1., 1., 0.,
        ];
        let out = h.ok(
            "mesh.from_buffers",
            json!({
                "name": "Rgba",
                "positions": [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0],
                "indices": [2, 3, 0, 0, 1, 2],
                "colors": rgba,
                "uvs": [0, 0, 1, 0, 1, 1, 0, 1],
            }),
        );
        assert_eq!(out["color_layers"], json!(["Color"]));
        assert_eq!(out["uv_layers"], json!(["UVMap"]));
        assert_eq!(floats(&h, "Rgba", "Color", 4), rgba);
        assert_eq!(active_colors(&h, "Rgba"), ["Color", "Color"]);
        assert_eq!(author::read_mesh(&h.engine, "Rgba").unwrap().uvs.len(), 6);
        assert_eq!(corners(&h, "Rgba").len(), 6);

        // The mesh that replaces another brings its own colors.
        h.ok(
            "mesh.from_buffers",
            json!({"name": "Rgb", "positions": TRIANGLE, "colors": vec![0.5; 12], "replace": true}),
        );
        assert_eq!(floats(&h, "Rgb", "Color", 4), [0.5; 12]);
    }

    #[test]
    fn attributes_are_stored_by_domain_and_type() {
        let mut h = Harness::empty();
        let spin = [
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ];
        let out = h.ok(
            "mesh.from_buffers",
            json!({
                "name": "Quad",
                "positions": [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0],
                "indices": [0, 1, 2, 0, 2, 3],
                "attributes": {
                    "weight": [0.5, 0.25, 0.75, 1],
                    "regionId": {"data": [0, 0, 1, 1], "type": "INT"},
                    "face": {"domain": "FACE", "data": [42, 10], "type": "INT"},
                    "corner": {"domain": "CORNER", "type": "FLOAT", "data": [1, 2, 3, 4, 5, 6]},
                    "flow": {"data": [1, 2, 3, 4, 5, 6, 7, 8], "type": "FLOAT2"},
                    "dir": [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1],
                    "tint": {"data": [1, 0, 0, 1, 0, 1, 0, 1], "domain": "FACE"},
                    "Color": {"data": [0, 0, 1, 1, 1, 1, 0, 1], "domain": "FACE"},
                    "paint": {"data": vec![0.5; 24], "domain": "CORNER", "type": "FLOAT_COLOR"},
                    "spin": {"data": spin, "type": "QUATERNION"},
                },
            }),
        );
        assert_eq!(
            out["attributes"],
            json!([
                "Color", "corner", "dir", "face", "flow", "paint", "regionId", "spin", "tint",
                "weight"
            ])
        );
        assert_eq!(out["color_layers"], json!([]));
        assert_eq!(out["uv_layers"], json!([]));
        assert_eq!(floats(&h, "Quad", "weight", 1), [0.5, 0.25, 0.75, 1.]);
        assert_eq!(ints(&h, "Quad", "regionId"), [0, 0, 1, 1]);
        assert_eq!(ints(&h, "Quad", "face"), [42, 10]);
        assert_eq!(floats(&h, "Quad", "corner", 1), [1., 2., 3., 4., 5., 6.]);
        assert_eq!(
            floats(&h, "Quad", "flow", 2),
            [1., 2., 3., 4., 5., 6., 7., 8.]
        );
        assert_eq!(
            floats(&h, "Quad", "dir", 3),
            [1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1.]
        );
        assert_eq!(
            floats(&h, "Quad", "tint", 4),
            [1., 0., 0., 1., 0., 1., 0., 1.]
        );
        assert_eq!(floats(&h, "Quad", "paint", 4), [0.5; 24]);
        assert_eq!(floats(&h, "Quad", "spin", 4), spin);
        // A color on corners is one the mesh can show; one on faces is plain data.
        assert_eq!(active_colors(&h, "Quad"), ["paint", "paint"]);
        // The geometry is the two triangles asked for.
        let mesh = author::read_mesh(&h.engine, "Quad").unwrap();
        assert_eq!(author::polygons(&mesh), [[0, 1, 2], [0, 2, 3]]);
        assert!(mesh.uvs.is_empty());

        // Saved and opened again, the layers are still there.
        let path = h.dir.path().join("quad.blend");
        std::fs::write(&path, h.engine.exact_save()).unwrap();
        let reopened = NativeEngine::from_bytes(&std::fs::read(&path).unwrap()).unwrap();
        let handle = author::mesh_handle(&reopened, "Quad").unwrap();
        assert_eq!(
            reopened
                .foreach_get_ints(handle, "attributes", "face", 1)
                .unwrap(),
            [42, 10]
        );
        assert_eq!(
            reopened
                .foreach_get_floats(handle, "attributes", "paint", 4)
                .unwrap(),
            [0.5; 24]
        );
    }

    #[test]
    fn typed_columns_stand_in_for_json_lists() {
        let mut h = Harness::empty();
        let mut columns = Columns::default();
        columns.insert(
            &["positions"],
            Column::F32(vec![0., 0., 0., 1., 0., 0., 1., 0., -1., 0., 0., -1.]),
        );
        columns.insert(&["indices"], Column::U32(vec![0, 1, 2, 0, 2, 3]));
        columns.insert(
            &["uvs", "UV1"],
            Column::F32(vec![0., 0., 1., 0., 1., 1., 0., 1.]),
        );
        columns.insert(
            &["colors"],
            Column::U8(vec![255, 0, 51, 255, 0, 51, 255, 0, 51, 255, 0, 51]),
        );
        columns.insert(
            &["attributes", "bones"],
            Column::U16(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]),
        );
        columns.insert(&["attributes", "mask"], Column::U8(vec![1, 0, 255, 0]));
        columns.insert(&["attributes", "id", "data"], Column::I32(vec![-1, 7]));
        columns.insert(
            &["attributes", "q", "data"],
            Column::F32([1., 0., 0., 0.].repeat(4)),
        );
        let params = json!({
            "name": "A",
            "positions": [],
            "indices": [],
            "uvs": {"UV1": []},
            "colors": [],
            "up_axis": "Y",
            "attributes": {
                "bones": [],
                "mask": [],
                "id": {"data": [], "domain": "FACE"},
                "q": {"type": "QUATERNION", "data": []},
            },
        });
        let out = with_columns(columns, || h.ok("mesh.from_buffers", params.clone()));
        assert_eq!(out["vertices"], 4);
        assert_eq!(out["triangles"], 2);
        assert_eq!(out["uv_layers"], json!(["UV1"]));
        assert_eq!(out["color_layers"], json!(["Color"]));
        // An integer column of four per point is four INT layers.
        assert_eq!(
            out["attributes"],
            json!([
                "bones_0", "bones_1", "bones_2", "bones_3", "id", "mask", "q"
            ])
        );
        assert_eq!(out["bounds_max"], json!([1.0, 1.0, 0.0]));
        assert_eq!(ints(&h, "A", "bones_0"), [1, 5, 9, 13]);
        assert_eq!(ints(&h, "A", "bones_3"), [4, 8, 12, 16]);
        assert_eq!(ints(&h, "A", "mask"), [1, 0, 255, 0]);
        assert_eq!(ints(&h, "A", "id"), [-1, 7]);
        assert_eq!(floats(&h, "A", "q", 4), [1., 0., 0., 0.].repeat(4));
        // Bytes are colors over 255, RGB opaque.
        assert_eq!(floats(&h, "A", "Color", 4), [1., 0., 0.2, 1.].repeat(4));
        assert_eq!(
            h.engine
                .foreach_get_floats(mesh_of(&h, "A"), "uv_layers", "UV1.uv", 2)
                .unwrap(),
            [0., 0., 1., 0., 1., 1., 0., 0., 1., 1., 0., 1.]
        );

        // The columns went with that call: the same JSON alone has no positions.
        let mut params = params;
        params["name"] = json!("B");
        let error = h.err("mesh.from_buffers", params);
        assert_eq!(
            error.message,
            "mesh.from_buffers: positions must contain XYZ triples"
        );
    }

    #[test]
    fn typed_columns_of_the_wrong_kind_are_refused() {
        let mut h = Harness::factory();
        let before = bytes(&h);
        let triangle = || Column::F32(TRIANGLE.to_vec());
        let cases: [(&[&str], Column, Value, &str); 9] = [
            (
                &["positions"],
                Column::U8(vec![0; 9]),
                json!({}),
                "invalid positions buffer",
            ),
            (
                &["positions"],
                Column::F32(vec![0., 0., 0., 1., 0., 0., 0., f32::NAN, 0.]),
                json!({}),
                "invalid positions buffer",
            ),
            (
                &["positions"],
                Column::F32(Vec::new()),
                json!({}),
                "invalid positions buffer",
            ),
            (
                &["indices"],
                Column::I32(vec![0, 1, 2]),
                json!({"indices": []}),
                "invalid indices buffer",
            ),
            (
                &["indices"],
                Column::U32(vec![0, 1, u32::MAX]),
                json!({"indices": []}),
                "expected nonempty distinct in-range triples of indices",
            ),
            (
                &["uvs"],
                Column::U8(vec![0; 6]),
                json!({"uvs": []}),
                "invalid uvs buffer",
            ),
            (
                &["colors"],
                Column::U16(vec![0; 9]),
                json!({"colors": []}),
                "expected Float32Array",
            ),
            (
                &["attributes", "id"],
                Column::U32(vec![0, 1, u32::MAX]),
                json!({"attributes": {"id": []}}),
                "invalid attributes.id buffer",
            ),
            (
                &["attributes", "id", "data"],
                Column::F32(vec![0., 1., 2.]),
                json!({"attributes": {"id": {"data": [], "type": "INT"}}}),
                "invalid id type or stride",
            ),
        ];
        for (path, column, overrides, says) in cases {
            let mut columns = Columns::default();
            if path != ["positions"] {
                columns.insert(&["positions"], triangle());
            }
            columns.insert(path, column);
            let mut params = json!({"name": "Bad", "positions": []});
            for (key, value) in overrides.as_object().unwrap() {
                params[key] = value.clone();
            }
            let error = with_columns(columns, || h.err("mesh.from_buffers", params));
            assert_eq!(error.code, ErrorCode::ValidationError, "{path:?}");
            assert_eq!(
                error.message,
                format!("mesh.from_buffers: {says}"),
                "{path:?}"
            );
            assert_eq!(bytes(&h), before, "{path:?}");
        }
    }
    #[test]
    fn an_unknown_up_axis_is_refused() {
        let mut h = Harness::empty();
        let before = bytes(&h);
        for axis in [json!("X"), json!("y"), json!(""), json!(1), json!(null)] {
            let params = json!({"name": "T", "positions": TRIANGLE, "up_axis": axis});
            let error = h
                .reg
                .run(
                    "mesh.from_buffers",
                    &params,
                    &mut h.engine,
                    &mut h.state,
                    &mut h.config,
                    &h.specs,
                )
                .unwrap_err();
            assert_eq!(error.code, ErrorCode::ValidationError, "{axis}");
            assert_eq!(error.message, "mesh.from_buffers: up_axis must be Z or Y");
            assert_eq!(bytes(&h), before);
        }
    }
    #[test]
    fn collection_and_material_are_applied() {
        let mut h = Harness::factory();
        let props = h.engine.create(Kind::Collection, "Props").unwrap();
        let scene = h.engine.active_scene().unwrap();
        h.engine.link_child(scene, props).unwrap();
        h.engine.create(Kind::Material, "Red").unwrap();

        let out = h.ok(
            "mesh.from_buffers",
            json!({"name": "Tri", "positions": TRIANGLE, "collection": "Props", "material": "Red"}),
        );
        assert_eq!(out["object"], "Tri");
        let info = capture::object(&h.engine, "Tri").unwrap();
        assert_eq!(info.collections, ["Props"]);
        assert_eq!(info.materials, [Some("Red".to_string())]);
        assert!(info.in_scene);
        assert_eq!(corners(&h, "Tri").len(), 3);

        // A replaced object takes the new mesh's slots: none, or the material asked for.
        h.ok(
            "mesh.from_buffers",
            json!({"name": "Tri", "positions": TRIANGLE, "replace": true}),
        );
        assert!(
            capture::object(&h.engine, "Tri")
                .unwrap()
                .materials
                .is_empty()
        );
        h.ok(
            "mesh.from_buffers",
            json!({"name": "Tri", "positions": TRIANGLE, "replace": true, "material": "Red"}),
        );
        let info = capture::object(&h.engine, "Tri").unwrap();
        assert_eq!(info.materials, [Some("Red".to_string())]);
        assert_eq!(info.collections, ["Props"]);

        // It stays where it was linked and joins the named collection once.
        let linked = capture::object(&h.engine, "Cube").unwrap().collections;
        assert!(!linked.contains(&"Props".to_string()));
        for _ in 0..2 {
            h.ok(
                "mesh.from_buffers",
                json!({"name": "Cube", "positions": TRIANGLE, "collection": "Props", "replace": true}),
            );
            let now = capture::object(&h.engine, "Cube").unwrap().collections;
            assert_eq!(now.len(), linked.len() + 1, "{now:?}");
            assert!(now.contains(&"Props".to_string()));
            assert!(linked.iter().all(|name| now.contains(name)));
        }
    }
}
