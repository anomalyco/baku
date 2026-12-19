//! Flat columns stay outside the command JSON. Only the synchronous call on
//! the engine thread can access the VM views. Never lock two views at once:
//! even positions and indices may share one backing ArrayBuffer.
use super::asset::{
    Handles,
    rna::{Arg, R},
};
use crate::CommandContext;
use ba_protocol::{CommandError, ErrorCode};
#[cfg(feature = "script")]
use psychoscript::{HostValue, TypedArray, TypedKind};
use serde_json::{Value, json};
use std::{collections::BTreeSet, time::Instant};

#[derive(Default)]
pub(super) struct Columns {
    #[cfg(feature = "script")]
    views: std::collections::BTreeMap<Vec<String>, TypedArray>,
}
#[cfg(feature = "script")]
thread_local! { static ACTIVE:std::cell::Cell<Columns> = std::cell::Cell::default(); }

#[cfg(feature = "script")]
pub(super) fn with_columns<T>(columns: Columns, run: impl FnOnce() -> T) -> T {
    if columns.views.is_empty() {
        return run();
    }
    struct Reset(Columns);
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.set(std::mem::take(&mut self.0))
        }
    }
    let _guard = Reset(ACTIVE.replace(columns));
    run()
}

#[cfg(feature = "script")]
pub(super) fn metadata(v: &HostValue, columns: &mut Columns) -> Value {
    fn visit(v: &HostValue, path: &mut Vec<String>, columns: &mut Columns) -> Value {
        match v {
            HostValue::Object(fields) if path.len() < 3 => Value::Object(
                fields
                    .iter()
                    .filter(|(_, v)| !matches!(v, HostValue::Undefined))
                    .map(|(k, v)| {
                        path.push(k.to_string());
                        let item = visit(v, path, columns);
                        path.pop();
                        (k.to_string(), item)
                    })
                    .collect(),
            ),
            HostValue::TypedArray(a) => {
                columns.views.insert(path.clone(), a.clone());
                json!([])
            }
            _ => v.to_json().unwrap_or(Value::Null),
        }
    }
    visit(v, &mut vec![], columns)
}

type Result<T> = std::result::Result<T, String>;
// A column is owned only for conversion, e.g. U16 -> i32, or axis rotation.
enum Buffer<T> {
    Owned(Vec<T>),
    #[cfg(feature = "script")]
    View(TypedArray),
}
impl<T: bytemuck::Pod> Buffer<T> {
    fn len(&self) -> usize {
        match self {
            Self::Owned(v) => v.len(),
            #[cfg(feature = "script")]
            Self::View(a) => a.len(),
        }
    }
    fn with<U>(&self, f: impl FnOnce(&[T]) -> U) -> U {
        match self {
            Self::Owned(v) => f(v),
            #[cfg(feature = "script")]
            Self::View(a) => a.with_bytes(|b| f(bytemuck::cast_slice(b))),
        }
    }
    fn write(&mut self, f: impl FnOnce(&mut [T]) -> Result<()>) -> Result<()> {
        match self {
            Self::Owned(v) => f(v),
            #[cfg(feature = "script")]
            Self::View(a) => a.with_bytes_mut(|b| f(bytemuck::cast_slice_mut(b))),
        }
    }
    fn convert(self) -> Vec<T> {
        match self {
            Self::Owned(v) => v,
            #[cfg(feature = "script")]
            Self::View(a) => a.with_bytes(|b| bytemuck::cast_slice(b).to_vec()),
        }
    }
}
enum Data {
    Float(Buffer<f32>),
    Int(Buffer<i32>),
}
impl Data {
    fn floats(self) -> Result<Buffer<f32>> {
        match self {
            Self::Float(v) => Ok(v),
            _ => Err("expected Float32Array".into()),
        }
    }
    fn ints(self) -> Result<Buffer<i32>> {
        match self {
            Self::Int(v) => Ok(v),
            _ => Err("expected integer buffer".into()),
        }
    }
}
impl Columns {
    fn read(&self, path: &[&str], value: &Value, int: bool) -> Result<Data> {
        let invalid = || format!("invalid {} buffer", path.join("."));
        #[cfg(feature = "script")]
        if let Some(a) = self
            .views
            .get(&path.iter().map(|s| s.to_string()).collect::<Vec<_>>())
        {
            return a.with_bytes(|b| {
                if b.len() != a.byte_len() || b.is_empty() {
                    return Err(invalid());
                }
                Ok(match a.kind() {
                    TypedKind::F32 => {
                        if !bytemuck::try_cast_slice::<_, f32>(b)
                            .map_err(|_| invalid())?
                            .iter()
                            .all(|x| x.is_finite())
                        {
                            return Err(invalid());
                        }
                        Data::Float(Buffer::View(a.clone()))
                    }
                    TypedKind::I32 | TypedKind::U32
                        if a.kind() != TypedKind::I32 || path != ["indices"] =>
                    {
                        let v = bytemuck::try_cast_slice::<_, i32>(b).map_err(|_| invalid())?;
                        if a.kind() == TypedKind::U32
                            && path != ["indices"]
                            && v.iter().any(|&x| x < 0)
                        {
                            return Err(invalid());
                        }
                        Data::Int(Buffer::View(a.clone()))
                    }
                    TypedKind::U16 => Data::Int(Buffer::Owned(
                        bytemuck::try_cast_slice::<_, u16>(b)
                            .map_err(|_| invalid())?
                            .iter()
                            .map(|&i| i32::from(i))
                            .collect(),
                    )),
                    TypedKind::U8 | TypedKind::DataView if path == ["colors"] => {
                        Data::Float(Buffer::Owned(b.iter().map(|&x| x as f32 / 255.).collect()))
                    }
                    TypedKind::U8 | TypedKind::DataView if path[0] == "attributes" => {
                        Data::Int(Buffer::Owned(b.iter().copied().map(i32::from).collect()))
                    }
                    _ => return Err(invalid()),
                })
            });
        }
        let values = value.as_array().ok_or_else(invalid)?;
        if int {
            Ok(Data::Int(Buffer::Owned(
                values
                    .iter()
                    .map(|x| {
                        x.as_f64()
                            .filter(|&x| {
                                x.fract() == 0. && x >= i32::MIN as f64 && x <= i32::MAX as f64
                            })
                            .map(|x| x as i32)
                            .ok_or_else(invalid)
                    })
                    .collect::<Result<_>>()?,
            )))
        } else {
            Ok(Data::Float(Buffer::Owned(
                values
                    .iter()
                    .map(|x| {
                        x.as_f64()
                            .map(|x| x as f32)
                            .filter(|x| x.is_finite())
                            .ok_or_else(invalid)
                    })
                    .collect::<Result<_>>()?,
            )))
        }
    }
}

// With two views of one packed frame, nested with_bytes would deadlock.
// SAFETY: as in bulk.mesh_upload, the synchronous VM callback lends stable
// storage until return. No mutation, VM re-entry or escaping reference is
// possible during f; T's alignment and the view length were checked at read.
fn pair<T: bytemuck::Pod, U: bytemuck::Pod, V>(
    a: &Buffer<T>,
    b: &Buffer<U>,
    f: impl FnOnce(&[T], &[U]) -> V,
) -> V {
    #[cfg(feature = "script")]
    if let (Buffer::View(x), Buffer::View(y)) = (a, b) {
        let (ptr, len) = x.with_bytes(|bytes| (bytes.as_ptr(), bytes.len()));
        return y.with_bytes(|bytes| {
            let left = unsafe { std::slice::from_raw_parts(ptr, len) };
            f(bytemuck::cast_slice(left), bytemuck::cast_slice(bytes))
        });
    }
    a.with(|x| b.with(|y| f(x, y)))
}
struct Field<'a> {
    name: String,
    kind: &'a str,
    domain: &'a str,
    data: Data,
}
impl Field<'_> {
    fn write(&mut self, mesh: R) -> Result<()> {
        let attrs = mesh.ptr(if self.name == "Color" && self.kind == "FLOAT_COLOR" {
            "color_attributes"
        } else {
            "attributes"
        })?;
        let attr = attrs.make(
            "new",
            &[
                Arg::Str(&self.name),
                Arg::Str(self.kind),
                Arg::Str(self.domain),
            ],
        )?;
        if attr.string("name")? != self.name {
            return Err(format!("attribute name conflict: {}", self.name));
        }
        let data = attr.ptr("data")?;
        match &mut self.data {
            Data::Int(v) => v.write(|x| data.put_ints("value", x)),
            Data::Float(v) => v.write(|x| {
                data.put(
                    match self.kind {
                        "FLOAT" | "QUATERNION" => "value",
                        "FLOAT_COLOR" => "color",
                        _ => "vector",
                    },
                    x,
                )
            }),
        }
    }
}
fn check_name(s: &str) -> Result<()> {
    if s.trim().is_empty() || s.len() > 63 || s.contains('\0') {
        Err("expected a name of 1..63 bytes without NUL".into())
    } else {
        Ok(())
    }
}

pub(super) fn handle(
    ctx: &mut CommandContext<'_>,
    p: &Value,
) -> std::result::Result<Value, CommandError> {
    #[cfg(feature = "script")]
    let columns = ACTIVE.take();
    #[cfg(not(feature = "script"))]
    let columns = Columns::default();
    build(ctx, p, columns).map_err(|s| {
        CommandError::new(
            ErrorCode::ValidationError,
            format!("mesh.from_buffers: {s}"),
        )
        .with_hint("Check ba describe mesh.from_buffers --full for column types and counts.")
    })
}

fn build(ctx: &mut CommandContext<'_>, p: &Value, columns: Columns) -> Result<Value> {
    let start = Instant::now();
    let name = p["name"].as_str().ok_or("missing name")?;
    check_name(name)?;
    let axis = p["up_axis"].as_str().unwrap_or("Z");
    let xyz = |key: &str| -> Result<Buffer<f32>> {
        let v = columns.read(&[key], &p[key], false)?.floats()?;
        if v.len() == 0 || !v.len().is_multiple_of(3) || v.len() > i32::MAX as usize {
            return Err(format!("{key} must contain XYZ triples"));
        }
        if axis == "Y" {
            let rotated = v.with(|v| {
                v.as_chunks::<3>()
                    .0
                    .iter()
                    .map(|&[x, y, z]| [x, -z, y])
                    .collect::<Vec<_>>()
            });
            return Ok(Buffer::Owned(rotated.into_flattened()));
        }
        Ok(v)
    };
    let positions = xyz("positions")?;
    let n = positions.len() / 3;
    let indices = if let Some(v) = p.get("indices") {
        columns.read(&["indices"], v, true)?.ints()?
    } else {
        Buffer::Owned((0..n as i32).collect())
    };
    if indices.len() == 0
        || indices.len() > i32::MAX as usize
        || !indices.len().is_multiple_of(3)
        || indices.with(|v| {
            v.as_chunks::<3>().0.iter().any(|&[a, b, c]| {
                a as usize >= n || b as usize >= n || c as usize >= n || a == b || b == c || c == a
            })
        })
    {
        return Err("expected nonempty distinct in-range triples of indices".into());
    }
    let faces = indices.len() / 3;
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    positions.with(|p| {
        for v in p.as_chunks::<3>().0 {
            for i in 0..3 {
                lo[i] = lo[i].min(v[i]);
                hi[i] = hi[i].max(v[i])
            }
        }
    });
    let mut fields = vec![];
    let mut uvs = vec![];
    let mut colors = vec![];
    let mut attrs = vec![];
    if p.get("normals").is_some() {
        let v = xyz("normals")?;
        if v.len() != positions.len() || v.with(|x| x.as_chunks::<3>().0.contains(&[0.; 3])) {
            return Err("expected one nonzero normal per vertex".into());
        }
        fields.push(Field {
            name: "custom_normal".into(),
            kind: "FLOAT_VECTOR",
            domain: "POINT",
            data: Data::Float(v),
        });
    }
    if let Some(v) = p.get("uvs") {
        let mut add = |key: &str, path: &[&str], v: &Value| -> Result<()> {
            let values = columns.read(path, v, false)?.floats()?;
            if values.len() != n * 2 {
                return Err("expected UV pairs per point".into());
            }
            let loops = pair(&indices, &values, |indices, values| {
                let pairs = values.as_chunks::<2>().0;
                indices
                    .iter()
                    .map(|&i| pairs[i as usize])
                    .collect::<Vec<_>>()
                    .into_flattened()
            });
            fields.push(Field {
                name: key.into(),
                kind: "FLOAT2",
                domain: "CORNER",
                data: Data::Float(Buffer::Owned(loops)),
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
        let mut c = columns.read(&["colors"], v, false)?.floats()?;
        if c.len() == 3 * n {
            c = Buffer::Owned(c.with(|v| {
                v.as_chunks::<3>()
                    .0
                    .iter()
                    .flat_map(|&[r, g, b]| [r, g, b, 1.])
                    .collect()
            }))
        }
        if c.len() != 4 * n {
            return Err("expected RGB or RGBA per point".into());
        }
        fields.push(Field {
            name: "Color".into(),
            domain: "POINT",
            kind: "FLOAT_COLOR",
            data: Data::Float(c),
        });
        colors.push("Color");
    }
    if let Some(map) = p["attributes"].as_object() {
        for (key, v) in map {
            let mut path = vec!["attributes", key.as_str()];
            let data = if let Some(map) = v.as_object() {
                if map
                    .keys()
                    .any(|k| !matches!(k.as_str(), "domain" | "type" | "data"))
                {
                    return Err(format!("unknown field for {key}"));
                }
                path.push("data");
                &v["data"]
            } else {
                v
            };
            let text = |k: &str| {
                v.get(k)
                    .map(|s| s.as_str().ok_or("expected a string"))
                    .transpose()
            };
            let domain = text("domain")?.unwrap_or("POINT");
            let count = match domain {
                "POINT" => n,
                "CORNER" => indices.len(),
                "FACE" => faces,
                _ => return Err("unknown attribute domain".into()),
            };
            let kind = text("type")?;
            let data = columns.read(&path, data, kind == Some("INT"))?;
            let (len, int) = match &data {
                Data::Int(x) => (x.len(), true),
                Data::Float(x) => (x.len(), false),
            };
            if !len.is_multiple_of(count) {
                return Err(format!("wrong {key} length"));
            }
            let width = len / count;
            if int && kind.is_none() && (2..=4).contains(&width) {
                let values = data.ints()?.convert();
                for i in 0..width {
                    let name = format!("{key}_{i}");
                    attrs.push(name.clone());
                    fields.push(Field {
                        name,
                        domain,
                        kind: "INT",
                        data: Data::Int(Buffer::Owned(
                            values.iter().copied().skip(i).step_by(width).collect(),
                        )),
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
            if !matches!(
                (int, width, kind),
                (true, 1, "INT")
                    | (false, 1, "FLOAT")
                    | (false, 2, "FLOAT2")
                    | (false, 3, "FLOAT_VECTOR")
                    | (false, 4, "FLOAT_COLOR" | "QUATERNION")
            ) {
                return Err(format!("invalid {key} type or stride"));
            }
            attrs.push(key.clone());
            fields.push(Field {
                name: key.clone(),
                kind,
                domain,
                data,
            });
        }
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
            || (k == "custom_normal" && p.get("normals").is_none())
            || !names.insert(k)
        {
            return Err(format!("duplicate or reserved attribute {k}"));
        }
    }
    let (_, mesh_name) = publish(ctx, p, name, positions, indices, &mut fields, false)?;
    Ok(
        json!({"object":name,"mesh":mesh_name,"vertices":n,"triangles":faces,"up_axis":axis,"has_normals":p.get("normals").is_some(),"uv_layers":uvs,"color_layers":colors,"attributes":attrs,"bounds_min":lo,"bounds_max":hi,"elapsed_ms":start.elapsed().as_secs_f64()*1000.}),
    )
}

/// Publish an already validated triangle buffer without a JSON round trip.
pub(super) fn create_triangles(
    ctx: &CommandContext<'_>,
    name: &str,
    positions: Vec<f32>,
    indices: Vec<i32>,
) -> Result<String> {
    check_name(name)?;
    publish(
        ctx,
        &Value::Null,
        name,
        Buffer::Owned(positions),
        Buffer::Owned(indices),
        &mut [],
        true,
    )
    .map(|(object, _)| object)
}

fn publish(
    ctx: &CommandContext<'_>,
    p: &Value,
    name: &str,
    positions: Buffer<f32>,
    indices: Buffer<i32>,
    fields: &mut [Field],
    unique: bool,
) -> Result<(String, String)> {
    let faces = indices.len() / 3;
    let _handles = Handles::acquire()?;
    let root = R::data()?;
    let objects = root.ptr("objects")?;
    let meshes = root.ptr("meshes")?;
    let old = if unique { None } else { objects.named(name)? };
    if let Some(o) = old
        && (p["replace"] != true
            || o.string("type")? != "MESH"
            || o.string("mode")? != "OBJECT"
            || o.opt("library")?.is_some()
            || o.opt("override_library")?.is_some())
    {
        return Err("name occupied: replace requires a local mesh in object mode".into());
    }
    let collection = match p["collection"].as_str() {
        Some(k) => root
            .ptr("collections")?
            .named(k)?
            .ok_or("missing collection")?,
        None => R::context()?.ptr("scene")?.ptr("collection")?,
    };
    let material = p["material"]
        .as_str()
        .map(|k| {
            root.ptr("materials")?
                .named(k)?
                .ok_or_else(|| String::from("missing material"))
        })
        .transpose()?;
    let mesh = meshes.make("new", &[Arg::Str(name)])?;
    let mut temp = None;
    // Nothing linked to the scene until every Blender write succeeds.
    let result = (|| -> Result<(String, String)> {
        let obj = objects.make("new", &[Arg::Str(name), Arg::Ptr(mesh)])?;
        temp = Some(obj);
        let actual = obj.string("name")?;
        pair(&positions, &indices, |positions, indices| {
            ctx.engine
                .mesh_upload(&actual, positions, indices, &vec![3; faces], true)
        })
        .map_err(|e| e.message)?;
        for field in fields {
            field.write(mesh)?
        }
        if let Some(m) = material {
            mesh.ptr("materials")?.exec("append", &[Arg::Ptr(m)])?
        }
        let mesh_name = mesh.string("name")?;
        if let Some(old) = old {
            objects.exec("remove", &[Arg::Ptr(obj), Arg::Bool(true)])?;
            temp = None;
            let links = collection.ptr("objects")?;
            let link = p.get("collection").is_some() && links.named(name)?.is_none();
            if link {
                links.exec("link", &[Arg::Ptr(old)])?;
            }
            if let Err(error) = old.set_ptr("data", Some(mesh)) {
                if link && let Err(undo) = links.exec("unlink", &[Arg::Ptr(old)]) {
                    return Err(format!("{error}; unlink: {undo}"));
                }
                return Err(error);
            }
        } else {
            if !unique && actual != name {
                return Err("object name unavailable".into());
            }
            collection.ptr("objects")?.exec("link", &[Arg::Ptr(obj)])?;
        }
        Ok((actual, mesh_name))
    })();
    if let Err(error) = result {
        let mut errors = vec![error];
        for (coll, id) in [(objects, temp), (meshes, Some(mesh))] {
            if let Some(id) = id
                && let Err(e) = coll.exec("remove", &[Arg::Ptr(id), Arg::Bool(true)])
            {
                errors.push(format!("cleanup: {e}"))
            }
        }
        return Err(errors.join("; "));
    }
    result
}
