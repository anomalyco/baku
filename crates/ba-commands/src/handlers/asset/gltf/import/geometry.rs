//! Map each primitive's used accessor rows to Blender points. UVs and colors
//! follow the resulting corner indices; weights and morph keys follow points.
use super::{
    Arg, Input, R, Result, extras, id, index, items, motion::Skeleton, position, rotation,
};
use blender_sys::BlenderEngine;
use serde_json::Value;
use std::collections::BTreeMap;

pub(super) fn is_pointcloud(mesh: &Value, opts: &Value) -> bool {
    items(&mesh["primitives"]).iter().all(|p| p["mode"] == 0)
        && (opts["import_point_as_pointcloud"] == true
            || items(&mesh["primitives"])
                .iter()
                .any(|p| p["attributes"]["KHR_gaussian_splatting:ROTATION"].is_number()))
}

struct Field {
    width: usize,
    values: Vec<f32>,
}
#[derive(Default)]
struct Geometry {
    positions: Vec<f32>,
    fields: BTreeMap<String, Field>,
    corners: Vec<i32>,
    edges: Vec<i32>,
    material: Vec<i32>,
    slots: Vec<Option<usize>>,
    primitive: Vec<i32>,
    targets: Vec<Vec<f32>>,
}

fn width(input: &Input, id: usize) -> Result<usize> {
    match input.root["accessors"][id]["type"].as_str() {
        Some("SCALAR") => Ok(1),
        Some("VEC2") => Ok(2),
        Some("VEC3") => Ok(3),
        Some("VEC4") => Ok(4),
        _ => Err("unsupported vertex accessor type".into()),
    }
}

impl Geometry {
    fn read(input: &Input, mesh: &Value, merge: bool) -> Result<Self> {
        let mut geo = Geometry::default();
        for (prim, p) in items(&mesh["primitives"]).iter().enumerate() {
            let mode = p["mode"].as_u64().unwrap_or(4);
            let fields = p["attributes"]
                .as_object()
                .ok_or("missing primitive attributes")?;
            let positions = input.floats(index(&p["attributes"]["POSITION"])?, 3)?;
            let count = positions.len() / 3;
            let mut idx = match id(&p["indices"])? {
                Some(i) => input.indices(i)?,
                None => (0..count as u32).collect(),
            };
            let offset = geo.positions.len() / 3;
            let mut mapping = vec![-1; count];
            for &i in &idx {
                *mapping
                    .get_mut(i as usize)
                    .ok_or("primitive index outside POSITION")? = 0;
            }
            let mut used = vec![];
            for (i, dst) in mapping.iter_mut().enumerate() {
                if *dst < 0 {
                    continue;
                }
                *dst = i32::try_from(offset + used.len()).map_err(|_| "mesh too large")?;
                used.push(i);
                geo.positions.extend(position(&positions[3 * i..]));
            }
            for i in &mut idx {
                *i = mapping[*i as usize] as u32;
            }
            let slot = id(&p["material"])?;
            let slot_index =
                if let Some(i) = geo.slots.iter().position(|s| *s == slot).filter(|_| merge) {
                    i
                } else {
                    geo.slots.push(slot);
                    geo.slots.len() - 1
                };
            let before = geo.corners.len();
            let indices: Vec<_> = idx.into_iter().map(|i| i as i32).collect();
            match mode {
                0 => {}
                1 if indices.len().is_multiple_of(2) => geo.edges.extend(indices),
                2 | 3 => {
                    geo.edges.extend(indices.windows(2).flatten().copied());
                    if mode == 2 && indices.len() > 1 {
                        geo.edges.extend([indices[indices.len() - 1], indices[0]]);
                    }
                }
                4 if indices.len().is_multiple_of(3) => geo.corners.extend(indices),
                5 => {
                    for (i, w) in indices.windows(3).enumerate() {
                        geo.corners.extend(if i % 2 == 0 {
                            [w[0], w[1], w[2]]
                        } else {
                            [w[0], w[2], w[1]]
                        });
                    }
                }
                6 => {
                    for w in indices.windows(3) {
                        geo.corners.extend([indices[0], w[1], w[2]]);
                    }
                }
                _ => {
                    return Err(format!(
                        "invalid glTF primitive mode or element count: {mode}"
                    ));
                }
            }
            geo.material.extend(std::iter::repeat_n(
                slot_index as i32,
                (geo.corners.len() - before) / 3,
            ));
            geo.primitive
                .extend(std::iter::repeat_n(prim as i32, used.len()));
            for (name, value) in fields {
                if matches!(name.as_str(), "POSITION" | "TANGENT") {
                    continue;
                }
                let a = index(value)?;
                let w = width(input, a)?;
                let values = input.floats(a, w)?;
                if values.len() != count * w {
                    return Err(format!("mismatched {name} count"));
                }
                let color = name.starts_with("COLOR_");
                let width = if color { 4 } else { w };
                if (name == "NORMAL" && w != 3)
                    || (name.starts_with("TEXCOORD_") && w != 2)
                    || (color && w < 3)
                    || ((name.starts_with("JOINTS_") || name.starts_with("WEIGHTS_")) && w != 4)
                {
                    return Err(format!("invalid {name} component count"));
                }
                let field = geo.fields.entry(name.clone()).or_insert_with(|| Field {
                    width,
                    values: vec![],
                });
                if field.width != width {
                    return Err("inconsistent attribute widths".into());
                }
                field
                    .values
                    .resize(offset * width, if color { 1. } else { 0. });
                for &i in &used {
                    let row = &values[i * w..(i + 1) * w];
                    if name == "NORMAL" {
                        field.values.extend(position(row));
                    } else {
                        field.values.extend_from_slice(row);
                        if color && w == 3 {
                            field.values.push(1.);
                        }
                    }
                }
            }
            for (i, target) in items(&p["targets"]).iter().enumerate() {
                if i == geo.targets.len() {
                    geo.targets.push(vec![]);
                }
                let delta = &mut geo.targets[i];
                delta.resize(3 * offset, 0.);
                if let Some(a) = id(&target["POSITION"])? {
                    let v = input.floats(a, 3)?;
                    if v.len() != positions.len() {
                        return Err("morph count differs from point count".into());
                    }
                    for &index in &used {
                        delta.extend(position(&v[3 * index..]));
                    }
                }
            }
        }
        let count = geo.positions.len() / 3;
        for (key, field) in &mut geo.fields {
            field.values.resize(
                count * field.width,
                if key.starts_with("COLOR_") { 1. } else { 0. },
            );
        }
        for delta in &mut geo.targets {
            delta.resize(count * 3, 0.);
        }
        Ok(geo)
    }
}

fn attr(data: R, name: &str, kind: &str, domain: &str) -> Result<R> {
    let attrs = data.ptr("attributes")?;
    if let Some(attr) = attrs.named(name)? {
        return attr.ptr("data");
    }
    attrs
        .make("new", &[Arg::Str(name), Arg::Str(kind), Arg::Str(domain)])?
        .ptr("data")
}
fn layer_name(base: &str, i: usize) -> String {
    if i == 0 {
        base.into()
    } else {
        format!("{base}.{i:03}")
    }
}
#[allow(clippy::too_many_arguments)]
pub(super) fn populate(
    engine: &BlenderEngine,
    input: &Input,
    mesh: &Value,
    ob: R,
    data: R,
    materials: &[R],
    skin: Option<&Skeleton>,
    points: bool,
    options: &Value,
) -> Result<()> {
    let has_variants = input.root["extensions"]["KHR_materials_variants"].is_object();
    let mut geo = Geometry::read(
        input,
        mesh,
        !has_variants && options["import_merge_material_slots"] != false,
    )?;
    if let Some(skin) = skin {
        let mut matrices = vec![glam::Mat4::ZERO; geo.positions.len() / 3];
        let mut totals = vec![0.; matrices.len()];
        for set in 0..geo.fields.len() {
            let Some(j) = geo.fields.get(&format!("JOINTS_{set}")) else {
                break;
            };
            let w = geo
                .fields
                .get(&format!("WEIGHTS_{set}"))
                .ok_or("missing WEIGHTS")?;
            if j.width != 4
                || w.width != 4
                || j.values.len() != matrices.len() * 4
                || w.values.len() != j.values.len()
            {
                return Err("invalid skin attributes".into());
            }
            for (i, (&joint, &weight)) in j.values.iter().zip(&w.values).enumerate() {
                if weight > 0. {
                    matrices[i / 4] +=
                        *skin.deform.get(joint as usize).ok_or("invalid joint")? * weight;
                    totals[i / 4] += weight;
                }
            }
        }
        for (i, m) in matrices.iter_mut().enumerate() {
            if totals[i] <= 0. {
                continue;
            }
            *m *= 1. / totals[i];
            let p = &mut geo.positions[i * 3..i * 3 + 3];
            p.copy_from_slice(&m.transform_point3(glam::Vec3::from_slice(p)).to_array());
            if let Some(n) = geo.fields.get_mut("NORMAL")
                && let Some(row) = n.values.get_mut(i * 3..i * 3 + 3)
            {
                row.copy_from_slice(
                    &m.transform_vector3(glam::Vec3::from_slice(row))
                        .normalize_or_zero()
                        .to_array(),
                );
            }
            for target in &mut geo.targets {
                if let Some(row) = target.get_mut(i * 3..i * 3 + 3) {
                    row.copy_from_slice(
                        &m.transform_vector3(glam::Vec3::from_slice(row)).to_array(),
                    );
                }
            }
        }
    }
    if has_variants {
        super::super::variants::import(&input.root, mesh, data, materials)?;
    }
    extras(data, &mesh["extras"])?;
    let count = geo.positions.len() / 3;
    if count == 0 {
        return Ok(());
    }
    if points {
        data.exec("resize", &[Arg::Num(count as f64)])?;
        attr(data, "position", "FLOAT_VECTOR", "POINT")?.put("vector", &mut geo.positions)?;
        return point_fields(&mut geo, data);
    }
    // Author the same topology as Blender's importer, including loose
    // edges. Set each domain's storage before asking Blender to build edges.
    data.ptr("vertices")?
        .exec("add", &[Arg::Num(count as f64)])?;
    attr(data, "position", "FLOAT_VECTOR", "POINT")?.put("vector", &mut geo.positions)?;
    if !geo.corners.is_empty() {
        data.ptr("loops")?
            .exec("add", &[Arg::Num(geo.corners.len() as f64)])?;
        attr(data, ".corner_vert", "INT", "CORNER")?.put_ints("value", &mut geo.corners)?;
    }
    if !geo.edges.is_empty() {
        data.ptr("edges")?
            .exec("add", &[Arg::Num((geo.edges.len() / 2) as f64)])?;
        attr(data, ".edge_verts", "INT32_2D", "EDGE")?.put_ints("value", &mut geo.edges)?;
    }
    if !geo.corners.is_empty() {
        let faces = geo.corners.len() / 3;
        data.ptr("polygons")?
            .exec("add", &[Arg::Num(faces as f64)])?;
        let mut starts = (0..faces).map(|n| (n * 3) as i32).collect::<Vec<_>>();
        data.ptr("polygons")?.put_ints("loop_start", &mut starts)?;
    }
    let vertex_color = if geo.slots.contains(&None) && geo.fields.contains_key("COLOR_0") {
        Some(super::materials::vertex_color()?)
    } else {
        None
    };
    let has_material = vertex_color.is_some() || geo.slots.iter().any(Option::is_some);
    if has_material {
        for slot in &geo.slots {
            let arg = match slot {
                Some(i) => Arg::Ptr(*materials.get(*i).ok_or("material index out of range")?),
                None => vertex_color.map(Arg::Ptr).unwrap_or(Arg::Null),
            };
            data.ptr("materials")?.exec("append", &[arg])?;
        }
        if !geo.material.is_empty() {
            attr(data, "material_index", "INT", "FACE")?.put_ints("value", &mut geo.material)?;
        }
    }
    for i in 0..8 {
        if let Some(uv) = geo.fields.get(&format!("TEXCOORD_{i}"))
            && !geo.corners.is_empty()
        {
            let mut values = geo
                .corners
                .iter()
                .flat_map(|&v| {
                    let u = v as usize * 2;
                    [uv.values[u], 1. - uv.values[u + 1]]
                })
                .collect::<Vec<_>>();
            let layer = data
                .ptr("uv_layers")?
                .make("new", &[Arg::Str(&layer_name("UVMap", i))])?;
            layer.ptr("uv")?.put("vector", &mut values)?;
        }
        if let Some(layer) = geo.fields.get(&format!("COLOR_{i}")) {
            let domain = if geo.corners.is_empty() {
                "POINT"
            } else {
                "CORNER"
            };
            let mut values = if domain == "POINT" {
                layer.values.clone()
            } else {
                geo.corners
                    .iter()
                    .flat_map(|&v| {
                        layer.values[4 * v as usize..4 * v as usize + 4]
                            .iter()
                            .copied()
                    })
                    .collect()
            };
            attr(data, &layer_name("Color", i), "BYTE_COLOR", domain)?.put("color", &mut values)?;
        }
    }
    for (name, field) in geo.fields.iter_mut().filter(|(k, _)| k.starts_with('_')) {
        let (kind, key) = match field.width {
            1 => ("FLOAT", "value"),
            2 => ("FLOAT2", "vector"),
            3 => ("FLOAT_VECTOR", "vector"),
            _ => ("FLOAT_COLOR", "color"),
        };
        attr(data, name, kind, "POINT")?.put(key, &mut field.values)?;
    }
    if !geo.targets.is_empty() {
        ob.make("shape_key_add", &[Arg::Str("Basis"), Arg::Bool(false)])?;
        data.ptr("shape_keys")?
            .write("name", Arg::Str(&data.string("name")?))?;
        for (i, delta) in geo.targets.iter_mut().enumerate() {
            let name = mesh["extras"]["targetNames"][i]
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("target_{i}"));
            let key = ob.make("shape_key_add", &[Arg::Str(&name), Arg::Bool(false)])?;
            for (v, p) in delta.iter_mut().zip(&geo.positions) {
                *v += p;
            }
            key.ptr("points")?.put("co", delta)?;
            let weight = mesh["weights"][i].as_f64().unwrap_or(0.);
            key.write("value", Arg::Num(weight))?;
        }
    }
    if !geo.corners.is_empty() {
        let polygons = data.ptr("polygon_normals")?.floats("vector", 3)?;
        let normals = geo.fields.get("NORMAL");
        let mut sharp = Vec::with_capacity(geo.corners.len() / 3);
        for (face, tri) in geo.corners.as_chunks::<3>().0.iter().enumerate() {
            let flat = if options["import_shading"] == "FLAT" {
                true
            } else if let Some(normals) = normals {
                options["import_shading"] != "SMOOTH"
                    && tri.iter().all(|&i| {
                        let start = i as usize * 3;
                        let n = glam::Vec3::from_slice(&normals.values[start..]);
                        n.dot(glam::Vec3::from_slice(&polygons[face * 3..])) > 0.9999999
                    })
            } else {
                true
            };
            sharp.push(u8::from(flat));
        }
        let values = attr(data, "sharp_face", "BOOLEAN", "FACE")?;
        let len = sharp.len() as u32;
        blender_sys::rna::foreach(values.0, "value", true, &mut sharp, 3, len)
            .map_err(|e| e.message)?;
    }
    data.exec(
        "update",
        &[Arg::Bool(true), Arg::Bool(!geo.edges.is_empty())],
    )?;
    data.invoke("validate")?;
    if let Some(n) = geo.fields.get("NORMAL")
        && !geo.corners.is_empty()
    {
        data.exec(
            "normals_split_custom_set_from_vertices",
            &[Arg::Array(&n.values)],
        )?;
    }
    if let Some(skin) = skin {
        let name = ob.string("name")?;
        let mut groups = vec![(Vec::new(), Vec::new()); skin.names.len()];
        for b in &skin.names {
            ob.ptr("vertex_groups")?.make("new", &[Arg::Str(b)])?;
        }
        for set in 0..geo.fields.len() {
            let Some(j) = geo.fields.get(&format!("JOINTS_{set}")) else {
                break;
            };
            let w = geo
                .fields
                .get(&format!("WEIGHTS_{set}"))
                .ok_or("missing WEIGHTS")?;
            for (i, (&joint, &weight)) in j.values.iter().zip(&w.values).enumerate() {
                if weight <= 0. {
                    continue;
                }
                let (indices, weights) = groups.get_mut(joint as usize).ok_or("invalid JOINTS")?;
                indices.push((i / 4) as i32);
                weights.push(weight);
            }
        }
        for (b, (indices, weights)) in skin.names.iter().zip(groups) {
            if !indices.is_empty() {
                engine
                    .vertex_group_assign(&name, b, &indices, &weights, 0)
                    .map_err(|e| e.message)?;
            }
        }
    }
    Ok(())
}

const GS: &str = "KHR_gaussian_splatting:";
fn point_fields(geo: &mut Geometry, data: R) -> Result<()> {
    if !geo.fields.contains_key(&format!("{GS}OPACITY")) {
        attr(data, "glTF_primitive_index", "INT", "POINT")?
            .put_ints("value", &mut geo.primitive)?;
    } else {
        let opacity = geo.fields.remove(&format!("{GS}OPACITY")).unwrap();
        let base = geo
            .fields
            .remove(&format!("{GS}SH_DEGREE_0_COEF_0"))
            .ok_or("missing splat radiance")?;
        if base.width != 3 || opacity.width != 1 {
            return Err("invalid splat radiance".into());
        }
        let mut rgba = base
            .values
            .as_chunks::<3>()
            .0
            .iter()
            .zip(opacity.values)
            .flat_map(|(c, a)| [c[0], c[1], c[2], a])
            .collect::<Vec<_>>();
        attr(data, "radiance:base", "FLOAT4", "POINT")?.put("vector", &mut rgba)?;
        let mut index = 0;
        for degree in 1..=3 {
            let mut coefficients = Vec::new();
            for i in 0..=2 * degree {
                let Some(field) = geo
                    .fields
                    .remove(&format!("{GS}SH_DEGREE_{degree}_COEF_{i}"))
                else {
                    break;
                };
                if field.width != 3 {
                    return Err("invalid SH coefficient".into());
                }
                coefficients.push(field.values);
            }
            if coefficients.is_empty() {
                break;
            }
            if coefficients.len() != 2 * degree + 1 {
                return Err("incomplete SH degree".into());
            }
            for i in 0..geo.positions.len() {
                let mut c = [0.; 7];
                for (j, field) in coefficients.iter().enumerate() {
                    c[j] = field[i];
                }
                let [a, b, d, e, f, h, k] = c;
                let r = 3f32.sqrt() * 0.5;
                let (u, v, w) = (6f32.sqrt() / 4., 10f32.sqrt() / 4., 15f32.sqrt() / 4.);
                let rotated = match degree {
                    1 => [b, -a, d, 0., 0., 0., 0.],
                    2 => [e, -b, -0.5 * d - r * f, -a, -r * d + 0.5 * f, 0., 0.],
                    _ => [
                        -v * e + u * h,
                        -b,
                        -u * e - v * h,
                        u * d + v * a,
                        -0.25 * f - w * k,
                        v * d - u * a,
                        -w * f + 0.25 * k,
                    ],
                };
                for (j, field) in coefficients.iter_mut().enumerate() {
                    field[i] = rotated[j];
                }
            }
            for mut field in coefficients {
                attr(
                    data,
                    &format!("radiance:sh_{index}"),
                    "FLOAT_VECTOR",
                    "POINT",
                )?
                .put("vector", &mut field)?;
                index += 1;
            }
        }
    }
    for (key, field) in &mut geo.fields {
        let (name, kind, property) = match key.as_str() {
            "KHR_gaussian_splatting:ROTATION" if field.width == 4 => {
                for v in field.values.as_chunks_mut::<4>().0 {
                    *v = rotation(v);
                }
                ("rotation", "QUATERNION", "value")
            }
            "KHR_gaussian_splatting:SCALE" if field.width == 3 => {
                for v in field.values.as_chunks_mut::<3>().0 {
                    v.swap(1, 2);
                }
                ("scale", "FLOAT_VECTOR", "vector")
            }
            "_RADIUS" if field.width == 1 => ("radius", "FLOAT", "value"),
            _ if key.starts_with('_') => match field.width {
                1 => (key.as_str(), "FLOAT", "value"),
                2 => (key.as_str(), "FLOAT2", "vector"),
                3 => (key.as_str(), "FLOAT_VECTOR", "vector"),
                _ => (key.as_str(), "FLOAT4", "vector"),
            },
            _ => continue,
        };
        attr(data, name, kind, "POINT")?.put(property, &mut field.values)?;
    }
    Ok(())
}
