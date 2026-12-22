//! `bulk.*`: mesh and vertex-group columns as typed arrays, without JSON or per-element calls.
//! Each call's argument is checked before the document is touched, and what a read returns is
//! the program's own copy.

use super::rna::{command_thrown, not_serving, shim_command_error};
use super::scope::{Run, with_run};
use ba_core::dom::{
    BA_ERR_NOT_FOUND, Handle, Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues,
};
use ba_protocol::{CommandError, ErrorCode};
use psychoscript::{HostFunction, HostValue, TypedArray, TypedKind};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::time::Instant;

type Call<T> = Result<T, CommandError>;

fn invalid(name: &str, message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message)
        .with_hint(format!("Run ba describe {name} --full for its arguments."))
}

/// The call's one argument: an object holding only the keys the function takes.
fn argument<'v>(name: &str, args: &'v [HostValue], keys: &[&str]) -> Call<&'v HostValue> {
    let Some(arg @ HostValue::Object(fields)) = args.first() else {
        return Err(invalid(
            name,
            format!("{name}({{...}}) takes one object argument"),
        ));
    };
    for (key, _) in fields {
        let key = key.to_string_lossy();
        if !keys.contains(&key.as_ref()) {
            return Err(invalid(
                name,
                format!(
                    "unexpected argument '{key}'; parameters: {}",
                    keys.join(", ")
                ),
            ));
        }
    }
    Ok(arg)
}

fn object_name(name: &str, arg: &HostValue) -> Call<String> {
    match arg.get("object") {
        Some(HostValue::String(s)) if s != "" => Ok(s.to_string_lossy().into_owned()),
        _ => Err(invalid(name, "object: expected a mesh object name")),
    }
}

fn floats(name: &str, key: &str, value: Option<&HostValue>) -> Call<Vec<f32>> {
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
        _ => Err(invalid(name, format!("{key}: expected a Float32Array"))),
    }
}

/// Int32 and Uint32 hold the same bytes in the valid index range; the signed checks that follow
/// refuse the whole unsigned upper half.
fn ints(name: &str, key: &str, value: Option<&HostValue>) -> Call<Vec<i32>> {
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
        _ => Err(invalid(
            name,
            format!("{key}: expected an Int32Array or Uint32Array"),
        )),
    }
}

fn present(value: Option<&HostValue>) -> bool {
    !matches!(value, None | Some(HostValue::Undefined | HostValue::Null))
}

fn string_or(name: &str, arg: &HostValue, key: &str, default: &str) -> Call<String> {
    match arg.get(key) {
        None | Some(HostValue::Undefined) => Ok(default.to_owned()),
        Some(HostValue::String(s)) if s != "" => Ok(s.to_string_lossy().into_owned()),
        _ => Err(invalid(name, format!("{key}: expected a non-empty string"))),
    }
}

fn f32_array(values: &[f32]) -> HostValue {
    HostValue::TypedArray(TypedArray::from_f32(values))
}

fn i32_array(values: &[i32]) -> HostValue {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    HostValue::TypedArray(TypedArray::new(TypedKind::I32, bytes).expect("whole elements"))
}

/// The mesh object named `object`.
fn mesh_object(run: &Run<'_>, object: &str) -> Call<Handle> {
    let handle = run.engine.find(Kind::Object, object).map_err(|error| {
        if error.code == BA_ERR_NOT_FOUND {
            CommandError::new(ErrorCode::NotFound, format!("No object named '{object}'"))
        } else {
            shim_command_error(error)
        }
    })?;
    let value = run.engine.value(handle).map_err(shim_command_error)?;
    if value.int("type") != 1 {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            format!("'{object}' is not a mesh object"),
        ));
    }
    Ok(handle)
}

fn mesh_upload(run: &mut Run<'_>, args: &[HostValue]) -> Call<HostValue> {
    const NAME: &str = "bulk.mesh_upload";
    let arg = argument(
        NAME,
        args,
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
    let object = object_name(NAME, arg)?;
    let positions = floats(NAME, "positions", arg.get("positions"))?;
    let face_vertices = ints(NAME, "face_vertices", arg.get("face_vertices"))?;
    let face_sizes = ints(NAME, "face_sizes", arg.get("face_sizes"))?;
    let smooth = matches!(arg.get("smooth"), Some(HostValue::Bool(true)));
    let bad = |message: &str| invalid(NAME, message);
    if !positions.len().is_multiple_of(3) {
        return Err(bad("positions length must be a multiple of 3"));
    }
    if positions.iter().any(|v| !v.is_finite()) {
        return Err(bad("positions must be finite"));
    }
    let corners: i64 = face_sizes.iter().map(|size| i64::from(*size)).sum();
    if face_sizes.iter().any(|size| *size < 3) || corners != face_vertices.len() as i64 {
        return Err(bad(
            "face_sizes must be at least 3 each and sum to face_vertices' length",
        ));
    }
    let vertices = (positions.len() / 3) as i64;
    if face_vertices
        .iter()
        .any(|index| i64::from(*index) >= vertices || *index < 0)
    {
        return Err(bad("face_vertices holds an index outside positions"));
    }
    let material_indices = present(arg.get("material_indices"))
        .then(|| ints(NAME, "material_indices", arg.get("material_indices")))
        .transpose()?;
    if let Some(indices) = &material_indices {
        if indices.len() != face_sizes.len() {
            return Err(bad("material_indices requires one index per face"));
        }
        if indices.iter().any(|index| *index < 0) {
            return Err(bad("material_indices must be non-negative"));
        }
    }
    let uvs = present(arg.get("uvs"))
        .then(|| floats(NAME, "uvs", arg.get("uvs")))
        .transpose()?;
    let uv_name = string_or(NAME, arg, "uv_name", "UVMap")?;
    if let Some(uvs) = &uvs {
        if uvs.len() != 2 * face_vertices.len() {
            return Err(bad("uvs requires two floats per face corner"));
        }
        if uvs.iter().any(|v| !v.is_finite()) {
            return Err(bad("uvs must be finite"));
        }
    }
    let colors = present(arg.get("colors"))
        .then(|| floats(NAME, "colors", arg.get("colors")))
        .transpose()?;
    let color_name = string_or(NAME, arg, "color_name", "Color")?;
    let color_domain = string_or(NAME, arg, "color_domain", "CORNER")?;
    if !matches!(color_domain.as_str(), "CORNER" | "POINT") {
        return Err(bad("color_domain is CORNER or POINT"));
    }
    if let Some(colors) = &colors {
        let count = if color_domain == "POINT" {
            positions.len() / 3
        } else {
            face_vertices.len()
        };
        if colors.len() != 4 * count {
            return Err(bad(
                "colors requires four floats per vertex (POINT) or face corner (CORNER)",
            ));
        }
        if colors.iter().any(|v| !v.is_finite()) {
            return Err(bad("colors must be finite"));
        }
        if uvs.is_some() && color_name == uv_name {
            return Err(bad("uv_name and color_name must differ"));
        }
    }
    // Topology cannot be written into linked or overridden data: a reopen would silently
    // replace it with the library's.
    if let Ok(existing) = run.engine.find(Kind::Object, &object) {
        let value = run.engine.value(existing).map_err(shim_command_error)?;
        let foreign =
            |id: ba_blend::Value<'_>| id.ptr("id.lib") != 0 || id.ptr("id.override_library") != 0;
        if foreign(value) || value.follow("data").is_some_and(foreign) {
            return Err(bad(
                "the mesh is linked or overridden; make a local copy before uploading vertices",
            ));
        }
    }
    run.touched = true;
    let engine = &mut *run.engine;
    engine
        .transaction(|engine| {
            engine.mesh_upload(&object, &positions, &face_vertices, &face_sizes, smooth)?;
            let handle = engine.find(Kind::Object, &object)?;
            if let Some(indices) = &material_indices {
                engine.foreach_set_ints(handle, "polygons", "material_index", indices)?;
            }
            if let Some(uvs) = &uvs {
                engine.foreach_set_floats(handle, &format!("uv_layers.{uv_name}"), "uv", uvs)?;
            }
            if let Some(colors) = &colors {
                use ba_blend::mesh::MeshDomain;
                let existing = engine.mesh_read(handle)?;
                // A colour attribute of the name takes the column; without one it is made.
                // Any other attribute of the name is not a place for colours.
                match existing.colors.iter().find(|c| c.name == color_name) {
                    Some(attribute) => {
                        if !matches!(
                            (&attribute.domain, color_domain.as_str()),
                            (MeshDomain::Point, "POINT") | (MeshDomain::Corner, "CORNER")
                        ) {
                            return Err(ba_core::dom::ShimError::value(format!(
                                "colors: the color attribute '{color_name}' is not on the {color_domain} domain"
                            )));
                        }
                        engine.foreach_set_floats(
                            handle,
                            &format!("color_attributes.{color_name}"),
                            "color",
                            colors,
                        )?;
                    }
                    None => {
                        if engine
                            .mesh_attributes(handle)?
                            .iter()
                            .any(|attribute| attribute.name == color_name)
                        {
                            return Err(ba_core::dom::ShimError::value(format!(
                                "colors: the mesh's attribute '{color_name}' is not a color attribute; pass another color_name"
                            )));
                        }
                        let domain = match color_domain.as_str() {
                            "POINT" => MeshAttributeDomain::Point,
                            _ => MeshAttributeDomain::Corner,
                        };
                        engine.mesh_attribute_set(
                            handle,
                            &color_name,
                            domain,
                            MeshAttributeType::FloatColor,
                            MeshAttributeValues::Floats(colors),
                        )?;
                    }
                }
            }
            Ok(())
        })
        .map_err(|error| invalid(NAME, error.message))?;
    Ok(HostValue::from_json(&json!({
        "object": object,
        "vertices": vertices,
        "polygons": face_sizes.len(),
    })))
}

fn mesh_read(run: &mut Run<'_>, args: &[HostValue]) -> Call<HostValue> {
    const NAME: &str = "bulk.mesh_read";
    let arg = argument(NAME, args, &["object", "evaluated", "normals"])?;
    let object = object_name(NAME, arg)?;
    let enabled = |key| !matches!(arg.get(key), Some(HostValue::Bool(false)));
    let (evaluated, normals) = (enabled("evaluated"), enabled("normals"));
    let handle = mesh_object(run, &object)?;
    let failed = |error: ba_core::dom::ShimError| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Reading mesh '{object}': {}", error.message),
        )
    };
    // Without modifiers the evaluated mesh is the base mesh, polygons and all; with them it is
    // what the document's evaluation produced, as triangles.
    let shaped = {
        let value = run.engine.value(handle).map_err(failed)?;
        value
            .follow("data")
            .is_some_and(|mesh| mesh.ptr("key") != 0)
    };
    // An object in no scene is not evaluated: its mesh is what it holds.
    let in_scene = run
        .engine
        .active_scene()
        .and_then(|scene| run.engine.collection_items(scene, "objects"))
        .is_ok_and(|objects| objects.contains(&handle));
    let modified = evaluated
        && in_scene
        && (shaped || !run.engine.modifiers(handle).map_err(failed)?.is_empty());
    let mut fields: Vec<(psychoscript::HostString, HostValue)> = Vec::new();
    if modified {
        run.engine.depsgraph_update().map_err(failed)?;
        let base = run.engine.mesh_read(handle).ok();
        let has_quad_source = base
            .as_ref()
            .is_some_and(|b| b.face_offsets.windows(2).any(|w| w[1] - w[0] == 4))
            || run
                .engine
                .modifiers(handle)
                .ok()
                .into_iter()
                .flatten()
                .any(|m| {
                    run.engine.modifier_kind(m).is_ok_and(|k| {
                        matches!(
                            k,
                            "SUBSURF" | "NODES" | "SOLIDIFY" | "BEVEL" | "MULTIRES" | "SKIN"
                        )
                    })
                });
        let has_geonodes = run
            .engine
            .modifiers(handle)
            .ok()
            .into_iter()
            .flatten()
            .any(|m| run.engine.modifier_kind(m).ok() == Some("NODES"));
        let shown = std::slice::from_ref(&object);
        let mesh = crate::native_core_ops::mesh::evaluate::with_viewport_stacks(
            run.engine,
            shown,
            |eng| {
                eng.evaluated_mesh_named(&object)
                    .map_err(shim_command_error)
            },
        )?;
        let has_uvs = !mesh.uvs.is_empty() && mesh.uvs.len() == 3 * mesh.triangles.len();
        let mut corners = Vec::with_capacity(mesh.triangles.len() * 3);
        let mut face_sizes = Vec::with_capacity(mesh.triangles.len());
        let mut materials = Vec::with_capacity(mesh.triangles.len());
        let mut poly_uvs = Vec::with_capacity(if has_uvs { mesh.uvs.len() } else { 0 });
        let tri_normal = |t: [u32; 3]| -> Option<Vec3> {
            let a = *mesh.positions.get(t[0] as usize)?;
            let b = *mesh.positions.get(t[1] as usize)?;
            let c = *mesh.positions.get(t[2] as usize)?;
            let ab = sub(b, a);
            let ac = sub(c, a);
            let n = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let len = dot(n, n).sqrt();
            (len > 1e-12 && len.is_finite()).then(|| n.map(|v| v / len))
        };
        let mut i = 0usize;
        while i < mesh.triangles.len() {
            let t0 = mesh.triangles[i];
            let mat0 = mesh.tri_material.get(i).map_or(0, |m| *m as i32);
            #[allow(clippy::type_complexity)]
            let mut merged: Option<([u32; 4], Option<[[f32; 2]; 4]>)> = None;
            if has_quad_source && i + 1 < mesh.triangles.len() {
                let t1 = mesh.triangles[i + 1];
                let mat1 = mesh.tri_material.get(i + 1).map_or(0, |m| *m as i32);
                if mat0 == mat1
                    && mesh.tri_flags.get(i) == mesh.tri_flags.get(i + 1)
                    && let (Some(n0), Some(n1)) = (tri_normal(t0), tri_normal(t1))
                    && dot(n0, n1) >= 0.5
                {
                    'pair: for e0 in 0..3 {
                        let a = t0[e0];
                        let b = t0[(e0 + 1) % 3];
                        let o0 = t0[(e0 + 2) % 3];
                        for e1 in 0..3 {
                            if t1[e1] == b && t1[(e1 + 1) % 3] == a {
                                let o1 = t1[(e1 + 2) % 3];
                                if o1 != o0 && o1 != a && o1 != b {
                                    let uv_ok = if has_uvs {
                                        let u0a = mesh.uvs[i * 3 + e0];
                                        let u0b = mesh.uvs[i * 3 + (e0 + 1) % 3];
                                        let u1b = mesh.uvs[(i + 1) * 3 + e1];
                                        let u1a = mesh.uvs[(i + 1) * 3 + (e1 + 1) % 3];
                                        let close = |p: [f32; 2], q: [f32; 2]| {
                                            (p[0] - q[0]).abs() <= 1e-5
                                                && (p[1] - q[1]).abs() <= 1e-5
                                        };
                                        close(u0a, u1a) && close(u0b, u1b)
                                    } else {
                                        true
                                    };
                                    if uv_ok {
                                        let quad = match e0 {
                                            2 => [t0[0], t0[1], t0[2], o1],
                                            1 => [t0[0], t0[1], o1, t0[2]],
                                            _ => [t0[0], o1, t0[1], t0[2]],
                                        };
                                        let quv = has_uvs.then(|| {
                                            let u0 = [
                                                mesh.uvs[i * 3],
                                                mesh.uvs[i * 3 + 1],
                                                mesh.uvs[i * 3 + 2],
                                            ];
                                            let uo1 = mesh.uvs[(i + 1) * 3 + (e1 + 2) % 3];
                                            match e0 {
                                                2 => [u0[0], u0[1], u0[2], uo1],
                                                1 => [u0[0], u0[1], uo1, u0[2]],
                                                _ => [u0[0], uo1, u0[1], u0[2]],
                                            }
                                        });
                                        merged = Some((quad, quv));
                                        break 'pair;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some((quad, quv)) = merged {
                corners.extend(quad.into_iter().map(|v| v as i32));
                face_sizes.push(4);
                materials.push(mat0);
                if let Some(quv) = quv {
                    poly_uvs.extend_from_slice(&quv);
                }
                i += 2;
            } else {
                corners.extend(t0.into_iter().map(|v| v as i32));
                face_sizes.push(3);
                materials.push(mat0);
                if has_uvs {
                    poly_uvs.extend_from_slice(&mesh.uvs[i * 3..i * 3 + 3]);
                }
                i += 1;
            }
        }
        let flat: Vec<f32> = mesh.positions.iter().flatten().copied().collect();
        fields.push(("positions".into(), f32_array(&flat)));
        fields.push(("face_vertices".into(), i32_array(&corners)));
        fields.push(("face_sizes".into(), i32_array(&face_sizes)));
        fields.push(("material_indices".into(), i32_array(&materials)));
        if normals {
            let per_vertex: Vec<Vec3> = if mesh.corner_normals {
                let mut sums = vec![[0f32; 3]; mesh.positions.len()];
                for (corner, vertex) in mesh.triangles.iter().flatten().enumerate() {
                    if let (Some(normal), Some(sum)) =
                        (mesh.normals.get(corner), sums.get_mut(*vertex as usize))
                    {
                        for axis in 0..3 {
                            sum[axis] += normal[axis];
                        }
                    }
                }
                sums.into_iter()
                    .map(|sum| {
                        let length = dot(sum, sum).sqrt();
                        if length > 0. {
                            sum.map(|v| v / length)
                        } else {
                            sum
                        }
                    })
                    .collect()
            } else {
                mesh.normals.clone()
            };
            if per_vertex.len() == mesh.positions.len() {
                let flat: Vec<f32> = per_vertex.iter().flatten().copied().collect();
                fields.push(("normals".into(), f32_array(&flat)));
            }
        }
        if has_uvs && poly_uvs.len() == corners.len() {
            let uv_name = base
                .as_ref()
                .filter(|_| !has_geonodes)
                .and_then(|b| {
                    b.uv_maps
                        .iter()
                        .find(|l| std::sync::Arc::ptr_eq(&l.values, &b.uvs) || *l.values == *b.uvs)
                        .or_else(|| b.uv_maps.first())
                })
                .map_or("UVMap", |l| l.name.as_str());
            fields.push(("uv_name".into(), HostValue::from(uv_name)));
            let flat: Vec<f32> = poly_uvs.iter().flatten().copied().collect();
            fields.push(("uvs".into(), f32_array(&flat)));
        }
        if !has_geonodes
            && let Some(base) = &base
            && let Some(color) = base.colors.first()
        {
            use ba_blend::mesh::MeshDomain;
            match color.domain {
                MeshDomain::Point if color.values.len() == mesh.positions.len() => {
                    fields.push(("color_name".into(), HostValue::from(color.name.as_str())));
                    fields.push(("color_domain".into(), HostValue::from("POINT")));
                    let flat: Vec<f32> = color.values.iter().flatten().copied().collect();
                    fields.push(("colors".into(), f32_array(&flat)));
                }
                MeshDomain::Corner if color.values.len() == base.corner_verts.len() => {
                    let mut cur_offsets = base.face_offsets.clone();
                    let mut cur_colors: Vec<[f32; 4]> = color.values.to_vec();
                    while cur_colors.len() < corners.len()
                        && cur_colors.len().saturating_mul(4) <= corners.len()
                        && cur_offsets.len() >= 2
                    {
                        let mut next_offsets = Vec::with_capacity((cur_offsets.len() - 1) * 4 + 1);
                        let mut next_colors = Vec::with_capacity(cur_colors.len() * 4);
                        next_offsets.push(0);
                        for w in cur_offsets.windows(2) {
                            let s = w[0] as usize;
                            let e = w[1] as usize;
                            let k = e - s;
                            if k < 3 {
                                break;
                            }
                            let mut center = [0.0_f32; 4];
                            for c in &cur_colors[s..e] {
                                for ch in 0..4 {
                                    center[ch] += c[ch] / k as f32;
                                }
                            }
                            for idx in 0..k {
                                let ci = cur_colors[s + idx];
                                let cnext = cur_colors[s + (idx + 1) % k];
                                let cprev = cur_colors[s + (idx + k - 1) % k];
                                let mid_next =
                                    std::array::from_fn(|ch| 0.5 * (ci[ch] + cnext[ch]));
                                let mid_prev =
                                    std::array::from_fn(|ch| 0.5 * (ci[ch] + cprev[ch]));
                                next_colors.extend([ci, mid_next, center, mid_prev]);
                                next_offsets.push(next_colors.len() as i32);
                            }
                        }
                        if next_colors.is_empty() {
                            break;
                        }
                        cur_colors = next_colors;
                        cur_offsets = next_offsets;
                    }
                    if cur_colors.len() == corners.len() {
                        fields.push(("color_name".into(), HostValue::from(color.name.as_str())));
                        fields.push(("color_domain".into(), HostValue::from("CORNER")));
                        let flat: Vec<f32> = cur_colors.iter().flatten().copied().collect();
                        fields.push(("colors".into(), f32_array(&flat)));
                    }
                }
                _ => {}
            }
        }
        return Ok(HostValue::Object(fields));
    }
    let mesh = run.engine.mesh_read(handle).map_err(failed)?;
    let flat: Vec<f32> = mesh.positions.iter().flatten().copied().collect();
    fields.push(("positions".into(), f32_array(&flat)));
    fields.push(("face_vertices".into(), i32_array(&mesh.corner_verts)));
    let sizes: Vec<i32> = mesh.face_offsets.windows(2).map(|w| w[1] - w[0]).collect();
    fields.push(("face_sizes".into(), i32_array(&sizes)));
    // As stored: the extracted mesh clamps an index to the slots the mesh has.
    let mut materials = if sizes.is_empty() {
        Vec::new()
    } else {
        run.engine
            .foreach_get_ints(handle, "polygons", "material_index", 1)
            .map_err(failed)?
    };
    materials.resize(sizes.len(), 0);
    fields.push(("material_indices".into(), i32_array(&materials)));
    if normals && mesh.normals.len() == mesh.positions.len() {
        let flat: Vec<f32> = mesh.normals.iter().flatten().copied().collect();
        fields.push(("normals".into(), f32_array(&flat)));
    }
    if !mesh.uvs.is_empty() && mesh.uvs.len() == mesh.corner_verts.len() {
        let name = mesh
            .uv_maps
            .iter()
            .find(|layer| {
                std::sync::Arc::ptr_eq(&layer.values, &mesh.uvs) || *layer.values == *mesh.uvs
            })
            .map_or("UVMap", |layer| layer.name.as_str());
        fields.push(("uv_name".into(), HostValue::from(name)));
        let flat: Vec<f32> = mesh.uvs.iter().flatten().copied().collect();
        fields.push(("uvs".into(), f32_array(&flat)));
    }
    if let Some(color) = mesh.colors.first() {
        use ba_blend::mesh::MeshDomain;
        let domain = match color.domain {
            MeshDomain::Point if color.values.len() == mesh.positions.len() => Some("POINT"),
            MeshDomain::Corner if color.values.len() == mesh.corner_verts.len() => Some("CORNER"),
            _ => None,
        };
        if let Some(domain) = domain {
            fields.push(("color_name".into(), HostValue::from(color.name.as_str())));
            fields.push(("color_domain".into(), HostValue::from(domain)));
            let flat: Vec<f32> = color.values.iter().flatten().copied().collect();
            fields.push(("colors".into(), f32_array(&flat)));
        }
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

/// The squared distance from `p` to the triangle `abc` (Ericson, Real-Time Collision Detection).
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
            [
                from[0] + edge[0] * t,
                from[1] + edge[1] * t,
                from[2] + edge[2] * t,
            ]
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
        [
            a[0] + ab[0] * v + ac[0] * w,
            a[1] + ab[1] * v + ac[1] * w,
            a[2] + ab[2] * v + ac[2] * w,
        ]
    };
    let d = sub(p, closest);
    dot(d, d)
}

/// Whether every edge is shared by exactly two triangles that run it in opposite directions.
fn closed_manifold(triangles: &[[u32; 3]]) -> bool {
    let mut edges = std::collections::HashMap::<(u32, u32), (i32, u32)>::new();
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

/// The solid angle the triangle `abc` subtends at `p`, signed by its winding (Van Oosterom and
/// Strackee). Summed over a closed surface and divided by 4 pi it is the winding number of `p`:
/// 1 inside, 0 outside, with no ray to graze an edge.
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

fn mesh_distance(run: &mut Run<'_>, args: &[HostValue]) -> Call<HostValue> {
    const NAME: &str = "bulk.mesh_distance";
    let arg = argument(NAME, args, &["object", "positions"])?;
    let object = object_name(NAME, arg)?;
    let positions = floats(NAME, "positions", arg.get("positions"))?;
    let (points, remainder) = positions.as_chunks::<3>();
    if !remainder.is_empty() || positions.iter().any(|v| !v.is_finite()) {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "positions must contain finite XYZ triples",
        ));
    }
    mesh_object(run, &object)?;
    let failed = |error: ba_core::dom::ShimError| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Reading mesh '{object}': {}", error.message),
        )
    };
    run.engine.depsgraph_update().map_err(failed)?;
    let mesh = run.engine.evaluated_mesh_named(&object).map_err(failed)?;
    if mesh.triangles.is_empty() {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            format!("'{object}' has no triangle to measure against"),
        ));
    }
    // The evaluated positions are local; the points are the world's.
    let m = mesh.transform;
    let world: Vec<Vec3> = mesh
        .positions
        .iter()
        .map(|p| {
            [
                m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
                m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
                m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
            ]
        })
        .collect();
    let corners = |triangle: &[u32; 3]| triangle.map(|v| world[v as usize]);
    // Metres: the scene's unit scale times its own units.
    let scale = run
        .engine
        .active_scene()
        .and_then(|scene| run.engine.value(scene))
        .ok()
        .filter(|scene| scene.field("unit.scale_length").is_some())
        // A scene with no unit system measures in its own units.
        .filter(|scene| scene.field("unit.system").is_none() || scene.int("unit.system") != 0)
        .map(|scene| scene.float("unit.scale_length"))
        .filter(|scale| scale.is_finite() && *scale > 0.)
        .unwrap_or(1.);
    // Vertices split at seams share a position: weld them to test for a closed surface. Only
    // inside one is a distance negative.
    let mut ids = std::collections::HashMap::<[u32; 3], u32>::new();
    let welded: Vec<[u32; 3]> = mesh
        .triangles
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
    // About a million triangle tests between two looks at the run's clock.
    let batch_size = (1_000_000 / mesh.triangles.len()).clamp(1, 1024);
    let mut distances = Vec::with_capacity(points.len());
    // In batches, so a cancel or a spent budget ends a long measurement between two of them.
    for batch in points.chunks(batch_size) {
        if run.cancelled() {
            return Err(CommandError::new(
                ErrorCode::JobCancelled,
                "script.run cancelled",
            ));
        }
        distances.par_extend(batch.par_iter().map(|point| {
            let mut nearest = f32::INFINITY;
            let mut angle = 0f64;
            for triangle in &mesh.triangles {
                let corners = corners(triangle);
                nearest = nearest.min(triangle_distance_squared(*point, corners));
                angle += solid_angle(*point, corners);
            }
            let nearest = nearest.sqrt() * scale;
            // Inside a consistently wound closed surface the winding number is a whole
            // number of turns; on an open one it is a fraction and the distance is unsigned.
            let winding = angle / (4. * std::f64::consts::PI);
            if closed && winding.abs() > 0.5 && nearest > 0. {
                -nearest
            } else {
                nearest
            }
        }));
    }
    Ok(HostValue::object([("distances", f32_array(&distances))]))
}

/// A list of names; anything else is refused rather than read as no names.
fn string_list(name: &str, key: &str, value: Option<&HostValue>) -> Call<Vec<String>> {
    let bad = || invalid(name, format!("{key}: expected an array of names"));
    match value {
        None | Some(HostValue::Undefined | HostValue::Null) => Ok(Vec::new()),
        Some(HostValue::Array(items)) => items
            .iter()
            .map(|item| match item.as_ref().and_then(HostValue::as_str) {
                Some(text) => Ok(text.to_string()),
                None => Err(bad()),
            })
            .collect(),
        Some(_) => Err(bad()),
    }
}

/// The object's vertex count, and each of its vertex groups with the number of vertices it is
/// assigned to. One group's weights are held at a time.
fn group_listing(run: &Run<'_>, handle: Handle) -> Call<(usize, Vec<(String, usize)>)> {
    let vertices = run
        .engine
        .mesh_read(handle)
        .map_err(shim_command_error)?
        .positions
        .len();
    let mut groups = Vec::new();
    for name in run
        .engine
        .mesh_vertex_group_names(handle)
        .map_err(shim_command_error)?
    {
        let assigned = run
            .engine
            .mesh_vertex_group_weights(handle, &name)
            .map_err(shim_command_error)?
            .iter()
            .filter(|weight| **weight != 0.)
            .count();
        groups.push((name, assigned));
    }
    Ok((vertices, groups))
}

fn vertex_groups(run: &mut Run<'_>, args: &[HostValue]) -> Call<HostValue> {
    const NAME: &str = "bulk.vertex_groups";
    let arg = argument(NAME, args, &["object", "groups", "mode", "remove", "clear"])?;
    let object = object_name(NAME, arg)?;
    let mode_of = |value: Option<&HostValue>| -> Call<Option<i32>> {
        match value {
            None | Some(HostValue::Undefined) => Ok(None),
            Some(HostValue::String(s)) if s == "REPLACE" => Ok(Some(0)),
            Some(HostValue::String(s)) if s == "ADD" => Ok(Some(1)),
            Some(HostValue::String(s)) if s == "SUBTRACT" => Ok(Some(2)),
            _ => Err(invalid(NAME, "mode is REPLACE, ADD or SUBTRACT")),
        }
    };
    let default_mode = mode_of(arg.get("mode"))?.unwrap_or(0);
    let remove = string_list(NAME, "remove", arg.get("remove"))?;
    let clear = match arg.get("clear") {
        None | Some(HostValue::Undefined | HostValue::Null) => false,
        Some(HostValue::Bool(clear)) => *clear,
        Some(_) => return Err(invalid(NAME, "clear: expected true or false")),
    };
    match arg.get("groups") {
        None | Some(HostValue::Undefined | HostValue::Null) => {}
        Some(HostValue::Array(items)) if items.iter().all(Option::is_some) => {}
        Some(_) => {
            return Err(invalid(
                NAME,
                "groups: expected an array of {name, weights | indices, mode}",
            ));
        }
    }
    let handle = mesh_object(run, &object)?;
    let mut writes = Vec::new();
    if let Some(HostValue::Array(items)) = arg.get("groups") {
        for (i, item) in items.iter().flatten().enumerate() {
            let HostValue::Object(fields) = item else {
                return Err(invalid(NAME, format!("groups[{i}]: expected an object")));
            };
            if let Some((key, _)) = fields.iter().find(|(key, _)| {
                !["name", "weights", "indices", "mode"].contains(&key.to_string_lossy().as_ref())
            }) {
                return Err(invalid(
                    NAME,
                    format!(
                        "groups[{i}]: unexpected argument '{}'; parameters: name, weights, indices, mode",
                        key.to_string_lossy()
                    ),
                ));
            }
            let name = match item.get("name") {
                Some(HostValue::String(s)) if s != "" => s.to_string_lossy().into_owned(),
                _ => return Err(invalid(NAME, "Every vertex group needs a name")),
            };
            let indices = if present(item.get("indices")) {
                ints(NAME, &format!("groups[{i}].indices"), item.get("indices"))?
            } else {
                Vec::new()
            };
            let weights = match item.get("weights") {
                Some(HostValue::Number(_)) if indices.is_empty() => {
                    return Err(invalid(
                        NAME,
                        format!(
                            "groups[{i}].weights: one number needs indices (an Int32Array of at least one vertex); without them, a Float32Array of one weight per vertex"
                        ),
                    ));
                }
                Some(HostValue::Number(n)) => vec![*n as f32; indices.len()],
                value => floats(NAME, &format!("groups[{i}].weights"), value)?,
            };
            writes.push((
                name,
                indices,
                weights,
                mode_of(item.get("mode"))?.unwrap_or(default_mode),
            ));
        }
    }
    if clear || !remove.is_empty() || !writes.is_empty() {
        run.touched = true;
        let engine = &mut *run.engine;
        // Every group goes first, then the named ones, then the writes: whole or not at all.
        let mut group = None;
        engine
            .transaction(|engine| {
                if clear {
                    engine.vertex_groups_remove(handle, &[], true)?;
                }
                for name in &remove {
                    group = Some(name);
                    engine.vertex_groups_remove(handle, std::slice::from_ref(name), false)?;
                }
                for (name, indices, weights, mode) in &writes {
                    group = Some(name);
                    engine.vertex_group_assign(handle, name, indices, weights, *mode)?;
                }
                Ok(())
            })
            .map_err(|error| {
                let missing = error.code == BA_ERR_NOT_FOUND;
                let error = shim_command_error(error)
                    .with_details(json!({"object": object, "group": group}));
                match (missing, group) {
                    (true, Some(name)) => CommandError {
                        code: ErrorCode::NotFound,
                        message: format!("'{object}' has no vertex group named '{name}'"),
                        ..error
                    },
                    _ => error,
                }
            })?;
    }
    let (vertices, groups) = group_listing(run, handle)?;
    let listed: Vec<Value> = groups
        .iter()
        .enumerate()
        .map(|(index, (name, assigned))| {
            json!({
                "name": name,
                "index": index,
                "assigned": assigned,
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

fn vertex_group_weights(run: &mut Run<'_>, args: &[HostValue]) -> Call<HostValue> {
    const NAME: &str = "bulk.vertex_group_weights";
    let arg = argument(NAME, args, &["object", "groups"])?;
    let object = object_name(NAME, arg)?;
    let only = match arg.get("groups") {
        groups if present(groups) => Some(string_list(NAME, "groups", groups)?),
        _ => None,
    };
    let handle = mesh_object(run, &object)?;
    let vertices = run
        .engine
        .mesh_read(handle)
        .map_err(shim_command_error)?
        .positions
        .len();
    let present = run
        .engine
        .mesh_vertex_group_names(handle)
        .map_err(shim_command_error)?;
    // Only the groups asked for are read.
    let names = match only {
        None => present,
        Some(names) => {
            if let Some(name) = names.iter().find(|name| !present.contains(name)) {
                return Err(CommandError::new(
                    ErrorCode::NotFound,
                    format!("'{object}' has no vertex group named '{name}'"),
                ));
            }
            names
        }
    };
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        if run.cancelled() {
            return Err(CommandError::new(
                ErrorCode::JobCancelled,
                "script.run cancelled",
            ));
        }
        let weights = run
            .engine
            .mesh_vertex_group_weights(handle, &name)
            .map_err(shim_command_error)?;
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

type Body = fn(&mut Run<'_>, &[HostValue]) -> Call<HostValue>;

/// One bulk function of the program: checked against the run's policy, timed and recorded like
/// a command.
fn function(name: &'static str, body: Body) -> HostValue {
    HostValue::Function(HostFunction::new(move |args, call| {
        let location = call.location().map(super::vm::program_location);
        let outcome = with_run(|run| {
            if run.cancelled() {
                return Err(HostValue::Interrupt);
            }
            let started = Instant::now();
            let result = body(run, &args);
            run.stats.record(name, &result, location, started);
            // A call the run's end cut short is the run's end, not an error to catch.
            if result.is_err() && run.cancelled() {
                return Err(HostValue::Interrupt);
            }
            result.map_err(|error| command_thrown(name, &error))
        });
        outcome.unwrap_or_else(|| Err(not_serving(name)))
    }))
}

/// The `bulk` global (also `ba.bulk`).
pub(super) fn object() -> HostValue {
    HostValue::object([
        ("mesh_upload", function("bulk.mesh_upload", mesh_upload)),
        ("mesh_read", function("bulk.mesh_read", mesh_read)),
        (
            "mesh_distance",
            function("bulk.mesh_distance", mesh_distance),
        ),
        (
            "vertex_groups",
            function("bulk.vertex_groups", vertex_groups),
        ),
        (
            "vertex_group_weights",
            function("bulk.vertex_group_weights", vertex_group_weights),
        ),
    ])
}
