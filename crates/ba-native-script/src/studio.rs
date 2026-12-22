//! RNA authoring metadata travels separately from large vertex buffers.
//! The VM owns a private copy; sync at a save, geometry barrier or successful
//! return. Evaluating a pending stack must never bake it into the next frame.
use crate::{
    Camera, Document, Draft, Light, Material, Transform, edit, fallback, images, modifiers, text,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::borrow::Cow;

pub(crate) fn named<'a>(records: &'a Value, name: &str) -> Option<&'a Value> {
    records.as_array()?.iter().find(|r| r["name"] == name)
}

/// The mesh datablock name an object references, defaulting to its own name.
pub(crate) fn mesh_data_name(doc: &Document, object: &crate::Object) -> String {
    named(&doc.studio["objects"], &object.name)
        .and_then(|record| record["data"].as_str())
        .filter(|name| !name.is_empty())
        .unwrap_or(&object.name)
        .to_owned()
}

pub(crate) fn device_count(doc: &Document) -> usize {
    doc.studio["objects"].as_array().map_or_else(
        || usize::from(doc.camera.is_some()) + usize::from(doc.light.is_some()),
        |objects| {
            objects
                .iter()
                .filter(|o| {
                    o["linked"] != false
                        && matches!(o["type"].as_str(), Some("LIGHT" | "CAMERA" | "EMPTY"))
                })
                .count()
        },
    )
}

fn string<'a>(record: &'a Value, key: &str) -> Result<&'a str> {
    record[key]
        .as_str()
        .with_context(|| format!("missing {key}"))
}

fn transform(record: &Value) -> Result<Transform> {
    let t: Transform = serde_json::from_value(record.clone())?;
    ensure!(t.matrix().is_finite(), "non-finite transform");
    Ok(t)
}

fn apply_state(doc: &mut Document, mut state: Value) -> Result<()> {
    for key in [
        "meshes",
        "fonts",
        "materials",
        "cameras",
        "lights",
        "images",
        "worlds",
        "collections",
    ] {
        let mut seen = std::collections::HashSet::new();
        for rec in state[key].as_array().context("missing data collection")? {
            let name = string(rec, "name")?;
            ensure!(
                !name.is_empty() && name.len() < 64 && !name.contains('\0') && seen.insert(name),
                "invalid or duplicate {key} name"
            );
            for prop in [
                "size",
                "angle",
                "shadow_soft_size",
                "energy",
                "lens",
                "noise_scale",
                "bump_strength",
                "metallic",
                "roughness",
            ] {
                if let Some(v) = rec[prop].as_f64() {
                    ensure!(
                        (v as f32).is_finite() && v >= 0. && (prop != "lens" || v > 0.),
                        "invalid {key}.{prop}"
                    );
                }
            }
        }
    }
    let objects = state["objects"].as_array().context("missing objects")?;
    if let Some(active) = state["scene"]["camera"].as_str()
        && !objects
            .iter()
            .any(|o| o["name"] == active && o["type"] == "CAMERA" && o["linked"] == true)
    {
        return Err(fallback("scene.camera: unlinked camera"));
    }
    let mut names = std::collections::HashSet::new();
    let mut camera = None;
    let mut light = None;
    for o in objects {
        let name = string(o, "name")?;
        ensure!(
            !name.is_empty() && name.len() < 64 && !name.contains('\0') && names.insert(name),
            "invalid or duplicate object name"
        );
        let t = transform(o)?;
        match string(o, "type")? {
            "MESH" | "FONT" => {
                let material = serde_json::from_value(o["material"].clone())?;
                let data = o["data"]
                    .as_str()
                    .filter(|data| !data.is_empty())
                    .unwrap_or(name);
                if let Some(mesh) = doc.meshes.iter_mut().find(|m| m.name == name) {
                    mesh.transform = t;
                    mesh.material = material;
                } else {
                    let geometry = doc
                        .meshes
                        .iter()
                        .find(|m| m.name == data)
                        .map(|m| m.geometry.clone())
                        .context("missing mesh")?;
                    doc.meshes.push(crate::Object {
                        name: name.to_owned(),
                        transform: t,
                        geometry,
                        material,
                    });
                }
            }
            "EMPTY" => {}
            "CAMERA"
                if o["linked"] != false
                    && (camera.is_none() || state["scene"]["camera"] == name) =>
            {
                let data =
                    named(&state["cameras"], string(o, "data")?).context("missing camera")?;
                camera = Some(Camera {
                    transform: t,
                    lens: serde_json::from_value(data["lens"].clone())?,
                });
            }
            "LIGHT" if o["linked"] != false && light.is_none() => {
                let data = named(&state["lights"], string(o, "data")?).context("missing light")?;
                let kind = string(data, "type")?;
                let size = match kind {
                    "SUN" => "angle",
                    "POINT" => "shadow_soft_size",
                    "AREA" => "size",
                    _ => return Err(fallback(format!("bpy.data.lights: {kind}"))),
                };
                light = Some(Light {
                    transform: t,
                    kind: kind.into(),
                    color: serde_json::from_value(data["color"].clone())?,
                    energy: serde_json::from_value(data["energy"].clone())?,
                    size: serde_json::from_value(data[size].clone())?,
                });
            }
            "CAMERA" | "LIGHT" | "ARMATURE" => {}
            other => return Err(fallback(format!("bpy.data.objects: {other}"))),
        }
    }
    let mut materials = Vec::new();
    for raw in state["materials"].as_array().context("missing materials")? {
        let mut mat = Material {
            name: string(raw, "name")?.into(),
            base_color: serde_json::from_value(raw["diffuse_color"].clone())?,
            metallic: serde_json::from_value(raw["metallic"].clone())?,
            roughness: serde_json::from_value(raw["roughness"].clone())?,
            ..Default::default()
        };
        if let Some(n) = raw["noise_scale"].as_f64() {
            mat.noise_scale = n as f32;
        }
        if let Some(n) = raw["bump_strength"].as_f64() {
            mat.bump_strength = n as f32;
        }
        // Preserve PBR values in export formats which carry only a subset.
        if raw["use_nodes"] == true {
            for node in raw["tree"]["nodes"].as_array().into_iter().flatten() {
                for input in node["inputs"].as_array().into_iter().flatten() {
                    if input["value"].is_null() {
                        continue;
                    }
                    let v = &input["value"];
                    match (node["type"].as_str(), input["name"].as_str()) {
                        (Some("ShaderNodeBsdfPrincipled"), Some("Base Color")) => {
                            mat.base_color = serde_json::from_value(v.clone())?
                        }
                        (Some("ShaderNodeBsdfPrincipled"), Some("Metallic")) => {
                            mat.metallic = serde_json::from_value(v.clone())?
                        }
                        (Some("ShaderNodeBsdfPrincipled"), Some("Roughness")) => {
                            mat.roughness = serde_json::from_value(v.clone())?
                        }
                        (Some("ShaderNodeTexNoise"), Some("Scale")) => {
                            mat.noise_scale = serde_json::from_value(v.clone())?
                        }
                        (Some("ShaderNodeBump"), Some("Strength")) => {
                            mat.bump_strength = serde_json::from_value(v.clone())?
                        }
                        _ => {}
                    }
                }
            }
        }
        materials.push(mat);
    }
    // Instances share their prototype's mesh datablock geometry.
    for o in objects {
        if !matches!(string(o, "type")?, "MESH" | "FONT") {
            continue;
        }
        let name = string(o, "name")?;
        let data = o["data"]
            .as_str()
            .filter(|data| !data.is_empty())
            .unwrap_or(name);
        if data != name
            && let Some(geometry) = doc
                .meshes
                .iter()
                .find(|m| m.name == data)
                .map(|m| m.geometry.clone())
            && let Some(mesh) = doc.meshes.iter_mut().find(|m| m.name == name)
        {
            mesh.geometry = geometry;
        }
    }
    doc.materials = materials;
    doc.camera = camera;
    doc.light = light;
    doc.active = serde_json::from_value(state["active"].clone())?;
    if let Some(fields) = state.as_object_mut() {
        for key in ["__bulk", "__bulk_groups"] {
            if fields.get(key).is_none()
                && let Some(value) = doc.studio.get(key)
            {
                fields.insert(key.into(), value.clone());
            }
        }
    }
    doc.studio = state;
    Ok(())
}

pub(crate) fn evaluated(doc: &Document) -> Result<Cow<'_, Document>> {
    let mut result = Cow::Borrowed(doc);
    for (index, record) in doc.studio["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let name = string(record, "name")?;
        if record["linked"] == false {
            result.to_mut().meshes.retain(|m| m.name != name);
            continue;
        }
        if record["type"] == "FONT" {
            let data = named(&doc.studio["fonts"], string(record, "data")?)
                .context("missing text data")?;
            let mesh = result
                .to_mut()
                .meshes
                .iter_mut()
                .find(|m| m.name == name)
                .context("missing text object")?;
            if data["bevel_depth"].as_f64().is_some_and(|d| d != 0.) {
                return Err(fallback("text.bevel_depth"));
            }
            let mut fields = data.clone();
            if let Some(fields) = fields.as_object_mut() {
                for k in ["name", "resolution_u", "bevel_resolution", "bevel_depth"] {
                    fields.remove(k);
                }
            }
            mesh.geometry = text::geometry(&fields)?;
        }
        for m in record["modifiers"].as_array().into_iter().flatten() {
            if m["show_viewport"] == false
                || (m["type"] == "BOOLEAN"
                    && m["operand_type"] != "COLLECTION"
                    && m["object"].is_null())
            {
                continue;
            }
            let doc = result.to_mut();
            let polygons = crate::polygons::apply(doc, name, m)?;
            if polygons.is_none() {
                modifiers::apply(doc, name, m)?;
            }
            let rec = &mut doc.studio["objects"][index];
            rec["faces"] = polygons.map_or(Value::Null, |mut result| result["faces"].take());
            rec["primitive"] = Value::Null;
        }
    }
    Ok(result)
}

impl Draft {
    pub(crate) fn studio_call(&mut self, cmd: &str, p: &Value) -> Result<Value> {
        match cmd {
            "studio.read" => {
                let meshes: Vec<_> = self
                    .doc
                    .meshes
                    .iter()
                    .map(|m| {
                        json!({
                            "name": m.name,
                            "data": mesh_data_name(&self.doc, m),
                            "material": m.material,
                            "transform": m.transform,
                        })
                    })
                    .collect();
                return Ok(
                    json!({"state":self.doc.studio,"meshes":meshes,"materials":self.doc.materials,"active":self.doc.active,"camera":self.doc.camera,"light":self.doc.light}),
                );
            }
            "studio.image" => return images::load(self.root.as_deref(), string(p, "path")?),
            "studio.sync" => {
                let mut state = p.clone();
                images::sequence_frames(self.root.as_deref(), &mut state)?;
                apply_state(&mut self.doc, state)?;
            }
            "studio.boolean" => {
                let name = string(p, "base")?;
                let mut geometry = crate::boolean::boolean(&self.doc, p)?.unwrap_or_default();
                let ob = self
                    .doc
                    .meshes
                    .iter_mut()
                    .find(|m| m.name == name)
                    .context("missing boolean target")?;
                let basis = ob.transform.matrix();
                ensure!(basis.determinant().is_normal(), "singular boolean target");
                let inverse = basis.inverse();
                for point in &mut geometry.positions {
                    *point = inverse.transform_point3((*point).into()).to_array();
                }
                if basis.determinant() < 0. {
                    for tri in &mut geometry.indices {
                        tri.swap(1, 2);
                    }
                }
                ob.geometry = geometry;
            }
            "studio.cube_faces" => return Ok(json!(crate::polygons::CUBE)),
            "studio.apply" => {
                let name = string(p, "object")?;
                if let Some(result) = crate::polygons::apply(&mut self.doc, name, &p["modifier"])? {
                    self.dirty = true;
                    return Ok(result);
                }
                modifiers::apply(&mut self.doc, name, &p["modifier"])?;
            }
            "studio.triangles" => {
                let name = string(p, "object")?;
                let evaluated = evaluated(&self.doc)?;
                let mesh = evaluated
                    .meshes
                    .iter()
                    .find(|o| o.name == name)
                    .context("missing mesh")?;
                return Ok(json!(mesh.geometry.indices.len()));
            }
            "studio.stats" => {
                let evaluated = evaluated(&self.doc)?;
                let mut result = edit::stats(&evaluated, p)?;
                let name = string(p, "object")?;
                let mesh = evaluated
                    .meshes
                    .iter()
                    .find(|o| o.name == name)
                    .context("missing mesh")?;
                if let Some(faces) = crate::polygons::faces(&evaluated, name)? {
                    result["polygons"] = json!(faces.len());
                    result["edges"] = json!(crate::polygons::edge_count(&faces));
                    return Ok(result);
                }
                let mut edges = std::collections::HashSet::new();
                for &[a, b, c] in &mesh.geometry.indices {
                    for (x, y) in [(a, b), (b, c), (c, a)] {
                        edges.insert((x.min(y), x.max(y)));
                    }
                }
                result["edges"] = json!(edges.len());
                return Ok(result);
            }
            "studio.vertex" => return edit::vertex(evaluated(&self.doc)?.as_ref(), p),
            "studio.transform_apply"
            | "studio.duplicate"
            | "studio.empty_mesh"
            | "studio.from_pydata" => {
                let result = edit::command(&mut self.doc, cmd, p)?;
                self.dirty = true;
                return Ok(result);
            }
            _ => return Err(fallback(cmd)),
        }
        self.dirty = true;
        Ok(Value::Null)
    }
}

pub(crate) fn hidden(studio: &Value, record: &Value, key: &str) -> bool {
    if record[key] == true {
        return true;
    }
    let Some(names) = record["collections"].as_array().filter(|n| !n.is_empty()) else {
        return false;
    };
    let Some(collections) = studio["collections"].as_array() else {
        return false;
    };
    let mut pending = names.iter().filter_map(Value::as_str).collect::<Vec<_>>();
    let mut seen = std::collections::HashSet::new();
    while let Some(name) = pending.pop() {
        if !seen.insert(name) || named(&studio["collections"], name).is_some_and(|r| r[key] == true)
        {
            continue;
        }
        if name == "Collection" {
            return false;
        }
        for c in collections {
            if c["children"]
                .as_array()
                .is_some_and(|a| a.iter().any(|v| v == name))
                && let Some(parent) = c["name"].as_str()
            {
                pending.push(parent);
            }
        }
    }
    true
}

pub(crate) fn visibility(file: &mut ba_blend::Blend<'_>, studio: &Value) -> Result<()> {
    let mut edits = Vec::new();
    for ob in file.ids("OB") {
        let Some(record) = named(&studio["objects"], ob.id_name()) else {
            continue;
        };
        let flags = u32::from(hidden(studio, record, "hide_viewport"))
            | (u32::from(hidden(studio, record, "hide_render")) << 2)
            | (u32::from(record["hide_camera"] == true) << 3);
        if flags != 0 {
            let f = ob
                .field("visibility_flag")
                .or_else(|| ob.field("restrictflag"))
                .context("visibility flag")?;
            ensure!(
                matches!(f.bytes().len(), 1 | 2 | 4),
                "unexpected visibility flags"
            );
            edits.push((ob.old(), f.offset(), f.bytes().len(), flags));
        }
    }
    for (old, start, len, flags) in edits {
        file.data_mut(old)?[start..start + len].copy_from_slice(&flags.to_le_bytes()[..len]);
    }
    Ok(())
}

/// Default planar UVs are corner attributes, not per-vertex data. Preserve
/// the winding of both triangles even after an object transform is baked.
pub(crate) fn uv(studio: &Value, o: &crate::Object) -> Vec<[f32; 2]> {
    let rec = named(&studio["objects"], &o.name);
    if rec.is_some_and(|r| r["shape"] == true) {
        return crate::shape::uv(&o.geometry);
    }
    if rec.is_some_and(|r| r["isDecal"] == true || r["primitive"] == "plane")
        && o.geometry.positions.len() == 4
        && o.geometry.indices.len() == 2
    {
        let corners = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
        return o
            .geometry
            .indices
            .iter()
            .flatten()
            .map(|&i| corners[i as usize])
            .collect();
    }
    Vec::new()
}
