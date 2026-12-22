use crate::{
    Camera, Document, Draft, Geometry, Light, Material, Object, Transform, boolean, export,
    fallback, topology,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

pub(crate) fn only(p: &Value, keys: &[&str]) -> Result<()> {
    for key in p.as_object().context("expected an options object")?.keys() {
        if !keys.contains(&key.as_str()) {
            return Err(fallback(format!("unsupported option: {key}")));
        }
    }
    Ok(())
}

fn number(p: &Value, key: &str, default: f32) -> Result<f32> {
    let Some(n) = p.get(key) else {
        return Ok(default);
    };
    let v = n.as_f64().context("expected number")? as f32;
    ensure!(v.is_finite() && v > 0., "expected positive {key}");
    Ok(v)
}

fn torus(p: &Value) -> Result<Geometry> {
    let major = number(p, "major_radius", 1.)?;
    let minor = number(p, "minor_radius", 0.25)?;
    ensure!(major > minor, "expected a ring torus");
    let count = |key, default| -> Result<u32> {
        let n = match p.get(key) {
            Some(v) => v.as_u64().context("expected segment count")?,
            None => default,
        };
        ensure!((3..=1024).contains(&n), "invalid {key}");
        Ok(n as u32)
    };
    let n = count("major_segments", 48)?;
    let m = count("minor_segments", 12)?;
    let mut g = Geometry::default();
    for i in 0..n {
        let (s, c) = (std::f32::consts::TAU * i as f32 / n as f32).sin_cos();
        for j in 0..m {
            let (z, r) = (std::f32::consts::TAU * j as f32 / m as f32).sin_cos();
            let radius = major + minor * r;
            g.positions.push([radius * c, radius * s, minor * z]);
            let a = i * m;
            let b = (i + 1) % n * m;
            let k = (j + 1) % m;
            g.indices
                .extend([[a + j, b + j, b + k], [a + j, b + k, a + k]]);
        }
    }
    Ok(g)
}

pub(crate) fn primitive(cmd: &str, p: &Value) -> Result<(&'static str, Geometry)> {
    let mut keys = vec![
        "name",
        "location",
        "rotation",
        "rotation_euler",
        "scale",
        "material",
        "calc_uvs",
    ];
    keys.extend_from_slice(match cmd {
        "mesh.primitive_cube_add" | "mesh.primitive_plane_add" => &["size"][..],
        "mesh.primitive_uv_sphere_add" => &["radius", "segments", "ring_count", "rings"],
        "mesh.primitive_cylinder_add" => &["radius", "depth", "vertices", "segments"],
        "mesh.primitive_torus_add" => &[
            "generate_uvs",
            "major_radius",
            "minor_radius",
            "major_segments",
            "minor_segments",
        ],
        _ => return crate::primitives::primitive(cmd, p),
    });
    only(p, &keys)?;
    let default = |k: &str, d: u32| p.get(k).cloned().unwrap_or(json!(d));
    let (name, spec) = match cmd {
        "mesh.primitive_torus_add" => return Ok(("Torus", torus(p)?)),
        "mesh.primitive_plane_add" => {
            let s = number(p, "size", 2.)? / 2.;
            return Ok((
                "Plane",
                Geometry {
                    positions: vec![[-s, -s, 0.], [s, -s, 0.], [s, s, 0.], [-s, s, 0.]],
                    indices: vec![[0, 1, 2], [0, 2, 3]],
                },
            ));
        }
        "mesh.primitive_cube_add" => {
            let s = number(p, "size", 2.)? * 0.5;
            let positions = vec![
                [-s, -s, -s],
                [s, -s, -s],
                [s, s, -s],
                [-s, s, -s],
                [-s, -s, s],
                [s, -s, s],
                [s, s, s],
                [-s, s, s],
            ];
            let indices = crate::polygons::CUBE
                .iter()
                .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
                .collect();
            return Ok(("Cube", Geometry { positions, indices }));
        }
        "mesh.primitive_uv_sphere_add" => (
            "Sphere",
            json!({"type":"sphere","radius":number(p,"radius",1.)?,"segments":default("segments",32),"rings":p.get("ring_count").cloned().unwrap_or_else(||default("rings",16))}),
        ),
        _ => (
            "Cylinder",
            json!({"type":"cylinder","radius":number(p,"radius",1.)?,"height":number(p,"depth",2.)?,"segments":p.get("vertices").cloned().unwrap_or_else(||default("segments",32))}),
        ),
    };
    Ok((name, boolean::primitive(&spec)?))
}

fn primitive_uvs(cmd: &str, p: &Value, g: &Geometry) -> Option<Vec<[f32; 2]>> {
    match cmd {
        "mesh.primitive_plane_add" => Some(
            g.indices
                .iter()
                .flatten()
                .map(|&index| match index {
                    0 => [0.0, 0.0],
                    1 => [1.0, 0.0],
                    2 => [1.0, 1.0],
                    _ => [0.0, 1.0],
                })
                .collect(),
        ),
        "mesh.primitive_uv_sphere_add" => Some(
            g.indices
                .iter()
                .flatten()
                .map(|&index| {
                    let point = g.positions[index as usize];
                    let length =
                        (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt();
                    if length <= 1e-12 {
                        return [0.5, 0.5];
                    }
                    let u = (point[1].atan2(point[0]) / std::f32::consts::TAU + 0.5).clamp(0.0, 1.0);
                    let v = (0.5
                        + (point[2] / length).clamp(-1.0, 1.0).asin() / std::f32::consts::PI)
                        .clamp(0.0, 1.0);
                    [u, v]
                })
                .collect(),
        ),
        "mesh.primitive_cylinder_add" => {
            let min_z = g
                .positions
                .iter()
                .map(|p| p[2])
                .fold(f32::INFINITY, f32::min);
            let max_z = g
                .positions
                .iter()
                .map(|p| p[2])
                .fold(f32::NEG_INFINITY, f32::max);
            let span = (max_z - min_z).max(1e-12);
            Some(
                g.indices
                    .iter()
                    .flatten()
                    .map(|&index| {
                        let point = g.positions[index as usize];
                        let u =
                            (point[1].atan2(point[0]) / std::f32::consts::TAU + 0.5).clamp(0.0, 1.0);
                        [u, ((point[2] - min_z) / span).clamp(0.0, 1.0)]
                    })
                    .collect(),
            )
        }
        "mesh.primitive_torus_add" => {
            let major = p
                .get("major_radius")
                .and_then(Value::as_f64)
                .unwrap_or(1.0) as f32;
            Some(
                g.indices
                    .iter()
                    .flatten()
                    .map(|&index| {
                        let point = g.positions[index as usize];
                        let u = (point[1].atan2(point[0]) / std::f32::consts::TAU + 0.5)
                            .clamp(0.0, 1.0);
                        let radial = (point[0] * point[0] + point[1] * point[1]).sqrt() - major;
                        let v = (radial.atan2(point[2]) / std::f32::consts::TAU + 0.5)
                            .clamp(0.0, 1.0);
                        [u, v]
                    })
                    .collect(),
            )
        }
        _ => crate::primitives::primitive_uvs(cmd, p, g),
    }
}

impl Document {
    fn device_transform(&mut self, name: &str) -> Option<&mut Transform> {
        match name {
            "Camera" => self.camera.as_mut().map(|c| &mut c.transform),
            "Light" => self.light.as_mut().map(|l| &mut l.transform),
            _ => None,
        }
    }
    fn index(&self, name: &str) -> Result<usize> {
        self.meshes
            .iter()
            .position(|o| o.name == name)
            .with_context(|| format!("unknown object: {name}"))
    }
    fn unique(&self, name: &str) -> Result<String> {
        ensure!(
            !name.is_empty() && name.len() < 64 && !name.contains('\0'),
            "invalid object name"
        );
        let mut candidate = name.to_owned();
        for i in 1..=self.meshes.len() + 2 {
            if !matches!(candidate.as_str(), "Camera" | "Light")
                && !self.meshes.iter().any(|m| m.name == candidate)
            {
                return Ok(candidate);
            }
            candidate = format!("{name}.{i:03}");
        }
        anyhow::bail!("no available name")
    }
    fn join(&mut self, p: &Value) -> Result<Value> {
        let names: Vec<String> = serde_json::from_value(p["objects"].clone())?;
        let first = names.first().context("empty join")?;
        let i = self.index(first)?;
        let active = &self.meshes[i];
        let world = active.transform.matrix();
        if !world.determinant().is_normal() {
            return Err(fallback("singular join transform"));
        }
        let to_local = world.inverse();
        let mut g = Geometry::default();
        let mut seen = std::collections::HashSet::new();
        for name in &names {
            ensure!(seen.insert(name), "duplicate join object");
            let object = &self.meshes[self.index(name)?];
            if object.material != active.material {
                return Err(fallback("join requires multiple material slots"));
            }
            // Blender keeps the active object's basis and pivot. Only the
            // other operands are baked into that basis, not world space.
            let transform = if name == first {
                glam::Mat4::IDENTITY
            } else {
                to_local * object.transform.matrix()
            };
            let determinant = transform.determinant();
            if !determinant.is_normal() {
                return Err(fallback("singular join transform"));
            }
            let offset = u32::try_from(g.positions.len())?;
            ensure!(
                g.positions
                    .len()
                    .checked_add(object.geometry.positions.len())
                    .is_some_and(|len| len <= u32::MAX as usize),
                "join too large"
            );
            ensure!(
                g.indices
                    .len()
                    .checked_add(object.geometry.indices.len())
                    .is_some(),
                "join too large"
            );
            g.positions.extend(
                object
                    .geometry
                    .positions
                    .iter()
                    .map(|v| transform.transform_point3((*v).into()).to_array()),
            );
            g.indices.extend(object.geometry.indices.iter().map(|tri| {
                let mut indices = tri.map(|v| v + offset);
                if determinant < 0. {
                    indices.swap(1, 2);
                }
                indices
            }));
        }
        self.active = Some(first.clone());
        self.meshes[i].geometry = g;
        self.meshes
            .retain(|o| o.name == *first || !seen.contains(&o.name));
        Ok(json!({"object":first}))
    }
}

impl Draft {
    pub(crate) fn add(&mut self, name: &str, p: &Value, geometry: Geometry) -> Result<Value> {
        let name = self.doc.unique(p["name"].as_str().unwrap_or(name))?;
        let object = Object {
            name: name.clone(),
            transform: serde_json::from_value(p.clone())?,
            geometry,
            material: serde_json::from_value(p["material"].clone())?,
        };
        let result = if p.get("operation").is_some() {
            let result = topology::inspect(&object)?;
            ensure!(
                result["watertight"] == true,
                "mesh.boolean: not watertight at mesh precision"
            );
            result
        } else {
            json!({"object":name,"mesh":name,"vertices":object.geometry.positions.len(),"triangles":object.geometry.indices.len()})
        };
        self.doc.active = Some(name);
        self.doc.meshes.push(object);
        Ok(result)
    }

    pub(crate) fn call(&mut self, cmd: &str, p: &Value) -> Result<Value> {
        let name = || p["object"].as_str().context("object name required");
        match cmd {
            _ if cmd.starts_with("studio.") => return self.studio_call(cmd, p),
            "mesh.inspect" => {
                only(p, &["object", "against", "gap_threshold_mm"])?;
                let mut report = topology::inspect(&self.doc.meshes[self.doc.index(name()?)?])?;
                if p.get("against").is_some() || p.get("gap_threshold_mm").is_some() {
                    let limit = f64::from(number(p, "gap_threshold_mm", 2.)?);
                    let distance =
                        boolean::gap(&self.doc, &p["object"], &p["against"], limit / 1000.)?
                            * 1000.;
                    report["gap_threshold_mm"] = json!(limit);
                    report["gap_mm"] = if distance < limit {
                        json!(distance)
                    } else {
                        Value::Null
                    };
                    report["near_gap"] = json!(distance > 0. && distance < limit);
                }
                return Ok(report);
            }
            "data.get" | "data.set" => {
                let key = p["key"].as_str().context("missing data key")?;
                let update = cmd == "data.set";
                let value = match (name()?, key) {
                    ("Camera", "lens") => {
                        let c = self.doc.camera.as_mut().context("missing camera")?;
                        if update {
                            c.lens = number(p, "value", c.lens)?;
                        }
                        json!(c.lens)
                    }
                    ("Light", "energy" | "size") => {
                        let l = self.doc.light.as_mut().context("missing light")?;
                        let v = if key == "energy" {
                            &mut l.energy
                        } else {
                            &mut l.size
                        };
                        if update {
                            *v = number(p, "value", *v)?;
                        }
                        json!(*v)
                    }
                    ("Light", "color") => {
                        let l = self.doc.light.as_mut().context("missing light")?;
                        if update {
                            l.color = serde_json::from_value(p["value"].clone())?;
                        }
                        json!(l.color)
                    }
                    _ => return Err(fallback(format!("bpy.context.object.data.{key}"))),
                };
                self.dirty |= update;
                return Ok(value);
            }
            "object.active" => return Ok(json!(self.doc.active)),
            "object.get" => {
                if let Some(t) = self.doc.device_transform(name()?) {
                    return Ok(json!({"name":name()?,"transform":t}));
                }
                let Some(m) = self
                    .doc
                    .meshes
                    .iter()
                    .find(|o| Some(o.name.as_str()) == p["object"].as_str())
                else {
                    return Ok(Value::Null);
                };
                return Ok(json!({"name":m.name,"transform":m.transform,"material":m.material}));
            }
            "session.save" | "export.glb" => return self.output(cmd, p),
            _ => {}
        }
        self.dirty = true;
        match cmd {
            "session.reset" => {
                only(p, &[])?;
                self.doc = Document {
                    revision: self.doc.revision,
                    ..Default::default()
                };
                Ok(json!({"object_count":0}))
            }
            "mesh.boolean" => {
                only(p, &["operation", "base", "cutters", "name"])?;
                match boolean::boolean(&self.doc, p)? {
                    Some(g) => self.add("Boolean", p, g),
                    None => Ok(json!({"object":null})),
                }
            }
            "mesh.from_buffers" => self.add("Mesh", p, topology::from_buffers(p)?),
            "object.join" => self.doc.join(p),
            "object.remove" => {
                only(p, &["object"])?;
                let name = name()?;
                match name {
                    "Camera" if self.doc.camera.is_some() => self.doc.camera = None,
                    "Light" if self.doc.light.is_some() => self.doc.light = None,
                    _ => {
                        self.doc.meshes.remove(self.doc.index(name)?);
                    }
                }
                if self.doc.active.as_deref() == Some(name) {
                    self.doc.active = None;
                }
                Ok(json!({}))
            }
            "object.transform" => {
                only(
                    p,
                    &[
                        "object",
                        "name",
                        "location",
                        "rotation",
                        "rotation_euler",
                        "scale",
                        "material",
                    ],
                )?;
                let mut t = match self.doc.device_transform(name()?) {
                    Some(t) => serde_json::to_value(t)?,
                    None => {
                        serde_json::to_value(&self.doc.meshes[self.doc.index(name()?)?].transform)?
                    }
                };
                for key in ["location", "rotation", "rotation_euler", "scale"] {
                    if let Some(v) = p.get(key) {
                        t[if key == "rotation_euler" {
                            "rotation"
                        } else {
                            key
                        }] = v.clone();
                    }
                }
                let transform = serde_json::from_value(t)?;
                if let Some(t) = self.doc.device_transform(name()?) {
                    only(
                        p,
                        &["object", "location", "rotation", "rotation_euler", "scale"],
                    )?;
                    *t = transform;
                    return Ok(json!({"object":name()?}));
                }
                let i = self.doc.index(name()?)?;
                if let Some(new) = p["name"].as_str()
                    && new != name()?
                {
                    self.doc.meshes[i].name = self.doc.unique(new)?;
                    if self.doc.active.as_deref() == Some(name()?) {
                        self.doc.active = Some(self.doc.meshes[i].name.clone());
                    }
                }
                let o = &mut self.doc.meshes[i];
                o.transform = transform;
                if let Some(v) = p.get("material") {
                    o.material = serde_json::from_value(v.clone())?;
                }
                Ok(json!({"object":o.name}))
            }
            "material.create" => {
                only(
                    p,
                    &[
                        "name",
                        "base_color",
                        "roughness",
                        "metallic",
                        "noise_scale",
                        "bump_strength",
                    ],
                )?;
                let m: Material = serde_json::from_value(p.clone())?;
                ensure!(
                    m.base_color
                        .into_iter()
                        .chain([m.roughness, m.metallic])
                        .all(|x| (0.0..=1.0).contains(&x)),
                    "PBR factors must lie in [0,1]"
                );
                ensure!(
                    !self.doc.materials.iter().any(|v| v.name == m.name),
                    "duplicate material"
                );
                let result = json!({"name":m.name});
                self.doc.materials.push(m);
                Ok(result)
            }
            "camera.add" => {
                only(p, &["location", "rotation", "rotation_euler", "lens"])?;
                if self.doc.camera.is_some() {
                    return Err(fallback("multiple cameras"));
                }
                self.doc.camera = Some(Camera {
                    transform: serde_json::from_value(p.clone())?,
                    lens: number(p, "lens", 50.)?,
                });
                self.doc.active = Some("Camera".into());
                Ok(json!({"object":"Camera"}))
            }
            "light.add" => {
                only(
                    p,
                    &[
                        "type",
                        "location",
                        "rotation",
                        "rotation_euler",
                        "energy",
                        "color",
                        "size",
                    ],
                )?;
                if self.doc.light.is_some() {
                    return Err(fallback("multiple lights"));
                }
                let kind = p["type"].as_str().unwrap_or("POINT").to_uppercase();
                if !matches!(kind.as_str(), "POINT" | "SUN" | "AREA") {
                    return Err(fallback(kind));
                }
                self.doc.light = Some(Light {
                    kind,
                    transform: serde_json::from_value(p.clone())?,
                    energy: number(p, "energy", 1000.)?,
                    size: number(p, "size", 1.)?,
                    color: match p.get("color") {
                        Some(v) => serde_json::from_value(v.clone())?,
                        None => [1.; 3],
                    },
                });
                self.doc.active = Some("Light".into());
                Ok(json!({"object":"Light"}))
            }
            _ => {
                let (name, g) = primitive(cmd, p)?;
                let calc_uvs = p.get("calc_uvs").and_then(Value::as_bool) != Some(false)
                    && p.get("generate_uvs").and_then(Value::as_bool) != Some(false);
                let uvs = if calc_uvs {
                    primitive_uvs(cmd, p, &g)
                } else {
                    None
                };
                let mut result = self.add(name, p, g)?;
                if let Some(uvs) = uvs {
                    result["uv_name"] = json!("UVMap");
                    result["uvs"] = json!(uvs);
                }
                Ok(result)
            }
        }
    }

    fn output(&mut self, cmd: &str, p: &Value) -> Result<Value> {
        only(p, &["path", "overwrite"])?;
        let raw = Path::new(p["path"].as_str().context("path required")?);
        let path = if let Some(root) = self.output_root.as_ref().or(self.root.as_ref()) {
            let target = root.join(raw);
            let parent = target.parent().context("invalid output")?.canonicalize()?;
            ensure!(parent.starts_with(root), "output escapes script root");
            parent.join(target.file_name().context("missing filename")?)
        } else {
            std::path::absolute(raw)?
        };
        let blend = cmd == "session.save";
        let ext = if blend { "blend" } else { "glb" };
        ensure!(
            path.extension()
                .is_some_and(|v| v.eq_ignore_ascii_case(ext)),
            "expected .{ext} path"
        );
        ensure!(
            self.writes.len() < 16 && self.writes.iter().all(|(dest, _, _)| *dest != path),
            "duplicate or excessive outputs"
        );
        let evaluated = crate::studio::evaluated(&self.doc)?;
        let (data, result) = if blend {
            let data = export::blend(&evaluated)?;
            let triangles: usize = evaluated
                .meshes
                .iter()
                .map(|m| m.geometry.indices.len())
                .sum();
            let result = json!({
                "path": path,
                "bytes": data.len(),
                "objects": evaluated.meshes.len(),
                "triangles": triangles,
            });
            (data, result)
        } else if evaluated.studio["objects"]
            .as_array()
            .is_some_and(|objects| {
                objects
                    .iter()
                    .any(|obj| obj["shape"] == true || obj["studioRig"] == true)
            })
        {
            // Export to a private path: the draft can still fail after this call.
            let tmp = tempfile::tempdir()?;
            let file = tmp.path().join("model.glb");
            let mut report = ba_core::glb::export(&crate::graph::model(&evaluated)?, &file, false)?;
            report["path"] = json!(path);
            (std::fs::read(file)?, report)
        } else {
            let data = export::glb(&evaluated)?;
            let result = export::glb_stats(&evaluated, &path, data.len())?;
            (data, result)
        };
        self.writes.push((path, data, p["overwrite"] != false));
        Ok(result)
    }
}
