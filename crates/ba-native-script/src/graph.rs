//! Project a native authoring document into a validated BSG1 snapshot.

use crate::{Document, Transform};
use anyhow::Context;
use ba_blend::writer::Shader;
use ba_scene_graph as bsg;
use bsg::shader::{Link, Node, Value};
use std::collections::{BTreeMap, HashMap};

const OBJECT_ID: u8 = 0x10;
const CAMERA_ID: u8 = 0x20;
const LIGHT_ID: u8 = 0x30;
const GEOMETRY_ID: u8 = 0x40;
const MATERIAL_ID: u8 = 0x50;
const DEFAULT_MATERIAL_ID: bsg::Id = [0x51, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

pub(crate) fn stable_id(prefix: u8, index: u32) -> bsg::Id {
    let mut id = [0u8; 16];
    id[0] = prefix;
    id[1..5].copy_from_slice(&index.to_be_bytes());
    id
}

/// Row-major 3x4 affine from the authoring transform's column-major matrix.
pub(crate) fn transform_affine(transform: &Transform) -> bsg::Affine {
    let m = transform.matrix().to_cols_array_2d();
    [
        m[0][0], m[1][0], m[2][0], m[3][0], m[0][1], m[1][1], m[2][1], m[3][1], m[0][2], m[1][2],
        m[2][2], m[3][2],
    ]
}

/// Procedural material: noise scale -> bump strength -> principled normal.
fn material_graph(material: &Shader) -> bsg::MaterialGraph {
    let bsdf = BTreeMap::from([
        (
            "base_color",
            Value::F3([
                material.base_color[0],
                material.base_color[1],
                material.base_color[2],
            ]),
        ),
        ("alpha", Value::F32(material.base_color[3])),
        ("metallic", Value::F32(material.metallic)),
        ("roughness", Value::F32(material.roughness)),
        ("ior", Value::F32(1.5)),
        ("coat", Value::F32(0.0)),
        ("emission_color", Value::F3(material.emission_color)),
        ("emission_strength", Value::F32(material.emission_strength)),
        ("transmission", Value::F32(material.transmission)),
    ]);
    let noise = BTreeMap::from([
        ("detail", Value::F32(2.0)),
        ("dimensions", Value::Enum("3D".to_owned())),
        ("scale", Value::F32(material.noise_scale)),
    ]);
    let bump = BTreeMap::from([("strength", Value::F32(material.bump_strength))]);
    let nodes = BTreeMap::from([
        (
            1,
            Node {
                ty: "principled_bsdf",
                params: bsdf,
            },
        ),
        (
            2,
            Node {
                ty: "noise_texture",
                params: noise,
            },
        ),
        (
            3,
            Node {
                ty: "bump",
                params: bump,
            },
        ),
    ]);
    let links = vec![
        Link {
            src: 2,
            out: "fac",
            dst: 3,
            inlet: "height",
        },
        Link {
            src: 3,
            out: "normal",
            dst: 1,
            inlet: "normal",
        },
        Link {
            src: 1,
            out: "BSDF",
            dst: 0,
            inlet: "surface",
        },
    ];
    bsg::MaterialGraph { nodes, links }
}

// Form smooth fans at each vertex, cutting adjacency at sharp and boundary
// edges. A fan is transitive: e.g. four shallow bevel segments can span
// more than the threshold angle without introducing a shading seam.
fn split_normals(g: &crate::Geometry, angle: f32) -> anyhow::Result<Vec<[f32; 3]>> {
    use glam::Vec3;
    anyhow::ensure!(
        (0.0..=std::f32::consts::PI).contains(&angle),
        "invalid smooth angle"
    );
    let count = g
        .indices
        .len()
        .checked_mul(3)
        .context("corner count overflow")?;
    let mut parent = (0..u32::try_from(count)?).collect::<Vec<_>>();
    let mut edges = Vec::with_capacity(count);
    let mut normals = Vec::with_capacity(g.indices.len());
    for (i, face) in g.indices.iter().enumerate() {
        let [a, b, c] = face.map(|v| Vec3::from_array(g.positions[v as usize]));
        normals.push((b - a).cross(c - a).normalize_or_zero());
        for j in 0..3 {
            let (x, y) = (face[j], face[(j + 1) % 3]);
            edges.push((x.min(y), x.max(y), (3 * i + j) as u32));
        }
    }
    edges.sort_unstable();
    fn root(p: &mut [u32], mut c: u32) -> u32 {
        while p[c as usize] != c {
            p[c as usize] = p[p[c as usize] as usize];
            c = p[c as usize];
        }
        c
    }
    let threshold = angle.cos();
    let next = |i: u32| i / 3 * 3 + (i + 1) % 3;
    for group in edges.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
        let &[(_, _, i), (_, _, j)] = group else {
            continue;
        };
        if normals[i as usize / 3].dot(normals[j as usize / 3]) < threshold
            || g.indices[i as usize / 3][i as usize % 3]
                == g.indices[j as usize / 3][j as usize % 3]
        {
            continue;
        }
        for (x, y) in [(i, next(j)), (next(i), j)] {
            let a = root(&mut parent, x);
            let b = root(&mut parent, y);
            parent[b as usize] = a;
        }
    }
    drop(edges);
    let mut totals = vec![Vec3::ZERO; count];
    for (i, face) in g.indices.iter().enumerate() {
        let p = face.map(|v| Vec3::from_array(g.positions[v as usize]));
        for j in 0..3 {
            let a = (p[(j + 1) % 3] - p[j]).normalize_or_zero();
            let b = (p[(j + 2) % 3] - p[j]).normalize_or_zero();
            let weight = a.dot(b).clamp(-1., 1.).acos();
            let fan = root(&mut parent, (3 * i + j) as u32);
            totals[fan as usize] += weight * normals[i];
        }
    }
    Ok((0..count)
        .map(|i| {
            let fan = root(&mut parent, i as u32);
            totals[fan as usize]
                .try_normalize()
                .unwrap_or(Vec3::Z)
                .to_array()
        })
        .collect())
}
fn scene(doc: &Document) -> anyhow::Result<bsg::Scene> {
    let mut scene = bsg::Scene::default();
    let mut materials = HashMap::new();
    for (index, material) in doc.materials.iter().enumerate() {
        let index = u32::try_from(index).context("too many materials")?;
        let id = stable_id(MATERIAL_ID, index);
        let raw = crate::studio::named(&doc.studio["materials"], &material.name);
        let graph = if let Some(raw) = raw
            && raw["use_nodes"] == true
        {
            crate::shader::compile(&raw["tree"], &doc.studio["images"], &mut scene)?
        } else {
            material_graph(&crate::export::shader(material, raw)?)
        };
        scene.materials.insert(id, graph);
        materials.insert(material.name.clone(), id);
    }
    if doc.meshes.iter().any(|object| object.material.is_none()) {
        scene.materials.insert(
            DEFAULT_MATERIAL_ID,
            material_graph(&Shader {
                bump_strength: 0.,
                ..Default::default()
            }),
        );
    }

    for (index, object) in doc.meshes.iter().enumerate() {
        let index = u32::try_from(index).context("too many objects")?;
        let entity_id = stable_id(OBJECT_ID, index);
        let geometry_id = stable_id(GEOMETRY_ID, index);
        let material_id = match &object.material {
            Some(name) => *materials.get(name).with_context(|| {
                format!(
                    "object {:?} references missing material {name:?}",
                    object.name
                )
            })?,
            None => DEFAULT_MATERIAL_ID,
        };
        let triangles = object.geometry.indices.len();
        let meta = crate::studio::named(&doc.studio["objects"], &object.name);
        let smooth = meta.is_some_and(|o| o["smooth"] == true);
        let normals = if smooth && let Some(angle) = meta.and_then(|m| m["angle"].as_f64()) {
            split_normals(&object.geometry, angle as f32)?
        } else {
            Vec::new()
        };
        scene.meshes.insert(
            geometry_id,
            bsg::Mesh {
                positions: object.geometry.positions.clone(),
                indices: object.geometry.indices.clone(),
                uv: crate::studio::uv(&doc.studio, object),
                tri_material: vec![0; triangles],
                tri_flags: vec![u8::from(smooth); triangles],
                corner_normals: !normals.is_empty(),
                normals,
                slots: vec![material_id],
                ..Default::default()
            },
        );
        let mut entity = bsg::Entity::new(entity_id);
        entity.geometry = geometry_id;
        if crate::studio::named(&doc.studio["objects"], &object.name)
            .is_some_and(|r| crate::studio::hidden(&doc.studio, r, "hide_render"))
        {
            entity.visibility = 0;
        }
        entity.transform = transform_affine(&object.transform);
        if !object.name.is_empty() {
            entity.name = scene.resources.string(&object.name)?;
        }
        scene.entities.insert(entity_id, entity);
    }

    if let Some(camera) = &doc.camera {
        let entity_id = stable_id(CAMERA_ID, 0);
        let mut entity = bsg::Entity::new(entity_id);
        entity.transform = transform_affine(&camera.transform);
        entity.name = scene.resources.string("Camera")?;
        scene.entities.insert(entity_id, entity);
        scene.cameras.insert(
            entity_id,
            bsg::Camera {
                entity: entity_id,
                projection: 1,
                fit: 0,
                lens_mm: camera.lens,
                sensor_x_mm: 36.0,
                sensor_y_mm: 24.0,
                shift_x: 0.0,
                shift_y: 0.0,
                ortho_scale: 1.0,
                near: 0.1,
                far: 1000.0,
                focus_m: 10.0,
                fstop: 2.8,
                aperture_ratio: 1.0,
                blade_rotation: 0.0,
                blades: 0,
                options: bsg::NULL,
            },
        );
        scene.render.camera = entity_id;
    }

    if let Some(light) = &doc.light {
        let (kind, size_x, size_y, radius, sun_angle) = match light.kind.as_str() {
            "POINT" => (1, 0.0, 0.0, light.size, 0.0),
            "SUN" => (2, 0.0, 0.0, 0.0, light.size),
            "AREA" => (4, light.size, light.size, 0.0, 0.0),
            other => anyhow::bail!(crate::FallbackRequired {
                reason: format!("light kind {other:?} is not supported"),
            }),
        };
        let entity_id = stable_id(LIGHT_ID, 0);
        let mut entity = bsg::Entity::new(entity_id);
        entity.transform = transform_affine(&light.transform);
        entity.name = scene.resources.string("Light")?;
        scene.entities.insert(entity_id, entity);
        scene.lights.insert(
            entity_id,
            bsg::Light {
                entity: entity_id,
                kind,
                flags: 0,
                rgb: light.color,
                energy: light.energy,
                size_x,
                size_y,
                radius,
                spot_angle: std::f32::consts::PI,
                blend: 0.0,
                sun_angle,
                shader: bsg::NULL,
                options: bsg::NULL,
            },
        );
    }

    if !doc.studio.is_null() {
        crate::settings::project(&doc.studio, &mut scene)?;
    }
    Ok(scene)
}

/// Model export retains corner normals, UV seams and camera optics. The
/// studio ground is a render aid, not part of the authored model. Use the
/// base PBR value for procedural color inputs glTF cannot represent.
pub(crate) fn model(doc: &Document) -> anyhow::Result<bsg::Scene> {
    let mut model = scene(doc)?;
    for (index, object) in doc.meshes.iter().enumerate() {
        if crate::studio::named(&doc.studio["objects"], &object.name)
            .is_some_and(|r| r["studioRig"] == true)
        {
            model.entities.remove(&stable_id(OBJECT_ID, index as u32));
        }
    }
    for (index, material) in doc.materials.iter().enumerate() {
        let raw = crate::studio::named(&doc.studio["materials"], &material.name);
        if raw.is_some_and(|m| m["shape_sig"].is_string()) {
            let shader = crate::export::shader(material, raw)?;
            model.materials.insert(
                stable_id(MATERIAL_ID, index as u32),
                material_graph(&shader),
            );
        }
    }
    Ok(model)
}

pub(crate) fn session(doc: &Document) -> anyhow::Result<ba_core::Session> {
    let scene = scene(doc)?;
    let snapshot = scene
        .build()
        .map_err(|error| anyhow::anyhow!("invalid projected scene: {error}"))?;
    Ok(ba_core::Session::new(snapshot))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Camera, Geometry, Light, Object};

    fn quad() -> Geometry {
        Geometry {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            indices: vec![[0, 1, 2], [0, 2, 3]],
        }
    }

    fn slab_string(snapshot: &bsg::Snapshot, hash: bsg::H) -> String {
        let bytes = snapshot.bytes(hash).unwrap();
        assert_eq!(u32::from_le_bytes(bytes[..4].try_into().unwrap()), 1);
        let len = usize::try_from(u32::from_le_bytes(bytes[4..8].try_into().unwrap())).unwrap();
        std::str::from_utf8(&bytes[8..8 + len]).unwrap().to_owned()
    }

    #[test]
    fn projects_mesh_material_camera_and_light() {
        let doc = Document {
            active: None,
            revision: 9,
            studio: serde_json::json!({"materials":[{"name":"Paint","emission_color":[1.,0.5,0.],"emission_strength":4.,"transmission":0.25}]}),
            meshes: vec![Object {
                name: "Cube".into(),
                transform: Transform {
                    location: [1.0, 2.0, 3.0],
                    rotation: [0.0, 0.0, std::f32::consts::FRAC_PI_2],
                    scale: [2.0, 1.0, 1.0],
                },
                geometry: quad(),
                material: Some("Paint".into()),
            }],
            materials: vec![crate::Material {
                name: "Paint".into(),
                base_color: [0.2, 0.4, 0.6, 0.8],
                roughness: 0.3,
                metallic: 0.7,
                bump_strength: 0.25,
                noise_scale: 4.0,
            }],
            camera: Some(Camera {
                transform: Transform {
                    location: [0.0, 0.0, 5.0],
                    ..Default::default()
                },
                lens: 35.0,
            }),
            light: Some(Light {
                transform: Transform::default(),
                kind: "AREA".into(),
                color: [1.0, 0.8, 0.6],
                energy: 250.0,
                size: 1.5,
            }),
        };
        let session = session(&doc).unwrap();
        let snapshot = session.head();
        assert_eq!(snapshot.revision(), 0);

        let object_id = stable_id(OBJECT_ID, 0);
        let entity = snapshot.entity(object_id).unwrap();
        assert_eq!(slab_string(&snapshot, entity.name), "Cube");
        assert_eq!(entity.geometry, stable_id(GEOMETRY_ID, 0));
        let [a, _, _, x, d, _, _, y, g, _, _, z] = entity.transform;
        assert!((x - 1.0).abs() < 1e-5 && (y - 2.0).abs() < 1e-5 && (z - 3.0).abs() < 1e-5);
        assert!(a.abs() < 1e-5 && (d - 2.0).abs() < 1e-5 && g.abs() < 1e-5);

        let view = snapshot.mesh_view(entity.geometry).unwrap();
        assert_eq!(view.positions.len(), 4);
        assert_eq!(view.triangle(1), Some([0, 2, 3]));
        assert_eq!(view.slots.len(), 1);
        assert_eq!(view.slots[0], stable_id(MATERIAL_ID, 0));

        let graph = snapshot.material(view.slots[0]).unwrap();
        assert_eq!(graph.nodes.len(), 3);
        assert_eq!(graph.nodes[&1].ty, "principled_bsdf");
        assert_eq!(graph.nodes[&2].ty, "noise_texture");
        assert_eq!(graph.nodes[&3].ty, "bump");
        assert_eq!(
            graph.nodes[&1].params.get("base_color"),
            Some(&Value::F3([0.2, 0.4, 0.6]))
        );
        assert_eq!(graph.nodes[&1].params.get("alpha"), Some(&Value::F32(0.8)));
        assert_eq!(
            graph.nodes[&1].params["emission_color"],
            Value::F3([1., 0.5, 0.])
        );
        assert_eq!(graph.nodes[&1].params["emission_strength"], Value::F32(4.));
        assert_eq!(graph.nodes[&1].params["transmission"], Value::F32(0.25));
        assert_eq!(graph.nodes[&2].params.get("scale"), Some(&Value::F32(4.0)));
        assert_eq!(
            graph.nodes[&3].params.get("strength"),
            Some(&Value::F32(0.25))
        );
        assert!(graph.links.iter().any(|link| {
            link.src == 2 && link.out == "fac" && link.dst == 3 && link.inlet == "height"
        }));
        assert!(graph.links.iter().any(|link| {
            link.src == 3 && link.out == "normal" && link.dst == 1 && link.inlet == "normal"
        }));

        let camera_id = stable_id(CAMERA_ID, 0);
        let camera_entity = snapshot.entity(camera_id).unwrap();
        assert_eq!(slab_string(&snapshot, camera_entity.name), "Camera");
        assert_eq!(camera_entity.transform[11], 5.0);
        assert_eq!(snapshot.camera(camera_id).unwrap().lens_mm, 35.0);
        assert_eq!(snapshot.render_settings().camera, camera_id);

        let light_id = stable_id(LIGHT_ID, 0);
        assert_eq!(
            slab_string(&snapshot, snapshot.entity(light_id).unwrap().name),
            "Light"
        );
        let light = snapshot.light(light_id).unwrap();
        assert_eq!(light.kind, 4);
        assert_eq!(light.rgb, [1.0, 0.8, 0.6]);
        assert_eq!(light.energy, 250.0);
        assert_eq!((light.size_x, light.size_y), (1.5, 1.5));
    }

    #[test]
    fn missing_optional_material_uses_default_slot() {
        let doc = Document {
            meshes: vec![Object {
                name: "Plain".into(),
                geometry: quad(),
                material: None,
                ..Default::default()
            }],
            ..Default::default()
        };
        let session = session(&doc).unwrap();
        let snapshot = session.head();
        let view = snapshot
            .mesh_view(snapshot.entity(stable_id(OBJECT_ID, 0)).unwrap().geometry)
            .unwrap();
        assert_eq!(view.slots, &[DEFAULT_MATERIAL_ID][..]);
        assert!(snapshot.material(DEFAULT_MATERIAL_ID).is_some());
    }

    #[test]
    fn unsupported_light_kind_requires_fallback() {
        let doc = Document {
            light: Some(Light {
                kind: "SPOT".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let error = match session(&doc) {
            Ok(_) => panic!("expected fallback"),
            Err(error) => error,
        };
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());
    }
}
