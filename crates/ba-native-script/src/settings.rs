//! Project bpy facade studio settings onto the evaluated BSG1 scene.

use anyhow::{Context, ensure};
use ba_scene_graph as bsg;
use bsg::shader::{Link, Node, Value as ShaderValue};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

const CAMERA_ID: u8 = 0x20;
const LIGHT_ID: u8 = 0x30;
const EMPTY_ID: u8 = 0x60;

fn find<'a>(records: &'a Value, name: &str) -> Option<&'a Value> {
    records
        .as_array()?
        .iter()
        .find(|record| record["name"].as_str() == Some(name))
}

fn number(value: &Value, default: f32, what: &str) -> anyhow::Result<f32> {
    if value.is_null() {
        return Ok(default);
    }
    let number = value
        .as_f64()
        .with_context(|| format!("{what} must be a number"))? as f32;
    ensure!(number.is_finite(), "{what} must be finite");
    Ok(number)
}

fn u32_field(value: &Value, default: u32, what: &str) -> anyhow::Result<u32> {
    if value.is_null() {
        return Ok(default);
    }
    let number = value
        .as_f64()
        .with_context(|| format!("{what} must be a number"))?;
    ensure!(
        number.is_finite() && (0.0..=f64::from(u32::MAX)).contains(&number),
        "invalid {what}"
    );
    Ok(number as u32)
}

fn i32_field(value: &Value, default: i32, what: &str) -> anyhow::Result<i32> {
    if value.is_null() {
        return Ok(default);
    }
    let number = value
        .as_f64()
        .with_context(|| format!("{what} must be a number"))?;
    ensure!(
        number.is_finite() && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&number),
        "invalid {what}"
    );
    Ok(number as i32)
}

fn color3(value: &Value, default: [f32; 3], what: &str) -> anyhow::Result<[f32; 3]> {
    if value.is_null() {
        return Ok(default);
    }
    let values = value
        .as_array()
        .with_context(|| format!("{what} must be an array"))?;
    ensure!(values.len() >= 3, "{what} must have three components");
    Ok([
        number(&values[0], 0.0, what)?,
        number(&values[1], 0.0, what)?,
        number(&values[2], 0.0, what)?,
    ])
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let next = a % b;
        a = b;
        b = next;
    }
    a
}

fn fps_rational(value: &Value, default: [u32; 2]) -> anyhow::Result<[u32; 2]> {
    if value.is_null() {
        return Ok(default);
    }
    if let Some(fps) = value.as_u64() {
        ensure!(fps > 0 && fps <= u64::from(u32::MAX), "invalid render fps");
        return Ok([fps as u32, 1]);
    }
    let fps = value.as_f64().context("render fps must be a number")?;
    ensure!(fps.is_finite() && fps > 0.0, "invalid render fps");
    let denominator = 1000u64;
    let rounded = (fps * denominator as f64).round();
    ensure!(
        rounded >= 1.0 && rounded <= (u32::MAX as f64) * denominator as f64,
        "invalid render fps"
    );
    let mut numerator = rounded as u64;
    let mut denominator = denominator;
    let divisor = gcd(numerator, denominator);
    numerator /= divisor;
    denominator /= divisor;
    ensure!(
        numerator <= u64::from(u32::MAX) && denominator <= u64::from(u32::MAX),
        "invalid render fps"
    );
    Ok([numerator as u32, denominator as u32])
}

fn fps_pair(value: &Value, base: &Value, default: [u32; 2]) -> anyhow::Result<[u32; 2]> {
    let fps = fps_rational(value, default)?;
    if base.is_null() {
        return Ok(fps);
    }
    let base = base.as_f64().context("render fps_base must be a number")?;
    ensure!(base.is_finite() && base > 0.0, "invalid render fps_base");
    let base_scaled = (base * 1000.0).round();
    ensure!(
        base_scaled >= 1.0 && base_scaled <= (u32::MAX as f64) * 1000.0,
        "invalid render fps_base"
    );
    let numerator = u64::from(fps[0])
        .checked_mul(1000)
        .context("render fps overflow")?;
    let denominator = u64::from(fps[1])
        .checked_mul(base_scaled as u64)
        .context("render fps_base overflow")?;
    let divisor = gcd(numerator, denominator);
    let numerator = numerator / divisor;
    let denominator = denominator / divisor;
    ensure!(
        numerator <= u64::from(u32::MAX) && denominator <= u64::from(u32::MAX),
        "invalid render fps"
    );
    Ok([numerator as u32, denominator as u32])
}

fn transform(record: &Value) -> anyhow::Result<crate::Transform> {
    serde_json::from_value::<crate::Transform>(record.clone()).context("invalid transform")
}

fn entity_name(scene: &mut bsg::Scene, entity: &mut bsg::Entity, name: &str) -> anyhow::Result<()> {
    if !name.is_empty() {
        entity.name = scene.resources.string(name)?;
    }
    Ok(())
}

fn background_graph(color: [f32; 3], strength: f32) -> bsg::MaterialGraph {
    let params = BTreeMap::from([
        ("color", ShaderValue::F3(color)),
        ("strength", ShaderValue::F32(strength)),
    ]);
    bsg::MaterialGraph {
        nodes: BTreeMap::from([(
            1,
            Node {
                ty: "background_shader",
                params,
            },
        )]),
        links: vec![Link {
            src: 1,
            out: "background",
            dst: 0,
            inlet: "surface",
        }],
    }
}

fn project_camera(
    studio: &Value,
    record: &Value,
    index: u32,
    scene: &mut bsg::Scene,
) -> anyhow::Result<()> {
    let name = record["name"].as_str().unwrap_or_default();
    let data_name = record["data"]
        .as_str()
        .with_context(|| format!("camera object {name:?} has no data"))?;
    let data = find(&studio["cameras"], data_name)
        .with_context(|| format!("missing camera data {data_name:?}"))?;
    let transform = transform(record)?;
    let id = crate::graph::stable_id(CAMERA_ID, index);
    let mut entity = bsg::Entity::new(id);
    entity.transform = crate::graph::transform_affine(&transform);
    entity_name(scene, &mut entity, name)?;

    let projection = match data["type"].as_str().unwrap_or("PERSP") {
        "PERSP" => 1,
        "ORTHO" => 2,
        other => return Err(crate::fallback(format!("bpy.data.cameras: {other}"))),
    };
    let lens_mm = number(&data["lens"], 50.0, "camera lens")?;
    ensure!(lens_mm > 0.0, "camera lens must be positive");
    let sensor_x_mm = number(&data["sensor_width"], 36.0, "camera sensor width")?;
    let sensor_y_mm = number(&data["sensor_height"], 24.0, "camera sensor height")?;
    ensure!(
        sensor_x_mm > 0.0 && sensor_y_mm > 0.0,
        "camera sensor must be positive"
    );
    let near = number(&data["clip_start"], 0.1, "camera clip start")?;
    let far = number(&data["clip_end"], 1000.0, "camera clip end")?;
    ensure!(
        near > 0.0 && far > near,
        "camera clip range must be positive"
    );
    let ortho_scale = number(&data["ortho_scale"], 6.0, "camera ortho scale")?;
    ensure!(ortho_scale > 0.0, "camera ortho scale must be positive");
    let shift_x = number(&data["shift_x"], 0.0, "camera shift_x")?;
    let shift_y = number(&data["shift_y"], 0.0, "camera shift_y")?;
    let dof = &data["dof"];
    let use_dof = dof["use_dof"].as_bool().unwrap_or(false);
    let focus_m = number(&dof["focus_distance"], 10.0, "camera focus distance")?;
    ensure!(focus_m >= 0.0, "camera focus distance must be non-negative");
    let aperture_fstop = number(&dof["aperture_fstop"], 2.8, "camera aperture fstop")?;
    ensure!(
        aperture_fstop >= 0.0,
        "camera aperture fstop must be non-negative"
    );
    let fstop = if use_dof { aperture_fstop } else { 0.0 };

    scene.entities.insert(id, entity);
    scene.cameras.insert(
        id,
        bsg::Camera {
            entity: id,
            projection,
            fit: 0,
            lens_mm,
            sensor_x_mm,
            sensor_y_mm,
            shift_x,
            shift_y,
            ortho_scale,
            near,
            far,
            focus_m,
            fstop,
            aperture_ratio: 1.0,
            blade_rotation: 0.0,
            blades: 0,
            options: bsg::NULL,
        },
    );
    Ok(())
}

fn project_light(
    studio: &Value,
    record: &Value,
    index: u32,
    scene: &mut bsg::Scene,
) -> anyhow::Result<()> {
    let name = record["name"].as_str().unwrap_or_default();
    let data_name = record["data"]
        .as_str()
        .with_context(|| format!("light object {name:?} has no data"))?;
    let data = find(&studio["lights"], data_name)
        .with_context(|| format!("missing light data {data_name:?}"))?;
    let transform = transform(record)?;
    let id = crate::graph::stable_id(LIGHT_ID, index);
    let mut entity = bsg::Entity::new(id);
    entity.transform = crate::graph::transform_affine(&transform);
    entity_name(scene, &mut entity, name)?;

    let kind_name = data["type"].as_str().unwrap_or("POINT");
    let default_energy = if kind_name == "SUN" { 1.0 } else { 10.0 };
    let energy = number(&data["energy"], default_energy, "light energy")?;
    ensure!(energy >= 0.0, "light energy must be non-negative");
    let rgb = color3(&data["color"], [1.0; 3], "light color")?;
    let size = number(&data["size"], 1.0, "light size")?;
    ensure!(size >= 0.0, "light size must be non-negative");

    let (kind, size_x, size_y, radius, sun_angle) = match kind_name {
        "POINT" => {
            let radius = if data.get("shadow_soft_size").is_some() {
                number(&data["shadow_soft_size"], size, "light radius")?
            } else {
                size
            };
            ensure!(radius >= 0.0, "light radius must be non-negative");
            (1, 0.0, 0.0, radius, 0.0)
        }
        "SUN" => {
            let angle = if data.get("angle").is_some() {
                number(&data["angle"], size, "light angle")?
            } else {
                size
            };
            ensure!(
                (0.0..=std::f32::consts::PI).contains(&angle),
                "invalid sun light angle"
            );
            (2, 0.0, 0.0, 0.0, angle)
        }
        "AREA" => {
            let size_y = if data["shape"].as_str() == Some("RECTANGLE") {
                number(&data["size_y"], size, "light size_y")?
            } else {
                size
            };
            ensure!(
                size > 0.0 && size_y > 0.0,
                "area light size must be positive"
            );
            (4, size, size_y, 0.0, 0.0)
        }
        other => return Err(crate::fallback(format!("bpy.data.lights: {other}"))),
    };

    scene.entities.insert(id, entity);
    scene.lights.insert(
        id,
        bsg::Light {
            entity: id,
            kind,
            flags: 0,
            rgb,
            energy,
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
    Ok(())
}

fn project_empty(record: &Value, index: u32, scene: &mut bsg::Scene) -> anyhow::Result<()> {
    let name = record["name"].as_str().unwrap_or_default();
    let transform = transform(record)?;
    let id = crate::graph::stable_id(EMPTY_ID, index);
    let mut entity = bsg::Entity::new(id);
    entity.transform = crate::graph::transform_affine(&transform);
    entity_name(scene, &mut entity, name)?;
    scene.entities.insert(id, entity);
    Ok(())
}

fn project_world(
    studio: &Value,
    scene_value: &Value,
    scene: &mut bsg::Scene,
) -> anyhow::Result<()> {
    let Some(world_name) = scene_value["world"]
        .as_str()
        .filter(|name| !name.is_empty())
    else {
        return Ok(());
    };
    let world = find(&studio["worlds"], world_name)
        .with_context(|| format!("missing world {world_name:?}"))?;
    if world["use_nodes"].as_bool().unwrap_or(false) {
        let graph = crate::shader::compile(&world["tree"], &studio["images"], scene)
            .with_context(|| format!("world {world_name:?}"))?;
        scene.world.shader = scene.resources.material(&graph)?;
    } else {
        let color = color3(&world["color"], [0.05; 3], "world color")?;
        let graph = background_graph(color, 1.0);
        scene.world.shader = scene.resources.material(&graph)?;
    }
    scene.world.rotation = bsg::IDENTITY;
    scene.world.strength = 1.0;
    scene.world.visibility = 63;
    Ok(())
}

fn project_scene(
    _studio: &Value,
    scene_value: &Value,
    cameras: &HashMap<String, bsg::Id>,
    scene: &mut bsg::Scene,
) -> anyhow::Result<()> {
    if !scene_value["frame_current"].is_null() {
        scene.frame = i32_field(&scene_value["frame_current"], scene.frame, "frame_current")?;
    }

    let render = &scene_value["render"];
    if !render.is_null() {
        if let Some(engine) = render["engine"].as_str()
            && engine != "CYCLES"
        {
            return Err(crate::fallback(format!("render engine {engine:?}")));
        }
        if render["film_transparent"].as_bool().unwrap_or(false) {
            return Err(crate::fallback("film_transparent"));
        }
        let resolution_x = u32_field(&render["resolution_x"], scene.render.width, "resolution_x")?;
        let resolution_y = u32_field(&render["resolution_y"], scene.render.height, "resolution_y")?;
        ensure!(
            resolution_x > 0 && resolution_y > 0,
            "render resolution must be positive"
        );
        let percentage = u32_field(
            &render["resolution_percentage"],
            100,
            "resolution_percentage",
        )?;
        ensure!(percentage > 0, "resolution_percentage must be positive");
        let width = (u64::from(resolution_x) * u64::from(percentage) / 100).max(1);
        let height = (u64::from(resolution_y) * u64::from(percentage) / 100).max(1);
        scene.render.width = u32::try_from(width).context("render width overflow")?;
        scene.render.height = u32::try_from(height).context("render height overflow")?;
        scene.fps = fps_pair(&render["fps"], &render["fps_base"], scene.fps)?;
    }

    let cycles = &scene_value["cycles"];
    if !cycles.is_null() && !cycles["samples"].is_null() {
        let samples = u32_field(&cycles["samples"], scene.render.samples, "cycles samples")?;
        ensure!(samples > 0, "cycles samples must be positive");
        scene.render.samples = samples;
    }

    if let Some(camera_name) = scene_value["camera"]
        .as_str()
        .filter(|name| !name.is_empty())
    {
        let camera = cameras
            .get(camera_name)
            .copied()
            .with_context(|| format!("missing scene camera {camera_name:?}"))?;
        scene.render.camera = camera;
    }

    let view = &scene_value["view_settings"];
    if !view.is_null() {
        if let Some(name) = view["view_transform"]
            .as_str()
            .filter(|name| !name.is_empty())
        {
            scene.color.view = scene.resources.string(name)?;
        }
        if let Some(name) = view["look"].as_str().filter(|name| !name.is_empty()) {
            scene.color.look = scene.resources.string(name)?;
        }
        if !view["exposure"].is_null() {
            scene.color.exposure = number(&view["exposure"], 0.0, "view exposure")?;
        }
        if !view["gamma"].is_null() {
            let gamma = number(&view["gamma"], 1.0, "view gamma")?;
            ensure!(gamma > 0.0, "view gamma must be positive");
            scene.color.gamma = gamma;
        }
    }
    Ok(())
}

pub(crate) fn project(studio: &Value, scene: &mut bsg::Scene) -> anyhow::Result<()> {
    let mut cameras = HashMap::new();
    if let Some(objects) = studio["objects"].as_array() {
        let mut camera_index = 0u32;
        let mut light_index = 0u32;
        let mut empty_index = 0u32;
        for record in objects {
            if record["linked"].as_bool() == Some(false) {
                continue;
            }
            let ty = record["type"]
                .as_str()
                .context("studio object is missing a type")?;
            match ty {
                "CAMERA" => {
                    project_camera(studio, record, camera_index, scene)?;
                    let name = record["name"].as_str().unwrap_or_default();
                    cameras.insert(
                        name.to_owned(),
                        crate::graph::stable_id(CAMERA_ID, camera_index),
                    );
                    camera_index = camera_index.checked_add(1).context("too many cameras")?;
                }
                "LIGHT" => {
                    project_light(studio, record, light_index, scene)?;
                    light_index = light_index.checked_add(1).context("too many lights")?;
                }
                "EMPTY" => {
                    project_empty(record, empty_index, scene)?;
                    empty_index = empty_index.checked_add(1).context("too many empties")?;
                }
                "MESH" | "FONT" | "ARMATURE" => {}
                other => return Err(crate::fallback(format!("bpy.data.objects: {other}"))),
            }
        }
    }
    let scene_value = &studio["scene"];
    project_world(studio, scene_value, scene)?;
    project_scene(studio, scene_value, &cameras, scene)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn slab_string(snapshot: &bsg::Snapshot, hash: bsg::H) -> String {
        let bytes = snapshot.bytes(hash).unwrap();
        assert_eq!(u32::from_le_bytes(bytes[..4].try_into().unwrap()), 1);
        let len = usize::try_from(u32::from_le_bytes(bytes[4..8].try_into().unwrap())).unwrap();
        std::str::from_utf8(&bytes[8..8 + len]).unwrap().to_owned()
    }

    #[test]
    fn projects_studio_settings_and_replaces_placeholders() {
        let mut scene = bsg::Scene {
            frame: 1,
            render: bsg::RenderSettings {
                camera: crate::graph::stable_id(CAMERA_ID, 0),
                ..scene_default_render()
            },
            ..bsg::Scene::default()
        };
        let studio = json!({
            "objects": [
                {"type":"CAMERA","name":"Cam","data":"CamData","linked":true,
                 "location":[1,2,3],"rotation":[0,0,0],"scale":[1,1,1]},
                {"type":"EMPTY","name":"Rig","data":null,"linked":true,
                 "location":[4,5,6],"rotation":[0,0,0.5],"scale":[1,1,1]},
                {"type":"MESH","name":"Cube","data":"Cube","linked":true,
                 "location":[0,0,0],"rotation":[0,0,0],"scale":[1,1,1]},
                {"type":"LIGHT","name":"Key","data":"KeyData","linked":true,
                 "location":[7,8,9],"rotation":[0,0,0],"scale":[1,1,1]},
                {"type":"LIGHT","name":"Hidden","data":"KeyData","linked":false,
                 "location":[0,0,0],"rotation":[0,0,0],"scale":[1,1,1]}
            ],
            "cameras": [
                {"name":"CamData","lens":35,
                 "dof":{"use_dof":true,"focus_distance":3.5,"aperture_fstop":4.0}}
            ],
            "lights": [
                {"name":"KeyData","type":"AREA","energy":250,"size":2.5,"color":[1,0.8,0.6]}
            ],
            "worlds": [
                {"name":"World","use_nodes":false,"tree":{},"color":[0.1,0.2,0.3]}
            ],
            "images": [],
            "scene": {
                "frame_current": 7,
                "frame_start": 1,
                "frame_end": 250,
                "camera": "Cam",
                "world": "World",
                "render": {
                    "resolution_x": 800,
                    "resolution_y": 450,
                    "resolution_percentage": 50,
                    "fps": 24
                },
                "cycles": {"samples": 16},
                "view_settings": {
                    "view_transform": "AgX",
                    "look": "AgX - Medium High Contrast",
                    "exposure": 1.5,
                    "gamma": 2.2
                }
            }
        });
        project(&studio, &mut scene).unwrap();
        let snapshot = scene.build().unwrap();

        assert_eq!(snapshot.root_record().frame, 7);
        let render = snapshot.render_settings();
        assert_eq!((render.width, render.height), (400, 225));
        assert_eq!(render.samples, 16);
        assert_eq!(render.camera, crate::graph::stable_id(CAMERA_ID, 0));
        let color = snapshot.color_config();
        assert_eq!(slab_string(&snapshot, color.view), "AgX");
        assert_eq!(
            slab_string(&snapshot, color.look),
            "AgX - Medium High Contrast"
        );
        assert!((color.exposure - 1.5).abs() < 1e-5);
        assert!((color.gamma - 2.2).abs() < 1e-5);

        let camera_id = crate::graph::stable_id(CAMERA_ID, 0);
        let camera_entity = snapshot.entity(camera_id).unwrap();
        assert_eq!(slab_string(&snapshot, camera_entity.name), "Cam");
        assert_eq!(camera_entity.transform[3], 1.0);
        assert_eq!(camera_entity.transform[7], 2.0);
        assert_eq!(camera_entity.transform[11], 3.0);
        let camera = snapshot.camera(camera_id).unwrap();
        assert_eq!(camera.lens_mm, 35.0);
        assert_eq!(camera.focus_m, 3.5);
        assert_eq!(camera.fstop, 4.0);

        let light_id = crate::graph::stable_id(LIGHT_ID, 0);
        let light_entity = snapshot.entity(light_id).unwrap();
        assert_eq!(slab_string(&snapshot, light_entity.name), "Key");
        let light = snapshot.light(light_id).unwrap();
        assert_eq!(light.kind, 4);
        assert_eq!(light.energy, 250.0);
        assert_eq!((light.size_x, light.size_y), (2.5, 2.5));
        assert_eq!(light.rgb, [1.0, 0.8, 0.6]);
        assert!(
            snapshot
                .light(crate::graph::stable_id(LIGHT_ID, 1))
                .is_none()
        );

        let empty_id = crate::graph::stable_id(EMPTY_ID, 0);
        let empty = snapshot.entity(empty_id).unwrap();
        assert_eq!(slab_string(&snapshot, empty.name), "Rig");
        assert_eq!(empty.transform[3], 4.0);

        let world = snapshot.world();
        assert_eq!(world.strength, 1.0);
        let bytes = snapshot.bytes(world.shader).unwrap();
        let strings_hash: bsg::H = bytes[32..64].try_into().unwrap();
        let graph =
            bsg::MaterialGraph::decode(bytes, snapshot.bytes(strings_hash).unwrap()).unwrap();
        let background = graph.nodes.get(&1).unwrap();
        assert_eq!(background.ty, "background_shader");
        assert_eq!(
            background.params.get("color"),
            Some(&ShaderValue::F3([0.1, 0.2, 0.3]))
        );
    }

    fn scene_default_render() -> bsg::RenderSettings {
        bsg::Scene::default().render
    }

    #[test]
    fn adds_extra_cameras_and_lights_and_selects_scene_camera() {
        let mut scene = bsg::Scene::default();
        let studio = json!({
            "objects": [
                {"type":"CAMERA","name":"Cam1","data":"C1","linked":true},
                {"type":"CAMERA","name":"Cam2","data":"C2","linked":true},
                {"type":"LIGHT","name":"L1","data":"L","linked":true},
                {"type":"LIGHT","name":"L2","data":"L","linked":true}
            ],
            "cameras": [
                {"name":"C1","lens":20},
                {"name":"C2","lens":85,
                 "dof":{"use_dof":false,"focus_distance":10,"aperture_fstop":2.8}}
            ],
            "lights": [
                {"name":"L","type":"POINT","energy":50,"size":0.5,"color":[1,1,1]}
            ],
            "worlds": [],
            "images": [],
            "scene": {
                "frame_current": 1,
                "camera": "Cam2",
                "world": null,
                "render": {"resolution_x": 64, "resolution_y": 64,
                           "resolution_percentage": 100, "fps": 30},
                "cycles": {"samples": 8},
                "view_settings": {"view_transform": "Standard", "look": "None",
                                  "exposure": 0, "gamma": 1}
            }
        });
        project(&studio, &mut scene).unwrap();
        let snapshot = scene.build().unwrap();
        let first = crate::graph::stable_id(CAMERA_ID, 0);
        let second = crate::graph::stable_id(CAMERA_ID, 1);
        assert_eq!(snapshot.camera(first).unwrap().lens_mm, 20.0);
        assert_eq!(snapshot.camera(first).unwrap().fstop, 0.0);
        assert_eq!(snapshot.camera(second).unwrap().lens_mm, 85.0);
        assert_eq!(snapshot.render_settings().camera, second);
        assert_eq!(snapshot.render_settings().samples, 8);
        let light1 = crate::graph::stable_id(LIGHT_ID, 0);
        let light2 = crate::graph::stable_id(LIGHT_ID, 1);
        assert_eq!(snapshot.light(light1).unwrap().kind, 1);
        assert_eq!(snapshot.light(light1).unwrap().radius, 0.5);
        assert!(snapshot.light(light2).is_some());
        assert_eq!(snapshot.root_record().fps_num, 30);
        assert_eq!(snapshot.root_record().fps_den, 1);
    }

    #[test]
    fn unsupported_light_and_camera_types_require_fallback() {
        let mut scene = bsg::Scene::default();
        let spot = json!({
            "objects": [{"type":"LIGHT","name":"S","data":"S","linked":true}],
            "lights": [{"name":"S","type":"SPOT","energy":10,"size":1,"color":[1,1,1]}],
            "scene": {}
        });
        let error = project(&spot, &mut scene).unwrap_err();
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());

        let mut scene = bsg::Scene::default();
        let pano = json!({
            "objects": [{"type":"CAMERA","name":"P","data":"P","linked":true}],
            "cameras": [{"name":"P","type":"PANO","lens":50}],
            "scene": {}
        });
        let error = project(&pano, &mut scene).unwrap_err();
        assert!(error.downcast_ref::<crate::FallbackRequired>().is_some());
    }
}
