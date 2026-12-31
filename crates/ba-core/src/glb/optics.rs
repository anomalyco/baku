//! glTF 2.0 cameras and KHR_lights_punctual for the evaluated BSG1 frame.
//!
//! BSG1 stores world-space optics in Blender's Z-up units. Cameras and lights
//! share Blender's local -Z forward, +Y up convention with glTF, so converting
//! their world matrices to +Y up left-multiplies the axis conversion [x,z,-y].
//! Photometric intensities use the glTF exporter's SPEC mode (683 lm/W);
//! BSG1 light energy has already folded in light area and exposure.
use anyhow::{Context, Result, bail, ensure};
use ba_data_abi::scene_graph::{Camera, Entity, Light, RenderSettings, Scene};
use glam::DVec3;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::f64::consts::PI;

const WATTS_TO_LUMENS: f64 = 683.0;
const SPHERE: f64 = 4.0 * PI;

/// Append camera and punctual light nodes, their root definitions, and the
/// required root extension metadata. Mesh nodes are owned by the caller.
#[allow(dead_code)]
pub(super) fn append(scene: &Scene, root: &mut Value, nodes: &mut Vec<Value>) -> Result<()> {
    let options = super::ExportOptions::default();
    let entities = super::EntityNotes::new();
    append_with(scene, root, nodes, &options, &entities)
}

pub(super) fn append_with(
    scene: &Scene,
    root: &mut Value,
    nodes: &mut Vec<Value>,
    options: &super::ExportOptions,
    entities: &super::EntityNotes,
) -> Result<()> {
    ensure!(root.is_object(), "GLB root must be an object");
    let mut cameras = BTreeMap::new();
    for camera in scene.cameras.values() {
        ensure!(
            scene.entities.contains_key(&camera.entity),
            "camera is missing its entity"
        );
        cameras.insert(camera.entity, camera);
    }
    let mut lights = BTreeMap::new();
    for light in scene.lights.values() {
        ensure!(
            scene.entities.contains_key(&light.entity),
            "light is missing its entity"
        );
        lights.insert(light.entity, light);
    }
    for entity in scene.entities.values().filter(|e| super::exportable(e)) {
        let note = entities.get(&entity.id);
        if let Some(camera) = cameras.get(&entity.id).copied() {
            if options.cameras {
                append_camera(scene, entity, camera, root, nodes, options.y_up, note)?;
            }
        } else if let Some(light) = lights.get(&entity.id).copied()
            && options.lights
        {
            append_light(scene, entity, light, root, nodes, options.y_up, note)?;
        }
    }
    Ok(())
}

fn append_camera(
    scene: &Scene,
    entity: &Entity,
    camera: &Camera,
    root: &mut Value,
    nodes: &mut Vec<Value>,
    y_up: bool,
    note: Option<&super::EntityNote>,
) -> Result<()> {
    let name = super::name(scene, entity)?;
    let mut definition = camera_definition(camera, &scene.render)?;
    if let Some(name) = &name {
        definition["name"] = json!(name);
    }
    if let Some(extras) = note.and_then(|note| note.camera_extras.as_ref()) {
        definition["extras"] = extras.clone();
    }
    let mut node = json!({});
    if let Some(name) = &name {
        node["name"] = json!(name);
    }
    transform(&mut node, entity.transform, y_up)?;
    let index = push_array(root, "cameras", definition)?;
    node["camera"] = json!(index);
    nodes.push(node);
    Ok(())
}

fn append_light(
    scene: &Scene,
    entity: &Entity,
    light: &Light,
    root: &mut Value,
    nodes: &mut Vec<Value>,
    y_up: bool,
    note: Option<&super::EntityNote>,
) -> Result<()> {
    let name = super::name(scene, entity)?;
    let mut node = json!({});
    if let Some(name) = &name {
        node["name"] = json!(name);
    }
    transform(&mut node, entity.transform, y_up)?;
    if let Some(mut definition) = light_definition(light)? {
        if let Some(range) = note.and_then(|n| n.light_range)
            && range.is_finite()
            && range > 0.0
            && matches!(light.kind, 1 | 3)
        {
            definition["range"] = json!(range);
        }
        if let Some(name) = &name {
            definition["name"] = json!(name);
        }
        if let Some(extras) = note.and_then(|note| note.light_extras.as_ref()) {
            definition["extras"] = extras.clone();
        }
        let index = push_light(root, definition)?;
        node["extensions"] = json!({"KHR_lights_punctual":{"light":index}});
    }
    // Area lights have no KHR_lights_punctual equivalent. Keep the evaluated
    // node transform as a plain node, as the reference exporter does, rather
    // than approximating it with a punctual light.
    nodes.push(node);
    Ok(())
}

fn camera_definition(camera: &Camera, render: &RenderSettings) -> Result<Value> {
    ensure!(
        render.width > 0
            && render.height > 0
            && render.aspect.iter().all(|v| v.is_finite() && *v > 0.0),
        "invalid render aspect"
    );
    ensure!(
        camera.fit <= 2
            && camera.lens_mm.is_finite()
            && camera.lens_mm > 0.0
            && camera.sensor_x_mm.is_finite()
            && camera.sensor_x_mm > 0.0
            && camera.sensor_y_mm.is_finite()
            && camera.sensor_y_mm > 0.0
            && camera.ortho_scale.is_finite()
            && camera.ortho_scale > 0.0
            && camera.near.is_finite()
            && camera.far.is_finite()
            && camera.near > 0.0
            && camera.far > camera.near,
        "invalid camera optics"
    );
    let width = f64::from(render.width) * f64::from(render.aspect[0]);
    let height = f64::from(render.height) * f64::from(render.aspect[1]);
    ensure!(
        width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0,
        "invalid render aspect"
    );
    let aspect = width / height;
    let znear = f64::from(camera.near);
    let zfar = f64::from(camera.far);
    match camera.projection {
        1 => {
            // Blender's sensor fit: AUTO and HORIZONTAL use the width,
            // VERTICAL uses the height. Its angle is stored in f32.
            let sensor = if camera.fit == 2 {
                camera.sensor_y_mm
            } else {
                camera.sensor_x_mm
            };
            // atan(f32) differs by one ULP across libm implementations.
            // Work directly with the half-angle tangent in f64, rounding
            // only the final field of view to Blender's scalar precision.
            let horizontal = camera.fit == 1 || (camera.fit == 0 && width >= height);
            let tangent = f64::from(sensor) / (2. * f64::from(camera.lens_mm));
            let vertical = if horizontal {
                tangent / aspect
            } else {
                tangent
            };
            let yfov = (2. * vertical.atan()) as f32;
            ensure!(
                aspect.is_finite() && yfov.is_finite(),
                "non-finite camera projection"
            );
            Ok(json!({
                "type": "perspective",
                "perspective": {
                    "aspectRatio": aspect,
                    "yfov": yfov,
                    "znear": znear,
                    "zfar": zfar,
                },
            }))
        }
        2 => {
            let scale = f64::from(camera.ortho_scale);
            let longest = width.max(height);
            let xmag = scale * (width / longest) / 2.0;
            let ymag = scale * (height / longest) / 2.0;
            ensure!(
                xmag.is_finite() && ymag.is_finite(),
                "non-finite camera projection"
            );
            Ok(json!({
                "type": "orthographic",
                "orthographic": {
                    "xmag": xmag,
                    "ymag": ymag,
                    "znear": znear,
                    "zfar": zfar,
                },
            }))
        }
        other => bail!("unsupported BSG1 camera projection {other}"),
    }
}

fn light_definition(light: &Light) -> Result<Option<Value>> {
    ensure!(
        light.rgb.iter().all(|v| v.is_finite()) && light.energy.is_finite() && light.energy >= 0.0,
        "invalid light parameters"
    );
    let kind = match light.kind {
        1 => "point",
        2 => "directional",
        3 => "spot",
        4 => return Ok(None),
        other => bail!("unsupported BSG1 light kind {other}"),
    };
    let energy = f64::from(light.energy);
    let intensity = if light.kind == 2 {
        energy * WATTS_TO_LUMENS
    } else {
        energy * WATTS_TO_LUMENS / SPHERE
    };
    ensure!(intensity.is_finite(), "non-finite light intensity");
    // glTF restricts color to [0,1]. Preserve radiance from overbright
    // linear Blender colors by transferring their maximum to intensity.
    let peak = light.rgb.into_iter().fold(1_f32, f32::max);
    let intensity = intensity * f64::from(peak);
    let color = light.rgb.map(|v| f64::from(v.max(0.)) / f64::from(peak));
    let mut value = json!({
        "type": kind,
        "color": color,
        "intensity": intensity,
    });
    if light.kind == 3 {
        ensure!(
            light.spot_angle.is_finite()
                && (0.0..=std::f32::consts::PI).contains(&light.spot_angle)
                && light.blend.is_finite()
                && (0.0..=1.0).contains(&light.blend),
            "invalid spot light parameters"
        );
        // glTF requires a strictly positive cone, with inner < outer.
        let outer = (f64::from(light.spot_angle) * 0.5).clamp(1e-6, std::f64::consts::FRAC_PI_2);
        let inner = outer * (1. - f64::from(light.blend).max(1e-6));
        ensure!(
            outer.is_finite() && inner.is_finite() && inner >= 0.0,
            "invalid spot light parameters"
        );
        value["spot"] = json!({
            "innerConeAngle": inner,
            "outerConeAngle": outer,
        });
    }
    Ok(Some(value))
}

fn push_array(root: &mut Value, key: &str, value: Value) -> Result<usize> {
    let object = root.as_object_mut().context("GLB root must be an object")?;
    if !object.contains_key(key) || object.get(key).is_some_and(Value::is_null) {
        object.insert(key.to_owned(), Value::Array(Vec::new()));
    }
    let array = object
        .get_mut(key)
        .and_then(Value::as_array_mut)
        .with_context(|| format!("GLB root '{key}' must be an array"))?;
    let index = array.len();
    array.push(value);
    Ok(index)
}

fn push_light(root: &mut Value, light: Value) -> Result<usize> {
    let index = {
        let object = root.as_object_mut().context("GLB root must be an object")?;
        let extensions = object.entry("extensions").or_insert_with(|| json!({}));
        if extensions.is_null() {
            *extensions = json!({});
        }
        let extensions = extensions
            .as_object_mut()
            .context("GLB root extensions must be an object")?;
        let punctual = extensions
            .entry("KHR_lights_punctual")
            .or_insert_with(|| json!({}));
        if punctual.is_null() {
            *punctual = json!({});
        }
        let punctual = punctual
            .as_object_mut()
            .context("KHR_lights_punctual must be an object")?;
        if !punctual.contains_key("lights") || punctual.get("lights").is_some_and(Value::is_null) {
            punctual.insert("lights".to_owned(), Value::Array(Vec::new()));
        }
        let lights = punctual
            .get_mut("lights")
            .and_then(Value::as_array_mut)
            .context("KHR_lights_punctual lights must be an array")?;
        let index = lights.len();
        lights.push(light);
        index
    };
    for key in ["extensionsUsed", "extensionsRequired"] {
        let object = root.as_object_mut().context("GLB root must be an object")?;
        if !object.contains_key(key) || object.get(key).is_some_and(Value::is_null) {
            object.insert(key.to_owned(), json!(["KHR_lights_punctual"]));
        } else {
            let list = object
                .get_mut(key)
                .and_then(Value::as_array_mut)
                .with_context(|| format!("GLB {key} must be an array"))?;
            if !list
                .iter()
                .any(|value| value.as_str() == Some("KHR_lights_punctual"))
            {
                list.push(json!("KHR_lights_punctual"));
            }
        }
    }
    Ok(index)
}

fn round_near(value: f64, target: f64) -> f64 {
    if (value - target).abs() <= 2.0e-6 {
        target
    } else {
        value
    }
}

/// Convert a Blender row-major affine to glTF +Y up (or keep +Z up when
/// `y_up` is false) and write its TRS, or an explicit matrix when the affine
/// cannot be decomposed without shear loss.
fn transform(node: &mut Value, affine: [f32; 12], y_up: bool) -> Result<()> {
    let t = affine.map(f64::from);
    ensure!(t.iter().all(|v| v.is_finite()), "non-finite GLB transform");
    // Affine rows are [a b c x; d e f y; g h i z]. Applying [x,z,-y] to
    // Blender's columns gives glTF columns; camera and light local axes keep
    // their -Z forward convention, so this is a left-multiplication.
    let (c0, c1, c2, translation) = if y_up {
        (
            DVec3::new(t[0], t[8], -t[4]),
            DVec3::new(t[1], t[9], -t[5]),
            DVec3::new(t[2], t[10], -t[6]),
            DVec3::new(t[3], t[11], -t[7]),
        )
    } else {
        (
            DVec3::new(t[0], t[4], t[8]),
            DVec3::new(t[1], t[5], t[9]),
            DVec3::new(t[2], t[6], t[10]),
            DVec3::new(t[3], t[7], t[11]),
        )
    };
    if let Some((translation, rotation, scale)) = decompose([c0, c1, c2], translation) {
        let mut translation = translation.to_array();
        let mut rotation = rotation;
        let mut scale = scale.to_array();
        for value in &mut translation {
            *value = round_near(*value, 0.0);
        }
        for (value, target) in rotation.iter_mut().zip([0.0, 0.0, 0.0, 1.0]) {
            *value = round_near(*value, target);
        }
        for value in &mut scale {
            *value = round_near(*value, 1.0);
        }
        if translation.iter().any(|&v| v != 0.0) {
            node["translation"] = json!(translation);
        }
        if rotation != [0.0, 0.0, 0.0, 1.0] {
            node["rotation"] = json!(rotation);
        }
        if scale.iter().any(|&v| v != 1.0) {
            node["scale"] = json!(scale);
        }
    } else {
        node["matrix"] = json!([
            c0.x,
            c0.y,
            c0.z,
            0.0,
            c1.x,
            c1.y,
            c1.z,
            0.0,
            c2.x,
            c2.y,
            c2.z,
            0.0,
            translation.x,
            translation.y,
            translation.z,
            1.0,
        ]);
    }
    Ok(())
}

/// Blender's matrix decomposition puts a negative determinant entirely into
/// the three scale signs. Matching that keeps mirrored optics equivalent and
/// keeps positive scales rounded to identity.
fn decompose(cols: [DVec3; 3], translation: DVec3) -> Option<(DVec3, [f64; 4], DVec3)> {
    let lens = cols.map(DVec3::length);
    if lens.iter().any(|&len| !len.is_finite() || len <= 1.0e-12) {
        return None;
    }
    let det = cols[0].dot(cols[1].cross(cols[2]));
    if !det.is_finite() || det == 0.0 {
        return None;
    }
    let negative = det < 0.0;
    let sign = if negative { -1.0 } else { 1.0 };
    let axes = [
        cols[0] * (sign / lens[0]),
        cols[1] * (sign / lens[1]),
        cols[2] * (sign / lens[2]),
    ];
    let tolerance = 1.0e-4;
    if axes[0].dot(axes[1]).abs() > tolerance
        || axes[0].dot(axes[2]).abs() > tolerance
        || axes[1].dot(axes[2]).abs() > tolerance
        || axes[0].dot(axes[1].cross(axes[2])) < 0.0
    {
        return None;
    }
    let rotation = quaternion(axes)?;
    let scale = DVec3::new(
        if negative { -lens[0] } else { lens[0] },
        if negative { -lens[1] } else { lens[1] },
        if negative { -lens[2] } else { lens[2] },
    );
    let factor = [scale.x, scale.y, scale.z];
    let max = lens.iter().fold(1.0f64, |m, &len| m.max(len));
    // The orthonormal axes and non-zero lengths reconstruct the columns to
    // within the orthogonality tolerance; reject sheared matrices to matrix.
    let err = axes
        .iter()
        .zip(&factor)
        .zip(cols.iter())
        .fold(0.0f64, |m, ((axis, &f), &col)| {
            m.max((*axis * f - col).length())
        });
    if !err.is_finite() || err > tolerance * max {
        return None;
    }
    Some((translation, rotation, scale))
}

fn quaternion(axes: [DVec3; 3]) -> Option<[f64; 4]> {
    let q = glam::DQuat::from_mat3(&glam::DMat3::from_cols_array_2d(
        &axes.map(|v| v.to_array()),
    ))
    .normalize();
    q.is_finite().then(|| {
        if q.w < 0. {
            (-q).to_array()
        } else {
            q.to_array()
        }
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use ba_data_abi::scene_graph::{Id, NULL, Scene};

    fn id(n: u32) -> Id {
        let mut id = [0; 16];
        id[..4].copy_from_slice(&n.to_le_bytes());
        id
    }

    fn add_entity(scene: &mut Scene, n: u32, name: &str, translation: [f32; 3]) -> Entity {
        let mut entity = Entity::new(id(n));
        entity.name = scene.resources.string(name).unwrap();
        entity.transform[3] = translation[0];
        entity.transform[7] = translation[1];
        entity.transform[11] = translation[2];
        scene.entities.insert(entity.id, entity.clone());
        entity
    }

    fn camera(entity: Id, projection: u32, fit: u32) -> Camera {
        Camera {
            entity,
            projection,
            fit,
            lens_mm: 50.0,
            sensor_x_mm: 36.0,
            sensor_y_mm: 24.0,
            shift_x: 0.1,
            shift_y: -0.2,
            ortho_scale: 15.6,
            near: 0.1,
            far: 200.0,
            focus_m: 10.0,
            fstop: 0.0,
            aperture_ratio: 1.0,
            blade_rotation: 0.0,
            blades: 0,
            options: NULL,
        }
    }

    fn light(entity: Id, kind: u32) -> Light {
        Light {
            entity,
            kind,
            flags: 0,
            rgb: [1.0, 0.888_780_3, 0.755_245_3],
            energy: 60.0,
            size_x: 0.0,
            size_y: 0.0,
            radius: 0.1,
            spot_angle: 0.610_865_24,
            blend: 0.35,
            sun_angle: 0.05,
            shader: NULL,
            options: NULL,
        }
    }

    fn approx(value: &Value, expected: f64, epsilon: f64) {
        let actual = value.as_f64().expect("numeric JSON value");
        assert!(
            (actual - expected).abs() <= epsilon,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn perspective_camera_uses_bsg1_sensor_fit_and_aspect() {
        let mut scene = Scene::default();
        scene.render.width = 1920;
        scene.render.height = 1080;
        scene.render.aspect = [1.0, 1.0];
        let entity = add_entity(&mut scene, 1, "Camera", [1.0, 2.0, 3.0]);
        scene.cameras.insert(entity.id, camera(entity.id, 1, 0));
        let mut root = json!({"extensionsUsed": ["KHR_materials_emissive_strength"]});
        let mut nodes = Vec::new();
        append(&scene, &mut root, &mut nodes).unwrap();

        let definition = &root["cameras"][0];
        assert_eq!(definition["type"], "perspective");
        assert_eq!(definition["name"], "Camera");
        let aspect = 1920.0 / 1080.0;
        approx(&definition["perspective"]["aspectRatio"], aspect, 1e-12);
        let angle = f64::from(2.0f32 * (36.0f32 / 100.0f32).atan());
        let yfov = 2.0 * ((angle * 0.5).tan() / aspect).atan();
        approx(&definition["perspective"]["yfov"], yfov, 1e-7);
        approx(
            &definition["perspective"]["znear"],
            f64::from(0.1f32),
            1e-12,
        );
        approx(&definition["perspective"]["zfar"], 200.0, 1e-12);
        assert_eq!(
            root["extensionsUsed"],
            json!(["KHR_materials_emissive_strength"])
        );
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0]["camera"], 0);
        assert_eq!(nodes[0]["name"], "Camera");
        assert_eq!(nodes[0]["translation"], json!([1.0, 3.0, -2.0]));
        approx(
            &nodes[0]["rotation"][0],
            -std::f64::consts::FRAC_1_SQRT_2,
            1e-6,
        );
        // Shifts have no glTF core equivalent and are not invented as extras.
        assert!(definition["perspective"].get("shift_x").is_none());
    }

    #[test]
    fn sensor_fit_and_portrait_aspect_match_blender_yfov() {
        let mut scene = Scene::default();
        scene.render.width = 1080;
        scene.render.height = 1920;
        scene.render.aspect = [1.0, 1.0];
        let e1 = add_entity(&mut scene, 1, "Auto", [0.0; 3]);
        let mut c1 = camera(e1.id, 1, 0);
        c1.sensor_x_mm = 32.0;
        c1.sensor_y_mm = 18.0;
        c1.lens_mm = 75.0;
        scene.cameras.insert(e1.id, c1);
        let e2 = add_entity(&mut scene, 2, "Vertical", [0.0; 3]);
        let mut c2 = camera(e2.id, 1, 2);
        c2.sensor_x_mm = 32.0;
        c2.sensor_y_mm = 18.0;
        c2.lens_mm = 75.0;
        scene.cameras.insert(e2.id, c2);
        let e3 = add_entity(&mut scene, 3, "Horizontal", [0.0; 3]);
        let mut c3 = camera(e3.id, 1, 1);
        c3.sensor_x_mm = 32.0;
        c3.sensor_y_mm = 18.0;
        c3.lens_mm = 75.0;
        scene.cameras.insert(e3.id, c3);

        let mut root = json!({});
        let mut nodes = Vec::new();
        append(&scene, &mut root, &mut nodes).unwrap();
        let aspect = 1080.0 / 1920.0;
        // AUTO portrait uses the sensor width but returns its angle directly.
        let auto_angle = 2. * (32.0f64 / 150.).atan();
        approx(&root["cameras"][0]["perspective"]["yfov"], auto_angle, 1e-7);
        // VERTICAL also returns its sensor-height angle directly.
        let vertical_angle = 2. * (18.0f64 / 150.).atan();
        approx(
            &root["cameras"][1]["perspective"]["yfov"],
            vertical_angle,
            1e-7,
        );
        // HORIZONTAL converts the sensor-width angle to a vertical FOV.
        let horizontal = 2.0 * ((auto_angle * 0.5).tan() / aspect).atan();
        approx(&root["cameras"][2]["perspective"]["yfov"], horizontal, 1e-7);
    }

    #[test]
    fn orthographic_camera_uses_longer_frame_axis_and_clip() {
        let mut scene = Scene::default();
        scene.render.width = 800;
        scene.render.height = 600;
        scene.render.aspect = [1.0, 1.0];
        let entity = add_entity(&mut scene, 1, "Ortho", [0.0; 3]);
        scene.cameras.insert(entity.id, camera(entity.id, 2, 0));
        let mut root = json!({});
        let mut nodes = Vec::new();
        append(&scene, &mut root, &mut nodes).unwrap();
        let definition = &root["cameras"][0];
        assert_eq!(definition["type"], "orthographic");
        approx(&definition["orthographic"]["xmag"], 15.6 / 2.0, 5e-7);
        approx(
            &definition["orthographic"]["ymag"],
            15.6 * (600.0 / 800.0) / 2.0,
            5e-7,
        );
        approx(
            &definition["orthographic"]["znear"],
            f64::from(0.1f32),
            1e-12,
        );
        approx(&definition["orthographic"]["zfar"], 200.0, 1e-12);
    }

    #[test]
    fn punctual_lights_convert_bsg1_energy_and_skip_area_definition() {
        use std::f64::consts::PI;
        let mut scene = Scene::default();
        let point = add_entity(&mut scene, 1, "Point", [0.0; 3]);
        scene.lights.insert(point.id, light(point.id, 1));
        let sun = add_entity(&mut scene, 2, "Sun", [0.0; 3]);
        scene.lights.insert(sun.id, {
            let mut value = light(sun.id, 2);
            value.energy = 3.0;
            value.rgb = [1.0, 0.94, 0.84];
            value
        });
        let spot = add_entity(&mut scene, 3, "Spot", [0.0; 3]);
        scene.lights.insert(spot.id, {
            let mut value = light(spot.id, 3);
            value.energy = 1900.0;
            value.rgb = [0.42, 0.82, 1.0];
            value
        });
        let area = add_entity(&mut scene, 4, "Area", [1.0, 2.0, 3.0]);
        scene.lights.insert(area.id, light(area.id, 4));

        let mut root = json!({
            "extensionsUsed": ["KHR_materials_clearcoat"],
            "extensions": {"OTHER": {"kept": true}},
        });
        let mut nodes = Vec::new();
        append(&scene, &mut root, &mut nodes).unwrap();

        assert_eq!(nodes.len(), 4);
        assert_eq!(
            root["extensionsUsed"],
            json!(["KHR_materials_clearcoat", "KHR_lights_punctual"])
        );
        assert_eq!(root["extensions"]["OTHER"], json!({"kept": true}));
        let lights = root["extensions"]["KHR_lights_punctual"]["lights"]
            .as_array()
            .unwrap();
        // The area light is a plain node, never converted to a punctual light.
        assert_eq!(lights.len(), 3);
        assert_eq!(nodes[0]["extensions"]["KHR_lights_punctual"]["light"], 0);
        assert_eq!(nodes[1]["extensions"]["KHR_lights_punctual"]["light"], 1);
        assert_eq!(nodes[2]["extensions"]["KHR_lights_punctual"]["light"], 2);
        assert!(nodes[3].get("extensions").is_none());
        assert_eq!(nodes[3]["name"], "Area");
        assert_eq!(nodes[3]["translation"], json!([1.0, 3.0, -2.0]));

        assert_eq!(lights[0]["type"], "point");
        approx(&lights[0]["intensity"], 60.0 * 683.0 / (4.0 * PI), 1e-9);
        approx(&lights[0]["color"][1], f64::from(0.888_780_3f32), 1e-12);
        assert_eq!(lights[1]["type"], "directional");
        approx(&lights[1]["intensity"], 3.0 * 683.0, 1e-9);
        assert_eq!(lights[2]["type"], "spot");
        approx(&lights[2]["intensity"], 1900.0 * 683.0 / (4.0 * PI), 1e-6);
        let outer = f64::from(0.610_865_24f32) * 0.5;
        approx(&lights[2]["spot"]["outerConeAngle"], outer, 1e-12);
        approx(
            &lights[2]["spot"]["innerConeAngle"],
            outer - outer * f64::from(0.35f32),
            1e-12,
        );
    }

    #[test]
    fn preserves_existing_root_arrays_and_punctual_extension() {
        let mut scene = Scene::default();
        let cam = add_entity(&mut scene, 1, "Cam", [0.0; 3]);
        scene.cameras.insert(cam.id, camera(cam.id, 1, 0));
        let lamp = add_entity(&mut scene, 2, "Lamp", [0.0; 3]);
        scene.lights.insert(lamp.id, light(lamp.id, 1));
        let mut root = json!({
            "cameras": [{"type": "perspective", "perspective": {"yfov": 1.0}}],
            "extensions": {
                "KHR_lights_punctual": {
                    "lights": [{"type": "point", "intensity": 1.0}]
                }
            },
            "extensionsUsed": ["KHR_texture_transform"],
        });
        let mut nodes = Vec::new();
        append(&scene, &mut root, &mut nodes).unwrap();
        assert_eq!(root["cameras"].as_array().unwrap().len(), 2);
        assert_eq!(nodes[0]["camera"], 1);
        let lights = root["extensions"]["KHR_lights_punctual"]["lights"]
            .as_array()
            .unwrap();
        assert_eq!(lights.len(), 2);
        assert_eq!(lights[0], json!({"type": "point", "intensity": 1.0}));
        assert_eq!(nodes[1]["extensions"]["KHR_lights_punctual"]["light"], 1);
        assert_eq!(
            root["extensionsUsed"],
            json!(["KHR_texture_transform", "KHR_lights_punctual"])
        );
    }

    #[test]
    fn camera_and_light_transform_to_y_up_with_identity_rotation() {
        let mut scene = Scene::default();
        let cam = add_entity(&mut scene, 1, "Cam", [0.0; 3]);
        scene.cameras.insert(cam.id, camera(cam.id, 1, 0));
        let lamp = add_entity(&mut scene, 2, "Lamp", [0.0; 3]);
        scene.lights.insert(lamp.id, light(lamp.id, 1));
        let mut root = json!({});
        let mut nodes = Vec::new();
        append(&scene, &mut root, &mut nodes).unwrap();
        // A Blender identity world faces Blender -Z, which is glTF -Y. With
        // the same local -Z convention the node rotation is -90 degrees about X.
        let half = std::f64::consts::FRAC_1_SQRT_2;
        for node in &nodes {
            assert!(node.get("translation").is_none());
            assert!(node.get("scale").is_none());
            let rotation = node["rotation"].as_array().unwrap();
            approx(&rotation[0], -half, 1e-6);
            approx(&rotation[1], 0.0, 1e-6);
            approx(&rotation[2], 0.0, 1e-6);
            approx(&rotation[3], half, 1e-6);
        }
    }

    #[test]
    fn sheared_transform_falls_back_to_matrix_and_nonfinite_rejected() {
        let mut scene = Scene::default();
        let entity = add_entity(&mut scene, 1, "Cam", [0.0; 3]);
        let mut sheared = entity.clone();
        sheared.transform = [1.0, 0.5, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 3.0];
        scene.entities.insert(sheared.id, sheared);
        scene.cameras.insert(entity.id, camera(entity.id, 1, 0));
        let mut root = json!({});
        let mut nodes = Vec::new();
        append(&scene, &mut root, &mut nodes).unwrap();
        let matrix = nodes[0]["matrix"].as_array().unwrap();
        assert_eq!(matrix.len(), 16);
        // Column 0 = [x,z,-y] of Blender column 0 (1,0,0) = (1,0,0).
        approx(&matrix[0], 1.0, 1e-12);
        approx(&matrix[1], 0.0, 1e-12);
        approx(&matrix[2], 0.0, 1e-12);
        // Column 1 of Blender (0.5,1,0) maps to (0.5,0,-1).
        approx(&matrix[4], 0.5, 1e-12);
        approx(&matrix[5], 0.0, 1e-12);
        approx(&matrix[6], -1.0, 1e-12);
        approx(&matrix[12], 1.0, 1e-12);
        approx(&matrix[13], 3.0, 1e-12);
        approx(&matrix[14], -2.0, 1e-12);

        scene.entities.get_mut(&id(1)).unwrap().transform[0] = f32::NAN;
        let mut root = json!({});
        let mut nodes = Vec::new();
        assert!(append(&scene, &mut root, &mut nodes).is_err());
    }
}
