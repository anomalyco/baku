//! glTF cameras and punctual lights for `asset.export`.
//!
//! Intensities use the add-on's default `SPEC` lighting mode: 683 lm/W, divided by 4π for point
//! and spot lights, with the light's exposure factor applied. `AREA` lights and panoramic
//! cameras have no glTF equivalent and are skipped with a warning. Outside EEVEE the active
//! light output's emission node supplies colour and strength, as in the add-on.

use std::f32::consts::PI;

use serde_json::{Value, json};

use super::{Doc, R, Result};

const WATTS_TO_LUMENS: f32 = 683.0;

/// The steradians of a whole sphere, the divisor turning a point or spot light's power into
/// candela.
const SPHERE: f32 = 4.0 * PI;

const MAX_STEPS: usize = 256;

/// Writes the camera or punctual light of object `ob` as a child of node `node`.
///
/// Other object types, and cameras or lights glTF cannot represent, are left as plain nodes.
pub(super) fn write(doc: &mut Doc, ob: R, node: usize, scene: R) -> Result<()> {
    match ob.string("type")?.as_str() {
        "CAMERA" => {
            let Some(mut camera) = camera(doc, &ob.ptr("data")?, scene)? else {
                return Ok(());
            };
            if doc.opt("export_extras", false)
                && let Some(extras) = super::extras::extras(doc, ob.ptr("data")?)?
            {
                camera["extras"] = extras;
            }
            let index = doc.push("cameras", camera);
            doc.root["nodes"][node]["camera"] = json!(index);
            Ok(())
        }
        "LIGHT" => {
            let Some(mut light) = light(doc, &ob.ptr("data")?, scene)? else {
                return Ok(());
            };
            if doc.opt("export_extras", false)
                && let Some(extras) = super::extras::extras(doc, ob.ptr("data")?)?
            {
                light["extras"] = extras;
            }
            let index = push_light(doc, light)?;
            doc.root["nodes"][node]["extensions"]["KHR_lights_punctual"] = json!({"light":index});
            Ok(())
        }
        _ => Ok(()),
    }
}

/// The glTF camera of a camera data block, or `None` for a panorama.
fn camera(doc: &mut Doc, data: &R, scene: R) -> Result<Option<Value>> {
    let name = data.string("name")?;
    let render = scene.ptr("render")?;
    let width = (render.int("resolution_x")? as f32 * render.num("pixel_aspect_x")?).max(1e-6);
    let height = (render.int("resolution_y")? as f32 * render.num("pixel_aspect_y")?).max(1e-6);

    let mut camera = match data.string("type")?.as_str() {
        "PERSP" => {
            let yfov = vertical_fov(
                data.num("angle")?,
                width,
                height,
                &data.string("sensor_fit")?,
            );
            let znear = data.num("clip_start")?;
            let zfar = data.num("clip_end")?;
            json!({
                "type": "perspective",
                "perspective": {
                    "aspectRatio": (width / height) as f64,
                    "yfov": yfov as f64,
                    "znear": znear as f64,
                    "zfar": zfar as f64,
                },
            })
        }
        "ORTHO" => {
            // ortho_scale spans the longer side of the frame, as the camera view shows it.
            let scale = data.num("ortho_scale")?;
            let longest = width.max(height);
            let xmag = scale * (width / longest) / 2.0;
            let ymag = scale * (height / longest) / 2.0;
            let znear = data.num("clip_start")?;
            let zfar = data.num("clip_end")?;
            json!({
                "type": "orthographic",
                "orthographic": {
                    "xmag": xmag as f64,
                    "ymag": ymag as f64,
                    "znear": znear as f64,
                    "zfar": zfar as f64,
                },
            })
        }
        other => {
            doc.warnings.push(format!(
                "camera '{name}': glTF has no {other} camera; skipped"
            ));
            return Ok(None);
        }
    };
    camera["name"] = json!(name);
    Ok(Some(camera))
}

/// `yfov_blender_to_gltf`: Blender's field of view spans the sensor's fitted axis, glTF's
/// `yfov` is always vertical.
pub(super) fn vertical_fov(angle: f32, width: f32, height: f32, sensor_fit: &str) -> f32 {
    let aspect = width / height;
    if width >= height {
        if sensor_fit == "VERTICAL" {
            angle
        } else {
            2.0 * ((angle * 0.5).tan() / aspect).atan()
        }
    } else if sensor_fit == "HORIZONTAL" {
        2.0 * ((angle * 0.5).tan() / aspect).atan()
    } else {
        angle
    }
}

/// The `KHR_lights_punctual` light of a light data block, or `None` for an area light.
fn light(doc: &mut Doc, data: &R, scene: R) -> Result<Option<Value>> {
    let name = data.string("name")?;
    let kind = data.string("type")?;
    let light_type = match kind.as_str() {
        "POINT" => "point",
        "SUN" => "directional",
        "SPOT" => "spot",
        other => {
            doc.warnings.push(format!(
                "light '{name}': glTF has no {other} light; skipped"
            ));
            return Ok(None);
        }
    };

    // EEVEE ignores the node tree for lights; Cycles and Workbench use its emission node.
    let engine = scene.ptr("render")?.string("engine")?;
    let emission = if engine == "BLENDER_EEVEE" {
        None
    } else {
        emission_node(data)?
    };

    let mut color = color(data)?;
    if let Some(node) = emission
        && let Some(socket) = input(node, "Color")
        && let Ok(rgb) = socket.array("default_value")
        && rgb.len() >= 3
    {
        for (channel, scale) in color.iter_mut().zip(&rgb[..3]) {
            *channel *= scale;
        }
    }

    let mut light = json!({
        "name": name,
        "type": light_type,
        "color": [color[0] as f64, color[1] as f64, color[2] as f64],
        "intensity": intensity(data, &kind, emission, doc)? as f64,
    });

    if kind == "SPOT" {
        let outer = data.num("spot_size")? * 0.5;
        let inner = outer - outer * data.num("spot_blend")?;
        light["spot"] = json!({
            "innerConeAngle": inner as f64,
            "outerConeAngle": outer as f64,
        });
    }
    if data.boolean("use_custom_distance")? {
        light["range"] = json!(data.num("cutoff_distance")? as f64);
    }
    Ok(Some(light))
}

/// The light's RGB colour, including its blackbody temperature when enabled.
fn color(data: &R) -> Result<[f32; 3]> {
    let base = data.array("color")?;
    if base.len() < 3 {
        return Err(format!(
            "light colour has {} components, expected 3",
            base.len()
        ));
    }
    let mut color = [base[0], base[1], base[2]];
    if data.boolean("use_temperature")? {
        let temperature = data.array("temperature_color")?;
        if temperature.len() < 3 {
            return Err(format!(
                "light temperature colour has {} components, expected 3",
                temperature.len()
            ));
        }
        for (channel, tint) in color.iter_mut().zip(&temperature[..3]) {
            *channel *= tint;
        }
    }
    Ok(color)
}

/// Radiant power in glTF's photometric units: lux for the sun, candela for point and spot.
fn intensity(data: &R, kind: &str, emission: Option<R>, doc: &mut Doc) -> Result<f64> {
    let mut power = data.num("energy")? as f64;
    if !data.boolean("normalize")? {
        power *= area(data, kind)? as f64;
    }

    let mut strength = 1.0f64;
    if let Some(node) = emission {
        if kind == "SUN" {
            strength = input(node, "Strength")
                .and_then(|socket| socket.num("default_value").ok())
                .unwrap_or(1.0) as f64;
        } else if let Some(falloff) =
            input(node, "Strength").and_then(|socket| find(socket, "ShaderNodeLightFalloff"))
        {
            // The add-on takes the falloff's strength, which already carries the 4π divisor.
            strength = input(falloff, "Strength")
                .and_then(|socket| socket.num("default_value").ok())
                .unwrap_or(0.0) as f64
                / (4. * std::f64::consts::PI);
            if !data.boolean("normalize")? {
                strength *= area(data, kind)? as f64;
            }
        } else {
            doc.warnings.push(format!(
                "light '{}': no quadratic light falloff node attached to emission strength",
                data.string("name")?
            ));
        }
    }

    let luminous = strength * power;
    let luminous = if kind == "SUN" {
        luminous
    } else {
        // Blender gives a point or spot light's total power; glTF wants it per steradian.
        luminous / (4. * std::f64::consts::PI)
    };
    let exposure = (2.0f64).powf(data.num("exposure")? as f64);
    Ok(
        match doc
            .setting("export_import_convert_lighting_mode", "SPEC")
            .as_str()
        {
            "RAW" => strength * power * exposure,
            "COMPAT" => luminous * exposure,
            _ => luminous * WATTS_TO_LUMENS as f64 * exposure,
        },
    )
}

/// `BKE_light_area` for the light types glTF supports; the normalize option divides the
/// intensity by this area.
fn area(data: &R, kind: &str) -> Result<f32> {
    Ok(if kind == "SUN" {
        let half = data.num("angle")? * 0.5;
        if half > 0.0 {
            PI * half.sin().powi(2)
        } else {
            1.0
        }
    } else {
        let radius = data.num("shadow_soft_size")?;
        if radius > 0.0 {
            SPHERE * radius * radius
        } else {
            4.0
        }
    })
}

/// The emission node feeding the active light output, if any.
fn emission_node(data: &R) -> Result<Option<R>> {
    let Some(tree) = data.opt("node_tree")? else {
        return Ok(None);
    };
    for node in tree.ptr("nodes")?.items().unwrap_or_default() {
        if node_kind(node) != "ShaderNodeOutputLight"
            || !node.boolean("is_active_output").unwrap_or(false)
        {
            continue;
        }
        if let Some(surface) = input(node, "Surface")
            && let Some(found) = find(surface, "ShaderNodeEmission")
        {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

/// Depth-first search upstream of `socket` for a node of `kind`, through reroutes and groups.
fn find(socket: R, kind: &str) -> Option<R> {
    let mut groups = Vec::new();
    find_from(socket, kind, &mut groups, 0)
}

fn find_from(socket: R, kind: &str, groups: &mut Vec<R>, depth: usize) -> Option<R> {
    if depth > MAX_STEPS || !is_linked(socket) {
        return None;
    }
    let link = socket.links().ok()?.into_iter().next()?;
    let node = link.ptr("from_node").ok()?;
    let from_socket = link.ptr("from_socket").ok()?;
    match node_kind(node).as_str() {
        "NodeReroute" => return find_from(input_at(node, 0)?, kind, groups, depth + 1),
        "ShaderNodeGroup" => {
            let index = sockets(node, "outputs")
                .iter()
                .position(|output| output.0 == from_socket.0)?;
            let tree = node.opt("node_tree").ok()??;
            let output = sockets(tree, "nodes")
                .into_iter()
                .find(|candidate| node_kind(*candidate) == "NodeGroupOutput")?;
            groups.push(node);
            return find_from(input_at(output, index)?, kind, groups, depth + 1);
        }
        "NodeGroupInput" => {
            let index = sockets(node, "outputs")
                .iter()
                .position(|output| output.0 == from_socket.0)?;
            let group = groups.pop()?;
            return find_from(input_at(group, index)?, kind, groups, depth + 1);
        }
        other if other == kind => return Some(node),
        _ => {}
    }
    for input in sockets(node, "inputs") {
        if let Some(found) = find_from(input, kind, groups, depth + 1) {
            return Some(found);
        }
    }
    None
}

fn node_kind(node: R) -> String {
    node.string("bl_idname").unwrap_or_default()
}

fn is_linked(socket: R) -> bool {
    socket.boolean("is_linked").unwrap_or(false)
}

fn sockets(node: R, property: &str) -> Vec<R> {
    node.ptr(property)
        .ok()
        .and_then(|collection| collection.items().ok())
        .unwrap_or_default()
}

fn input(node: R, name: &str) -> Option<R> {
    node.ptr("inputs").ok()?.named(name).ok()?
}

fn input_at(node: R, index: usize) -> Option<R> {
    node.ptr("inputs").ok()?.at(index).ok()
}

/// Appends the `KHR_lights_punctual` light and returns its index.
fn push_light(doc: &mut Doc, light: Value) -> Result<usize> {
    const EXT: &str = "KHR_lights_punctual";
    doc.extension(EXT);
    if !doc.root["extensionsRequired"]
        .as_array()
        .is_some_and(|a| a.contains(&json!(EXT)))
    {
        doc.push("extensionsRequired", json!(EXT));
    }
    let lights = &mut doc.root["extensions"][EXT]["lights"];
    if lights.is_null() {
        *lights = json!([]);
    }
    let lights = doc.root["extensions"][EXT]["lights"]
        .as_array_mut()
        .unwrap();
    lights.push(light);
    Ok(lights.len() - 1)
}
