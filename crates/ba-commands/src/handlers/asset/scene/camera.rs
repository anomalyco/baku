//! Shared camera and light data extraction from Blender RNA.

use super::{Result, rna::R};

#[derive(Clone, Debug)]
pub struct CameraData {
    pub name: String,
    pub kind: String,
    pub angle_x: f32,
    pub angle_y: f32,
    pub lens: f32,
    pub sensor_width: f32,
    pub sensor_height: f32,
    pub ortho_scale: f32,
    pub clip_start: f32,
    pub clip_end: f32,
    pub shift_x: f32,
    pub shift_y: f32,
    pub use_dof: bool,
    pub focus_distance: f32,
    pub res_x: f32,
    pub res_y: f32,
    pub pixel_aspect_x: f32,
    pub pixel_aspect_y: f32,
}

#[derive(Clone, Debug)]
pub struct LightData {
    pub name: String,
    pub kind: String,
    pub color: [f32; 3],
    pub energy: f32,
    pub exposure: f32,
    pub spot_size: f32,
    pub spot_blend: f32,
    pub use_shadow: bool,
}

pub fn read_camera(data: R, scene: R) -> Result<CameraData> {
    let render = scene.ptr("render")?;
    let res_x = (render.int("resolution_x")? as f32).max(1.0);
    let res_y = (render.int("resolution_y")? as f32).max(1.0);
    let pixel_aspect_x = render.num("pixel_aspect_x").unwrap_or(1.0).max(1e-6);
    let pixel_aspect_y = render.num("pixel_aspect_y").unwrap_or(1.0).max(1e-6);
    let (use_dof, focus_distance) = match data.opt("dof")? {
        Some(dof) => (
            dof.boolean("use_dof").unwrap_or(false),
            dof.num("focus_distance").unwrap_or(10.0),
        ),
        None => (false, 10.0),
    };
    let angle = data.num("angle")?;
    Ok(CameraData {
        name: data.string("name")?,
        kind: data.string("type")?,
        angle_x: data.num("angle_x").unwrap_or(angle),
        angle_y: data.num("angle_y").unwrap_or(angle),
        lens: data.num("lens").unwrap_or(50.0),
        sensor_width: data.num("sensor_width").unwrap_or(36.0),
        sensor_height: data.num("sensor_height").unwrap_or(24.0),
        ortho_scale: data.num("ortho_scale").unwrap_or(6.0),
        clip_start: data.num("clip_start")?,
        clip_end: data.num("clip_end")?,
        shift_x: data.num("shift_x").unwrap_or(0.0),
        shift_y: data.num("shift_y").unwrap_or(0.0),
        use_dof,
        focus_distance,
        res_x,
        res_y,
        pixel_aspect_x,
        pixel_aspect_y,
    })
}

pub fn read_light(data: R) -> Result<LightData> {
    let kind = data.string("type")?;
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
    let spot_size = if kind == "SPOT" {
        data.num("spot_size")?
    } else {
        std::f32::consts::FRAC_PI_4
    };
    let spot_blend = if kind == "SPOT" {
        data.num("spot_blend")?
    } else {
        0.15
    };
    Ok(LightData {
        name: data.string("name")?,
        kind,
        color,
        energy: data.num("energy")?,
        exposure: data.num("exposure")?,
        spot_size,
        spot_blend,
        use_shadow: data.boolean("use_shadow").unwrap_or(true),
    })
}
