//! Sample evaluated camera transforms and optics via `NativeEngine`.
use super::{Pose, View, failed};
use ba_core::dom::{Kind, NativeEngine};
use ba_protocol::CommandError;
use glam::{DMat4, Mat4};
use serde_json::{Value, json};

pub(in crate::handlers::render) fn capture(
    eng: &mut NativeEngine,
    frame: i32,
    name: Option<&str>,
    view: Option<&View>,
    size: [u32; 2],
) -> Result<Value, CommandError> {
    let checkpoint = (view.is_none() && eng.frame() != frame).then(|| eng.checkpoint());
    if checkpoint.is_some()
        && let Err(err) = eng.frame_set(frame)
    {
        return Err(failed(err.to_string()));
    }
    let result = evaluated(eng, name, view, size).map_err(failed);
    if let Some(cp) = checkpoint
        && let Err(err) = eng.restore(&cp)
    {
        eprintln!("[baku] restoring sheet playhead: {err}");
    }
    result
}

fn evaluated(
    eng: &NativeEngine,
    name: Option<&str>,
    view: Option<&View>,
    size: [u32; 2],
) -> Result<Value, String> {
    let scene = eng.active_scene().map_err(|e| e.to_string())?;
    let camera = match name {
        Some(name) => eng
            .find(Kind::Object, name)
            .map_err(|_| format!("No camera '{name}'"))?,
        None => eng
            .ptr(scene, "camera")
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "Scene has no active camera".to_owned())?,
    };
    let data = eng
        .ptr(camera, "data")
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "Camera object has no camera data".to_owned())?;
    let world_json = eng
        .get_json(camera, "matrix_world")
        .map_err(|e| e.to_string())?;
    let cols: Vec<f32> = world_json
        .as_array()
        .ok_or("invalid camera matrix_world")?
        .iter()
        .map(|v| v.as_f64().map(|n| n as f32).ok_or("invalid matrix entry"))
        .collect::<Result<_, _>>()?;
    let mut world = Mat4::from_cols_slice(&cols).as_dmat4();
    for axis in [&mut world.x_axis, &mut world.y_axis, &mut world.z_axis] {
        *axis = axis.try_normalize().ok_or("Zero camera axis")?;
    }
    if let Some(view) = view {
        world.w_axis += view.origin.extend(0.0);
    }
    let asp_x = eng
        .get_json(scene, "render.pixel_aspect_x")
        .ok()
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0) as f32;
    let asp_y = eng
        .get_json(scene, "render.pixel_aspect_y")
        .ok()
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0) as f32;
    let projection = eng
        .camera_projection(camera, size, [asp_x, asp_y])
        .map_err(|e| e.to_string())?
        .as_dmat4();
    if world.determinant() == 0.0 || !world.inverse().is_finite() || !projection.is_finite() {
        return Err("Invalid evaluated camera matrix".into());
    }
    let location = world.w_axis.truncate();
    let target = match view {
        Some(View {
            pose: Pose::LookAt { target, .. },
            origin,
            ..
        }) => *target + *origin,
        _ => location - world.z_axis.truncate(),
    };
    let cam_name = eng
        .value(camera)
        .map_err(|e| e.to_string())?
        .id_name()
        .to_owned();
    let eval_cameras = crate::handlers::watch::evaluated_cameras(&eng.snapshot());
    let eval = eval_cameras.get(&cam_name);
    let num = |k: &str, d: f64| {
        eng.get_json(data, k)
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(d)
    };
    let kind = eval
        .map(|c| if c.projection == 2 { "ORTHO" } else { "PERSP" }.to_owned())
        .or_else(|| {
            eng.get_json(data, "type")
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
        })
        .unwrap_or_else(|| "PERSP".into());
    let sensor_fit = eval
        .map(|c| {
            match c.fit {
                1 => "HORIZONTAL",
                2 => "VERTICAL",
                _ => "AUTO",
            }
            .to_owned()
        })
        .or_else(|| {
            eng.get_json(data, "sensor_fit")
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
        })
        .unwrap_or_else(|| "AUTO".into());
    let (horizontal, vertical) = fields_of_view(projection, kind == "ORTHO");
    let mut result = json!({
        "location": location.to_array(),
        "target": target.to_array(),
        "up": world.y_axis.truncate().to_array(),
        "projection": kind,
        "lens_mm": eval.map_or_else(|| num("lens", 50.0), |c| f64::from(c.lens_mm)),
        "sensor_width_mm": eval.map_or_else(|| num("sensor_width", 36.0), |c| f64::from(c.sensor_x_mm)),
        "sensor_height_mm": eval.map_or_else(|| num("sensor_height", 24.0), |c| f64::from(c.sensor_y_mm)),
        "sensor_fit": sensor_fit,
        "shift_x": eval.map_or_else(|| num("shift_x", 0.0), |c| f64::from(c.shift_x)),
        "shift_y": eval.map_or_else(|| num("shift_y", 0.0), |c| f64::from(c.shift_y)),
        "clip_start": eval.map_or_else(|| num("clip_start", 0.1), |c| f64::from(c.near)),
        "clip_end": eval.map_or_else(|| num("clip_end", 1000.0), |c| f64::from(c.far)),
        "matrix_world": world.to_cols_array(),
        "view_matrix": world.inverse().to_cols_array(),
        "projection_matrix": projection.to_cols_array(),
        "fov_v_deg": vertical,
        "fov_h_deg": horizontal,
    });
    if kind == "ORTHO" {
        result["ortho_scale"] =
            json!(eval.map_or_else(|| num("ortho_scale", 6.0), |c| f64::from(c.ortho_scale)));
    }
    Ok(result)
}

fn fields_of_view(matrix: DMat4, ortho: bool) -> (f64, f64) {
    let degrees = |scale: f64| {
        if ortho || scale == 0.0 {
            0.0
        } else {
            2.0 * scale.recip().atan().to_degrees()
        }
    };
    (degrees(matrix.x_axis.x), degrees(matrix.y_axis.y))
}