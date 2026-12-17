//! Sample evaluated transforms and optics. Use Blender's own projection:
//! reconstructing it from lens alone loses sensor fit, shift and pixel aspect.
use super::{Handles, Pose, R, View, failed};
use ba_protocol::CommandError;
use glam::DMat4;
use serde_json::{Value, json};

struct Playhead {
    scene: R,
    frame: i32,
    subframe: f32,
    camera: Option<R>,
}

impl Drop for Playhead {
    fn drop(&mut self) {
        if let Err(e) = self.scene.frame_set(self.frame, self.subframe) {
            eprintln!("[baku] restoring sheet playhead: {e}");
        }
        if self.scene.opt("camera").map(|c| c.map(|o| o.0)) != Ok(self.camera.map(|o| o.0))
            && let Err(e) = self.scene.set_ptr("camera", self.camera)
        {
            eprintln!("[baku] restoring sheet camera: {e}");
        }
    }
}

pub(in crate::handlers::render) fn capture(
    frame: i32,
    name: Option<&str>,
    view: Option<&View>,
    size: [u32; 2],
) -> Result<Value, CommandError> {
    let _handles = Handles::acquire().map_err(failed)?;
    evaluated(frame, name, view, size).map_err(failed)
}

fn evaluated(
    frame: i32,
    name: Option<&str>,
    view: Option<&View>,
    size: [u32; 2],
) -> Result<Value, String> {
    let ctx = R::context()?;
    let scene = ctx.ptr("scene")?;
    // Temporary cameras are unanimated. Named cameras (including shots
    // served from cache) may have animated parents, constraints and lenses.
    let current = scene.int("frame_current")?;
    let subframe = scene.num("frame_subframe")?;
    let _restore = if view.is_none() && (current != frame || subframe != 0.) {
        let guard = Playhead {
            scene,
            frame: current,
            subframe,
            camera: scene.opt("camera")?,
        };
        scene.frame_set(frame, 0.)?;
        Some(guard)
    } else {
        None
    };
    let camera = match name {
        Some(name) => scene
            .ptr("objects")?
            .named(name)?
            .ok_or_else(|| format!("No camera '{name}'"))?,
        None => scene.ptr("camera")?,
    };
    let graph = ctx.call("evaluated_depsgraph_get", &[])?;
    let camera = camera.call("evaluated_get", &[graph])?;
    let data = camera.ptr("data")?;
    let mut world = camera.matrix("matrix_world")?.as_dmat4();
    // Blender removes object scale before inverting the camera transform.
    for axis in [&mut world.x_axis, &mut world.y_axis, &mut world.z_axis] {
        *axis = axis.try_normalize().ok_or("Zero camera axis")?;
    }
    if let Some(view) = view {
        world.w_axis += view.origin.extend(0.);
    }
    let projection = camera
        .camera_projection(graph, size, scene.ptr("render")?)?
        .as_dmat4();
    if world.determinant() == 0. || !world.inverse().is_finite() || !projection.is_finite() {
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
    let kind = data.string("type")?;
    let (horizontal, vertical) = fields_of_view(projection, kind == "ORTHO");
    let mut result = json!({
        "location": location.to_array(), "target":target.to_array(), "up":world.y_axis.truncate().to_array(),
        "projection":kind, "lens_mm":f64::from(data.num("lens")?),
        "sensor_width_mm":f64::from(data.num("sensor_width")?), "sensor_height_mm":f64::from(data.num("sensor_height")?),
        "sensor_fit":data.string("sensor_fit")?, "shift_x":data.num("shift_x")?, "shift_y":data.num("shift_y")?,
        "clip_start":f64::from(data.num("clip_start")?), "clip_end":f64::from(data.num("clip_end")?),
        "matrix_world":world.to_cols_array(), "view_matrix":world.inverse().to_cols_array(),
        "projection_matrix":projection.to_cols_array(), "fov_v_deg":vertical,"fov_h_deg":horizontal,
    });
    if kind == "ORTHO" {
        result["ortho_scale"] = json!(f64::from(data.num("ortho_scale")?));
    }
    Ok(result)
}

fn fields_of_view(matrix: DMat4, ortho: bool) -> (f64, f64) {
    let degrees = |scale: f64| {
        if ortho {
            0.
        } else {
            2. * scale.recip().atan().to_degrees()
        }
    };
    (degrees(matrix.x_axis.x), degrees(matrix.y_axis.y))
}
