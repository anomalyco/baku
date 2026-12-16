//! Ad hoc perspectives. Use one camera per call (including a whole sheet),
//! on the renderer replica for GPU work. Never edit a user's camera.
use super::{CameraOverride, invalid};
use crate::handlers::asset::{
    Handles,
    rna::{Arg, R},
};
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::BlenderEngine;
use glam::{DMat3, DQuat, DVec3};
use serde_json::Value;

#[derive(Debug)]
pub(super) struct View {
    location: [f32; 3],
    rotation: [f32; 4],
    lens: f32,
    near: f32,
    far: f32,
}

impl View {
    pub(super) fn parse(value: &Value, path: &str) -> Result<Self, CommandError> {
        let vector = |key: &str| {
            serde_json::from_value::<[f32; 3]>(value[key].clone())
                .ok()
                .filter(|v| v.iter().all(|n| n.is_finite()))
                .map(|v| DVec3::from_array(v.map(f64::from)))
                .ok_or_else(|| {
                    invalid(
                        format!("{path}.{key} must be a finite XYZ vector"),
                        format!(
                            "Pass three finite world-space numbers for {path}.{key}, e.g. [0,-5,2]."
                        ),
                    )
                })
        };
        let location = vector("location")?;
        let target = vector("target")?;
        // Local -Z looks forward. Project up onto the image plane. At
        // the poles use +Y (or +X) to give a top-down view a stable roll.
        let z = (location - target).try_normalize().ok_or_else(|| {
            invalid(
                format!("{path}.location and {path}.target coincide"),
                format!("Move {path}.location away from {path}.target, e.g. location:[0,-5,2], target:[0,0,0]."),
            )
        })?;
        let up = if value.get("up").is_some() {
            vector("up")?
        } else {
            DVec3::Z
        };
        let up = up.try_normalize().ok_or_else(|| {
            invalid(
                format!("{path}.up is zero"),
                "Use a nonzero up vector, e.g. [0,0,1].",
            )
        })?;
        let x = up.cross(z);
        let x = if x.length_squared() < 1e-16 {
            (if z.y.abs() < 0.9 { DVec3::Y } else { DVec3::X }).cross(z)
        } else {
            x
        }
        .normalize();
        let q = DQuat::from_mat3(&DMat3::from_cols(x, z.cross(x), z)).normalize();
        let number = |key: &str, default: f64| {
            value
                .get(key)
                .map_or(default, |v| v.as_f64().unwrap_or(f64::NAN)) as f32
        };
        let lens = number("lens", 50.);
        if !lens.is_finite() || lens < 1. {
            return Err(invalid(
                format!("{path}.lens must be at least 1 mm"),
                format!(
                    "Use a finite {path}.lens in millimetres (minimum 1), or omit it for 50 mm."
                ),
            ));
        }
        let near = number("clip_start", 0.1);
        let far = number("clip_end", 1000.);
        if !near.is_finite() || !far.is_finite() || near < 1e-6 || far <= near {
            return Err(invalid(
                format!("{path} has an invalid clipping range"),
                "Use finite distances with 0.000001 <= clip_start < clip_end, e.g. 0.1 and 1000.",
            ));
        }
        Ok(Self {
            location: location.as_vec3().to_array(),
            rotation: [q.w, q.x, q.y, q.z].map(|n| n as f32),
            lens,
            near,
            far,
        })
    }
}

// A 50 mm camera with AUTO sensor fit uses the 36 mm sensor width
// along the longer image dimension. Solve all eight perspective inequalities
// for the nearest distance that leaves a small margin on every side.
fn framed(min: DVec3, max: DVec3, aspect: f64) -> Value {
    let center = (min + max) * 0.5;
    let half = (max - min) * 0.5;
    let z = DVec3::new(3., -5., 3.).normalize();
    let x = DVec3::Z.cross(z).normalize();
    let y = z.cross(x);
    let tan = 0.36 * 0.9;
    let (sx, sy) = (tan * aspect.min(1.), tan / aspect.max(1.));
    let mut distance = 1e-4_f64;
    let mut depth = 0_f64;
    for i in 0..8 {
        let sign = |bit| if i & bit == 0 { -1. } else { 1. };
        let p = half * DVec3::new(sign(1), sign(2), sign(4));
        depth = depth.max(p.dot(z));
        distance = distance.max(p.dot(z) + (p.dot(x).abs() / sx).max(p.dot(y).abs() / sy));
    }
    distance = distance.max(depth * 1.01);
    serde_json::json!({"location":(center+z*distance).to_array(),"target":center.to_array(),
        "clip_start":((distance-depth)*0.25).max(1e-6),"clip_end":(distance+depth)*2.})
}

pub(super) fn targets(
    names: &[Value],
    labels: &mut [Option<String>],
    overlay: bool,
    aspect: f64,
) -> Result<Vec<Value>, CommandError> {
    let _handles = Handles::acquire().map_err(failed)?;
    let context = R::context().map_err(failed)?;
    let graph = context
        .call("evaluated_depsgraph_get", &[])
        .map_err(failed)?;
    let objects = context
        .ptr("scene")
        .and_then(|s| s.ptr("objects"))
        .map_err(failed)?;
    names
        .iter()
        .zip(labels)
        .map(|(name, label)| {
            let name = name.as_str().unwrap_or_default();
            let ob = objects.named(name).map_err(failed)?.ok_or_else(|| {
                CommandError::new(
                    ErrorCode::NotFound,
                    format!("No scene object named '{name}'"),
                )
            })?;
            let ob = ob.call("evaluated_get", &[graph]).map_err(failed)?;
            let world = ob.matrix("matrix_world").map_err(failed)?.as_dmat4();
            let mesh = ob.string("type").map_err(failed)? == "MESH";
            let (coords, triangles) = if mesh {
                let data = ob.ptr("data").map_err(failed)?;
                let points = data
                    .ptr("vertices")
                    .and_then(|v| v.floats("co", 3))
                    .map_err(failed)?;
                let count = if overlay {
                    data.invoke("calc_loop_triangles").map_err(failed)?;
                    Some(
                        data.ptr("loop_triangles")
                            .and_then(R::len)
                            .map_err(failed)?,
                    )
                } else {
                    None
                };
                (points, count)
            } else {
                (ob.array("bound_box").map_err(failed)?, None)
            };
            if coords.is_empty() || (!mesh && coords.iter().all(|v| *v == -1.)) {
                return Err(invalid(
                    format!("'{name}' has no bounds"),
                    "Choose a non-empty geometry object.",
                ));
            }
            let (mut min, mut max) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
            for xyz in coords.as_chunks::<3>().0 {
                let p = world.transform_point3(DVec3::from_array(xyz.map(f64::from)));
                if !p.is_finite() {
                    return Err(failed(format!("invalid bounds for '{name}'")));
                }
                min = min.min(p);
                max = max.max(p);
            }
            if overlay {
                let size = (max - min)
                    .to_array()
                    .map(|n| {
                        format!("{n:.3}")
                            .trim_end_matches('0')
                            .trim_end_matches('.')
                            .to_owned()
                    })
                    .join("x");
                let count = triangles.map(|n| format!(" {n} tri")).unwrap_or_default();
                *label = Some(format!("{name}{count} {size}"));
            }
            Ok(framed(min, max, aspect))
        })
        .collect()
}

pub(super) fn validate(p: &Value) -> Result<(), CommandError> {
    if p.get("targets").is_some() && p.get("views").is_some() {
        return Err(invalid(
            "targets and views are mutually exclusive",
            "Pass one list of target names or explicit views.",
        ));
    }
    if p["stats_overlay"] == true && (p.get("targets").is_none() || p["label_position"] == "none") {
        return Err(invalid(
            "stats_overlay requires targets and visible labels",
            "Pass targets and use label_position above or over.",
        ));
    }
    if let Some(view) = p.get("view") {
        if p.get("camera").is_some() {
            return Err(invalid(
                "view and camera are mutually exclusive",
                "Pass view for a temporary perspective or camera for a named scene camera, not both.",
            ));
        }
        View::parse(view, "view")?;
    }
    if p["views"].is_array() || p["targets"].is_array() {
        for key in [
            "images",
            "shots",
            "per_shot",
            "frames",
            "count",
            "frame_start",
            "frame_end",
            "labels",
            "labels_from_markers",
        ] {
            if p.get(key).is_some() {
                let choice = if p["targets"].is_array() {
                    "targets"
                } else {
                    "views"
                };
                return Err(invalid(
                    format!("{choice} cannot be combined with {key}"),
                    format!("Remove {key} or omit {choice}."),
                ));
            }
        }
    }
    if let Some(views) = p["views"].as_array() {
        for (i, v) in views.iter().enumerate() {
            View::parse(v, &format!("views[{i}]"))?;
        }
    }
    Ok(())
}

fn failed(reason: String) -> CommandError {
    CommandError::new(ErrorCode::BlenderError, format!("Render view: {reason}"))
}

/// Keep the RNA table alive until both IDs are gone. Track each acquisition
/// immediately so an error in the next step also unwinds a partial setup.
pub(super) struct ViewCamera<'a> {
    through: Option<CameraOverride<'a>>,
    object: Option<R>,
    data: Option<R>,
    _handles: Handles,
}

impl<'a> ViewCamera<'a> {
    pub(super) fn new(eng: &'a BlenderEngine) -> Result<Self, CommandError> {
        let mut guard = Self {
            through: None,
            object: None,
            data: None,
            _handles: Handles::acquire().map_err(failed)?,
        };
        let name = guard.create().map_err(failed)?;
        guard.through = Some(CameraOverride::through(eng, &name)?);
        Ok(guard)
    }

    fn create(&mut self) -> Result<String, String> {
        let main = R::data()?;
        let name = Arg::Str(".Baku View");
        let camera = main.ptr("cameras")?.make("new", &[name])?;
        self.data = Some(camera);
        let ob = main
            .ptr("objects")?
            .make("new", &[name, Arg::Ptr(camera)])?;
        self.object = Some(ob);
        ob.write("rotation_mode", Arg::Str("QUATERNION"))?;
        R::context()?
            .ptr("scene")?
            .ptr("collection")?
            .ptr("objects")?
            .exec("link", &[Arg::Ptr(ob)])?;
        ob.string("name")
    }

    pub(super) fn aim(&self, view: &View) -> Result<(), CommandError> {
        let ob = self.object.expect("view camera created");
        let cam = self.data.expect("view data created");
        ob.write("location", Arg::Array(&view.location))
            .map_err(failed)?;
        ob.write("rotation_quaternion", Arg::Array(&view.rotation))
            .map_err(failed)?;
        cam.write("lens", Arg::Num(view.lens.into()))
            .map_err(failed)?;
        cam.write("clip_start", Arg::Num(view.near.into()))
            .map_err(failed)?;
        cam.write("clip_end", Arg::Num(view.far.into()))
            .map_err(failed)?;
        // A sheet can render the same frame repeatedly with different poses.
        blender_sys::rna::sync(false);
        Ok(())
    }
}

impl Drop for ViewCamera<'_> {
    fn drop(&mut self) {
        drop(self.through.take());
        for (collection, id) in [("objects", self.object), ("cameras", self.data)] {
            if let Some(id) = id
                && let Err(error) = R::data().and_then(|main| {
                    main.ptr(collection)?
                        .exec("remove", &[Arg::Ptr(id), Arg::Bool(true)])
                })
            {
                eprintln!("[baku] removing temporary view {collection}: {error}");
            }
        }
        // script.run flushes caller writes before dispatch. Consume only our
        // internal writes so the outer script remains a read-only operation.
        blender_sys::rna::sync(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};
    use serde_json::json;

    #[test]
    fn camera_minus_z_looks_at_target_and_local_y_follows_projected_up() {
        for (location, up) in [
            ([1., -4., 2.], [0., 0., 1.]),
            ([1., -4., 2.], [1., 1., 0.]),
            ([0., 0., 5.], [0., 0., 1.]),
            ([0., 0., -5.], [0., 0., 1.]),
        ] {
            let view = View::parse(
                &json!({"location":location,"target":[0,0,0],"up":up}),
                "view",
            )
            .unwrap();
            let [w, x, y, z] = view.rotation;
            let q = Quat::from_xyzw(x, y, z, w);
            let back = Vec3::from_array(location).normalize();
            assert!((q * Vec3::Z - back).length() < 1e-6);
            let up = Vec3::from_array(up);
            let expected = (up - back * up.dot(back))
                .try_normalize()
                .unwrap_or(Vec3::Y);
            assert!((q * Vec3::Y - expected).length() < 1e-6);
            assert_eq!((view.lens, view.near, view.far), (50., 0.1, 1000.));
        }
    }

    #[test]
    fn invalid_view_names_the_bad_tile_and_gives_a_fix() {
        let valid = json!({"location":[1,2,3],"target":[0,0,0]});
        for (key, value) in [
            ("target", json!([1, 2, 3])),
            ("up", json!([0, 0, 0])),
            ("location", json!([1e100, 0, 0])),
            ("lens", json!(0)),
            ("lens", json!(-3)),
            ("clip_end", json!(0.01)),
        ] {
            let mut bad = valid.clone();
            bad[key] = value;
            let err = validate(&json!({"views":[valid,bad]})).unwrap_err();
            assert_eq!(err.code, ErrorCode::ValidationError);
            assert!(err.message.contains("views[1]"), "{err:?}");
            assert!(err.fix_hint.is_some());
        }
        for params in [
            json!({"view":valid,"camera":"Cam"}),
            json!({"views":[valid],"frames":[1]}),
            json!({"views":[valid],"images":["a.png"]}),
            json!({"targets":["Cube"],"images":["a.png"]}),
            json!({"targets":["Cube"],"views":[valid]}),
            json!({"targets":["Cube"],"frames":[1]}),
            json!({"stats_overlay":true,"views":[valid]}),
        ] {
            assert_eq!(
                validate(&params).unwrap_err().code,
                ErrorCode::ValidationError
            );
        }
    }
}
