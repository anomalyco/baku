//! Ad hoc perspectives. Use one camera per call (including a whole sheet),
//! on the renderer replica for GPU work. Never edit a user's camera.
mod geometry;
mod metadata;
use super::{CameraOverride, invalid};
use ba_core::dom::{Checkpoint, Handle, Kind, NativeEngine};
use ba_core::engine_abi::{CommandError, ErrorCode};
use glam::{DMat3, DMat4, DQuat, DVec3};
pub(super) use metadata::capture;

#[cfg(test)]
pub(in crate::handlers) fn capture_camera(
    eng: &mut NativeEngine,
    frame: i32,
    name: &str,
    size: [u32; 2],
) -> Result<Value, CommandError> {
    metadata::capture(eng, frame, Some(name), None, size)
}
use serde_json::Value;

const SENSOR_HEIGHT: f64 = 24.;

#[derive(Debug)]
pub(super) struct View {
    pose: Pose,
    vertical: bool,
    lens: f32,
    near: f32,
    far: f32,
    origin: DVec3,
    instance_sources: std::collections::HashSet<String>,
}

#[derive(Debug)]
enum Pose {
    Matrix([f32; 16]),
    LookAt {
        location: [f32; 3],
        target: DVec3,
        rotation: [f32; 4],
    },
}

impl Pose {
    fn parse(value: &Value, path: &str) -> Result<Self, CommandError> {
        if value.get("matrix_world").is_some() || value.get("view_matrix").is_some() {
            let bad = || {
                invalid(
                    format!("{path}: invalid or conflicting camera matrix"),
                    "Use one finite, invertible column-major affine matrix_world or view_matrix (16 numbers), without location, target or up.",
                )
            };
            if ["location", "target", "up"]
                .iter()
                .any(|k| value.get(k).is_some())
                || (value.get("matrix_world").is_some() && value.get("view_matrix").is_some())
            {
                return Err(bad());
            }
            let inverse = value.get("view_matrix").is_some();
            let cols = serde_json::from_value::<[f64; 16]>(
                value[if inverse {
                    "view_matrix"
                } else {
                    "matrix_world"
                }]
                .clone(),
            )
            .map_err(|_| bad())?;
            let matrix = DMat4::from_cols_array(&cols);
            if !matrix.is_finite()
                || matrix.determinant() == 0.
                || !matrix.row(3).abs_diff_eq(glam::DVec4::W, 1e-8)
            {
                return Err(bad());
            }
            let world = if inverse { matrix.inverse() } else { matrix };
            let world = world.as_mat4();
            if !world.is_finite() || world.determinant() == 0. || !world.inverse().is_finite() {
                return Err(bad());
            }
            Ok(Self::Matrix(world.to_cols_array()))
        } else {
            Self::look_at(value, path)
        }
    }

    fn look_at(value: &Value, path: &str) -> Result<Self, CommandError> {
        let vector = |key: &str| {
            serde_json::from_value::<[f64; 3]>(value[key].clone())
                .ok()
                .filter(|v| v.iter().all(|n| n.is_finite()))
                .map(DVec3::from_array)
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
        let coincident = || {
            invalid(
                format!("{path}.location and {path}.target coincide"),
                format!(
                    "Move {path}.location away from {path}.target, e.g. location:[0,-5,2], target:[0,0,0]."
                ),
            )
        };
        // Compare the caller's values before quantizing only the eye. A
        // decimal point such as 0.1 otherwise acquires a spurious direction.
        if location == target {
            return Err(coincident());
        }
        let location = location.as_vec3().as_dvec3();
        if !location.is_finite() {
            return Err(invalid(
                format!("{path}.location outside float range"),
                "Use smaller world coordinates.",
            ));
        }
        // Local -Z looks forward. Project up onto the image plane. At
        // the poles use +Y (or +X) to give a top-down view a stable roll.
        let z = (location - target).try_normalize().ok_or_else(coincident)?;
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
        Ok(Self::LookAt {
            location: location.as_vec3().to_array(),
            target,
            rotation: [q.w, q.x, q.y, q.z].map(|n| n as f32),
        })
    }
}

impl View {
    pub(super) fn parse(value: &Value, path: &str) -> Result<Self, CommandError> {
        let pose = Pose::parse(value, path)?;
        let number = |key: &str, default: f64| {
            value
                .get(key)
                .map_or(default, |v| v.as_f64().unwrap_or(f64::NAN)) as f32
        };
        let vertical = value.get("fov_v").is_some();
        let lens = if vertical {
            let angle = value["fov_v"].as_f64().unwrap_or(f64::NAN);
            if value.get("lens").is_some() || !(0. < angle && angle < 180.) {
                return Err(invalid(
                    format!("{path}.fov_v must be between 0 and 180 degrees and replaces lens"),
                    "Pass fov_v:45 without lens.",
                ));
            }
            (SENSOR_HEIGHT / (2. * (angle.to_radians() * 0.5).tan())) as f32
        } else {
            number("lens", 50.)
        };
        if !lens.is_finite() || lens < 1. {
            if vertical {
                return Err(invalid(
                    format!("{path}.fov_v produces an unsupported lens"),
                    "Use a vertical FOV above 0 and at most 170.47 degrees (1 mm minimum lens).",
                ));
            }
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
            pose,
            vertical,
            origin: DVec3::ZERO,
            instance_sources: Default::default(),

            lens,
            near,
            far,
        })
    }
}

// A 50 mm camera with AUTO sensor fit uses the 36 mm sensor width
// along the longer image dimension. Solve all eight perspective inequalities
// for the nearest distance that leaves a small margin on every side.
fn framed(min: DVec3, max: DVec3, aspect: f64) -> Result<View, CommandError> {
    let center = (min + max) * 0.5;
    let half = (max - min) * 0.5;
    let origin = if center.abs().max_element() * f64::from(f32::EPSILON) > half.max_element() * 0.02
    {
        center.as_vec3().as_dvec3()
    } else {
        DVec3::ZERO
    };
    let center = center - origin;
    let z = DVec3::new(3., -5., 3.).normalize();
    let x = DVec3::Z.cross(z).normalize();
    let y = z.cross(x);
    let tan = 0.36 * 0.9;
    let (sx, sy) = (tan * aspect.min(1.), tan / aspect.max(1.));
    let mut distance = 1e-4_f64;
    let mut depth = 0_f64;
    let corners: [DVec3; 8] = std::array::from_fn(|i| {
        let sign = |bit: usize| if i & bit == 0 { -1. } else { 1. };
        half * DVec3::new(sign(1), sign(2), sign(4))
    });
    for p in corners {
        depth = depth.max(p.dot(z));
        distance = distance.max(p.dot(z) + (p.dot(x).abs() / sx).max(p.dot(y).abs() / sy));
    }
    distance = distance.max(depth * 1.01);
    // Camera locations are stored as f32. Refit using the representable
    // eye and actual optical axis, not the unrounded requested position.
    for _ in 0..64 {
        let eye = (center + z * distance).as_vec3().as_dvec3();
        let offset = eye - center;
        if let Some(back) = offset.try_normalize() {
            let right = DVec3::Z.cross(back).try_normalize().unwrap_or(DVec3::X);
            let up = back.cross(right);
            let mut nearest = f64::INFINITY;
            let mut farthest = 0_f64;
            let mut fill = 0_f64;
            for p in corners {
                let d = (offset - p).dot(back);
                nearest = nearest.min(d);
                farthest = farthest.max(d);
                fill = fill.max((p.dot(right).abs() / sx).max(p.dot(up).abs() / sy) / d);
            }
            if nearest > 4e-6 && fill <= 1.001 {
                let lens = if fill > 0. {
                    (50. / fill).clamp(50., 5000.)
                } else {
                    50.
                };
                let mut view = View::parse(
                    &serde_json::json!({
                        "location":eye.to_array(),"target":center.to_array(),
                        "lens":lens,"clip_start":nearest*0.25,"clip_end":farthest*2.
                    }),
                    "targets",
                )?;
                view.origin = origin;
                return Ok(view);
            }
        }
        distance = (distance * 1.15).max(center.abs().max_element() * f64::from(f32::EPSILON));
    }
    Err(failed("target outside camera precision".into()))
}

pub(super) fn targets(
    eng: &NativeEngine,
    names: &[Value],
    labels: &mut [Option<String>],
    overlay: bool,
    aspect: f64,
    simplify: i32,
) -> Result<Vec<View>, CommandError> {
    names
        .iter()
        .zip(labels)
        .map(|(name, label)| {
            let name = name.as_str().unwrap_or_default();
            if eng.find(Kind::Object, name).is_err() {
                return Err(CommandError::new(
                    ErrorCode::NotFound,
                    format!("No scene object named '{name}'"),
                ));
            }
            let geometry::Bounds {
                min,
                max,
                triangles,
            } = geometry::Bounds::measure(eng, name, simplify).map_err(|why| {
                invalid(
                    format!("Cannot frame '{name}': {why}"),
                    "Choose a render-visible geometry object.",
                )
            })?;
            if overlay {
                let size = (max - min)
                    .to_array()
                    .map(|n| {
                        if n > 0. && n < 0.001 {
                            format!("{n:.3e}")
                        } else {
                            format!("{n:.3}")
                                .trim_end_matches('0')
                                .trim_end_matches('.')
                                .to_owned()
                        }
                    })
                    .join("x");
                *label = Some(format!("{name} {triangles} tri {size}"));
            }
            let mut view = framed(min, max, aspect)?;
            if view.origin != DVec3::ZERO {
                geometry::instance_sources(eng, name, &mut view.instance_sources);
            }
            Ok(view)
        })
        .collect()
}

#[derive(Default)]
pub(super) struct TileOrigin(Option<Checkpoint>);

impl TileOrigin {
    pub(super) fn apply(
        eng: &mut NativeEngine,
        camera: &ViewCamera,
        view: &View,
    ) -> Result<Self, CommandError> {
        if view.origin == DVec3::ZERO {
            return Ok(Self(None));
        }
        let cam_name = eng
            .value(camera.object)
            .map_err(|e| failed(e.to_string()))?
            .id_name()
            .to_owned();
        let checkpoint = eng.checkpoint();
        for ob in eng.items(Kind::Object) {
            let Ok(v) = eng.value(ob) else { continue };
            let name = v.id_name().to_owned();
            if name == cam_name || v.ptr("parent") != 0 || view.instance_sources.contains(&name) {
                continue;
            }
            let prev = eng
                .get_json(ob, "delta_location")
                .ok()
                .and_then(|val| val.as_array().cloned())
                .filter(|a| a.len() == 3)
                .map(|a| {
                    [
                        a[0].as_f64().unwrap_or(0.0),
                        a[1].as_f64().unwrap_or(0.0),
                        a[2].as_f64().unwrap_or(0.0),
                    ]
                })
                .unwrap_or([0.0; 3]);
            let delta = (DVec3::from(prev) - view.origin).as_vec3().to_array();
            if let Err(err) = eng.set_vec(ob, "delta_location", &delta) {
                let _ = eng.restore(&checkpoint);
                return Err(failed(err.to_string()));
            }
        }
        Ok(Self(Some(checkpoint)))
    }

    pub(super) fn restore(mut self, eng: &mut NativeEngine) {
        if let Some(cp) = self.0.take()
            && let Err(e) = eng.restore(&cp)
        {
            eprintln!("[baku] restoring tile origin: {e}");
        }
    }
}

pub(super) fn validate(p: &Value) -> Result<(), CommandError> {
    if p.get("isolate").is_some() && p.get("images").is_some() {
        return Err(invalid(
            "images cannot be isolated",
            "Pass isolate only when rendering scene objects.",
        ));
    }
    if p.get("targets").is_some() && p.get("views").is_some() {
        return Err(invalid(
            "targets and views are mutually exclusive",
            "Pass one list of target names or explicit views.",
        ));
    }
    if p["stats_overlay"] == true
        && ((p.get("targets").is_none() && !super::auto_isolate(p))
            || p["label_position"] == "none")
    {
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
pub(super) struct ViewCamera {
    checkpoint: Option<Checkpoint>,
    pub(super) object: Handle,
    data: Handle,
    _through: Option<CameraOverride>,
}

impl ViewCamera {
    pub(super) fn new(eng: &mut NativeEngine) -> Result<Self, CommandError> {
        let checkpoint = eng.checkpoint();
        let created = (|| -> Result<(Handle, Handle, CameraOverride), CommandError> {
            let data = eng
                .create(Kind::Camera, ".Baku View")
                .map_err(|e| failed(e.to_string()))?;
            let object = eng
                .create_object(".Baku View", Some(data))
                .map_err(|e| failed(e.to_string()))?;
            eng.set_str(object, "rotation_mode", "QUATERNION")
                .map_err(|e| failed(e.to_string()))?;
            let name = eng
                .value(object)
                .map_err(|e| failed(e.to_string()))?
                .id_name()
                .to_owned();
            let through = CameraOverride::through(eng, &name)?;
            Ok((object, data, through))
        })();
        match created {
            Ok((object, data, through)) => Ok(Self {
                checkpoint: Some(checkpoint),
                object,
                data,
                _through: Some(through),
            }),
            Err(err) => {
                let _ = eng.restore(&checkpoint);
                Err(err)
            }
        }
    }

    pub(super) fn aim(&self, eng: &mut NativeEngine, view: &View) -> Result<(), CommandError> {
        match &view.pose {
            Pose::LookAt {
                location, rotation, ..
            } => {
                eng.set_vec(self.object, "scale", &[1.0; 3])
                    .map_err(|e| failed(e.to_string()))?;
                eng.set_vec(self.object, "location", location)
                    .map_err(|e| failed(e.to_string()))?;
                eng.set_vec(self.object, "rotation_quaternion", rotation)
                    .map_err(|e| failed(e.to_string()))?;
            }
            Pose::Matrix(cols) => {
                let mat = glam::Mat4::from_cols_array(cols);
                let (scale, rot, loc) = mat.to_scale_rotation_translation();
                eng.set_vec(self.object, "scale", &scale.to_array())
                    .map_err(|e| failed(e.to_string()))?;
                eng.set_vec(self.object, "location", &loc.to_array())
                    .map_err(|e| failed(e.to_string()))?;
                eng.set_vec(
                    self.object,
                    "rotation_quaternion",
                    &[rot.w, rot.x, rot.y, rot.z],
                )
                .map_err(|e| failed(e.to_string()))?;
            }
        }
        eng.set_str(
            self.data,
            "sensor_fit",
            if view.vertical { "VERTICAL" } else { "AUTO" },
        )
        .map_err(|e| failed(e.to_string()))?;
        eng.set_f64(self.data, "sensor_height", SENSOR_HEIGHT)
            .map_err(|e| failed(e.to_string()))?;
        eng.set_f64(self.data, "lens", f64::from(view.lens))
            .map_err(|e| failed(e.to_string()))?;
        eng.set_f64(self.data, "clip_start", f64::from(view.near))
            .map_err(|e| failed(e.to_string()))?;
        eng.set_f64(self.data, "clip_end", f64::from(view.far))
            .map_err(|e| failed(e.to_string()))?;
        Ok(())
    }

    pub(super) fn restore(mut self, eng: &mut NativeEngine) {
        if let Some(cp) = self.checkpoint.take()
            && let Err(e) = eng.restore(&cp)
        {
            eprintln!("[baku] removing temporary view camera: {e}");
        }
    }
}

/// Reuse the renderer's pose validation and vertical FOV convention without
/// allocating a Blender camera. Square rasters use sensor width for AUTO fit.
#[allow(dead_code)]
pub(in crate::handlers) fn software_view(
    v: &Value,
) -> Result<(DMat4, f64, f64, f64), CommandError> {
    let view = View::parse(v, "views")?;
    let world = match view.pose {
        Pose::Matrix(cols) => DMat4::from_cols_array(&cols.map(f64::from)),
        Pose::LookAt {
            location,
            rotation: [w, x, y, z],
            ..
        } => DMat4::from_rotation_translation(
            DQuat::from_xyzw(x as f64, y as f64, z as f64, w as f64).normalize(),
            DVec3::from_array(location.map(f64::from)),
        ),
    };
    Ok((
        world.inverse(),
        view.lens as f64 / if view.vertical { SENSOR_HEIGHT } else { 36. },
        view.near as f64,
        view.far as f64,
    ))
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
            let Pose::LookAt {
                rotation: [w, x, y, z],
                ..
            } = view.pose
            else {
                panic!()
            };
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
    fn matrix_views_are_finite_invertible_and_unambiguous() {
        let world = DMat4::from_translation(DVec3::new(1., -5., 2.));
        for view in [
            json!({"matrix_world":world.to_cols_array(),"fov_v":60.}),
            json!({"view_matrix":world.inverse().to_cols_array(),"fov_v":60.}),
        ] {
            let view = View::parse(&view, "view").unwrap();
            let Pose::Matrix(m) = view.pose else { panic!() };
            assert_eq!(m, world.as_mat4().to_cols_array());
            assert!((view.lens - 12. * 3_f32.sqrt()).abs() < 1e-5);
        }
        let m = world.to_cols_array();
        for bad in [
            json!({"matrix_world":[1,2,3]}),
            json!({"view_matrix":DMat4::ZERO.to_cols_array()}),
            json!({"view_matrix":DMat4::from_scale(DVec3::new(1.,0.,1.)).to_cols_array()}),
            json!({"matrix_world":DMat4::from_translation(DVec3::splat(1e100)).to_cols_array()}),
            json!({"matrix_world":m,"view_matrix":m}),
            json!({"matrix_world":m,"up":[0,1,0]}),
            json!({"view_matrix":m,"lens":35,"fov_v":65}),
            json!({"view_matrix":m,"fov_v":180}),
            json!({"view_matrix":m,"fov_v":0}),
            json!({"view_matrix":m,"fov_v":179}),
        ] {
            let err = validate(&json!({"views":[bad]})).unwrap_err();
            assert!(
                err.message.contains("views[0]") && err.fix_hint.is_some(),
                "{err:?}"
            );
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
        let decimal = json!([0.1, 0.2, 0.3]);
        let error =
            validate(&json!({"views":[valid,{"location":decimal,"target":decimal}]})).unwrap_err();
        assert!(
            error.message.contains("views[1].location") && error.message.contains("coincide"),
            "{error:?}"
        );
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

    #[test]
    fn capture_samples_animated_and_parented_camera_world_matrices() {
        let bytes = ba_core::dom::ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()
        .unwrap();
        let mut eng = NativeEngine::from_bytes(&bytes).unwrap();
        let scene = eng.active_scene().unwrap();
        eng.set_i32(scene, "frame_start", 1).unwrap();
        eng.set_i32(scene, "frame_end", 3).unwrap();
        let camera = eng.find(Kind::Object, "Camera").unwrap();
        let cube = eng.find(Kind::Object, "Cube").unwrap();

        eng.defer_edit_no_flush(|eng| -> ba_core::dom::Result<()> {
            eng.keyframes_insert(
                camera,
                "location",
                &[
                    (1.0, vec![0.0, -5.0, 2.0]),
                    (3.0, vec![7.0, -5.0, 2.0]),
                ],
            )?;
            let rig = eng.create(Kind::Object, "Rig")?;
            eng.create_constraint(rig, "COPY_LOCATION", "Copy")?;
            eng.keyframes_insert(
                rig,
                "location",
                &[(1.0, vec![0.0, 0.0, 0.0]), (3.0, vec![10.0, 0.0, 0.0])],
            )?;
            let rig_data = eng.create(Kind::Camera, "RigCamData")?;
            eng.create_object("RigCam", Some(rig_data))?;
            eng.rna_set_any_json("D.objects[\"RigCam\"].parent", "\"Rig\"")?;
            eng.keyframes_insert(
                cube,
                "location",
                &[(1.0, vec![0.0, 0.0, 0.0]), (3.0, vec![2.0, 0.0, 0.0])],
            )?;
            Ok(())
        })
        .unwrap();

        let animated = capture_camera(&mut eng, 3, "Camera", [64, 48]).unwrap();
        let x = animated["location"][0].as_f64().unwrap();
        assert!((x - 7.0).abs() < 1e-4, "{animated}");

        let parented = capture_camera(&mut eng, 3, "RigCam", [64, 48]).unwrap();
        let x = parented["location"][0].as_f64().unwrap();
        assert!((x - 10.0).abs() < 1e-4, "{parented}");

        eng.frame_set(3).unwrap();
        let mesh = eng.get_json(cube, "matrix_world").unwrap();
        let x = mesh[12].as_f64().unwrap();
        assert!((x - 2.0).abs() < 1e-4, "{mesh}");

        let rig_cam = eng.find(Kind::Object, "RigCam").unwrap();
        let parented_world = eng.get_json(rig_cam, "matrix_world").unwrap();
        let x = parented_world[12].as_f64().unwrap();
        assert!((x - 10.0).abs() < 1e-4, "{parented_world}");
    }
}
