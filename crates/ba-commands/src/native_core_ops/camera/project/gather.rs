//! The cameras and objects of the frames a request names, read from the engine.

use super::view::{Camera, Mesh, Obj, camera_info};
use crate::native_core_ops::geom::author::object_handle;
use crate::native_core_ops::geom::capture;
use crate::native_core_ops::geom::select::GEOMETRY_TYPES;
use crate::native_core_ops::geom::{ObjectInfo, Surface};
use crate::native_core_ops::support::{not_found, validation};
use crate::shots::{Marker, resolve_shots};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

/// One evaluated frame.
pub(crate) struct Frame {
    pub(crate) frame: i64,
    /// Name of the camera object the frame was projected through.
    pub(crate) camera_name: String,
    pub(crate) camera: Camera,
    /// The camera's optics and matrix_world as the result echoes them.
    pub(crate) camera_info: Value,
    /// Width over height of the pixel-aspect-corrected frame.
    pub(crate) aspect: f64,
    /// Render size in pixels (resolution times percentage).
    pub(crate) size: [i64; 2],
    /// The objects, for as long as the request holds them.
    pub(crate) objects: Vec<Obj>,
}

pub(crate) struct Gathered {
    /// The first frame's camera.
    pub(crate) camera: String,
    /// Render size in pixels (resolution times percentage).
    pub(crate) width: i64,
    pub(crate) height: i64,
    pub(crate) frames: Vec<Frame>,
}

/// The frames to evaluate, in order, and the camera each is seen through.
pub(crate) struct Plan {
    /// (frame, camera); without a camera the scene's own is used.
    frames: Vec<(i64, Option<String>)>,
    /// Whether the scene is moved to each frame; otherwise it is read where it stands.
    seek: bool,
}

impl Plan {
    /// `frames` through `camera` (None: the scene camera), or the current frame where the
    /// scene stands.
    pub(crate) fn single(
        engine: &NativeEngine,
        camera: Option<&str>,
        frames: Option<&[i64]>,
    ) -> Self {
        let current = [current_frame(engine)];
        Plan {
            frames: frames
                .unwrap_or(&current)
                .iter()
                .map(|f| (*f, camera.map(str::to_string)))
                .collect(),
            seek: frames.is_some(),
        }
    }

    /// How many frames are evaluated.
    pub(crate) fn len(&self) -> usize {
        self.frames.len()
    }

    /// Each group's frames through its camera, in frame order.
    pub(crate) fn switching(groups: &[(String, Vec<i64>)]) -> Self {
        let mut frames: Vec<(i64, Option<String>)> = groups
            .iter()
            .flat_map(|(camera, fs)| fs.iter().map(move |f| (*f, Some(camera.clone()))))
            .collect();
        frames.sort_by_key(|(f, _)| *f);
        Plan { frames, seek: true }
    }
}

pub(crate) fn current_frame(engine: &NativeEngine) -> i64 {
    i64::from(capture::scene_frame(engine))
}

/// What every frame keeps of its objects once it was visited.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Hold {
    /// Nothing: the visit took what the request reports.
    Nothing,
    /// The objects with their bounds.
    Bounds,
    /// The objects with their evaluated meshes too, to be measured again from other camera
    /// positions.
    Meshes,
}

fn missing_objects(missing: &[&str]) -> CommandError {
    not_found(format!("Object(s) not found: {}", missing.join(", ")))
        .with_hint("Run `scene.inspect` to list object names.")
        .with_details(json!({"missing": missing}))
}

fn mesh_of(surface: Surface) -> Option<Arc<Mesh>> {
    (!surface.positions.is_empty()).then(|| {
        Arc::new(Mesh {
            positions: surface.positions,
            triangles: surface.triangles,
        })
    })
}

/// The listed objects, or every renderable geometry object of the view layer, as the scene
/// has them now; `exact` also reads their evaluated meshes.
fn frame_objects(
    engine: &NativeEngine,
    listed: Option<&[String]>,
    exact: bool,
) -> Result<Vec<Obj>, CommandError> {
    // One object stands for each name, the scene's before a namesake outside it.
    let infos = capture::objects_by_name(engine)?;
    let chosen: Vec<&ObjectInfo> = match listed {
        Some(names) => {
            let by_name: HashMap<&str, &ObjectInfo> =
                infos.iter().map(|o| (o.name.as_str(), o)).collect();
            let missing: Vec<&str> = names
                .iter()
                .map(String::as_str)
                .filter(|n| !by_name.contains_key(n))
                .collect();
            if !missing.is_empty() {
                return Err(missing_objects(&missing));
            }
            names.iter().map(|n| by_name[n.as_str()]).collect()
        }
        None => infos
            .iter()
            .filter(|o| o.renders && GEOMETRY_TYPES.contains(&o.kind.as_str()))
            .collect(),
    };
    // One pass over the scene's meshes is cheaper than a lookup per object for long lists.
    let bulk = exact && chosen.len() > 8;
    let mut meshes: HashMap<String, Arc<Mesh>> = HashMap::new();
    if bulk {
        for surface in capture::surfaces(engine)? {
            let name = surface.name.clone();
            if let Some(mesh) = mesh_of(surface) {
                meshes.insert(name, mesh);
            }
        }
    }
    Ok(chosen
        .into_iter()
        .map(|info| {
            let mesh = if bulk {
                // The pass leaves out a mesh without faces, whose vertices still project.
                meshes.get(&info.name).cloned().or_else(|| {
                    info.bounds_local?;
                    capture::surface(engine, &info.name).ok().and_then(mesh_of)
                })
            } else if exact {
                capture::surface(engine, &info.name).ok().and_then(mesh_of)
            } else {
                None
            };
            Obj {
                name: info.name.clone(),
                kind: info.kind.clone(),
                matrix: info.matrix_world,
                bbox: info.bounds_local,
                mesh,
            }
        })
        .collect())
}

/// Whether one of the named objects is hidden from viewports and renders both, which the
/// engine keeps unevaluated.
fn any_disabled(engine: &NativeEngine, names: &[String]) -> bool {
    let file = engine.document();
    names.iter().any(|name| {
        object_handle(engine, name)
            .ok()
            .and_then(|handle| file.object(handle.old()))
            .is_some_and(|object| object.hide_viewport && object.hide_render)
    })
}

/// Reads the camera and the objects (`listed`, or every renderable geometry object) at each
/// frame of `plan`, with their evaluated meshes when `exact`, calling `each` while the scene
/// stands at that frame. The scene itself stays as it is; a listed object that is disabled
/// is evaluated like a shown one.
pub(crate) fn gather(
    engine: &mut NativeEngine,
    plan: &Plan,
    listed: Option<&[String]>,
    exact: bool,
    hold: Hold,
    mut each: impl FnMut(&NativeEngine, &Frame) -> Result<(), CommandError>,
) -> Result<Gathered, CommandError> {
    let mut frames: Vec<Frame> = Vec::with_capacity(plan.frames.len());
    let mut resolution = None;
    let mut visit = |engine: &NativeEngine, index: usize| -> Result<(), CommandError> {
        let (number, camera) = &plan.frames[index];
        let view = capture::camera(engine, camera.as_deref())?;
        resolution.get_or_insert(view.resolution);
        let mut frame = Frame {
            frame: *number,
            camera_name: view.name.clone(),
            camera: Camera::of(&view),
            camera_info: camera_info(&view),
            aspect: f64::from(view.resolution_base[0]) * view.pixel_aspect[0]
                / (f64::from(view.resolution_base[1]) * view.pixel_aspect[1]).max(1e-6),
            size: view.resolution.map(i64::from),
            objects: frame_objects(engine, listed, exact)?,
        };
        each(engine, &frame)?;
        match hold {
            Hold::Nothing => frame.objects = Vec::new(),
            Hold::Bounds => frame.objects.iter_mut().for_each(|o| o.mesh = None),
            Hold::Meshes => {}
        }
        frames.push(frame);
        Ok(())
    };
    let show = listed.unwrap_or(&[]);
    if plan.seek || any_disabled(engine, show) {
        let numbers = plan
            .frames
            .iter()
            .map(|(f, _)| i32::try_from(*f))
            .collect::<Result<Vec<i32>, _>>()
            .map_err(|_| validation("a frame number is out of range"))?;
        let mut index = 0;
        capture::at_frames_showing(engine, &numbers, show, |engine, _| {
            index += 1;
            visit(engine, index - 1)
        })?;
    } else {
        visit(engine, 0)?;
    }
    let resolution = resolution.ok_or_else(|| validation("no frames to evaluate"))?;
    Ok(Gathered {
        camera: frames
            .first()
            .map(|f| f.camera_name.clone())
            .unwrap_or_default(),
        width: i64::from(resolution[0]),
        height: i64::from(resolution[1]),
        frames,
    })
}

/// The scene's timeline markers, in list order.
fn markers(engine: &NativeEngine) -> Vec<Marker> {
    let Some(scene) = engine
        .active_scene()
        .ok()
        .and_then(|scene| engine.value(scene).ok())
    else {
        return Vec::new();
    };
    scene
        .list("markers")
        .enumerate()
        .map(|(index, marker)| Marker {
            index,
            name: marker.string("name").to_string(),
            frame: marker.int("frame") as i32,
            camera: marker
                .follow("camera")
                .map(|camera| camera.id_name().to_string())
                .filter(|name| !name.is_empty()),
        })
        .collect()
}

/// Scene time per frame, which marker frames are compared in.
fn frame_len(engine: &NativeEngine) -> f32 {
    engine
        .active_scene()
        .ok()
        .and_then(|scene| engine.value(scene).ok())
        .map(|scene| scene.float("r.framelen"))
        .filter(|len| len.is_finite() && *len > 0.0)
        .unwrap_or(1.0)
}

/// Without 'camera', the camera each of `frames` renders with when timeline markers bind
/// cameras, as (camera, frames) groups in first-use order. None when 'camera' is passed or no
/// marker binds a camera (the scene camera is used).
pub(crate) fn marker_cameras(
    engine: &NativeEngine,
    params: &Value,
    frames: &[i64],
) -> Option<Vec<(String, Vec<i64>)>> {
    if params.get("camera").is_some() {
        return None;
    }
    let (lo, hi) = (*frames.iter().min()?, *frames.iter().max()?);
    let markers = markers(engine);
    if markers.is_empty() {
        return None;
    }
    let hidden = |camera: &str| {
        object_handle(engine, camera)
            .ok()
            .and_then(|object| engine.get_json(object, "hide_render").ok())
            .and_then(|hidden| hidden.as_bool())
            .unwrap_or(true)
    };
    let (shots, _) = resolve_shots(
        &markers,
        hidden,
        i32::try_from(lo).ok()?,
        i32::try_from(hi).ok()?,
        frame_len(engine),
    );
    // Shots follow one another without gaps, so the one holding a frame is found by its end.
    let mut groups: Vec<(String, Vec<i64>)> = Vec::new();
    for &f in frames {
        let shot = shots
            .get(shots.partition_point(|s| i64::from(s.end) < f))
            .filter(|s| i64::from(s.start) <= f)?;
        match groups.iter_mut().find(|(c, _)| *c == shot.camera) {
            Some((_, fs)) => fs.push(f),
            None => groups.push((shot.camera.clone(), vec![f])),
        }
    }
    Some(groups)
}
