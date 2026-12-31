//! Camera and contact-sheet sidecar (`<image>.cam.json`, schema version 1).

use crate::dom::geom::math::{V3, length, normalize, scale};
use ba_data_abi::scene_graph::{Entity, Snapshot};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Schema version emitted in `<image>.cam.json`.
pub const CAM_SIDECAR_VERSION: u32 = 1;

/// Camera projection model for a panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CamProjection {
    #[serde(rename = "perspective")]
    Perspective,
    #[serde(rename = "ortho")]
    Ortho,
}

/// One rendered camera panel on a single frame or multi-panel contact sheet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CamPanel {
    pub name: String,
    pub rect_px: [u32; 4],
    pub projection: CamProjection,
    pub camera_pos: [f64; 3],
    pub forward: [f64; 3],
    pub right: [f64; 3],
    pub up: [f64; 3],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fov_y_rad: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ortho_scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub view_plane: Option<[f64; 4]>,
    pub near: f64,
    pub far: f64,
}

/// Top-level `<image>.cam.json` sidecar document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CamSidecar {
    pub version: u32,
    pub width: u32,
    pub height: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scene_path: Option<String>,
    pub frame: i32,
    pub panels: Vec<CamPanel>,
}

/// Sibling camera sidecar path by appending `.cam.json` to the full PNG path
/// (e.g. `hero.png` -> `hero.png.cam.json`).
pub fn cam_sidecar_path(image_path: &Path) -> PathBuf {
    let mut os = OsString::from(image_path.as_os_str());
    os.push(".cam.json");
    PathBuf::from(os)
}

/// Auto-discover `<image>.cam.json` first, falling back to `<stem>.cam.json`.
pub fn discover_cam_sidecar(image_path: &Path) -> Option<PathBuf> {
    let primary = cam_sidecar_path(image_path);
    if primary.is_file() {
        return Some(primary);
    }
    let fallback = image_path.with_extension("cam.json");
    if fallback != primary && fallback.is_file() {
        return Some(fallback);
    }
    None
}

/// Normalize a scene path for storage in `.cam.json`: returns `None` when empty.
pub fn normalize_scene_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let p = Path::new(trimmed);
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
    };
    Some(abs.to_string_lossy().into_owned())
}

/// Whether `path` is an internal `.ba-*` staging sibling that should not get a sidecar.
pub fn is_internal_staging_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with(".ba-") || n.starts_with(".baku-"))
}

/// Write `<image>.cam.json` beside `image_path`. Removes any partial file on I/O failure.
pub fn write_cam_sidecar(image_path: &Path, sidecar: &CamSidecar) {
    if sidecar.panels.is_empty() || is_internal_staging_file(image_path) {
        return;
    }
    let target = cam_sidecar_path(image_path);
    let Ok(bytes) = serde_json::to_vec_pretty(sidecar) else {
        return;
    };
    if std::fs::write(&target, &bytes).is_err() {
        let _ = std::fs::remove_file(&target);
    }
}

/// Build a [`CamPanel`] from `ba-commands` `views::capture` metadata JSON.
pub fn panel_from_metadata_json(
    name: &str,
    meta: &Value,
    rect_px: [u32; 4],
    pixel_aspect: [f64; 2],
    crop_subwindow: Option<([u32; 2], [u32; 4])>,
) -> Option<CamPanel> {
    if rect_px[2] == 0 || rect_px[3] == 0 {
        return None;
    }
    let mw = meta.get("matrix_world")?.as_array()?;
    if mw.len() != 16 {
        return None;
    }
    let mut cols = [0.0f64; 16];
    for (dst, src) in cols.iter_mut().zip(mw) {
        *dst = src.as_f64()?;
        if !dst.is_finite() {
            return None;
        }
    }
    let right = unit_axis([cols[0], cols[1], cols[2]])?;
    let up = unit_axis([cols[4], cols[5], cols[6]])?;
    let back = unit_axis([cols[8], cols[9], cols[10]])?;
    let forward = scale(back, -1.0);
    let camera_pos = [cols[12], cols[13], cols[14]];

    let is_ortho = matches!(
        meta.get("projection").and_then(Value::as_str),
        Some("ORTHO" | "ortho" | "orthographic")
    );
    let lens_mm = meta.get("lens_mm").and_then(Value::as_f64).unwrap_or(50.0);
    let sensor_w = meta
        .get("sensor_width_mm")
        .and_then(Value::as_f64)
        .unwrap_or(36.0);
    let sensor_h = meta
        .get("sensor_height_mm")
        .and_then(Value::as_f64)
        .unwrap_or(24.0);
    let sensor_fit = meta
        .get("sensor_fit")
        .and_then(Value::as_str)
        .unwrap_or("AUTO");
    let shift_x = meta.get("shift_x").and_then(Value::as_f64).unwrap_or(0.0);
    let shift_y = meta.get("shift_y").and_then(Value::as_f64).unwrap_or(0.0);
    let near = meta.get("clip_start").and_then(Value::as_f64)?;
    let far = meta.get("clip_end").and_then(Value::as_f64)?;
    let ortho_scale = meta
        .get("ortho_scale")
        .and_then(Value::as_f64)
        .unwrap_or(6.0);
    if !near.is_finite() || !far.is_finite() || far <= near {
        return None;
    }

    let [full_w, full_h] = crop_subwindow.map_or([rect_px[2], rect_px[3]], |(full, _)| full);
    let asp_x = if pixel_aspect[0].is_finite() && pixel_aspect[0] > 0.0 {
        pixel_aspect[0]
    } else {
        1.0
    };
    let asp_y = if pixel_aspect[1].is_finite() && pixel_aspect[1] > 0.0 {
        pixel_aspect[1]
    } else {
        1.0
    };
    let ax = f64::from(full_w) * asp_x;
    let ay = f64::from(full_h) * asp_y;
    if ax <= 0.0 || ay <= 0.0 {
        return None;
    }
    let horizontal = match sensor_fit {
        "HORIZONTAL" => true,
        "VERTICAL" => false,
        _ => ax >= ay,
    };
    let sensor = if sensor_fit == "VERTICAL" {
        sensor_h
    } else {
        sensor_w
    };
    let plane_size = if is_ortho {
        if !ortho_scale.is_finite() || ortho_scale <= 0.0 {
            return None;
        }
        ortho_scale
    } else {
        if !lens_mm.is_finite() || lens_mm <= 0.0 || !sensor.is_finite() || sensor <= 0.0 {
            return None;
        }
        sensor / lens_mm
    };
    let (half_x, half_y) = if horizontal {
        (0.5 * plane_size, 0.5 * plane_size * ay / ax)
    } else {
        (0.5 * plane_size * ax / ay, 0.5 * plane_size)
    };
    let (sx, sy) = (shift_x * plane_size, shift_y * plane_size);
    let mut view_plane = [sx - half_x, sx + half_x, sy - half_y, sy + half_y];
    if let Some(([fw, fh], [wx, wy, ww, wh])) = crop_subwindow
        && fw > 0
        && fh > 0
        && ww > 0
        && wh > 0
    {
        let [x0, x1, y0, y1] = view_plane;
        let u0 = f64::from(wx) / f64::from(fw);
        let u1 = f64::from(wx + ww) / f64::from(fw);
        let vf0 = 1.0 - f64::from(wy + wh) / f64::from(fh);
        let vf1 = 1.0 - f64::from(wy) / f64::from(fh);
        view_plane = [
            x0 + u0 * (x1 - x0),
            x0 + u1 * (x1 - x0),
            y0 + vf0 * (y1 - y0),
            y0 + vf1 * (y1 - y0),
        ];
    }
    if !view_plane.iter().all(|v| v.is_finite())
        || view_plane[1] <= view_plane[0]
        || view_plane[3] <= view_plane[2]
    {
        return None;
    }

    let (projection, fov_y_rad, ortho_scale_out) = if is_ortho {
        let eff_ortho = if crop_subwindow.is_some() {
            if rect_px[2] >= rect_px[3] {
                view_plane[1] - view_plane[0]
            } else {
                view_plane[3] - view_plane[2]
            }
        } else {
            ortho_scale
        };
        (CamProjection::Ortho, None, Some(eff_ortho))
    } else {
        let fov = 2.0 * (0.5 * (view_plane[3] - view_plane[2])).atan();
        if !fov.is_finite() || fov <= 0.0 || fov >= std::f64::consts::PI {
            return None;
        }
        (CamProjection::Perspective, Some(fov), None)
    };

    Some(CamPanel {
        name: if name.trim().is_empty() {
            "Camera".into()
        } else {
            name.to_owned()
        },
        rect_px,
        projection,
        camera_pos,
        forward,
        right,
        up,
        fov_y_rad,
        ortho_scale: ortho_scale_out,
        view_plane: Some(view_plane),
        near,
        far,
    })
}

fn entity_name<'a>(snapshot: &'a Snapshot, entity: &Entity) -> Option<&'a str> {
    let bytes = snapshot.bytes(entity.name)?;
    let len = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
    let text = bytes.get(8..)?;
    (len == text.len())
        .then(|| std::str::from_utf8(text).ok())
        .flatten()
}

/// Build a [`CamPanel`] directly from a BSG1 [`Snapshot`] (used by `ba-cli` renders).
pub fn panel_from_snapshot(
    snapshot: &Snapshot,
    cam_name: Option<&str>,
    rect_px: [u32; 4],
) -> Option<CamPanel> {
    if rect_px[2] == 0 || rect_px[3] == 0 {
        return None;
    }
    let settings = snapshot.render_settings();
    let root = snapshot.root_record();

    let mut chosen_id = None;
    if let Some(wanted) = cam_name.filter(|s| !s.is_empty()) {
        for id in crate::scene::ids(snapshot, root.cameras) {
            if let Some(cam) = snapshot.camera(id)
                && let Some(ent) = snapshot.entity(cam.entity).or_else(|| snapshot.entity(id))
                && entity_name(snapshot, &ent) == Some(wanted)
            {
                chosen_id = Some(id);
                break;
            }
        }
    }
    let camera_id = chosen_id
        .or_else(|| snapshot.camera(settings.camera).map(|_| settings.camera))
        .or_else(|| crate::scene::ids(snapshot, root.cameras).next())?;
    let camera = snapshot.camera(camera_id)?;
    let entity = snapshot
        .entity(camera.entity)
        .or_else(|| snapshot.entity(camera_id))?;
    let affine = entity.transform;
    if !affine.iter().all(|v| v.is_finite()) {
        return None;
    }
    let right = unit_axis([
        f64::from(affine[0]),
        f64::from(affine[4]),
        f64::from(affine[8]),
    ])?;
    let up = unit_axis([
        f64::from(affine[1]),
        f64::from(affine[5]),
        f64::from(affine[9]),
    ])?;
    let back = unit_axis([
        f64::from(affine[2]),
        f64::from(affine[6]),
        f64::from(affine[10]),
    ])?;
    let forward = scale(back, -1.0);
    let camera_pos = [
        f64::from(affine[3]),
        f64::from(affine[7]),
        f64::from(affine[11]),
    ];

    let near = if camera.near.is_finite() && camera.near > 0.0 {
        f64::from(camera.near)
    } else {
        0.01
    };
    let far = if camera.far.is_finite() && f64::from(camera.far) > near {
        f64::from(camera.far)
    } else {
        near + 1000.0
    };
    let asp_x = if settings.aspect[0].is_finite() && settings.aspect[0] > 0.0 {
        f64::from(settings.aspect[0])
    } else {
        1.0
    };
    let asp_y = if settings.aspect[1].is_finite() && settings.aspect[1] > 0.0 {
        f64::from(settings.aspect[1])
    } else {
        1.0
    };
    let ax = f64::from(rect_px[2]) * asp_x;
    let ay = f64::from(rect_px[3]) * asp_y;
    let horizontal = camera.fit == 1 || (camera.fit == 0 && ax >= ay);

    let resolved_name = cam_name
        .filter(|s| !s.is_empty())
        .or_else(|| entity_name(snapshot, &entity))
        .unwrap_or("Camera")
        .to_owned();

    match camera.projection {
        1 => {
            let lens = f64::from(camera.lens_mm);
            let sensor = if camera.fit == 2 {
                f64::from(camera.sensor_y_mm)
            } else {
                f64::from(camera.sensor_x_mm)
            };
            if !lens.is_finite() || lens <= 0.0 || !sensor.is_finite() || sensor <= 0.0 {
                return None;
            }
            let plane_size = sensor / lens;
            let (half_x, half_y) = if horizontal {
                (0.5 * plane_size, 0.5 * plane_size * ay / ax)
            } else {
                (0.5 * plane_size * ax / ay, 0.5 * plane_size)
            };
            let sx = f64::from(camera.shift_x) * plane_size;
            let sy = f64::from(camera.shift_y) * plane_size;
            let view_plane = [sx - half_x, sx + half_x, sy - half_y, sy + half_y];
            let fov_y_rad = 2.0 * half_y.atan();
            if !fov_y_rad.is_finite() || fov_y_rad <= 0.0 || fov_y_rad >= std::f64::consts::PI {
                return None;
            }
            Some(CamPanel {
                name: resolved_name,
                rect_px,
                projection: CamProjection::Perspective,
                camera_pos,
                forward,
                right,
                up,
                fov_y_rad: Some(fov_y_rad),
                ortho_scale: None,
                view_plane: Some(view_plane),
                near,
                far,
            })
        }
        2 => {
            let ortho_scale = f64::from(camera.ortho_scale);
            if !ortho_scale.is_finite() || ortho_scale <= 0.0 {
                return None;
            }
            let (half_x, half_y) = if horizontal {
                (0.5 * ortho_scale, 0.5 * ortho_scale * ay / ax)
            } else {
                (0.5 * ortho_scale * ax / ay, 0.5 * ortho_scale)
            };
            let sx = f64::from(camera.shift_x) * ortho_scale;
            let sy = f64::from(camera.shift_y) * ortho_scale;
            let view_plane = [sx - half_x, sx + half_x, sy - half_y, sy + half_y];
            Some(CamPanel {
                name: resolved_name,
                rect_px,
                projection: CamProjection::Ortho,
                camera_pos,
                forward,
                right,
                up,
                fov_y_rad: None,
                ortho_scale: Some(ortho_scale),
                view_plane: Some(view_plane),
                near,
                far,
            })
        }
        _ => None,
    }
}

/// Parse a `CamSidecar` from a JSON object (either a `{ panels: [...] }` sidecar object
/// or a single-panel inline `{ projection, camera_pos, forward, right, up, ... }` object).
pub fn parse_cam_meta_value(value: &Value, default_size: [u32; 2]) -> Result<CamSidecar, String> {
    let obj = value
        .as_object()
        .ok_or_else(|| "cam_meta must be a JSON object or file path".to_owned())?;

    let width = match obj.get("width") {
        Some(v) if !v.is_null() => u32::try_from(
            v.as_u64()
                .filter(|&n| n > 0)
                .ok_or("cam_meta.width must be a positive integer")?,
        )
        .map_err(|_| "cam_meta.width overflows u32")?,
        _ => default_size[0],
    };
    let height = match obj.get("height") {
        Some(v) if !v.is_null() => u32::try_from(
            v.as_u64()
                .filter(|&n| n > 0)
                .ok_or("cam_meta.height must be a positive integer")?,
        )
        .map_err(|_| "cam_meta.height overflows u32")?,
        _ => default_size[1],
    };
    let scene_path = obj
        .get("scene_path")
        .and_then(Value::as_str)
        .and_then(normalize_scene_path);
    let frame = match obj.get("frame") {
        Some(v) if !v.is_null() => i32::try_from(
            v.as_i64()
                .ok_or("cam_meta.frame must be an integer")?,
        )
        .map_err(|_| "cam_meta.frame out of i32 range")?,
        _ => 1,
    };

    let panels = if let Some(arr) = obj.get("panels") {
        let list = arr
            .as_array()
            .ok_or("cam_meta.panels must be an array of panel objects")?;
        if list.is_empty() {
            return Err("cam_meta.panels must contain at least one panel".into());
        }
        list.iter()
            .enumerate()
            .map(|(idx, p)| parse_panel_value(p, [0, 0, width, height], idx))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        vec![parse_panel_value(value, [0, 0, width, height], 0)?]
    };

    Ok(CamSidecar {
        version: obj
            .get("version")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(CAM_SIDECAR_VERSION),
        width,
        height,
        scene_path,
        frame,
        panels,
    })
}

fn parse_panel_value(
    value: &Value,
    default_rect: [u32; 4],
    idx: usize,
) -> Result<CamPanel, String> {
    let label = format!("panel[{idx}]");
    let obj = value
        .as_object()
        .ok_or_else(|| format!("{label} must be a JSON object"))?;

    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Camera")
        .to_owned();

    let rect_px = match obj.get("rect_px") {
        None | Some(Value::Null) => default_rect,
        Some(v) => {
            let arr = v
                .as_array()
                .filter(|a| a.len() == 4)
                .ok_or_else(|| format!("{label}.rect_px must be [x, y, w, h]"))?;
            let mut r = [0u32; 4];
            for (i, item) in arr.iter().enumerate() {
                let n = item
                    .as_u64()
                    .ok_or_else(|| format!("{label}.rect_px[{i}] must be a non-negative integer"))?;
                r[i] = u32::try_from(n).map_err(|_| format!("{label}.rect_px[{i}] overflows u32"))?;
            }
            r
        }
    };
    if rect_px[2] == 0 || rect_px[3] == 0 {
        return Err(format!(
            "{label}.rect_px width and height must be positive, got {:?}",
            rect_px
        ));
    }

    let proj_raw = obj
        .get("projection")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{label}.projection is required (\"perspective\" or \"ortho\")"))?;
    let projection = match proj_raw.trim().to_ascii_lowercase().as_str() {
        "perspective" | "persp" => CamProjection::Perspective,
        "ortho" | "orthographic" => CamProjection::Ortho,
        other => {
            return Err(format!(
                "{label}.projection must be \"perspective\" or \"ortho\", got '{other}'"
            ));
        }
    };

    let camera_pos = parse_vec3(obj.get("camera_pos"), &format!("{label}.camera_pos"))?;
    let forward = unit_axis(parse_vec3(obj.get("forward"), &format!("{label}.forward"))?)
        .ok_or_else(|| format!("{label}.forward must be a non-zero finite vector"))?;
    let right = unit_axis(parse_vec3(obj.get("right"), &format!("{label}.right"))?)
        .ok_or_else(|| format!("{label}.right must be a non-zero finite vector"))?;
    let up = unit_axis(parse_vec3(obj.get("up"), &format!("{label}.up"))?)
        .ok_or_else(|| format!("{label}.up must be a non-zero finite vector"))?;

    let near = match obj.get("near") {
        None | Some(Value::Null) => 0.1,
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("{label}.near must be a finite number"))?,
    };
    let far = match obj.get("far") {
        None | Some(Value::Null) => 1000.0,
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("{label}.far must be a finite number"))?,
    };
    if far <= near {
        return Err(format!(
            "{label}.far ({far}) must be greater than near ({near})"
        ));
    }
    if projection == CamProjection::Perspective && near < 0.0 {
        return Err(format!(
            "{label}.near ({near}) must be non-negative for perspective projection"
        ));
    }

    let view_plane = match obj.get("view_plane") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let arr = v
                .as_array()
                .filter(|a| a.len() == 4)
                .ok_or_else(|| format!("{label}.view_plane must be [xmin, xmax, ymin, ymax]"))?;
            let mut vp = [0.0f64; 4];
            for (i, item) in arr.iter().enumerate() {
                vp[i] = item
                    .as_f64()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| format!("{label}.view_plane[{i}] must be a finite number"))?;
            }
            if vp[1] <= vp[0] || vp[3] <= vp[2] {
                return Err(format!(
                    "{label}.view_plane requires xmin < xmax and ymin < ymax, got {:?}",
                    vp
                ));
            }
            Some(vp)
        }
    };

    let fov_y_rad = match obj.get("fov_y_rad") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let f = v
                .as_f64()
                .filter(|x| x.is_finite() && *x > 0.0 && *x < std::f64::consts::PI)
                .ok_or_else(|| format!("{label}.fov_y_rad must be in (0, pi)"))?;
            Some(f)
        }
    };

    let ortho_scale = match obj.get("ortho_scale") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let s = v
                .as_f64()
                .filter(|x| x.is_finite() && *x > 0.0)
                .ok_or_else(|| format!("{label}.ortho_scale must be > 0"))?;
            Some(s)
        }
    };

    if view_plane.is_none() {
        match projection {
            CamProjection::Perspective if fov_y_rad.is_none() => {
                return Err(format!(
                    "{label}: perspective panel requires fov_y_rad or view_plane"
                ));
            }
            CamProjection::Ortho if ortho_scale.is_none() => {
                return Err(format!(
                    "{label}: ortho panel requires ortho_scale or view_plane"
                ));
            }
            _ => {}
        }
    }

    Ok(CamPanel {
        name,
        rect_px,
        projection,
        camera_pos,
        forward,
        right,
        up,
        fov_y_rad: if projection == CamProjection::Perspective {
            fov_y_rad
        } else {
            None
        },
        ortho_scale: if projection == CamProjection::Ortho {
            ortho_scale
        } else {
            None
        },
        view_plane,
        near,
        far,
    })
}

fn parse_vec3(val: Option<&Value>, label: &str) -> Result<V3, String> {
    let arr = val
        .and_then(Value::as_array)
        .filter(|a| a.len() == 3)
        .ok_or_else(|| format!("{label} must be a [x, y, z] array of 3 finite numbers"))?;
    let mut out = [0.0f64; 3];
    for (i, item) in arr.iter().enumerate() {
        out[i] = item
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("{label}[{i}] must be a finite number"))?;
    }
    Ok(out)
}

fn unit_axis(v: V3) -> Option<V3> {
    if !v.iter().all(|x| x.is_finite()) {
        return None;
    }
    let len = length(v);
    if !len.is_finite() || len <= 1e-12 {
        return None;
    }
    Some(normalize(v))
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sidecar_path_discovery_and_json_omission_rules() {
        let dir = tempfile::tempdir().unwrap();
        let hero = dir.path().join("hero.png");
        fs::write(&hero, b"png").unwrap();
        assert_eq!(cam_sidecar_path(&hero), dir.path().join("hero.png.cam.json"));
        assert_eq!(discover_cam_sidecar(&hero), None);

        let persp = CamSidecar {
            version: CAM_SIDECAR_VERSION,
            width: 1024,
            height: 1024,
            scene_path: None,
            frame: 1,
            panels: vec![CamPanel {
                name: "Camera".into(),
                rect_px: [0, 0, 1024, 1024],
                projection: CamProjection::Perspective,
                camera_pos: [0.0, -5.0, 1.0],
                forward: [0.0, 1.0, 0.0],
                right: [1.0, 0.0, 0.0],
                up: [0.0, 0.0, 1.0],
                fov_y_rad: Some(0.6911),
                ortho_scale: None,
                view_plane: Some([-0.36, 0.36, -0.36, 0.36]),
                near: 0.1,
                far: 1000.0,
            }],
        };
        write_cam_sidecar(&hero, &persp);
        assert_eq!(
            discover_cam_sidecar(&hero),
            Some(dir.path().join("hero.png.cam.json"))
        );

        let raw: Value =
            serde_json::from_slice(&fs::read(dir.path().join("hero.png.cam.json")).unwrap())
                .unwrap();
        assert!(raw.get("scene_path").is_none());
        assert!(raw["panels"][0].get("ortho_scale").is_none());
        assert_eq!(raw["panels"][0]["projection"], "perspective");
        assert_eq!(raw["panels"][0]["fov_y_rad"], 0.6911);

        // Fallback to <stem>.cam.json when <image>.cam.json is absent.
        fs::remove_file(dir.path().join("hero.png.cam.json")).unwrap();
        let stem_sc = dir.path().join("hero.cam.json");
        fs::write(
            &stem_sc,
            serde_json::to_vec_pretty(&json!({
                "version": 1,
                "width": 512,
                "height": 512,
                "frame": 2,
                "panels": [{
                    "name": "Top",
                    "rect_px": [0, 0, 512, 512],
                    "projection": "ortho",
                    "camera_pos": [0.0, 0.0, 10.0],
                    "forward": [0.0, 0.0, -1.0],
                    "right": [1.0, 0.0, 0.0],
                    "up": [0.0, 1.0, 0.0],
                    "ortho_scale": 6.0,
                    "near": 0.1,
                    "far": 100.0
                }]
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(discover_cam_sidecar(&hero), Some(stem_sc.clone()));
        let parsed = parse_cam_meta_value(
            &serde_json::from_slice(&fs::read(&stem_sc).unwrap()).unwrap(),
            [512, 512],
        )
        .unwrap();
        assert_eq!(parsed.panels[0].projection, CamProjection::Ortho);
        assert_eq!(parsed.panels[0].ortho_scale, Some(6.0));
        assert_eq!(parsed.panels[0].fov_y_rad, None);
    }

    use std::fs;
}