//! Files a lint leaves behind: its baseline snapshot and highlighted crops.
use crate::native_core_ops::NativeCommandContext;
use crate::native_core_ops::support::{shim, validation};
use ba_core::dom::{Kind, NativeEngine, ShimError};
use ba_core::engine_abi::CommandError;
use image::{Rgba, RgbaImage};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{Cursor, Write},
    path::Path,
};

pub(super) fn stage(path: &Path) -> Result<tempfile::NamedTempFile, CommandError> {
    let failed = |e: std::io::Error| validation(format!("Writing {}: {e}", path.display()));
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).map_err(failed)?;
    tempfile::NamedTempFile::new_in(parent).map_err(failed)
}

pub(super) fn publish(
    ctx: &mut NativeCommandContext<'_>,
    path: &Path,
    file: tempfile::NamedTempFile,
) -> Result<(), CommandError> {
    let failed = |e: std::io::Error| validation(format!("Writing {}: {e}", path.display()));
    let tracked = ctx
        .state
        .before_file_write(path, ctx.config.file_rollback_max_bytes)?;
    let result = file.persist(path);
    if let Some(key) = tracked {
        ctx.state.after_file_write(&key);
    }
    result.map_err(|e| failed(e.error))?;
    Ok(())
}

// The part of the frame around a finding's pixel box, with the box drawn
// on it. `None` for a box that is no rectangle of finite numbers or that
// lies outside the frame.
fn highlight(image: &RgbaImage, row: &Value, canvas: [u32; 2]) -> Option<RgbaImage> {
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 || canvas.contains(&0) {
        return None;
    }
    // The box on the canvas, which is the frame scaled down.
    let mut edges = [0f64; 4];
    for (i, edge) in edges.iter_mut().enumerate() {
        let axis = i % 2;
        let full = row["resolution"][axis]
            .as_f64()
            .filter(|full| full.is_finite() && *full >= 1.)?;
        let pixel = row["bbox_px"][i].as_f64().filter(|p| p.is_finite())?;
        *edge = pixel / full * f64::from(canvas[axis]);
    }
    let [x0, y0, x1, y1] = edges;
    if x1 < x0
        || y1 < y0
        || x1 < 0.
        || y1 < 0.
        || x0 >= f64::from(canvas[0])
        || y0 >= f64::from(canvas[1])
    {
        return None;
    }
    let [x, y, r, b] = std::array::from_fn(|i| {
        let size = if i % 2 == 0 { w } else { h };
        let pixel = edges[i] / f64::from(canvas[i % 2]) * f64::from(size);
        pixel.round().clamp(0., f64::from(size - 1)) as u32
    });
    let padding = ((r - x).max(b - y) / 4).max(24);
    let (left, top) = (x.saturating_sub(padding), y.saturating_sub(padding));
    let mut crop = image::imageops::crop_imm(
        image,
        left,
        top,
        r.saturating_add(padding + 1).min(w) - left,
        b.saturating_add(padding + 1).min(h) - top,
    )
    .to_image();
    let ink = Rgba([255, 60, 30, 255]);
    for i in x..=r {
        crop.put_pixel(i - left, y - top, ink);
        crop.put_pixel(i - left, b - top, ink);
    }
    for j in y..=b {
        crop.put_pixel(x - left, j - top, ink);
        crop.put_pixel(r - left, j - top, ink);
    }
    Some(crop)
}

// The solid preview of the whole frame through `camera`: at `frame` when
// the findings were measured at frames sought, else of the scene as it
// stands, between frames or not. The frame and the camera are set on a
// private copy that is dropped, so the scene itself, its revisions and its
// renderer never see them.
fn render(
    engine: &mut NativeEngine,
    frame: i64,
    sought: bool,
    camera: Option<&str>,
    [width, height]: [u32; 2],
) -> Result<RgbaImage, CommandError> {
    let frame = i32::try_from(frame).map_err(|_| validation("frame outside scene limits"))?;
    let mut png = None;
    // An error is how a transaction discards its candidate.
    let _ = engine.transaction(|scratch| -> Result<(), ShimError> {
        png = Some((|| {
            let between = scratch
                .value(scratch.active_scene()?)
                .is_ok_and(|scene| scene.float("r.subframe") != 0.);
            if sought && (scratch.frame() != frame || between) {
                scratch.frame_set(frame)?;
            }
            if let Some(name) = camera {
                let scene = scratch.active_scene()?;
                let object = scratch.find(Kind::Object, name)?;
                if scratch.ptr(scene, "camera")? != Some(object) {
                    scratch.set_ptr(scene, "camera", Some(object))?;
                }
            }
            scratch.render_workbench(width, height)?.to_png()
        })());
        Err(ShimError::invalid("read-only"))
    });
    let png = png
        .unwrap_or_else(|| Err(ShimError::invalid("the session could not be copied")))
        .map_err(shim)?;
    Ok(image::load_from_memory(&png)
        .map_err(|e| validation(e.to_string()))?
        .into_rgba8())
}

/// Writes a highlighted crop for each finding the camera sees. `sought`
/// tells whether the findings were measured at frames the scene was moved
/// to, rather than on the scene as it stands.
pub(super) fn crops(
    ctx: &mut NativeCommandContext<'_>,
    dir: &str,
    rows: &mut [Value],
    sought: bool,
) -> Result<(), CommandError> {
    // A crossing can be intentional and a mirrored island can be correct.
    // A buried object is not visible; a missing UV has no local crop.
    let mut groups = BTreeMap::new();
    for (i, row) in rows.iter().enumerate() {
        if row["visible"] == true
            && (row["kind"] == "clipping" || row["severity"] == "warning")
            && let Some(frame) = row["frame"].as_i64()
        {
            groups.entry(frame).or_insert_with(Vec::new).push(i);
        }
    }
    for (frame, indices) in groups {
        let first = &rows[indices[0]];
        let w = first["resolution"][0].as_f64().unwrap_or(1.);
        let h = first["resolution"][1].as_f64().unwrap_or(1.);
        let scale = (1280. / w.max(h)).min(1.);
        let canvas = [w, h].map(|v| (v * scale).round().max(4.) as u32);
        let image = render(ctx.engine, frame, sought, first["camera"].as_str(), canvas)?;
        for i in indices {
            let Some(crop) = highlight(&image, &rows[i], canvas) else {
                continue;
            };
            let mut bytes = Cursor::new(vec![]);
            crop.write_to(&mut bytes, image::ImageFormat::Png)
                .map_err(|e| validation(e.to_string()))?;
            let file = Path::new(dir).join(format!("lint-{frame}-{i}.png"));
            let mut tmp = stage(&file)?;
            tmp.write_all(bytes.get_ref())
                .map_err(|e| validation(format!("Writing {}: {e}", file.display())))?;
            publish(ctx, &file, tmp)?;
            rows[i]["crop"] = json!(file);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_box_that_is_no_rectangle_is_not_cropped() {
        let image = RgbaImage::from_pixel(320, 180, Rgba([9, 9, 9, 255]));
        let row = |bbox: Value| json!({"resolution": [1920, 1080], "bbox_px": bbox});
        let crop = highlight(&image, &row(json!([600, 300, 900, 600])), [320, 180]).unwrap();
        assert!(crop.pixels().any(|p| p.0 == [255, 60, 30, 255]));
        for bbox in [
            json!([960., 100., 0., 400.]),
            json!([100., 400., 300., 100.]),
            json!([null, 100., 300., 400.]),
            json!([100., 100.]),
            json!(null),
        ] {
            assert!(
                highlight(&image, &row(bbox.clone()), [320, 180]).is_none(),
                "{bbox}"
            );
        }
        // A box that covers more than the frame is drawn where the frame is.
        for bbox in [
            json!([-500, -500, 5000, 5000]),
            json!([-1e300, -1e300, 1e300, 1e300]),
        ] {
            let wide = highlight(&image, &row(bbox), [320, 180]).unwrap();
            assert_eq!(wide.dimensions(), (320, 180));
        }
        // A resolution that is no size has nothing to scale by.
        let odd = json!({"resolution": [0, -4], "bbox_px": [10, 10, 20, 20]});
        let _ = highlight(&image, &odd, [320, 180]);
        let _ = highlight(&image, &row(json!([0, 0, 0, 0])), [0, 0]);
    }
}
