//! OpenEXR boxes are inclusive, in file coordinates. Blender saves a cropped
//! border as a *local* image. The separate gate rect uses top-left [x, y, width, height].
use super::{NativeEngine, rna_bool, rna_f64};
use anyhow::{Context, Result, ensure};
use exr::prelude::{IntegerBounds, MetaData};
use serde_json::{Value, json};
use std::path::Path;

/// Quantize both edges independently, in Blender's single precision. Flip
/// *after* truncation: truncating (1-y)*height can move a crop by one pixel.
pub fn render_window([w, h]: [u32; 2], border: [f32; 4]) -> Result<[u32; 4]> {
    let [left, bottom, right, top] = border;
    ensure!(
        border.iter().all(|v| (0.0..=1.0).contains(v)),
        "invalid render border"
    );
    let [x0, x1] = [left, right].map(|u| (u * w as f32) as u32);
    let [y0, y1] = [bottom, top].map(|v| (v * h as f32) as u32);
    ensure!(x0 < x1 && y0 < y1, "empty render window");
    Ok([x0, h - y1, x1 - x0, y1 - y0])
}

pub(crate) fn border(eng: &NativeEngine) -> Option<[f32; 4]> {
    if rna_bool(eng, "scene.render.use_border") != Some(true) {
        return None;
    }
    Some(["min_x", "min_y", "max_x", "max_y"].map(|edge| {
        rna_f64(eng, &format!("scene.render.border_{edge}")).unwrap_or(f64::NAN) as f32
    }))
}

fn bounds(b: IntegerBounds) -> [i32; 4] {
    [b.position.x(), b.position.y(), b.max().x(), b.max().y()]
}

pub(super) fn receipt(
    path: &Path,
    canvas: [u32; 2],
    border: Option<[f32; 4]>,
    crop: bool,
) -> Result<Value> {
    let metadata = MetaData::read_from_file(path, false)?;
    let header = metadata.headers.first().context("empty EXR")?;
    let data = header.data_window();
    let display = header.shared_attributes.display_window;
    let rect = if let Some(b) = border.filter(|_| crop) {
        let rect = render_window(canvas, b)?;
        ensure!(
            [rect[2] as usize, rect[3] as usize] == [data.size.x(), data.size.y()],
            "EXR size disagrees with the render border"
        );
        rect
    } else {
        [0, 0, data.size.x() as u32, data.size.y() as u32]
    };
    Ok(
        json!({"dataWindow":bounds(data),"displayWindow":bounds(display),
        "canvas":canvas,"border":border.unwrap_or([0.,0.,1.,1.]),"render_window":rect,
        "sha256":ba_frames::file_hash(path)?}),
    )
}

#[test]
fn fractional_border_rounds_before_flip() {
    assert_eq!(
        render_window([101, 75], [0.25, 0.1, 0.9, 0.75]).unwrap(),
        [25, 19, 65, 49]
    );
    assert!(render_window([16, 16], [0., 0., 0.01, 1.]).is_err());
}
