//! OpenEXR boxes are inclusive, in file coordinates. Blender saves a cropped
//! border as a *local* image. The separate gate rect uses top-left [x, y, width, height].
use super::{NativeEngine, rna_bool, rna_f64};
use anyhow::{Context, Result, ensure};
use exr::prelude::{IntegerBounds, MetaData};
use serde_json::{Value, json};
use std::path::Path;

/// Quantize both edges independently in `f64` so `u32` dimensions above 2^24
/// stay exact, clamping to `[0, dim]` before subtracting. Flip *after*
/// truncation: truncating `(1-y)*height` can move a crop by one pixel.
pub fn render_window([w, h]: [u32; 2], border: [f32; 4]) -> Result<[u32; 4]> {
    let [left, bottom, right, top] = border;
    ensure!(
        border.iter().all(|v| (0.0..=1.0).contains(v)),
        "invalid render border"
    );
    let [x0, x1] = [left, right].map(|u| ((f64::from(u) * f64::from(w)) as u32).min(w));
    let [y0, y1] = [bottom, top].map(|v| ((f64::from(v) * f64::from(h)) as u32).min(h));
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
    let rect = if let Some(b) = border {
        let rect = render_window(canvas, b)?;
        ensure!(
            [rect[2] as usize, rect[3] as usize] == [data.size.x(), data.size.y()],
            "EXR size disagrees with the render border"
        );
        if !crop {
            ensure!(
                [data.position.x(), data.position.y()] == [rect[0] as i32, rect[1] as i32],
                "EXR dataWindow origin disagrees with the uncropped render border"
            );
        }
        rect
    } else {
        [
            data.position.x().max(0) as u32,
            data.position.y().max(0) as u32,
            data.size.x() as u32,
            data.size.y() as u32,
        ]
    };
    Ok(
        json!({"dataWindow":bounds(data),"displayWindow":bounds(display),
        "canvas":canvas,"border":border.unwrap_or([0.,0.,1.,1.]),"render_window":rect,
        "sha256":ba_data_abi::frames::file_hash(path)?}),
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

#[test]
fn large_dimensions_keep_exact_bounds_and_crop_checks_limits() {
    // 16_842_495 (65535 * 257) exceeds 2^24 and rounds up to 16_842_496 in f32.
    assert_eq!(
        render_window([16_842_495, 4], [0.0, 0.0, 1.0, 1.0]).unwrap(),
        [0, 0, 16_842_495, 4]
    );
    assert_eq!(
        render_window([4, 16_842_495], [0.0, 0.0, 1.0, 1.0]).unwrap(),
        [0, 0, 4, 16_842_495]
    );
    assert_eq!(
        render_window([16_842_495, 4], [0.0, 0.25, 0.5, 0.75]).unwrap(),
        [0, 1, 8_421_247, 2]
    );
    assert_eq!(
        render_window([u32::MAX, u32::MAX], [0.0, 0.0, 1.0, 1.0]).unwrap(),
        [0, 0, u32::MAX, u32::MAX]
    );

    let small = || super::RenderOutput {
        width: 4,
        height: 4,
        rgba: vec![42; 4 * 4 * 4],
        depth: vec![1.0; 4 * 4],
        linear: vec![[0.5; 4]; 4 * 4],
        frame: 1,
        revision: 1,
        samples: 1,
        render_ms: 0.0,
        elapsed_ms: 0.0,
        engine: "CYCLES".into(),
        preview_backend: None,
    };
    for bad in [
        [0, 0, 5, 4],
        [0, 0, 4, 5],
        [2, 0, 3, 4],
        [0, 3, 4, 2],
        [u32::MAX, 0, 1, 1],
        [0, u32::MAX, 1, 1],
        [0, 0, 0, 2],
        [0, 0, 2, 0],
    ] {
        assert!(
            super::crop_render_output(small(), bad).is_err(),
            "expected error for window {bad:?}"
        );
    }
    let mut truncated = small();
    truncated.rgba.pop();
    assert!(super::crop_render_output(truncated, [0, 0, 2, 2]).is_err());

    let cropped = super::crop_render_output(small(), [1, 1, 2, 2]).unwrap();
    assert_eq!((cropped.width, cropped.height), (2, 2));
    assert_eq!(cropped.rgba.len(), 2 * 2 * 4);
    assert_eq!(cropped.depth.len(), 4);
    assert_eq!(cropped.linear.len(), 4);
}
