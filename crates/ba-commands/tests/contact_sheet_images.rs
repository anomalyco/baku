//! render.contact_sheet with images tiles PNG/JPEG files already on disk: no render, so it
//! runs in a GPU-free session. The images are made here.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use image::{Rgb, RgbImage};
use serde_json::{Value, json};
use std::path::Path;

const BORDER: u32 = 2;

/// Colour of frame f: red, green and blue in turn.
fn colour(frame: i32) -> [u8; 3] {
    match frame % 3 {
        0 => [220, 0, 0],
        1 => [0, 220, 0],
        _ => [0, 0, 220],
    }
}

/// Dominant channel at the centre of tile i of a sheet with tiles w x h in rows of cols
/// (labels off).
fn tile_channel(sheet: &Path, i: u32, cols: u32, w: u32, h: u32) -> usize {
    let img = image::open(sheet).unwrap().to_rgb8();
    let (col, row) = (i % cols, i / cols);
    let px = img
        .get_pixel(
            BORDER + col * (w + BORDER) + w / 2,
            BORDER + row * (h + BORDER) + h / 2,
        )
        .0;
    (0..3).max_by_key(|c| px[*c]).unwrap()
}

fn channel(frame: i32) -> usize {
    let c = colour(frame);
    (0..3).max_by_key(|i| c[*i]).unwrap()
}

/// One Blender per process, so every case shares one test.
#[test]
fn sheets_from_images_on_disk() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-r2-sheet-images");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        ..BaConfig::default()
    };
    // These tests check the sheet's full report.
    let mut call = |cmd: &str, mut params: Value| -> Result<Value, CommandError> {
        if cmd == "render.contact_sheet" && params.get("detail").is_none() {
            params["detail"] = json!(true);
        }
        let out = handlers.dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)?;
        let errors = ba_spec::validate_params(&out, &specs.get(cmd).unwrap().result_schema);
        assert!(
            errors.is_empty(),
            "{cmd} result vs schema: {errors:?}\n{out}"
        );
        Ok(out)
    };
    macro_rules! ok {
        ($cmd:expr, $params:expr) => {
            call($cmd, $params).unwrap_or_else(|e| panic!("{} failed: {e:?}", $cmd))
        };
    }
    let dir = std::env::temp_dir().join(format!("ba_r2_sheet_images_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let frames_dir = dir.join("frames");
    std::fs::create_dir_all(&frames_dir).unwrap();
    // Frames 1..12 at 64x36, written out of order, plus files a pattern must skip.
    for frame in (1..=12).rev() {
        RgbImage::from_pixel(64, 36, Rgb(colour(frame)))
            .save(frames_dir.join(format!("frame_{frame:04}.png")))
            .unwrap();
    }
    RgbImage::from_pixel(8, 8, Rgb([255, 255, 255]))
        .save(frames_dir.join("notes.png"))
        .unwrap();
    std::fs::write(frames_dir.join("frame_0099.txt"), "not an image").unwrap();
    let sheet = dir.join("sheet.png");

    ok!("session.reset", json!({}));

    // A directory: every numbered image, ordered by frame; tiles follow the image aspect.
    let out = ok!(
        "render.contact_sheet",
        json!({"images": frames_dir, "path": sheet, "tile_width": 32, "label_position": "none"})
    );
    assert_eq!(out["frames"], json!((1..=12).collect::<Vec<_>>()), "{out}");
    assert_eq!(
        (out["tile_width"].as_u64(), out["tile_height"].as_u64()),
        (Some(32), Some(18))
    );
    assert_eq!(out["cols"], 4);
    assert_eq!(out["labels"][0], "F001");
    assert!(
        out.get("gpu_slot").is_none() && out.get("preset").is_none(),
        "{out}"
    );
    for i in 0..12 {
        assert_eq!(
            tile_channel(&sheet, i, 4, 32, 18),
            channel(i as i32 + 1),
            "tile {i}"
        );
    }
    // cells.json next to the sheet: one cell per tile, in grid order, each rectangle on its
    // tile (its centre has the tile's colour), with the frame and label of that tile.
    let cells_path = out["cells"].as_str().expect("cells path");
    let cells: Value = serde_json::from_slice(&std::fs::read(cells_path).unwrap()).unwrap();
    let cells = cells["cells"].as_array().unwrap();
    assert_eq!(cells.len(), 12);
    let img = image::open(&sheet).unwrap().to_rgb8();
    for (i, cell) in cells.iter().enumerate() {
        assert_eq!(cell["index"], i, "{cell}");
        assert_eq!(
            (cell["row"].as_u64(), cell["col"].as_u64()),
            (Some(i as u64 / 4), Some(i as u64 % 4))
        );
        assert_eq!(cell["frame"], i + 1, "{cell}");
        assert_eq!(cell["label"], out["labels"][i], "{cell}");
        let r: Vec<u32> = serde_json::from_value(cell["rect"].clone()).unwrap();
        assert_eq!((r[2], r[3]), (32, 18), "{cell}");
        let px = img.get_pixel(r[0] + r[2] / 2, r[1] + r[3] / 2).0;
        assert_eq!(
            (0..3).max_by_key(|c| px[*c]).unwrap(),
            channel(i as i32 + 1),
            "{cell}"
        );
        // The tiles are single colours: lit, but without variance, so blank.
        assert!(cell["mean_luma"].as_f64().unwrap() > 0.0, "{cell}");
        assert_eq!(cell["blank"], true, "{cell}");
    }

    // Per-cell luma: a white frame is all clipped (luma >= 250/255), a black one all near
    // black (<= 5/255), a mid-grey one neither.
    let luma_dir = dir.join("luma");
    std::fs::create_dir_all(&luma_dir).unwrap();
    for (frame, v) in [(1, 255u8), (2, 0), (3, 128)] {
        RgbImage::from_pixel(32, 18, Rgb([v, v, v]))
            .save(luma_dir.join(format!("l_{frame:04}.png")))
            .unwrap();
    }
    let out = ok!(
        "render.contact_sheet",
        json!({"images": luma_dir, "path": dir.join("luma.png"), "label_position": "none"})
    );
    let cells: Value =
        serde_json::from_slice(&std::fs::read(out["cells"].as_str().unwrap()).unwrap()).unwrap();
    let share = |i: usize, key: &str| cells["cells"][i][key].as_f64().unwrap();
    assert!(
        share(0, "clipped") > 0.99 && share(0, "near_black") < 0.01,
        "{cells}"
    );
    assert!(
        share(1, "near_black") > 0.99 && share(1, "clipped") < 0.01,
        "{cells}"
    );
    assert!(
        share(2, "clipped") < 0.01 && share(2, "near_black") < 0.01,
        "{cells}"
    );
    assert!(
        (share(2, "mean_luma") - 128.0 / 255.0).abs() < 0.01,
        "{cells}"
    );

    // A pattern with count: evenly sampled within frame_start..frame_end.
    let out = ok!(
        "render.contact_sheet",
        json!({"images": frames_dir.join("frame_*.png"), "count": 3, "frame_start": 3, "frame_end": 11,
               "path": sheet, "tile_width": 32, "tile_height": 18})
    );
    assert_eq!(out["frames"], json!([3, 7, 11]), "{out}");

    // render.sequence frames rows pass as-is; frames picks among them in its own order.
    let rows: Vec<Value> = [2, 5, 9]
        .iter()
        .map(|f| json!({"frame": f, "path": frames_dir.join(format!("frame_{f:04}.png")), "mean_luma": 0.2}))
        .collect();
    let out = ok!(
        "render.contact_sheet",
        json!({"images": rows, "frames": [9, 2], "path": sheet, "tile_width": 32, "tile_height": 18,
               "label_position": "none", "cols": 2})
    );
    assert_eq!(out["frames"], json!([9, 2]));
    assert_eq!(tile_channel(&sheet, 0, 2, 32, 18), channel(9));
    assert_eq!(tile_channel(&sheet, 1, 2, 32, 18), channel(2));
    assert!(
        out["images"][0]
            .as_str()
            .unwrap()
            .ends_with("frame_0009.png")
    );

    // A larger tile scales up; labels and a title work as when rendering.
    let out = ok!(
        "render.contact_sheet",
        json!({"images": [frames_dir.join("frame_0001.png"), frames_dir.join("frame_0002.png")],
               "labels": ["one", ""], "title": "From disk", "path": sheet, "tile_width": 128, "tile_height": 72})
    );
    assert_eq!(out["labels"], json!(["one", "F002"]));
    assert_eq!(out["title"], "From disk");

    // Markers label tiles; camera-bound markers make shots, each showing its nearest image.
    ok!(
        "script.run",
        json!({"code": r#"
const sc = C.scene;
sc.frame_start = 1;
sc.frame_end = 12;
for (const n of ["A", "B"]) sc.collection.objects.link(D.objects.new("Cam" + n, D.cameras.new("Cam" + n)));
sc.timeline_markers.new("open", {frame: 1}).camera = D.objects.get("CamA");
sc.timeline_markers.new("close", {frame: 7}).camera = D.objects.get("CamB");
"#})
    );
    let out = ok!(
        "render.contact_sheet",
        json!({"images": frames_dir, "frames": [1, 6, 7], "labels_from_markers": true, "path": sheet})
    );
    assert_eq!(out["labels"], json!(["open", "open", "close"]));
    let out = ok!(
        "render.contact_sheet",
        json!({"images": frames_dir, "shots": true, "path": sheet})
    );
    // Shot middles: 1..6 -> 4, 7..12 -> 10.
    assert_eq!(out["frames"], json!([4, 10]), "{out}");
    assert_eq!(out["labels"], json!(["open / CamA", "close / CamB"]));
    let cells_text = std::fs::read_to_string(out["cells"].as_str().unwrap()).unwrap();
    let cells_json: Value = serde_json::from_str(&cells_text).unwrap();
    assert_eq!(
        cells_json["cells"][0]["shot"],
        json!("open"),
        "{cells_json}"
    );
    assert_eq!(
        cells_json["cells"][0]["camera"],
        json!("CamA"),
        "{cells_json}"
    );
    assert!(cells_json["cells"][0].get("time").is_some(), "{cells_json}");
    assert_eq!(
        cells_json["cells"][1]["shot"],
        json!("close"),
        "{cells_json}"
    );
    assert_eq!(
        cells_json["cells"][1]["camera"],
        json!("CamB"),
        "{cells_json}"
    );

    // Non-image dot suffix path (e.g. shot.v1) writes PNG and computes stats cleanly.
    let dot_sheet = dir.join("shot.v1");
    let dot_out = ok!(
        "render.contact_sheet",
        json!({"images": [frames_dir.join("frame_0002.png")], "path": dot_sheet})
    );
    assert_eq!(dot_out["path"], json!(dot_sheet));
    assert!(dot_sheet.is_file());
    // A shot without images is reported, not invented.
    let out = ok!(
        "render.contact_sheet",
        json!({"images": [frames_dir.join("frame_0002.png")], "shots": true, "path": sheet})
    );
    assert_eq!(out["frames"], json!([2]));
    assert!(
        out["warnings"][0].as_str().unwrap().contains("close"),
        "{out}"
    );

    // Per-tile labels on the images path, in grid order, and one spelling for them: a label
    // on an images row is refused rather than ignored.
    let labelled = ok!(
        "render.contact_sheet",
        json!({"images": frames_dir, "frames": [1, 2, 3], "cols": 3, "path": sheet,
               "labels": ["alpha", "beta", "gamma"], "tile_width": 32})
    );
    assert_eq!(
        labelled["labels"],
        json!(["alpha", "beta", "gamma"]),
        "{labelled}"
    );
    let cells_path = labelled["cells"].as_str().expect("cells path");
    let cells: Value = serde_json::from_slice(&std::fs::read(cells_path).unwrap()).unwrap();
    for (i, want) in ["alpha", "beta", "gamma"].iter().enumerate() {
        assert_eq!(cells["cells"][i]["label"], json!(want), "tile {i}");
    }

    // Tiles nobody sized fit the look budget, with the image aspect kept and the reported
    // size the file's own.
    let fitted = ok!(
        "render.contact_sheet",
        json!({"images": frames_dir, "cols": 1, "path": sheet, "label_position": "none"})
    );
    let (w, h) = (
        fitted["width"].as_u64().unwrap(),
        fitted["height"].as_u64().unwrap(),
    );
    assert!(w <= 1536 && h <= 1300, "{fitted}");
    let (fw, fh) = image::image_dimensions(&sheet).unwrap();
    assert_eq!(
        (fw as u64, fh as u64),
        (w, h),
        "reported size is the file's"
    );
    let (tw, th) = (
        fitted["tile_width"].as_u64().unwrap(),
        fitted["tile_height"].as_u64().unwrap(),
    );
    assert!(
        (tw as f64 / th as f64 - 64.0 / 36.0).abs() < 0.1,
        "aspect kept: {tw}x{th}"
    );
    // 12 rows of one tile: the tiles came from the grid and the budget, not a fixed size.
    assert_eq!(fitted["rows"], 12, "{fitted}");

    // A size the caller asked for is used exactly, over the budget included.
    let exact = ok!(
        "render.contact_sheet",
        json!({"images": frames_dir, "cols": 1, "path": sheet, "tile_width": 900,
               "label_position": "none"})
    );
    assert_eq!(exact["tile_width"], 900, "{exact}");
    assert!(exact["height"].as_u64().unwrap() > 1300, "{exact}");

    // Small images are never upscaled to fill the budget.
    let small = ok!(
        "render.contact_sheet",
        json!({"images": frames_dir, "frames": [1, 2], "cols": 2, "path": sheet,
               "label_position": "none"})
    );
    assert_eq!(small["tile_width"], 320, "{small}");
    // Plain images, whose names carry no frame number (target.png beside a render), tile side
    // by side in the order given, labelled with their file names; they get no frame.
    let target = dir.join("target.png");
    RgbImage::from_pixel(64, 36, Rgb(colour(3)))
        .save(&target)
        .unwrap();
    let render = dir.join("render.png");
    RgbImage::from_pixel(64, 36, Rgb(colour(9)))
        .save(&render)
        .unwrap();
    let out = ok!(
        "render.contact_sheet",
        json!({"images": [target, render], "path": sheet, "tile_width": 32, "tile_height": 18,
               "cols": 2, "label_position": "none"})
    );
    assert_eq!(out["frames"], json!([null, null]), "{out}");
    assert_eq!(out["labels"], json!(["target.png", "render.png"]), "{out}");
    assert_eq!(tile_channel(&sheet, 0, 2, 32, 18), channel(3));
    assert_eq!(tile_channel(&sheet, 1, 2, 32, 18), channel(9));
    let cells: Value =
        serde_json::from_slice(&std::fs::read(out["cells"].as_str().unwrap()).unwrap()).unwrap();
    assert_eq!(cells["cells"][0]["frame"], Value::Null, "{cells}");
    assert!(cells["cells"][0].get("time").is_none(), "{cells}");
    // One plain file, and plain and numbered images mixed; count samples in the order given.
    let out = ok!(
        "render.contact_sheet",
        json!({"images": target, "path": sheet})
    );
    assert_eq!(out["frames"], json!([null]), "{out}");
    let out = ok!(
        "render.contact_sheet",
        json!({"images": [target, frames_dir.join("frame_0002.png"), render], "count": 2,
               "path": sheet})
    );
    assert_eq!(out["frames"], json!([null, null]), "{out}");
    assert_eq!(out["labels"], json!(["target.png", "render.png"]), "{out}");
    let out = ok!(
        "render.contact_sheet",
        json!({"images": [target, frames_dir.join("frame_0002.png")], "labels": ["", "mine"],
               "path": sheet})
    );
    assert_eq!(out["frames"], json!([null, 2]), "{out}");
    assert_eq!(out["labels"], json!(["target.png", "mine"]), "{out}");
    // Errors.
    let mut err = |params: Value| call("render.contact_sheet", params).unwrap_err();
    let e = err(json!({"images": frames_dir, "preset": "workbench"}));
    assert_eq!(e.code, ErrorCode::ValidationError, "{e:?}");
    assert!(e.message.contains("preset"), "{e:?}");
    let e = err(json!({"images": [dir.join("missing_0001.png")]}));
    assert_eq!(e.code, ErrorCode::NotFound, "{e:?}");
    // Picking or labelling by frame needs a frame on every image it looks at.
    for by in [
        json!({"frame_start": 1}),
        json!({"frames": [1]}),
        json!({"labels_from_markers": true}),
        json!({"shots": true}),
    ] {
        let mut params =
            json!({"images": [frames_dir.join("frame_0001.png"), frames_dir.join("notes.png")]});
        params
            .as_object_mut()
            .unwrap()
            .extend(by.as_object().unwrap().clone());
        let e = err(params);
        assert_eq!(e.code, ErrorCode::ValidationError, "{e:?}");
        assert!(
            e.message.contains("images[1]") && e.message.contains("notes.png"),
            "{e:?}"
        );
    }
    let e = err(json!({"images": frames_dir, "frames": [1, 40]}));
    assert!(e.message.contains("[40]"), "{e:?}");
    let e = err(json!({"images": dir.join("frames/*.exr")}));
    assert_eq!(e.code, ErrorCode::ValidationError, "{e:?}");

    // The images row form that carries a label is refused, naming the one spelling.
    let e = err(json!({"images": [{"path": frames_dir.join("frame_0001.png"), "label": "x"}]}));
    assert_eq!(e.code, ErrorCode::ValidationError, "{e:?}");
    assert!(e.message.contains("label is not read"), "{e:?}");
    assert!(
        e.fix_hint.unwrap_or_default().contains("labels"),
        "names the one spelling"
    );
    // A label list of the wrong length errors instead of truncating.
    let e = err(json!({"images": frames_dir, "frames": [1, 2], "labels": ["only-one"]}));
    assert_eq!(e.code, ErrorCode::ValidationError, "{e:?}");
    assert!(e.message.contains("1 entries"), "{e:?}");
    let _ = std::fs::remove_dir_all(&dir);
}
