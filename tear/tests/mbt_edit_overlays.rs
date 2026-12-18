//! Each step compares an evolving project with a fresh realization of the
//! model, including its independently selected take and current file bytes.
use anyhow::Result;
use ba_edit::{Project, Timeline};
use image::{Rgb, RgbImage, Rgba, Rgba32FImage, RgbaImage};
use serde_json::{Value, json};
use std::path::Path;
use tear_pbt::prelude::*;

fn picture(dir: &Path, name: &str, level: u8) -> Result<()> {
    let target = dir.join(name);
    if name.ends_with(".exr") {
        Rgba32FImage::from_pixel(96, 64, Rgba([f32::from(level) / 510., 0., 0., 0.5]))
            .save(target)?;
    } else if name.ends_with(".jpg") {
        RgbImage::from_pixel(96, 64, Rgb([level, 0, 0])).save(target)?;
    } else {
        RgbaImage::from_pixel(96, 64, Rgba([level, 0, 0, 128])).save(target)?;
    }
    Ok(())
}

fn fixture(dir: &Path, ext: &str, alt: bool, layer: Option<&Value>, level: u8) -> Result<Project> {
    picture(dir, "mark.png", level)?;
    picture(dir, "other.webp", 214)?;
    for i in 0..4 {
        picture(dir, &format!("base_{i:02}.{ext}"), i * 61)?;
    }
    let mut t: Timeline = serde_json::from_value(json!({
        "schema":"baku.edit/1","canvas":[96,64],"rate":[24,1],
        "shots":{
            "s":{"pick":if alt {"b"} else {"a"},"takes":{
                "a":{"available":[0,4],"source":{"kind":"raster","path":format!("base_##.{ext}")}},
                "b":{"available":[0,4],"source":{"kind":"raster","path":format!("base_02.{ext}")}}
            }},
            "end":{"pick":"c","takes":{"c":{"available":[0,4],"source":{"kind":"solid","rgb":[0,0,200]}}}}
        },
        "clips":[{"id":"a","shot":"s","at":[0,4]},{"id":"b","shot":"end","at":[4,8]}]
    }))?;
    if let Some(o) = layer {
        t.overlays.push(serde_json::from_value(o.clone())?);
    }
    let p = Project::open(dir)?.with_gpu(false);
    p.init(t)?;
    Ok(p)
}

fn run(format: u8, steps: Vec<u8>) -> Result<()> {
    let ext = ["png", "exr", "webp", "jpg"][usize::from(format)];
    let dir = tempfile::tempdir()?;
    let mut level = 32;
    let mut alt = false;
    let mut layer: Option<Value> = None;
    let p = fixture(dir.path(), ext, alt, None, level)?;
    let mut prev = p.build(None)?;
    for (i, step) in steps.into_iter().enumerate() {
        let mut o = layer
            .clone()
            .unwrap_or_else(|| json!({"id":"mark","at":[0,4],"path":"mark.png"}));
        let op = match step {
            0 if layer.is_some() => {
                layer = None;
                Some(json!({"op":"overlay.remove","id":"mark"}))
            }
            1 => {
                alt = !alt;
                Some(json!({"op":"take.pick","shot":"s","take":if alt {"b"}else{"a"}}))
            }
            2 => {
                level = level.wrapping_add(73);
                picture(dir.path(), "mark.png", level)?;
                None
            }
            _ => {
                match step {
                    3 => o["path"] = json!("other.webp"),
                    4 => o["at"] = json!([2, 7]),
                    5 => o["x"] = json!(-24),
                    6 => o["opacity"] = json!(0.35),
                    7 => o["path"] = json!(format!("base_01.{ext}")),
                    _ => o["path"] = json!("mark.png"),
                }
                layer = Some(o.clone());
                o["op"] = json!("overlay.set");
                Some(o)
            }
        };
        if let Some(op) = op {
            p.apply(
                prev.revision,
                &format!("step{i}"),
                vec![serde_json::from_value(op)?],
            )?;
        }
        let got = p.build(None)?;
        let cold = tempfile::tempdir()?;
        let want = fixture(cold.path(), ext, alt, layer.as_ref(), level)?.build(None)?;
        assert_eq!(
            got.movies[0].sha256, want.movies[0].sha256,
            "{ext} step {i}: {step}"
        );
        assert_eq!(got.sound.aac, want.sound.aac);
        assert!(!got.aac_encoded);
        for (old, new) in prev.movies[0].segments.iter().zip(&got.movies[0].segments) {
            if old.recipe == new.recipe {
                assert!(!new.encoded);
                assert_eq!(old.payload, new.payload);
            }
        }
        prev = got;
    }
    p.verify(None)?;
    Ok(())
}

#[test]
fn dirty_vs_cold() {
    property(
        r#gen::tuple((
            r#gen::u8_range(0..=3),
            r#gen::vec(r#gen::u8_range(0..=8), 4..=10),
        )),
        |_, (ext, steps)| {
            run(ext, steps).unwrap();
        },
    )
    .property_id("M-EDIT-OVERLAY")
    .title("Overlay and take mutations equal a cold picture and audio build")
    .seed(0x0ba5)
    .runs(6)
    .suppress_health_check(HealthCheck::TooSlow)
    .example((0, vec![8, 2, 3, 4, 5, 6, 1, 0]))
    .example((1, vec![7, 1, 3, 0]))
    .example((2, vec![7, 4, 6, 1]))
    .example((3, vec![7, 1, 0, 8]))
    .check();
}
