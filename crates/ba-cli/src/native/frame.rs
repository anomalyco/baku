//! Static studio renders. Preflight every option before starting a job;
//! publication requires a complete frame from the requested revision.
use super::fallback;
use anyhow::{Context, Result, ensure};
use ba_core::cycles_live::{LiveConfig, LiveFrame, StudioRenderer};
use image::{DynamicImage, ImageFormat, Rgba32FImage, RgbaImage};
use serde_json::{Value, json};
use std::{fs, path::Path, time::Instant};

#[derive(Default)]
pub(super) struct Renderer(StudioRenderer);

impl Renderer {
    pub(super) fn run(
        &mut self,
        binary: &Path,
        blend: &Path,
        cmd: &str,
        p: &Value,
    ) -> Result<Value> {
        let sequence = cmd == "render.sequence";
        for (key, v) in p.as_object().context("expected render parameters")? {
            let supported = match key.as_str() {
                "width" | "height" | "percentage" | "samples" | "device" | "auto_bake" => true,
                "frame" | "path" | "attach" => !sequence,
                "out_dir" | "frame_start" | "frame_end" | "frame_step" | "detail"
                | "chunk_size" => sequence,
                "camera" => v == "Camera",
                "file_format" => v == "OPEN_EXR" || v == "PNG",
                "engine" => v == "CYCLES",
                "preset" => v == "scene",
                "background" | "film_transparent" | "bloom" | "strict_warnings" => v == false,
                _ => false,
            };
            if !supported {
                return Err(fallback(format!("unsupported {cmd} option {key}={v}")));
            }
        }
        let start = Instant::now();
        let number = |k: &str, default: i64| p[k].as_i64().unwrap_or(default);
        let size = |k: &str, d: i64| u32::try_from(number(k, d) * number("percentage", 100) / 100);
        let (w, h) = (size("width", 1920)?, size("height", 1080)?);
        if w > 16384 || h > 16384 || u64::from(w) * u64::from(h) > 16777216 {
            return Err(fallback(
                "requested dimensions exceed the live worker limits",
            ));
        }
        let samples = u32::try_from(number("samples", 16))?;
        let device = match p["device"].as_str() {
            Some("GPU") if cfg!(target_os = "macos") => "METAL",
            Some("GPU") => "OPTIX",
            _ => "CPU",
        };
        let config = LiveConfig::new(binary.to_owned(), w, h, vec![samples]).with_device(device);
        let first = i32::try_from(number(if sequence { "frame_start" } else { "frame" }, 1))?;
        let last = i32::try_from(number(
            "frame_end",
            if sequence { 250 } else { i64::from(first) },
        ))?;
        let step = usize::try_from(number("frame_step", 1))?;
        ensure!(step > 0 && first <= last, "invalid frame range");
        let exr = p["file_format"] == "OPEN_EXR"
            || (p["file_format"].is_null()
                && p["path"]
                    .as_str()
                    .is_some_and(|s| s.to_ascii_lowercase().ends_with(".exr")));
        let dir = Path::new(p["out_dir"].as_str().unwrap_or("."));
        self.0.load(blend, config)?;
        let mut frames = Vec::new();
        for frame in (first..=last).step_by(step) {
            let path = if sequence {
                dir.join(format!("frame_{frame:04}.png"))
            } else if let Some(path) = p["path"].as_str() {
                path.into()
            } else {
                tempfile::Builder::new()
                    .suffix(if exr { ".exr" } else { ".png" })
                    .tempfile()?
                    .into_temp_path()
                    .keep()?
            };
            let image = self.0.next_frame(frame != first)?;
            ensure!(
                (image.width, image.height, image.samples_done) == (w, h, samples),
                "incorrect frame dimensions or sample count"
            );
            let bytes = publish(&path, image, exr)?;
            let mut row = json!({"frame":frame,"path":path,"bytes":bytes,"width":w,"height":h});
            if !sequence {
                row["engine"] = json!("CYCLES");
                row["device"] = json!(device);
                row["samples"] = json!(samples);
                row["file_format"] = json!(if exr { "OPEN_EXR" } else { "PNG" });
                row["render_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
                return Ok(row);
            }
            frames.push(row);
        }
        let mut result = json!({"engine":"CYCLES","device":device,"out_dir":dir,"frames_rendered":frames.len(),
            "samples":samples,"resolution":[w,h],"elapsed_ms":start.elapsed().as_secs_f64()*1000.});
        if p["detail"] == true {
            result["frames"] = json!(frames);
        }
        Ok(result)
    }
}

fn publish(path: &Path, frame: LiveFrame, exr: bool) -> Result<u64> {
    let parent = path.parent().context("missing output directory")?;
    fs::create_dir_all(parent)?;
    let file = tempfile::NamedTempFile::new_in(parent)?;
    let (w, h) = (frame.width, frame.height);
    let (pixels, format) = if exr {
        let linear = frame.linear.into_flattened();
        ensure!(linear.iter().all(|x| x.is_finite()), "nonfinite EXR pixels");
        (
            DynamicImage::ImageRgba32F(
                Rgba32FImage::from_raw(w, h, linear).context("short linear frame")?,
            ),
            ImageFormat::OpenExr,
        )
    } else {
        (
            DynamicImage::ImageRgba8(
                RgbaImage::from_raw(w, h, frame.rgba8).context("short display frame")?,
            ),
            ImageFormat::Png,
        )
    };
    pixels.save_with_format(file.path(), format)?;
    let verified = image::ImageReader::with_format(std::io::BufReader::new(file.reopen()?), format)
        .decode()?;
    ensure!(
        verified.as_bytes() == pixels.as_bytes(),
        "frame verification failed"
    );
    let len = file.as_file().metadata()?.len();
    file.persist(path)?;
    Ok(len)
}
