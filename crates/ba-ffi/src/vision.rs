//! Agent inspection is frame-local. Meter grids live only in the camera image.
use super::*;
use ba_imaging::{ContactSheetOptions, RgbTile, compose_contact_sheet_rgb8};
use glam::{Vec2, Vec3};
use image::{Rgb, RgbImage, RgbaImage};
use std::path::Path;

fn tile(img: RgbImage, label: String) -> RgbTile {
    RgbTile {
        width: img.width(),
        height: img.height(),
        rgb: img.into_raw(),
        label: Some(label),
        frame: 0,
        alpha: None,
    }
}
fn sheet(tiles: Vec<RgbTile>, cols: usize, path: &str) -> Result {
    if let Some(parent) = Path::new(path).parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(crate::io_at(parent))?;
    }
    compose_contact_sheet_rgb8(
        tiles,
        &ContactSheetOptions {
            cols,
            border: 5,
            max_pixels: u64::MAX,
            label_plate: [28, 38, 51],
            label_color: [224, 241, 255],
            ..Default::default()
        },
        Path::new(path),
    )
    .map_err(engine)?;
    Ok(())
}

fn label(img: &mut RgbImage, text: &str, left: i32, top: i32, scale: i32) {
    for y in top - 3..top + 7 * scale + 3 {
        for x in left - 3..left + text.len() as i32 * 6 * scale + 2 {
            if let Some(p) = img.get_pixel_mut_checked(x as u32, y as u32) {
                *p = Rgb([23, 37, 50]);
            }
        }
    }
    for (i, ch) in text.chars().enumerate() {
        let Some(bits) = ba_imaging::glyph(ch) else {
            continue;
        };
        for y in 0..7 * scale {
            for x in 0..6 * scale {
                let px = left + i as i32 * 6 * scale + x;
                let py = top + y;
                if let Some(p) = img.get_pixel_mut_checked(px as u32, py as u32) {
                    *p = if x < 5 * scale
                        && bits[(y / scale) as usize] & (1 << (4 - x / scale)) != 0
                    {
                        Rgb([204, 239, 255])
                    } else {
                        Rgb([23, 37, 50])
                    }
                }
            }
        }
    }
}

// A multiple of 1, 2 or 5 eN keeps ticks legible at any scale. Sample the
// actual orthographic view plane, with signed coordinates in reverse views.
fn grid(img: &mut RgbImage, center: Vec3, back: Vec3, span: f32) {
    let (u, v) = spatial::basis(back);
    let (w, h) = img.dimensions();
    let scale = (w.min(h) / 254).max(1) as i32;
    let ppm = w.max(h) as f64 / span as f64;
    let wanted = 46. * f64::from(scale) / ppm;
    let unit = 10f64.powf(wanted.log10().floor());
    let step = [1., 2., 2.5, 5., 10.]
        .into_iter()
        .map(|s| s * unit)
        .find(|s| *s >= wanted)
        .unwrap_or(10. * unit);
    let decimals = (1. - step.log10().floor()).max(0.) as usize;
    let mut labels = Vec::new();
    for (axis, length, cross, horizontal) in [(u, w, h, true), (-v, h, w, false)] {
        let idx = axis.abs().max_position();
        let mid = f64::from(center[idx]);
        let sign = axis[idx].signum() as f64;
        let pitch = step / 5.;
        let first = (mid / pitch).round();
        let r = (f64::from(length) * 0.5 / (ppm * pitch)).ceil() as i64 + 1;
        for i in -r..=r {
            let tick = first + i as f64;
            let value = tick * pitch;
            let pos = (f64::from(length) * 0.5 + (value - mid) * sign * ppm).round() as i32;
            if !(0..length as i32).contains(&pos) {
                continue;
            }
            let major = tick % 5. == 0.;
            for j in 0..cross {
                let (x, y) = if horizontal {
                    (pos as u32, j)
                } else {
                    (j, pos as u32)
                };
                let pixel = img.get_pixel_mut(x, y);
                let amount = if j < if major { 10 } else { 5 } {
                    0.95
                } else if tick == 0. {
                    0.55
                } else if major {
                    0.29
                } else {
                    0.10
                };
                let ink = if tick == 0. {
                    [247., 152., 70.]
                } else if pixel[1] > 145 {
                    [15., 53., 75.]
                } else {
                    [146., 219., 246.]
                };
                for k in 0..3 {
                    pixel[k] = (pixel[k] as f32 * (1. - amount) + ink[k] * amount) as u8;
                }
            }
            if major {
                let text = if value == 0. {
                    "0".to_string()
                } else {
                    let s = format!("{value:.decimals$}");
                    if decimals > 0 {
                        s.trim_end_matches('0').trim_end_matches('.').to_owned()
                    } else {
                        s
                    }
                };
                let width = text.len() as i32 * 6 * scale;
                let (x, y) = if horizontal {
                    (pos - width / 2, 12)
                } else {
                    (12, pos - 3 * scale)
                };
                if x >= 0
                    && x + width < w as i32
                    && y >= 0
                    && y + 7 * scale < h as i32
                    && (horizontal || y > 14 + 7 * scale)
                {
                    labels.push((text, x, y));
                }
            }
        }
    }
    for (text, x, y) in labels {
        label(img, &text, x, y, scale)
    }
}
/// # Safety
/// See baku.h. ids is a list of count mesh IDs, or empty for all visible meshes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_views(
    scene: u64,
    film: *const BaFilm,
    device: *const c_char,
    frame: u32,
    preset: *const c_char,
    ids: *const u32,
    count: usize,
    rulers: u32,
    steps: u32,
    png: *const c_char,
) -> BaStatus {
    boundary(|| unsafe {
        let f = pointer(film.cast_mut())?.read();
        let preview_preset = crate::active_preview_preset();
        let raw_device = if preview_preset.is_some() {
            crate::raw_cstr(device)?
        } else {
            text(device)?
        };
        let preview = match preview_preset {
            Some(p) => Some((p, crate::parse_preview_device(&raw_device)?)),
            None => None,
        };
        let cycles_device = if preview.is_none() {
            Some(worker::normalize_device(&raw_device)?)
        } else {
            None
        };
        let path = path_text(png)?;
        let preset = text(preset)?;
        if rulers > 1 || f.width == 0 || f.height == 0 {
            return Err(invalid("invalid rulers or dimensions"));
        }
        let ids = slice(ids, count)?;
        let dims = Vec2::new(f.width as f32, f.height as f32);
        let views = match preset.as_str() {
            "four_angles" => 4,
            "six_angles" => 6,
            "turntable" if steps > 0 => steps,
            _ => {
                return Err(invalid(
                    "expected four_angles, six_angles or turntable with steps",
                ));
            }
        };
        if engine::is_engine_scene(scene) {
            let targets = ids.to_vec();
            let (frames, glare, transparent) = engine::with_engine(scene, |ctx| {
                let glare = ctx
                    .map
                    .glare
                    .or_else(|| ctx.overlay.doc.as_ref().and_then(|doc| doc.film.glare));
                let transparent = engine::spatial_render::engine_film_transparent(ctx.engine);
                let (frames, _views) = engine::spatial_render::prepare_views_frames(
                    ctx,
                    &preset,
                    f.width,
                    f.height,
                    f.samples,
                    frame,
                    &targets,
                    steps,
                )?;
                Ok((frames, glare, transparent))
            })?;
            let columns = if f.columns == 0 {
                u32::try_from(ba_imaging::auto_cols(frames.len()))
                    .map_err(|_| invalid("view count overflow"))?
            } else {
                f.columns
            };
            return engine::spatial_render::render_frames_to_png_opts(
                frames,
                glare,
                f.width,
                f.height,
                f.samples,
                columns,
                cycles_device.as_deref().unwrap_or(&raw_device),
                false,
                transparent,
                &path,
            );
        }
        let mut tiles = vec![];
        with(&SCENES, scene, |d| {
            let pts = spatial::points(d, ids, frame)?;
            let (lo, hi) = spatial::bounds(&pts);
            let center = (lo + hi) * 0.5;
            let size = (hi - lo).max_element();
            if size <= 0. {
                return Err(invalid("point target"));
            }
            let span = size * dims.max_element()
                / dims.min_element()
                / if rulers == 1 { 0.72 } else { 0.86 };
            let selected: std::collections::HashSet<_> =
                ids.iter().map(|&id| scene::id(3, id as usize)).collect();
            // Use one radius for the entire orbit so the framing doesn't
            // breathe as a long prop rotates through its narrow side.
            let orbit_radius = if preset == "turntable" {
                let mut radius = 0f32;
                for i in 0..views {
                    let az = std::f32::consts::TAU * i as f32 / views as f32;
                    let cam = spatial::fit(&pts, spatial::orbit(az, 0.32), 0.83, 55., dims)?;
                    radius = radius.max(Vec3::from(cam.eye).distance(center));
                }
                Some(radius)
            } else {
                None
            };
            for i in 0..views {
                let (back, title, ortho) = if preset == "turntable" {
                    let az = std::f32::consts::TAU * i as f32 / views as f32;
                    (
                        spatial::orbit(az, 0.32),
                        format!("{:.1} deg", az.to_degrees()),
                        false,
                    )
                } else if preset == "four_angles" && i == 3 {
                    (spatial::orbit(0.69, 0.48), "Three-quarter".into(), false)
                } else {
                    let (dir, name, axes) = [
                        (-Vec3::Y, "Front", "X, Z"),
                        (Vec3::X, "Right", "Y, Z"),
                        (Vec3::Z, "Top", "X, Y"),
                        (Vec3::Y, "Back", "X, Z"),
                        (-Vec3::X, "Left", "Y, Z"),
                        (-Vec3::Z, "Bottom", "X, Y"),
                    ][i as usize];
                    (
                        dir,
                        if rulers == 1 {
                            format!("{name}   ({axes}) m")
                        } else {
                            name.into()
                        },
                        true,
                    )
                };
                let mut camera = spatial::fit(&pts, back, 0.83, 55., dims)?;
                if ortho {
                    camera.eye = (center + back * (size * 2. + 1.)).into();
                } else if let Some(radius) = orbit_radius {
                    camera.eye = (center + back * radius).into();
                }
                let pose = film::aim(camera.eye, camera.target)?;
                let snap = d.export_snapshot_configured(
                    frame,
                    [f.width, f.height, f.samples],
                    Some([0.; 2]),
                    |g| {
                        for (id, e) in &mut g.entities {
                            if g.lights.contains_key(id) {
                                // Keep illumination but exclude visible lamp panels from inspection.
                                e.visibility &= !1;
                            } else if !selected.is_empty()
                                && !selected.contains(id)
                                && *id != g.render.camera
                            {
                                e.visibility = 0;
                            }
                        }
                        let c = g.cameras.get_mut(&g.render.camera).unwrap();
                        g.entities.get_mut(&c.entity).unwrap().transform =
                            scene::affine_from_transform(&pose, "inspection")?;
                        c.lens_mm = camera.lens_mm;
                        c.focus_m = 0.;
                        c.fstop = 0.;
                        camera.clip(c);
                        if ortho {
                            c.projection = 2;
                            c.ortho_scale = span;
                        }
                        Ok(())
                    },
                )?;
                let rgba = if let Some((p, dev)) = preview {
                    let out = crate::render_preview_snapshot(
                        &snap, p, f.width, f.height, dev, false, false,
                    )?;
                    crate::preview_output_to_rgba(out)?
                } else {
                    worker::render_snapshot(
                        snap,
                        f.width,
                        f.height,
                        f.samples,
                        cycles_device.as_deref().expect("cycles device"),
                    )?
                };
                let mut img = image::DynamicImage::ImageRgba8(rgba).into_rgb8();
                if ortho && rulers == 1 {
                    grid(&mut img, center, back, span)
                }
                tiles.push(tile(img, title));
            }
            Ok(())
        })?;
        sheet(tiles, f.columns as usize, &path)
    })
}

#[repr(C)]
pub struct BaImageStats {
    pub width: u32,
    pub height: u32,
    pub mean_luma: f64,
    pub min_luma: f64,
    pub max_luma: f64,
    pub std_luma: f64,
    pub clipped_pct: f64,
    pub is_blank: u32,
}
fn luma(p: &image::Rgba<u8>) -> f64 {
    (0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64) * p[3] as f64
        / (255. * 255.)
}
fn load(path: String) -> Result<RgbaImage> {
    let reader = image::ImageReader::open(&path)
        .and_then(|r| r.with_guessed_format())
        .map_err(engine)?;
    if reader.format() == Some(image::ImageFormat::OpenExr) {
        let decoded = ba_imaging::read_exr_rgba_from_reader(reader.into_inner(), None)
            .map_err(|e| engine(format!("{path}: {e}")))?;
        return Ok(decoded.to_srgb8_rgba());
    }
    Ok(reader.decode().map_err(engine)?.into_rgba8())
}
/// # Safety
/// path is a UTF-8 C string; out points to one BaImageStats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_image_stats(path: *const c_char, out: *mut BaImageStats) -> BaStatus {
    boundary(|| unsafe {
        let out = pointer(out)?;
        let img = load(path_text(path)?)?;
        let (width, height) = img.dimensions();
        let (mut lo, mut hi) = (1f64, 0f64);
        let (mut mean, mut m2, mut clipped) = (0., 0., 0u64);
        let (mut amin, mut amax) = (255, 0);
        for (i, p) in img.pixels().enumerate() {
            let x = luma(p);
            amin = amin.min(p[3]);
            amax = amax.max(p[3]);
            lo = lo.min(x);
            hi = hi.max(x);
            let delta = x - mean;
            mean += delta / (i + 1) as f64;
            m2 += delta * (x - mean);
            clipped += u64::from(x >= 0.995);
        }
        let n = width as f64 * height as f64;
        let std_luma = (m2 / n).sqrt();
        out.write(BaImageStats {
            width,
            height,
            mean_luma: mean,
            min_luma: lo,
            max_luma: hi,
            std_luma,
            clipped_pct: 100. * clipped as f64 / n,
            is_blank: ((hi < 0.002 || std_luma < 1e-5) && amin == amax).into(),
        });
        Ok(())
    })
}

#[repr(C)]
#[derive(Default)]
pub struct BaDiff {
    pub psnr_db: f64,
    pub ssim: f64,
    pub mse: f64,
    pub mean_abs_diff: f64,
    pub max_abs_diff: f64,
    pub changed_pct: f64,
    pub bbox_2d: [u32; 4],
    pub bbox_3d: [f32; 6],
    pub has_2d: u32,
    pub has_3d: u32,
}

// Local luminance SSIM, population moments in non-overlapping 8x8 windows,
// weighted by pixel count so partial edge windows are not over-represented.
fn ssim(a: &RgbaImage, b: &RgbaImage) -> f64 {
    let (w, h) = a.dimensions();
    let mut total = 0.;
    for y in (0..h).step_by(8) {
        for x in (0..w).step_by(8) {
            let (mut u, mut v, mut uu, mut vv, mut uv, mut n) = (0., 0., 0., 0., 0., 0.);
            for j in y..h.min(y.saturating_add(8)) {
                for i in x..w.min(x.saturating_add(8)) {
                    let (p, q) = (luma(&a[(i, j)]), luma(&b[(i, j)]));
                    u += p;
                    v += q;
                    uu += p * p;
                    vv += q * q;
                    uv += p * q;
                    n += 1.;
                }
            }
            u /= n;
            v /= n;
            total += n * (2. * u * v + 0.0001) * (2. * (uv / n - u * v) + 0.0009)
                / ((u * u + v * v + 0.0001) * (uu / n - u * u + vv / n - v * v + 0.0009));
        }
    }
    (total / (w as f64 * h as f64)).clamp(-1., 1.)
}

fn compare(a: RgbaImage, b: RgbaImage, path: &str, visual: bool) -> Result<BaDiff> {
    if a.dimensions() != b.dimensions() {
        return Err(invalid("image dimensions differ"));
    }
    let (w, h) = a.dimensions();
    let mut diff = BaDiff {
        ssim: ssim(&a, &b),
        ..Default::default()
    };
    let mut bounds = [w, h, 0, 0];
    let (mut abs, mut square, mut changed) = (0u64, 0u64, 0u64);
    let mut heat = RgbImage::new(w, h);
    let channels = if a
        .pixels()
        .zip(b.pixels())
        .any(|(p, q)| p[3] != 255 || q[3] != 255)
    {
        4
    } else {
        3
    };
    for ((x, y, p), q) in a.enumerate_pixels().zip(b.pixels()) {
        let mut delta = 0;
        for k in 0..channels {
            let d = p[k].abs_diff(q[k]);
            delta = delta.max(d);
            abs += d as u64;
            square += u64::from(d).pow(2);
        }
        if delta > 0 {
            changed += 1;
            bounds = [
                bounds[0].min(x),
                bounds[1].min(y),
                bounds[2].max(x),
                bounds[3].max(y),
            ];
        }
        diff.max_abs_diff = diff.max_abs_diff.max(delta as f64 / 255.);
        let t = (delta as f32 / 255.).sqrt();
        heat[(x, y)] = Rgb([
            (12. + 450. * t) as u8,
            (18. + (t - 0.37).max(0.) * 370.) as u8,
            (32. + 110. * (1. - (t * 3. - 1.).abs()).max(0.)) as u8,
        ]);
    }
    let pixels = w as f64 * h as f64;
    let n = pixels * channels as f64;
    diff.mse = square as f64 / (n * 255. * 255.);
    diff.psnr_db = -10. * diff.mse.log10();
    diff.mean_abs_diff = abs as f64 / (n * 255.);
    diff.changed_pct = 100. * changed as f64 / pixels;
    if changed == 0 {
        diff.ssim = 1.;
    }
    if changed > 0 {
        diff.has_2d = 1;
        diff.bbox_2d = bounds;
    }
    if visual {
        sheet(
            vec![
                tile(
                    image::DynamicImage::ImageRgba8(a).into_rgb8(),
                    "Before".into(),
                ),
                tile(
                    image::DynamicImage::ImageRgba8(b).into_rgb8(),
                    "After".into(),
                ),
                tile(heat, format!("Delta   {:.2}% changed", diff.changed_pct)),
            ],
            3,
            path,
        )?;
    } else {
        if let Some(parent) = Path::new(path).parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(crate::io_at(parent))?;
        }
        heat.save_with_format(path, image::ImageFormat::Png)
            .map_err(engine)?;
    }
    Ok(diff)
}

macro_rules! image_diff {
    ($name:ident,$visual:expr) => {
        /// # Safety
        /// All paths are UTF-8 C strings; out points to one BaDiff.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            before: *const c_char,
            after: *const c_char,
            png: *const c_char,
            out: *mut BaDiff,
        ) -> BaStatus {
            boundary(|| unsafe {
                pointer(out)?.write(compare(
                    load(path_text(before)?)?,
                    load(path_text(after)?)?,
                    &path_text(png)?,
                    $visual,
                )?);
                Ok(())
            })
        }
    };
}
image_diff!(ba_image_diff, false);
image_diff!(ba_visual_diff, true);

type Triangle = [[u32; 3]; 3];
// Count triangles from the exact snapshot supplied to Cycles. A multiset
// cancels unchanged geometry even across object/index reordering and seams.
fn collect_triangles(
    g: &ba_data_abi::scene_graph::Scene,
    triangles: &mut HashMap<Triangle, i64>,
    sign: i64,
) {
    for entity in g.entities.values() {
        let Some(mesh) = g.meshes.get(&entity.geometry) else {
            continue;
        };
        let rows = entity.transform.as_chunks::<4>().0;
        let vertices: Vec<_> = mesh
            .positions
            .iter()
            .map(|&p| {
                let p = Vec3::from(p).extend(1.);
                std::array::from_fn(|i| (p.dot(rows[i].into()) + 0.).to_bits())
            })
            .collect();
        for tri in &mesh.indices {
            let mut key = tri.map(|v| vertices[v as usize]);
            key.sort_unstable();
            *triangles.entry(key).or_default() += sign;
        }
    }
}

fn snapshot(
    scene: u64,
    frame: u32,
    cfg: BaFilm,
    device: &str,
    triangles: &mut HashMap<Triangle, i64>,
    sign: i64,
) -> Result<RgbaImage> {
    let interval = cfg.interval()?;
    if engine::is_engine_scene(scene) {
        let (snapshot, preview_out) = engine::with_engine(scene, |ctx| {
            let snapshot = engine::spatial_render::snapshot_at_frame(ctx, frame)?;
            let preview_out = match crate::active_preview_preset() {
                Some(preset) => {
                    let dev = crate::parse_preview_device(device)?;
                    Some(ctx.render_preview_at_frame(
                        Some(frame),
                        preset,
                        cfg.width,
                        cfg.height,
                        dev,
                        false,
                        false,
                    )?)
                }
                None => None,
            };
            Ok((snapshot, preview_out))
        })?;
        let graph = ba_core::scene::rebuild(&snapshot).map_err(engine)?;
        collect_triangles(&graph, triangles, sign);
        if let Some(out) = preview_out {
            return crate::preview_output_to_rgba(out);
        }
        return worker::render_snapshot(
            (*snapshot).clone(),
            cfg.width,
            cfg.height,
            cfg.samples,
            device,
        );
    }
    let preview = crate::active_preview_preset();
    let use_warm = preview.is_none() && !worker::has_live_hook();
    let (snap, warm) = with(&SCENES, scene, |d| {
        let snap = d.export_snapshot_configured(
            frame,
            [cfg.width, cfg.height, cfg.samples],
            interval,
            |g| {
                collect_triangles(&*g, triangles, sign);
                Ok(())
            },
        )?;
        Ok((snap, if use_warm { d.warm.0.take() } else { None }))
    })?;
    if let Some(preset) = preview {
        let dev = crate::parse_preview_device(device)?;
        let out = crate::render_preview_snapshot(
            &snap, preset, cfg.width, cfg.height, dev, false, false,
        )?;
        return crate::preview_output_to_rgba(out);
    }
    if !use_warm {
        return worker::render_snapshot(snap, cfg.width, cfg.height, cfg.samples, device);
    }
    // Match ba_scene_render_ex: standalone scenes use their persistent warm
    // Cycles worker so visual_diff_scenes measures the same frames s.render wrote.
    let mut warm = warm.unwrap_or_else(worker::WarmCycles::new);
    let rendered = warm.render(
        std::sync::Arc::new(snap),
        cfg.width,
        cfg.height,
        cfg.samples,
        device,
        false,
    );
    let _ = with(&SCENES, scene, |d| {
        d.warm.0 = Some(warm);
        Ok(())
    });
    let frame = rendered?;
    image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba8)
        .ok_or_else(|| engine("malformed RGBA8 framebuffer from warm Cycles worker"))
}

/// # Safety
/// See baku.h. Scene handles may be the same for a frame comparison.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_visual_diff_scenes(
    before: u64,
    frame_a: u32,
    after: u64,
    frame_b: u32,
    film: *const BaFilm,
    device: *const c_char,
    png: *const c_char,
    out: *mut BaDiff,
) -> BaStatus {
    boundary(|| unsafe {
        let out = pointer(out)?;
        let f = pointer(film.cast_mut())?.read();
        let device = if crate::active_preview_preset().is_some() {
            let raw = crate::raw_cstr(device)?;
            let _ = crate::parse_preview_device(&raw)?;
            raw
        } else {
            worker::normalize_device(&text(device)?)?
        };
        let mut geometry = HashMap::new();
        let a = snapshot(before, frame_a, f, &device, &mut geometry, 1)?;
        let b = snapshot(after, frame_b, f, &device, &mut geometry, -1)?;
        let mut diff = compare(a, b, &path_text(png)?, true)?;
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for (face, n) in geometry {
            if n != 0 {
                for p in face {
                    let p = Vec3::from(p.map(f32::from_bits));
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
                diff.has_3d = 1;
            }
        }
        if diff.has_3d == 1 {
            diff.bbox_3d = [lo.x, lo.y, lo.z, hi.x, hi.y, hi.z];
        }
        out.write(diff);
        Ok(())
    })
}
