//! One-shot, frame-local Cycles jobs, OCIO color management, HDR glare/bloom,
//! multilayer EXR/AOVs, and GPU selected-to-active / tangent-normal baking.
use super::*;
use ba_core::blend_bridge::{CurveHandle, ViewCurvePoint, ViewCurves};
use ba_core::engine_abi::gpu_hook::bake::{Corner as BakeCorner, Format as BakeFormat, Map as BakeMap, Settings as BakeSettings, Triangle as BakeTriangle};
use ba_scene_graph::{MaterialGraph, shader::Value};
use glam::{Mat4, Vec3};
use std::path::{Path, PathBuf};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaColorConfig {
    pub view_transform: *const c_char,
    pub look: *const c_char,
    pub exposure: f32,
    pub gamma: f32,
}

/// See `BaCurvePoint` in baku.h.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BaCurvePoint {
    pub x: f32,
    pub y: f32,
    pub handle: u32,
}

/// See `BaViewCurves` in baku.h.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaViewCurves {
    pub struct_size: u32,
    pub tone: u32,
    pub extend: u32,
    pub counts: [u32; 4],
    pub black_level: [f32; 3],
    pub white_level: [f32; 3],
}

pub const BA_TONE_STANDARD: u32 = 0;
pub const BA_TONE_FILMLIKE: u32 = 1;
pub const BA_CURVE_EXTRAPOLATED: u32 = 0;
pub const BA_CURVE_HORIZONTAL: u32 = 1;
pub const BA_CURVE_AUTO: u32 = 0;
pub const BA_CURVE_AUTO_CLAMPED: u32 = 1;
pub const BA_CURVE_VECTOR: u32 = 2;

fn view_curves(c: &BaViewCurves, points: &[BaCurvePoint]) -> Result<ViewCurves> {
    if c.struct_size as usize != size_of::<BaViewCurves>() {
        return Err(invalid("BaViewCurves has another size: set struct_size, or build with the newer baku.h"));
    }
    if c.tone > BA_TONE_FILMLIKE {
        return Err(invalid("unknown tone of the view curves: it is STANDARD (0) or FILMLIKE (1)"));
    }
    if c.extend > BA_CURVE_HORIZONTAL {
        return Err(invalid("unknown extend of the view curves: it is EXTRAPOLATED (0) or HORIZONTAL (1)"));
    }
    let counted: usize = c.counts.iter().map(|&n| n as usize).sum();
    if counted != points.len() {
        let given = points.len();
        return Err(invalid(&format!("the counts of the curves add up to {counted}, but {given} points are given")));
    }
    let mut rest = points.iter();
    let mut curves = [const { Vec::new() }; 4];
    for (curve, &count) in curves.iter_mut().zip(&c.counts) {
        for p in rest.by_ref().take(count as usize) {
            let handle = match p.handle {
                BA_CURVE_AUTO => CurveHandle::Auto,
                BA_CURVE_AUTO_CLAMPED => CurveHandle::AutoClamped,
                BA_CURVE_VECTOR => CurveHandle::Vector,
                _ => {
                    return Err(invalid(&format!(
                        "unknown handle of the curve point at x {}: it is AUTO (0), AUTO_CLAMPED (1) or VECTOR (2)",
                        p.x
                    )));
                }
            };
            curve.push(ViewCurvePoint { x: p.x, y: p.y, handle });
        }
    }
    let curves = ViewCurves {
        film_like: c.tone == BA_TONE_FILMLIKE,
        extrapolate: c.extend == BA_CURVE_EXTRAPOLATED,
        curves,
        black_level: c.black_level,
        white_level: c.white_level,
    };
    curves.bake().map_err(|e| invalid(&e))?;
    Ok(curves)
}

/// The snapshot writer knows no view: give its file the curves, and the view they belong to.
pub(super) fn restore_view(
    bytes: &[u8],
    view: Option<&ColorSettings>,
    curves: &ViewCurves,
) -> Result<Vec<u8>> {
    let shim = engine::shim_err;
    let mut file = ba_core::dom::NativeEngine::from_bytes(bytes).map_err(shim)?;
    let scene = file.active_scene().map_err(shim)?;
    if let Some(view) = view {
        engine::spatial_render::write_view(&mut file, scene, view).map_err(shim)?;
    }
    file.set_view_curves(scene, Some(curves)).map_err(shim)?;
    Ok(file.exact_save().to_vec())
}

/// # Safety
/// curves is null or readable; points is readable for count, or null if that is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_set_view_curves(
    scene: u64,
    curves: *const BaViewCurves,
    points: *const BaCurvePoint,
    count: usize,
) -> BaStatus {
    boundary(|| {
        let curves = if curves.is_null() {
            None
        } else {
            let points = unsafe { slice(points, count)? };
            Some(view_curves(&unsafe { pointer(curves.cast_mut())?.read() }, points)?)
        };
        if engine::is_engine_scene(scene) {
            return engine::with_engine(scene, |ctx| {
                let active = ctx.engine.active_scene().map_err(engine::shim_err)?;
                let set = ctx.engine.set_view_curves(active, curves.as_ref());
                set.map_err(engine::shim_err)?;
                ctx.mark_edited();
                Ok(())
            });
        }
        with(&SCENES, scene, |d| {
            d.film.view_curves = curves;
            d.edited = true;
            Ok(())
        })
    })
}

/// See `BaRenderSettings` in baku.h.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BaRenderSettings {
    pub struct_size: u32,
    pub max_bounces: u32,
    pub diffuse_bounces: u32,
    pub glossy_bounces: u32,
    pub transmission_bounces: u32,
    pub transparent_max_bounces: u32,
    pub clamp_direct: f32,
    pub clamp_indirect: f32,
    pub adaptive_threshold: f32,
    pub denoise_prefilter: u32,
}

pub const BA_PREFILTER_NONE: u32 = 1;
pub const BA_PREFILTER_FAST: u32 = 2;
pub const BA_PREFILTER_ACCURATE: u32 = 3;

/// Refuse another layout before touching more than its first field.
fn render_settings_of(
    scene: u64,
    settings: *const BaRenderSettings,
) -> Result<std::ptr::NonNull<BaRenderSettings>> {
    if !engine::is_engine_scene(scene) {
        return Err(invalid(
            "render settings need an engine-backed scene: use `ba run` or ba_scene_open_native",
        ));
    }
    let settings = pointer(settings.cast_mut())?;
    // SAFETY: every version of the struct starts with its size.
    let size = unsafe { (&raw const (*settings.as_ptr()).struct_size).read() };
    if size as usize != size_of::<BaRenderSettings>() {
        return Err(invalid("BaRenderSettings has an unknown size"));
    }
    Ok(settings)
}

/// # Safety
/// settings points to a writable `BaRenderSettings` whose struct_size is set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_get_render_settings(
    scene: u64,
    settings: *mut BaRenderSettings,
) -> BaStatus {
    boundary(|| {
        let settings = render_settings_of(scene, settings)?;
        let value = engine::with_engine(scene, engine::spatial_render::render_settings)?;
        unsafe { settings.write(value) };
        Ok(())
    })
}

/// # Safety
/// settings points to a readable `BaRenderSettings` whose struct_size is set.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_set_render_settings(
    scene: u64,
    settings: *const BaRenderSettings,
) -> BaStatus {
    // Settings are put back after a failed render, whose reason must survive that.
    let reason = crate::host::last_error_string();
    let status = boundary(|| {
        let settings = unsafe { render_settings_of(scene, settings)?.read() };
        engine::with_engine(scene, |ctx| {
            engine::spatial_render::set_render_settings(ctx, &settings)
        })
    });
    if status == BaStatus::Ok && !reason.is_empty() {
        crate::set_thread_error(&reason);
    }
    status
}

#[derive(Clone)]
pub(super) struct ColorSettings {
    pub view_transform: String,
    pub look: String,
    pub exposure: f32,
    pub gamma: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaGlareConfig {
    pub enabled: u32,
    pub threshold: f32,
    pub mix: f32,
    pub size: u32,
    pub intensity: f32,
    pub tint: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaBakeConfig {
    pub target_id: u32,
    pub high_id: u32,
    pub cage_id: u32,
    pub resolution: u32,
    pub map_kind: u32,
    pub directx: u32,
    pub aa: u32,
    pub ao_samples: u32,
    pub ao_distance: f32,
    pub cage_extrusion: f32,
    pub max_ray_distance: f32,
    pub margin_px: u32,
    pub format: u32,
}

pub(super) fn override_materials(g: &mut ba_scene_graph::Scene, pass: &str) -> anyhow::Result<()> {
    let mut mat = MaterialGraph::principled([0.55; 3]);
    if pass == "ao" {
        let ao = shader::add(&mut mat, "ambient_occlusion").map_err(|(_, e)| anyhow::anyhow!(e))?;
        let emit = shader::add(&mut mat, "emission").map_err(|(_, e)| anyhow::anyhow!(e))?;
        shader::link(&mut mat, ao, "ao", emit, "color").map_err(|(_, e)| anyhow::anyhow!(e))?;
        shader::link(&mut mat, emit, "emission", 0, "surface")
            .map_err(|(_, e)| anyhow::anyhow!(e))?;
    } else {
        mat.nodes
            .get_mut(&1)
            .unwrap()
            .params
            .insert("roughness", Value::F32(0.85));
    }
    let id = scene::id(9, 0);
    g.materials.insert(id, shader::reachable(&mat));
    for mesh in g.meshes.values_mut() {
        mesh.slots = vec![id];
        mesh.tri_material.fill(0);
    }
    Ok(())
}

pub(super) fn apply_glare_rgba8(img: &mut image::RgbaImage, cfg: BaGlareConfig) {
    if cfg.enabled == 0 || cfg.intensity <= 0.0 || cfg.size == 0 {
        return;
    }
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 {
        return;
    }
    let srgb_to_lin = |c: u8| -> f32 {
        let v = c as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let lin_to_srgb = |v: f32| -> u8 {
        let c = v.clamp(0.0, 1.0);
        let s = if c <= 0.0031308 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round().clamp(0.0, 255.0) as u8
    };
    let mut src = vec![[0.0f32; 3]; w * h];
    let mut bright = vec![[0.0f32; 3]; w * h];
    let thresh = cfg.threshold.max(0.0);
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x as u32, y as u32);
            let rgb = [srgb_to_lin(p[0]), srgb_to_lin(p[1]), srgb_to_lin(p[2])];
            src[y * w + x] = rgb;
            let lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            if lum > thresh {
                let scale = (lum - thresh) / lum.max(1e-6);
                bright[y * w + x] = [rgb[0] * scale, rgb[1] * scale, rgb[2] * scale];
            }
        }
    }
    let radius = (cfg.size as usize).max(1);
    let sigma = (radius as f32 * 0.45).max(0.5);
    let mut kernel = Vec::with_capacity(radius * 2 + 1);
    let mut ksum = 0.0f32;
    for i in -(radius as isize)..=(radius as isize) {
        let wgt = (-(i as f32 * i as f32) / (2.0 * sigma * sigma)).exp();
        kernel.push(wgt);
        ksum += wgt;
    }
    for k in &mut kernel {
        *k /= ksum;
    }
    // Separable horizontal then vertical Gaussian blur.
    let mut tmp = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (ki, &kw) in kernel.iter().enumerate() {
                let sx = (x as isize + ki as isize - radius as isize).clamp(0, w as isize - 1) as usize;
                let px = bright[y * w + sx];
                acc[0] += px[0] * kw;
                acc[1] += px[1] * kw;
                acc[2] += px[2] * kw;
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut blur = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (ki, &kw) in kernel.iter().enumerate() {
                let sy = (y as isize + ki as isize - radius as isize).clamp(0, h as isize - 1) as usize;
                let px = tmp[sy * w + x];
                acc[0] += px[0] * kw;
                acc[1] += px[1] * kw;
                acc[2] += px[2] * kw;
            }
            blur[y * w + x] = acc;
        }
    }
    let mix = cfg.mix.clamp(-1.0, 1.0);
    let base_w = (1.0 - mix.max(0.0)).max(0.0);
    let bloom_w = cfg.intensity * (1.0 + mix).max(0.0);
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let s = src[idx];
            let b = blur[idx];
            let p = img.get_pixel_mut(x as u32, y as u32);
            p[0] = lin_to_srgb(s[0] * base_w + b[0] * bloom_w * cfg.tint[0]);
            p[1] = lin_to_srgb(s[1] * base_w + b[1] * bloom_w * cfg.tint[1]);
            p[2] = lin_to_srgb(s[2] * base_w + b[2] * bloom_w * cfg.tint[2]);
        }
    }
}

/// # Safety
/// cfg and its view_transform string must be readable; look is optional/nullable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_set_color_config(
    scene: u64,
    cfg: *const BaColorConfig,
) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let c = unsafe { pointer(cfg.cast_mut())?.read() };
            engine::with_engine(scene, |ctx| {
                engine::spatial_render::color_config(ctx, &c)
            })
        });
    }
    film::edit(scene, |d| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        let view = unsafe { text(c.view_transform)? };
        if !matches!(
            view.as_str(),
            "AgX" | "Filmic" | "Khronos PBR Neutral" | "ACES" | "Standard" | "Raw" | "False Color"
        ) {
            return Err(invalid(
                "unsupported OCIO view transform (expected AgX, Filmic, Khronos PBR Neutral, ACES, Standard, Raw, or False Color)",
            ));
        }
        let look = if !c.look.is_null() && unsafe { *c.look } != 0 {
            unsafe { text(c.look)? }
        } else {
            String::new()
        };
        if !c.exposure.is_finite() || !c.gamma.is_finite() || c.gamma <= 0.0 {
            return Err(invalid("exposure must be finite and gamma must be > 0"));
        }
        d.film.color_config = Some(ColorSettings {
            view_transform: view,
            look,
            exposure: c.exposure,
            gamma: c.gamma,
        });
        Ok(())
    })
}

/// # Safety
/// cfg points to an initialized BaGlareConfig.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_set_glare(scene: u64, cfg: *const BaGlareConfig) -> BaStatus {
    if engine::is_engine_scene(scene) {
        return boundary(|| {
            let c = unsafe { pointer(cfg.cast_mut())?.read() };
            engine::with_engine(scene, |ctx| {
                engine::spatial_render::glare(ctx, &c)
            })
        });
    }
    film::edit(scene, |d| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        if c.enabled > 1
            || ![c.threshold, c.mix, c.intensity]
                .into_iter()
                .chain(c.tint)
                .all(f32::is_finite)
            || c.threshold < 0.0
            || c.intensity < 0.0
            || !(-1.0..=1.0).contains(&c.mix)
            || c.tint.iter().any(|&v| v < 0.0)
        {
            return Err(invalid("invalid glare parameters"));
        }
        d.film.glare = if c.enabled != 0 { Some(c) } else { None };
        Ok(())
    })
}

/// # Safety
/// in_path, cfg, and out_path are valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_image_apply_glare(
    in_path: *const c_char,
    cfg: *const BaGlareConfig,
    out_path: *const c_char,
) -> BaStatus {
    boundary(|| unsafe {
        let input = path_text(in_path)?;
        let output = path_text(out_path)?;
        let c = pointer(cfg.cast_mut())?.read();
        if c.enabled > 1
            || ![c.threshold, c.mix, c.intensity]
                .into_iter()
                .chain(c.tint)
                .all(f32::is_finite)
            || c.threshold < 0.0
            || c.intensity < 0.0
        {
            return Err(invalid("invalid glare parameters"));
        }
        let mut img = image::open(&input).map_err(engine)?.into_rgba8();
        apply_glare_rgba8(&mut img, c);
        if let Some(parent) = Path::new(&output).parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(crate::io_at(parent))?;
        }
        img.save(&output).map_err(engine)?;
        Ok(())
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WarmAov {
    Beauty,
    Alpha,
    Transmittance,
    Depth,
    Z,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum WarmPassPlan {
    /// Diagnostic clay/AO pass (unnamed RGBA channels in EXR, display RGBA8 in PNG).
    Diagnostic,
    /// Named AOV subset derived directly from the persistent worker's scene-linear Combined pass.
    Named(Vec<WarmAov>),
}

fn parse_warm_passes(
    pass: &str,
    transparent_film: bool,
    bake: bool,
    diagnostic: Option<&str>,
) -> Option<WarmPassPlan> {
    if bake || transparent_film {
        return None;
    }
    if diagnostic.is_some() {
        return Some(WarmPassPlan::Diagnostic);
    }
    let mut out = Vec::new();
    for token in pass.split(',') {
        let aov = match token {
            "beauty" => WarmAov::Beauty,
            "alpha" => WarmAov::Alpha,
            "transmittance" => WarmAov::Transmittance,
            _ => return None,
        };
        if !out.contains(&aov) {
            out.push(aov);
        }
    }
    (!out.is_empty()).then_some(WarmPassPlan::Named(out))
}

fn clamp_unit(v: f32) -> f32 {
    if !v.is_finite() {
        0.0
    } else {
        v.clamp(0.0, 1.0)
    }
}

fn parse_preview_passes(pass: &str, diagnostic: Option<&str>) -> Result<(WarmPassPlan, bool)> {
    if diagnostic.is_some() {
        return Ok((WarmPassPlan::Diagnostic, false));
    }
    let mut out = Vec::new();
    let mut need_depth = false;
    for token in pass.split(',') {
        let aov = match token {
            "beauty" => WarmAov::Beauty,
            "alpha" => WarmAov::Alpha,
            "transmittance" => WarmAov::Transmittance,
            "depth" => {
                need_depth = true;
                WarmAov::Depth
            }
            "z" | "Z" => {
                need_depth = true;
                WarmAov::Z
            }
            _ => {
                return Err(invalid(&format!(
                    "AOV pass {token:?} is not supported by preview engine (supported: beauty, alpha, transmittance, depth)"
                )));
            }
        };
        if !out.contains(&aov) {
            out.push(aov);
        }
    }
    if out.is_empty() {
        return Err(invalid("expected at least one AOV pass"));
    }
    Ok((WarmPassPlan::Named(out), need_depth))
}

fn write_warm_exr(
    path: &Path,
    width: u32,
    height: u32,
    linear: &[[f32; 4]],
    plan: &WarmPassPlan,
) -> Result {
    write_warm_exr_with_depth(path, width, height, linear, None, plan)
}

fn write_warm_exr_with_depth(
    path: &Path,
    width: u32,
    height: u32,
    linear: &[[f32; 4]],
    depth: Option<&[f32]>,
    plan: &WarmPassPlan,
) -> Result {
    use exr::prelude::{
        AnyChannel, AnyChannels, AttributeValue, Encoding, FlatSamples, Image, Layer,
        LayerAttributes, SmallVec, Text, WritableImage,
    };

    if width == 0 || height == 0 {
        return Err(invalid("EXR image dimensions must be non-zero"));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| invalid("EXR image dimensions overflow"))?;
    if linear.len() != expected {
        return Err(engine(format!(
            "linear framebuffer length {} does not match {}x{}",
            linear.len(),
            width,
            height
        )));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(crate::io_at(parent))?;
    }

    let mut channels: SmallVec<[AnyChannel<FlatSamples>; 4]> = SmallVec::new();
    let push_f32 = |channels: &mut SmallVec<[AnyChannel<FlatSamples>; 4]>,
                    name: &str,
                    samples: Vec<f32>| {
        channels.push(AnyChannel::new(name, FlatSamples::F32(samples)));
    };

    match plan {
        WarmPassPlan::Diagnostic => {
            let mut r = Vec::with_capacity(expected);
            let mut g = Vec::with_capacity(expected);
            let mut b = Vec::with_capacity(expected);
            let mut a = Vec::with_capacity(expected);
            for p in linear {
                r.push(p[0]);
                g.push(p[1]);
                b.push(p[2]);
                a.push(p[3]);
            }
            push_f32(&mut channels, "R", r);
            push_f32(&mut channels, "G", g);
            push_f32(&mut channels, "B", b);
            push_f32(&mut channels, "A", a);
        }
        WarmPassPlan::Named(aovs) => {
            for &aov in aovs {
                match aov {
                    WarmAov::Beauty => {
                        let mut r = Vec::with_capacity(expected);
                        let mut g = Vec::with_capacity(expected);
                        let mut b = Vec::with_capacity(expected);
                        let mut a = Vec::with_capacity(expected);
                        for p in linear {
                            r.push(p[0]);
                            g.push(p[1]);
                            b.push(p[2]);
                            a.push(clamp_unit(p[3]));
                        }
                        push_f32(&mut channels, "beauty.R", r);
                        push_f32(&mut channels, "beauty.G", g);
                        push_f32(&mut channels, "beauty.B", b);
                        push_f32(&mut channels, "beauty.A", a);
                    }
                    WarmAov::Alpha => {
                        let a: Vec<f32> = linear.iter().map(|p| clamp_unit(p[3])).collect();
                        push_f32(&mut channels, "alpha", a);
                    }
                    WarmAov::Transmittance => {
                        let t: Vec<f32> =
                            linear.iter().map(|p| 1.0 - clamp_unit(p[3])).collect();
                        push_f32(&mut channels, "transmittance", t);
                    }
                    WarmAov::Depth | WarmAov::Z => {
                        let d = depth.ok_or_else(|| {
                            engine("depth AOV requested without a depth framebuffer")
                        })?;
                        if d.len() != expected {
                            return Err(engine(format!(
                                "depth framebuffer length {} does not match {}x{}",
                                d.len(),
                                width,
                                height
                            )));
                        }
                        let name = if aov == WarmAov::Z { "Z" } else { "depth" };
                        push_f32(&mut channels, name, d.to_vec());
                    }
                }
            }
        }
    }

    let mut attrs = LayerAttributes::default();
    attrs.other.insert(
        Text::from(ba_imaging::COLOR_INTEROP_ID_ATTR),
        AttributeValue::Text(Text::from(ba_imaging::LIN_REC709_SCENE)),
    );
    // ZIP16 lossless scanlines in increasing line order, matching
    // `ba-cycles-worker`'s OIIO OpenEXR output, `ffmpeg -layer`, and `ba-edit`.
    let layer = Layer::new(
        (width as usize, height as usize),
        attrs,
        Encoding::SMALL_LOSSLESS,
        AnyChannels::sort(channels),
    );
    Image::from_layer(layer).write().to_file(path).map_err(engine)
}

#[allow(clippy::too_many_arguments)]
fn job(
    scene: u64,
    cfg: BaFilm,
    device: String,
    frame: u32,
    path: String,
    pass: String,
    denoise: bool,
    transparent_film: bool,
    bake: Option<(u32, u32, String)>,
) -> Result {
    let diagnostic = if bake.is_none() && matches!(pass.as_str(), "clay" | "ao") {
        Some(pass.as_str())
    } else {
        None
    };
    let png = path.ends_with(".png");
    if let Some(preset) = crate::active_preview_preset() {
        if bake.is_some() {
            return Err(invalid("baking requires Film.engine = \"CYCLES\""));
        }
        if (!png && !path.ends_with(".exr"))
            || cfg.columns != 0
            || (png && diagnostic.is_none())
        {
            return Err(invalid("expected single frame; named AOVs require EXR"));
        }
        let dev = crate::parse_preview_device(&device)?;
        let (plan, need_depth) = parse_preview_passes(&pass, diagnostic)?;
        let out = if engine::is_engine_scene(scene) {
            let _ = cfg.interval()?;
            engine::with_engine(scene, |ctx| {
                ctx.render_preview_at_frame(
                    Some(frame),
                    preset,
                    cfg.width,
                    cfg.height,
                    dev,
                    transparent_film,
                    need_depth,
                )
            })?
        } else {
            let shutter = cfg.interval()?.unwrap_or([0.; 2]);
            let snap = with(&SCENES, scene, |d| {
                d.export_snapshot_configured(
                    frame,
                    [cfg.width, cfg.height, cfg.samples],
                    Some(shutter),
                    |_| Ok(()),
                )
            })?;
            crate::render_preview_snapshot(
                &snap,
                preset,
                cfg.width,
                cfg.height,
                dev,
                transparent_film,
                need_depth,
            )?
        };
        let out_path = Path::new(&path);
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(crate::io_at(parent))?;
        }
        if png {
            crate::preview_output_to_rgba(out)?
                .save_with_format(out_path, image::ImageFormat::Png)
                .map_err(engine)?;
        } else {
            let linear = crate::preview_rgba_to_linear(&out.rgba);
            let depth = need_depth.then_some(out.depth.as_slice());
            write_warm_exr_with_depth(out_path, out.width, out.height, &linear, depth, &plan)?;
        }
        return Ok(());
    }
    if !png && !path.ends_with(".exr")
        || cfg.columns != 0
        || !matches!(device.as_str(), "CPU" | "OPTIX" | "METAL" | "CUDA" | "HIP" | "ONEAPI")
        || png && bake.is_none() && diagnostic.is_none()
    {
        return Err(invalid("expected single frame; named AOVs require EXR"));
    }
    if let Some(plan) = parse_warm_passes(&pass, transparent_film, bake.is_some(), diagnostic) {
        let shutter = cfg.interval()?.unwrap_or([0.; 2]);
        let (snapshot, mut standalone_warm) = if engine::is_engine_scene(scene) {
            let snap = engine::with_engine(scene, |ctx| {
                let snapshot = engine::spatial_render::snapshot_at_frame(ctx, frame)?;
                if diagnostic.is_none() && snapshot.render_settings().shutter == shutter {
                    // Reuse the evaluated Snapshot directly without rebuilding the
                    // scene graph or copying geometry arenas; LiveRenderer overrides
                    // width, height, samples and denoise per request.
                    return Ok(snapshot);
                }
                let mut graph = ba_core::scene::rebuild(&snapshot).map_err(engine)?;
                graph.frame =
                    i32::try_from(frame).map_err(|_| invalid("frame outside scene range"))?;
                graph.render.width = cfg.width;
                graph.render.height = cfg.height;
                graph.render.samples = cfg.samples;
                graph.render.shutter = shutter;
                if let Some(diag) = diagnostic {
                    override_materials(&mut graph, diag).map_err(engine)?;
                }
                Ok(std::sync::Arc::new(graph.build().map_err(engine)?))
            })?;
            (snap, None)
        } else {
            with(&SCENES, scene, |d| {
                let snap = d.export_snapshot_configured(
                    frame,
                    [cfg.width, cfg.height, cfg.samples],
                    Some(shutter),
                    |graph| {
                        if let Some(diag) = diagnostic {
                            override_materials(graph, diag)?;
                        }
                        Ok(())
                    },
                )?;
                // EXR requires scene-linear RGBA32F from `LIVE_FULL_HOOK`; never
                // downgrade HDR EXR through the 8-bit display-referred `LIVE_HOOK`.
                let use_hook = if png {
                    worker::has_live_hook()
                } else {
                    worker::has_live_full_hook()
                };
                let warm = if use_hook {
                    None
                } else {
                    Some(d.warm.0.take().unwrap_or_else(worker::WarmCycles::new))
                };
                Ok((std::sync::Arc::new(snap), warm))
            })?
        };
        let rendered = if let Some(warm) = standalone_warm.as_mut() {
            let res = warm.render(snapshot, cfg.width, cfg.height, cfg.samples, &device, denoise);
            // Return the persistent worker to the Document so subsequent frames reuse it.
            let _ = with(&SCENES, scene, |d| {
                d.warm.0 = standalone_warm.take();
                Ok(())
            });
            res?
        } else {
            worker::render_snapshot_full_arc(
                snapshot,
                cfg.width,
                cfg.height,
                cfg.samples,
                &device,
                denoise,
            )?
        };
        let out_path = Path::new(&path);
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(crate::io_at(parent))?;
        }
        if png {
            let img = image::RgbaImage::from_raw(rendered.width, rendered.height, rendered.rgba8)
                .ok_or_else(|| engine("malformed RGBA8 framebuffer from live Cycles worker"))?;
            img.save_with_format(out_path, image::ImageFormat::Png)
                .map_err(engine)?;
        } else {
            write_warm_exr(out_path, rendered.width, rendered.height, &rendered.linear, &plan)?;
        }
        return Ok(());
    }
    let out_path = Path::new(&path);
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(crate::io_at(parent))?;
    }
    let mut command = Command::new(worker::resolve(None)?);
    if denoise {
        command.arg("--denoise");
    }
    if transparent_film {
        command.arg("--transparent-film");
    }
    let (desc, data) = if engine::is_engine_scene(scene) {
        engine::with_engine(scene, |ctx| {
            let snapshot = engine::spatial_render::snapshot_at_frame(ctx, frame)?;
            let mut graph = ba_core::scene::rebuild(&snapshot).map_err(engine)?;
            let shutter = if let Some((id, margin, filter)) = &bake {
                let (obj, mesh) = ctx.resolve_mesh_object(*id)?;
                let geo = ctx.engine.mesh_geometry(mesh).map_err(engine::shim_err)?;
                if geo.uvs.is_empty() {
                    return Err(invalid("bake target has no UVs"));
                }
                let name = ctx.object_name_str(obj);
                let entity = ctx
                    .engine
                    .object_entity_id(&name)
                    .unwrap_or_else(|| scene::id(3, *id as usize));
                let hex: String = entity.iter().map(|v| format!("{v:02x}")).collect();
                command.args([
                    "--bake-object",
                    &hex,
                    "--bake-type",
                    &pass,
                    "--bake-margin",
                    &margin.to_string(),
                ]);
                if !filter.is_empty() {
                    command.args(["--bake-pass-filter", filter]);
                }
                [0.; 2]
            } else {
                if diagnostic.is_none() {
                    command.args(["--aovs", &pass]);
                    if pass.split(',').any(|p| p == "holdout") {
                        let mut holdout = None;
                        for obj in ctx.engine.items(ba_core::dom::Kind::Object) {
                            if ctx
                                .engine
                                .get_json(obj, "is_holdout")
                                .ok()
                                .and_then(|value| value.as_bool())
                                == Some(true)
                            {
                                holdout = Some(obj);
                                break;
                            }
                        }
                        if let Some(obj) = holdout {
                            let name = ctx.object_name_str(obj);
                            if let Some(entity) = ctx.engine.object_entity_id(&name) {
                                let hex: String =
                                    entity.iter().map(|v| format!("{v:02x}")).collect();
                                command.args(["--holdout-object", &hex]);
                            }
                        }
                    }
                }
                cfg.interval()?.unwrap_or([0.; 2])
            };
            graph.frame = i32::try_from(frame).map_err(|_| invalid("frame outside scene range"))?;
            graph.render.width = cfg.width;
            graph.render.height = cfg.height;
            graph.render.samples = cfg.samples;
            graph.render.shutter = shutter;
            if let Some(pass) = diagnostic {
                override_materials(&mut graph, pass).map_err(engine)?;
            }
            let built = graph.build().map_err(engine)?;
            scene::encode_snapshot(&built).map_err(engine)
        })?
    } else {
        with(&SCENES, scene, |d| {
            let shutter = if let Some((id, margin, filter)) = bake {
                if film::mesh(d, id)?.geometry.uvs.is_empty() {
                    return Err(invalid("bake target has no UVs"));
                }
                let hex: String = scene::id(3, id as usize)
                    .iter()
                    .map(|v| format!("{v:02x}"))
                    .collect();
                command.args([
                    "--bake-object",
                    &hex,
                    "--bake-type",
                    &pass,
                    "--bake-margin",
                    &margin.to_string(),
                ]);
                if !filter.is_empty() {
                    command.args(["--bake-pass-filter", &filter]);
                }
                Some([0.; 2])
            } else {
                if diagnostic.is_none() {
                    command.args(["--aovs", &pass]);
                    if pass.split(',').any(|p| p == "holdout")
                        && let Some(id) = d
                            .film
                            .objects
                            .holdouts()
                            .find(|i| !d.film.hidden.contains(i))
                    {
                        let hex: String = scene::id(3, id as usize)
                            .iter()
                            .map(|v| format!("{v:02x}"))
                            .collect();
                        command.args(["--holdout-object", &hex]);
                    }
                }
                Some(cfg.interval()?.unwrap_or([0.; 2]))
            };
            d.export_with(
                frame,
                cfg.width,
                cfg.height,
                cfg.samples,
                shutter,
                diagnostic,
            )
        })?
    };
    let dir = worker::scratch()?;
    let file = dir.path().join("scene.bsg");
    let arena = dir.path().join("scene.bin");
    fs::write(&file, desc).map_err(io)?;
    fs::write(&arena, data).map_err(io)?;
    let result = command
        .arg("--scene")
        .arg(file)
        .arg("--arena")
        .arg(arena)
        .arg("--device")
        .arg(device)
        .arg(if png { "--out-png" } else { "--out-exr" })
        .arg(path)
        .output()
        .map_err(io)?;
    if !result.status.success() {
        return Err(engine(format!(
            "worker {}: {}",
            result.status,
            String::from_utf8_lossy(&result.stderr)
        )));
    }
    Ok(())
}

/// # Safety
/// See baku.h. filter is nullable; other strings and film are required.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_bake(
    scene: u64,
    film: *const BaFilm,
    device: *const c_char,
    frame: u32,
    id: u32,
    kind: *const c_char,
    margin: u32,
    filter: *const c_char,
    path: *const c_char,
) -> BaStatus {
    boundary(|| unsafe {
        let kind = text(kind)?;
        if !matches!(
            kind.as_str(),
            "COMBINED"
                | "DIFFUSE"
                | "GLOSSY"
                | "TRANSMISSION"
                | "EMIT"
                | "NORMAL"
                | "AO"
                | "ROUGHNESS"
                | "SHADOW"
                | "UV"
                | "ENVIRONMENT"
                | "POSITION"
        ) {
            return Err(invalid("bake type"));
        }
        let dev = if crate::active_preview_preset().is_some() {
            crate::raw_cstr(device)?
        } else {
            worker::normalize_device(&text(device)?)?
        };
        job(
            scene,
            pointer(film.cast_mut())?.read(),
            dev,
            frame,
            path_text(path)?,
            kind,
            false,
            false,
            Some((id, margin, worker::requested(filter)?.unwrap_or_default())),
        )
    })
}

/// # Safety
/// See baku.h. All strings and film are required.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_render_aovs(
    scene: u64,
    film: *const BaFilm,
    device: *const c_char,
    frame: u32,
    passes: *const c_char,
    path: *const c_char,
) -> BaStatus {
    unsafe { ba_scene_render_exr(scene, film, device, frame, passes, 0, 0, path) }
}

/// # Safety
/// See baku.h. Renders multilayer EXR with named AOV passes plus optional denoising and transparent film.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_render_exr(
    scene: u64,
    film: *const BaFilm,
    device: *const c_char,
    frame: u32,
    passes: *const c_char,
    denoise: u32,
    transparent_film: u32,
    path: *const c_char,
) -> BaStatus {
    boundary(|| unsafe {
        if denoise > 1 || transparent_film > 1 {
            return Err(invalid("denoise and transparent_film must be 0 or 1"));
        }
        let pass = text(passes)?;
        if !matches!(pass.as_str(), "ao" | "clay") {
            let mut seen = std::collections::HashSet::new();
            for p in pass.split(',') {
                if !matches!(
                    p,
                    "beauty"
                        | "alpha"
                        | "normal"
                        | "depth"
                        | "albedo"
                        | "emission"
                        | "diffuse_direct"
                        | "glossy_direct"
                        | "transmittance"
                        | "holdout"
                ) {
                    return Err(invalid("unknown AOV or mixed diagnostic"));
                }
                if !seen.insert(p) {
                    return Err(invalid(&format!("duplicate AOV pass: {p}")));
                }
            }
        }
        let dev = if crate::active_preview_preset().is_some() {
            crate::raw_cstr(device)?
        } else {
            worker::normalize_device(&text(device)?)?
        };
        job(
            scene,
            pointer(film.cast_mut())?.read(),
            dev,
            frame,
            path_text(path)?,
            pass,
            denoise != 0,
            transparent_film != 0,
            None,
        )
    })
}

fn extract_bake_triangles(
    obj: &MeshObject,
    to_low_space: Mat4,
    require_uv: bool,
) -> Result<Vec<BakeTriangle>> {
    let g = &obj.geometry;
    let has_uvs = g.uvs.len() == g.corner_verts.len() && !g.uvs.is_empty();
    if require_uv && !has_uvs {
        return Err(invalid("bake target mesh has no UVs"));
    }
    let norm_mat = to_low_space.inverse().transpose();
    // Compute smooth per-vertex normals in target space.
    let mut vnormals = vec![Vec3::ZERO; g.positions.len()];
    let mut face_tris = Vec::new();
    for (fi, w) in g.face_offsets.windows(2).enumerate() {
        let start = w[0] as usize;
        let end = w[1] as usize;
        let mat = g.material_indices.get(fi).copied().unwrap_or(0).max(0) as u32;
        for ci in start + 1..end.saturating_sub(1) {
            let i0 = g.corner_verts[start] as usize;
            let i1 = g.corner_verts[ci] as usize;
            let i2 = g.corner_verts[ci + 1] as usize;
            let p0 = to_low_space.transform_point3(Vec3::from(g.positions[i0]));
            let p1 = to_low_space.transform_point3(Vec3::from(g.positions[i1]));
            let p2 = to_low_space.transform_point3(Vec3::from(g.positions[i2]));
            let fn_raw = (p1 - p0).cross(p2 - p0);
            vnormals[i0] += fn_raw;
            vnormals[i1] += fn_raw;
            vnormals[i2] += fn_raw;
            face_tris.push((start, ci, ci + 1, i0, i1, i2, mat));
        }
    }
    for n in &mut vnormals {
        *n = norm_mat.transform_vector3(*n).normalize_or_zero();
        if n.length_squared() < 1e-8 {
            *n = Vec3::Z;
        }
    }
    let mut out = Vec::with_capacity(face_tris.len());
    for (c0, c1, c2, i0, i1, i2, mat) in face_tris {
        let corner = |ci: usize, vi: usize| BakeCorner {
            position: to_low_space
                .transform_point3(Vec3::from(g.positions[vi]))
                .to_array(),
            normal: vnormals[vi].to_array(),
            uv: if has_uvs { g.uvs[ci] } else { [0.0, 0.0] },
            color: [1.0, 1.0, 1.0],
        };
        out.push(BakeTriangle {
            corners: [corner(c0, i0), corner(c1, i1), corner(c2, i2)],
            material: mat,
        });
    }
    Ok(out)
}

/// # Safety
/// cfg and out_path are valid for the duration of the call. Runs GPU selected-to-active /
/// multi-slot / tangent-normal baking via the pure-Blood GPU bake solver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_bake_selected(
    scene: u64,
    frame: u32,
    cfg: *const BaBakeConfig,
    out_path: *const c_char,
) -> BaStatus {
    boundary(|| unsafe {
        if engine::is_engine_scene(scene) {
            return Err(engine(
                "ba_scene_bake_selected requires a standalone document scene: GPU selected-to-active baking is not supported on engine-backed scenes yet",
            ));
        }
        let c = pointer(cfg.cast_mut())?.read();
        let path = PathBuf::from(path_text(out_path)?);
        let map = match c.map_kind {
            0 => BakeMap::Normal,
            1 => BakeMap::ObjectNormal,
            2 => BakeMap::Ao,
            3 => BakeMap::BentNormal,
            4 => BakeMap::Curvature,
            5 => BakeMap::Thickness,
            6 => BakeMap::Height,
            7 => BakeMap::MaterialId,
            8 => BakeMap::VertexColor,
            _ => return Err(invalid("unknown bake map_kind (0..=8)")),
        };
        let format = match c.format {
            0 => BakeFormat::Png8,
            1 => BakeFormat::Png16,
            2 => BakeFormat::Exr32,
            _ => return Err(invalid("unknown bake format (0=Png8, 1=Png16, 2=Exr32)")),
        };
        if c.directx > 1 {
            return Err(invalid("directx must be 0 or 1"));
        }
        let settings = BakeSettings {
            resolution: c.resolution,
            maps: vec![map],
            format,
            directx: c.directx != 0,
            aa: c.aa.max(1),
            ao_samples: c.ao_samples.max(1),
            ao_distance: if c.ao_distance > 0.0 { c.ao_distance } else { 1.0 },
            cage_extrusion: c.cage_extrusion.max(0.0),
            max_ray_distance: if c.max_ray_distance > 0.0 {
                c.max_ray_distance
            } else {
                0.1
            },
            margin_px: c.margin_px,
        };
        settings.validate().map_err(|e| invalid(&e.to_string()))?;
        let (low_tris, high_tris, cage_tris) = with(&SCENES, scene, |d| {
            let eval = d.film.geometry(&d.scene, frame)?;
            let low_obj = eval
                .meshes
                .get(c.target_id as usize)
                .ok_or_else(|| invalid("bake target_id out of range"))?;
            let low_mat = scene::mat4_from_transform(&low_obj.transform).map_err(engine)?;
            let inv_low = low_mat.inverse();
            let low_tris = extract_bake_triangles(low_obj, Mat4::IDENTITY, true)?;
            let high_tris = if c.high_id != u32::MAX {
                let high_obj = eval
                    .meshes
                    .get(c.high_id as usize)
                    .ok_or_else(|| invalid("bake high_id out of range"))?;
                let high_mat = scene::mat4_from_transform(&high_obj.transform).map_err(engine)?;
                Some(extract_bake_triangles(high_obj, inv_low * high_mat, false)?)
            } else {
                None
            };
            let cage_tris = if c.cage_id != u32::MAX {
                let cage_obj = eval
                    .meshes
                    .get(c.cage_id as usize)
                    .ok_or_else(|| invalid("bake cage_id out of range"))?;
                let cage_mat = scene::mat4_from_transform(&cage_obj.transform).map_err(engine)?;
                Some(extract_bake_triangles(cage_obj, inv_low * cage_mat, false)?)
            } else {
                None
            };
            Ok((low_tris, high_tris, cage_tris))
        })?;
        let baked = ba_core::engine_abi::gpu_hook::bake::bake(
            &low_tris,
            high_tris.as_deref(),
            cage_tris.as_deref(),
            &settings,
        )
        .map_err(engine)?;
        baked.write(&[path]).map_err(engine)?;
        Ok(())
    })
}

#[cfg(test)]
mod glare_tests {
    use super::*;

    fn config(size: u32) -> BaGlareConfig {
        BaGlareConfig {
            enabled: 1,
            threshold: 0.0,
            mix: 1.0,
            size,
            intensity: 1.0,
            tint: [1.0, 1.0, 1.0],
        }
    }

    #[test]
    fn glare_size_above_64_is_not_clamped() {
        let mut source = image::RgbaImage::from_pixel(200, 1, image::Rgba([0, 0, 0, 255]));
        source.put_pixel(100, 0, image::Rgba([255, 255, 255, 255]));
        let mut wide = source.clone();
        apply_glare_rgba8(&mut wide, config(80));
        let mut capped = source.clone();
        apply_glare_rgba8(&mut capped, config(64));
        assert_ne!(wide, capped);
        assert_ne!(wide, source);
        assert!(wide.pixels().skip(1).any(|p| p[0] > 0));
    }
}

#[cfg(test)]
mod warm_exr_tests {
    use super::*;
    use std::collections::BTreeMap;

    fn read_exr_f32_channels(path: &Path) -> BTreeMap<String, Vec<f32>> {
        use exr::prelude::*;
        let image = read_first_flat_layer_from_file(path).expect("read written EXR");
        let mut out = BTreeMap::new();
        for ch in image.layer_data.channel_data.list {
            let vals: Vec<f32> = ch.sample_data.values_as_f32().collect();
            out.insert(ch.name.to_string(), vals);
        }
        out
    }

    #[test]
    fn parse_warm_passes_classifies_combined_diagnostic_and_cold_paths() {
        assert_eq!(
            parse_warm_passes("beauty", false, false, None),
            Some(WarmPassPlan::Named(vec![WarmAov::Beauty]))
        );
        assert_eq!(
            parse_warm_passes("beauty,alpha,transmittance", false, false, None),
            Some(WarmPassPlan::Named(vec![
                WarmAov::Beauty,
                WarmAov::Alpha,
                WarmAov::Transmittance,
            ]))
        );
        assert_eq!(
            parse_warm_passes("clay", false, false, Some("clay")),
            Some(WarmPassPlan::Diagnostic)
        );
        assert_eq!(
            parse_warm_passes("ao", false, false, Some("ao")),
            Some(WarmPassPlan::Diagnostic)
        );
        // Transparent film, extra AOVs, and bakes stay on the one-shot worker path.
        assert_eq!(parse_warm_passes("beauty", true, false, None), None);
        assert_eq!(parse_warm_passes("beauty,depth", false, false, None), None);
        assert_eq!(parse_warm_passes("beauty,normal", false, false, None), None);
        assert_eq!(parse_warm_passes("beauty,holdout", false, false, None), None);
        assert_eq!(parse_warm_passes("COMBINED", false, true, None), None);
    }

    #[test]
    fn write_warm_exr_matches_worker_channels_hdr_and_alpha_clamping() {
        let dir = tempfile::tempdir().unwrap();
        let exr_path = dir.path().join("nested").join("beauty_alpha_t.exr");
        let linear = vec![
            [3.5, 0.25, 12.0, 1.4],     // HDR > 1.0 + alpha > 1.0 clamped to 1.0
            [0.0, 0.5, 0.25, 0.25],     // partial coverage -> transmittance 0.75
            [0.1, 0.2, 0.3, -0.5],      // negative alpha clamped to 0.0 -> transmittance 1.0
            [1.0, 2.0, 3.0, f32::NAN],  // non-finite alpha clamped to 0.0
        ];
        let plan = WarmPassPlan::Named(vec![
            WarmAov::Beauty,
            WarmAov::Alpha,
            WarmAov::Transmittance,
        ]);
        write_warm_exr(&exr_path, 2, 2, &linear, &plan).expect("write warm EXR");
        let meta = exr::meta::MetaData::read_from_file(&exr_path, false).expect("read EXR meta");
        assert_eq!(meta.headers.len(), 1);
        assert_eq!(meta.headers[0].compression, exr::compression::Compression::ZIP16);
        assert!(matches!(
            meta.headers[0].blocks,
            exr::meta::BlockDescription::ScanLines
        ));
        assert_eq!(
            meta.headers[0].line_order,
            exr::meta::attribute::LineOrder::Increasing
        );
        assert_eq!(
            meta.headers[0]
                .own_attributes
                .other
                .get(&exr::meta::attribute::Text::from(ba_imaging::COLOR_INTEROP_ID_ATTR)),
            Some(&exr::meta::attribute::AttributeValue::Text(
                exr::meta::attribute::Text::from(ba_imaging::LIN_REC709_SCENE),
            ))
        );
        let ch = read_exr_f32_channels(&exr_path);
        let keys: Vec<&str> = ch.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            vec![
                "alpha",
                "beauty.A",
                "beauty.B",
                "beauty.G",
                "beauty.R",
                "transmittance"
            ]
        );
        assert_eq!(ch["beauty.R"], vec![3.5, 0.0, 0.1, 1.0]);
        assert_eq!(ch["beauty.G"], vec![0.25, 0.5, 0.2, 2.0]);
        assert_eq!(ch["beauty.B"], vec![12.0, 0.25, 0.3, 3.0]);
        assert_eq!(ch["beauty.A"], vec![1.0, 0.25, 0.0, 0.0]);
        assert_eq!(ch["alpha"], vec![1.0, 0.25, 0.0, 0.0]);
        assert_eq!(ch["transmittance"], vec![0.0, 0.75, 1.0, 1.0]);

        let diag_path = dir.path().join("diag.exr");
        write_warm_exr(&diag_path, 2, 2, &linear, &WarmPassPlan::Diagnostic).expect("write diag");
        let dch = read_exr_f32_channels(&diag_path);
        let dkeys: Vec<&str> = dch.keys().map(String::as_str).collect();
        assert_eq!(dkeys, vec!["A", "B", "G", "R"]);
        assert_eq!(dch["R"], vec![3.5, 0.0, 0.1, 1.0]);
    }

    #[test]
    fn ba_scene_render_exr_uses_live_full_hook_for_beauty_alpha_transmittance_and_diagnostics() {
        let dir = tempfile::tempdir().unwrap();
        let mut engine = ba_core::dom::NativeEngine::new().expect("engine");
        let mut calls: Vec<(u32, u32, u32, String, bool)> = Vec::new();
        let mut hook = |_snap: std::sync::Arc<ba_scene_graph::Snapshot>,
                        w: u32,
                        h: u32,
                        spp: u32,
                        dev: &str,
                        denoise: bool|
         -> anyhow::Result<worker::RenderedFrame> {
            let idx = calls.len() as f32;
            calls.push((w, h, spp, dev.to_owned(), denoise));
            let n = (w as usize) * (h as usize);
            let linear = vec![[1.5 + idx, 0.5, 0.25, 0.75]; n];
            let rgba8 = vec![128u8; n * 4];
            Ok(worker::RenderedFrame {
                width: w,
                height: h,
                rgba8,
                linear,
                elapsed_ms: 1.25,
            })
        };

        let film = BaFilm {
            width: 8,
            height: 6,
            samples: 4,
            columns: 0,
            shutter: 0.0,
        };
        let cam = BaCamera {
            eye: [0.0, -4.0, 1.5],
            target: [0.0, 0.0, 0.0],
            lens_mm: 35.0,
            focus_m: 0.0,
            fstop: 0.0,
            shutter: 0.0,
            shutter_open: 0.0,
            shutter_close: 0.0,
            continuous: 0,
        };

        let exr0 = dir.path().join("f0.exr");
        let exr1 = dir.path().join("f1.exr");
        let exr2 = dir.path().join("f2.exr");
        let clay_png = dir.path().join("clay.png");
        let dup_exr = dir.path().join("dup.exr");

        let c_exr0 = std::ffi::CString::new(exr0.to_str().unwrap()).unwrap();
        let c_exr1 = std::ffi::CString::new(exr1.to_str().unwrap()).unwrap();
        let c_exr2 = std::ffi::CString::new(exr2.to_str().unwrap()).unwrap();
        let c_clay = std::ffi::CString::new(clay_png.to_str().unwrap()).unwrap();
        let c_dup = std::ffi::CString::new(dup_exr.to_str().unwrap()).unwrap();

        worker::with_live_render_full(Some(&mut hook), || {
            let _ = crate::with_engine_scene(&mut engine, |scene| {
                assert_eq!(
                    unsafe { ba_scene_shot(scene, 0, c"Hero".as_ptr(), &cam) },
                    BaStatus::Ok
                );
                assert_eq!(
                    unsafe {
                        ba_scene_render_exr(
                            scene,
                            &film,
                            c"CPU".as_ptr(),
                            0,
                            c"beauty".as_ptr(),
                            0,
                            0,
                            c_exr0.as_ptr(),
                        )
                    },
                    BaStatus::Ok
                );
                assert_eq!(
                    unsafe {
                        ba_scene_render_exr(
                            scene,
                            &film,
                            c"CPU".as_ptr(),
                            1,
                            c"beauty,alpha,transmittance".as_ptr(),
                            1,
                            0,
                            c_exr1.as_ptr(),
                        )
                    },
                    BaStatus::Ok
                );
                assert_eq!(
                    unsafe {
                        ba_scene_render_exr(
                            scene,
                            &film,
                            c"CPU".as_ptr(),
                            2,
                            c"beauty".as_ptr(),
                            0,
                            0,
                            c_exr2.as_ptr(),
                        )
                    },
                    BaStatus::Ok
                );
                assert_eq!(
                    unsafe {
                        ba_scene_render_exr(
                            scene,
                            &film,
                            c"CPU".as_ptr(),
                            0,
                            c"clay".as_ptr(),
                            0,
                            0,
                            c_clay.as_ptr(),
                        )
                    },
                    BaStatus::Ok
                );
                // Duplicate AOV pass names must be rejected cleanly.
                assert_eq!(
                    unsafe {
                        ba_scene_render_exr(
                            scene,
                            &film,
                            c"CPU".as_ptr(),
                            0,
                            c"beauty,beauty".as_ptr(),
                            0,
                            0,
                            c_dup.as_ptr(),
                        )
                    },
                    BaStatus::InvalidArgument
                );
            });
        });

        assert_eq!(calls.len(), 4, "all 4 warm renders must use LIVE_FULL_HOOK");
        assert_eq!(calls[0], (8, 6, 4, "CPU".to_owned(), false));
        assert_eq!(calls[1], (8, 6, 4, "CPU".to_owned(), true));
        assert_eq!(calls[2], (8, 6, 4, "CPU".to_owned(), false));
        assert_eq!(calls[3], (8, 6, 4, "CPU".to_owned(), false));

        let ch0 = read_exr_f32_channels(&exr0);
        assert_eq!(
            ch0.keys().map(String::as_str).collect::<Vec<_>>(),
            vec!["beauty.A", "beauty.B", "beauty.G", "beauty.R"]
        );
        assert!((ch0["beauty.R"][0] - 1.5).abs() < 1e-6);

        let ch1 = read_exr_f32_channels(&exr1);
        assert_eq!(
            ch1.keys().map(String::as_str).collect::<Vec<_>>(),
            vec![
                "alpha",
                "beauty.A",
                "beauty.B",
                "beauty.G",
                "beauty.R",
                "transmittance"
            ]
        );
        assert!((ch1["beauty.R"][0] - 2.5).abs() < 1e-6);
        assert!((ch1["alpha"][0] - 0.75).abs() < 1e-6);
        assert!((ch1["transmittance"][0] - 0.25).abs() < 1e-6);

        assert!(clay_png.exists(), "clay diagnostic PNG written via warm worker");
        assert!(!dup_exr.exists(), "duplicate AOV rejected before output");
    }
}