//! Production farm integration of render.sequence and render.contact_sheet (PLAN §§6–8).
//!
//! The handlers keep planning, frame order, output names, statistics, MP4 encoding and sheet
//! composition. Only the pixels of individually renderable Cycles frames are distributed, and
//! every lane renders one *indivisible* unit through [`render_farm_unit`] — the same primitive
//! the sandboxed child calls — so the home lane and a worker produce the same bytes for one unit.
//!
//! Nothing here runs unless `config.farm` is on *and* a client is installed on this thread; the
//! feature being compiled in costs nothing else. A run that the farm declines, or a scene that
//! cannot be sealed exactly, stays on the ordinary local path with an actionable warning.

use super::super::{gpu, jobs};
use super::{
    EncodeSettings, FrameCb, RgbaImage, TempDir, cancelled_render, encode_render_output,
    invalid, io_err, native_render_one, render_tiles_cb, rna_bool, rna_i32,
    rna_str, scene_display_view, unique_path,
    write_bytes,
};
use crate::CommandContext;
use crate::render_export::fluids::Bundle;
use crate::render_plan;
use ba_core::dom::NativeEngine;
use crate::farm_abi::remote_run::{RemoteSceneMeta, RemoteScenePin};
use crate::farm_abi::{
    Calibration, Device, Outcome, Product, Recipe, RenderLane, Roster, RunSpec, Unit, Worker,
};
use ba_core::engine_abi::cp_hook::{self, CP_FARM_FOREGROUND, CP_FARM_PUBLISH};
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Smallest unit (in pixels) worth distributing: below it, staging and transfer cost more than
/// the render.
const MIN_FARM_UNIT_PIXELS: u64 = 16_384;
/// Native name of a sequence frame: render.sequence's `frame_####`.
#[allow(dead_code)]
const FRAME_STEM: &str = "frame_";
/// Upper bound on the units one sheet lease asks for (the scheduler caps leases too).
const TILE_CHUNK: u32 = 10;

fn push_lp(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn push_lp_str(out: &mut Vec<u8>, text: &str) {
    push_lp(out, text.as_bytes());
}

fn encode_bsl(items: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for item in items {
        push_lp_str(&mut out, item);
    }
    out
}

/// RAII local-foreground demand guard owned by the supervisor.
pub(super) struct ForegroundGuard {
    handle: u64,
}

impl Drop for ForegroundGuard {
    fn drop(&mut self) {
        if self.handle != 0 {
            let mut input = Vec::with_capacity(9);
            input.push(2);
            input.extend_from_slice(&self.handle.to_le_bytes());
            let _ = cp_hook::call(CP_FARM_FOREGROUND, &input);
        }
    }
}

/// Take the shared local-foreground demand lock through the supervisor hook.
pub(super) fn foreground() -> std::io::Result<ForegroundGuard> {
    #[cfg(any(test, feature = "test-hooks"))]
    crate::test_cp_hook::ensure();
    if !cp_hook::is_installed() {
        return Ok(ForegroundGuard { handle: 0 });
    }
    let root = ba_core::engine_abi::platform::runtime_dir();
    let mut input = Vec::new();
    input.push(1);
    push_lp(&mut input, root.as_os_str().as_encoded_bytes());
    match cp_hook::call(CP_FARM_FOREGROUND, &input) {
        Some((0, out)) => {
            let handle = out
                .get(0..8)
                .and_then(|b| b.try_into().ok())
                .map(u64::from_le_bytes)
                .unwrap_or(0);
            Ok(ForegroundGuard { handle })
        }
        Some((_, out)) => Err(std::io::Error::other(
            String::from_utf8_lossy(&out).into_owned(),
        )),
        None => Ok(ForegroundGuard { handle: 0 }),
    }
}

/// Publish farm outputs through the supervisor journaled publication transaction.
pub(super) fn publish_with_retirement(
    root: &Path,
    files: &[(PathBuf, PathBuf)],
    retire: impl FnOnce() -> std::io::Result<Vec<PathBuf>>,
    cancelled: impl Fn() -> bool,
) -> std::io::Result<()> {
    let retired = retire()?;
    if cancelled() {
        return Err(std::io::ErrorKind::Interrupted.into());
    }
    #[cfg(any(test, feature = "test-hooks"))]
    crate::test_cp_hook::ensure();
    if !cp_hook::is_installed() {
        return Ok(());
    }
    let mut pairs = Vec::with_capacity(files.len() * 2);
    for (source, target) in files {
        pairs.push(crate::engine_os::display_path(source));
        pairs.push(crate::engine_os::display_path(target));
    }
    let retired: Vec<String> = retired
        .iter()
        .map(|path| crate::engine_os::display_path(path))
        .collect();
    let mut input = Vec::new();
    input.push(1);
    push_lp(&mut input, root.as_os_str().as_encoded_bytes());
    push_lp(&mut input, &encode_bsl(&pairs));
    push_lp(&mut input, &encode_bsl(&retired));
    match cp_hook::call(CP_FARM_PUBLISH, &input) {
        Some((0, _)) => Ok(()),
        Some((_, out)) => Err(std::io::Error::other(
            String::from_utf8_lossy(&out).into_owned(),
        )),
        None => Ok(()),
    }
}

// --------------------------------------------------------------------------- //
// The unit primitive (shared by the home lane and the child)
// --------------------------------------------------------------------------- //

/// The Cycles backend the next render runs on, as the result reports it: the compute device the
/// session resolved when the scene asks for the GPU and a device is switched on, else the CPU.
pub(crate) fn effective_device(eng: &NativeEngine) -> Option<Device> {
    if !super::cycles_uses_gpu(eng) {
        return Some(Device::Cpu);
    }
    Device::from_backend(&super::cycles_device_state(eng).compute_type)
}

/// Frame callback of a farm unit: keeps the native frame timing and Blender's break check wired
/// to cancellation, and publishes no progress. Aggregate progress comes from verified commits.
///
/// SAFETY: installed by `ba_render_anim`/`ba_render_frames` on the render thread; `user_data`
/// is null. It calls only thread-local state and the job scope.
fn on_farm_frame(_frame: i32, _frames_done: i32, _total_frames: i32, _progress: f32) {
    super::FRAME_MARKS.with(|marks| marks.borrow_mut().push(Instant::now()));
    if jobs::is_cancelled() {
        jobs::render_cancel_if_ready();
        jobs::stage("cancelling");
    }
}

/// Render settings whose output is not one plain image at the recipe's size, or more than one
/// file per frame: they stay on the ordinary local path, where Blender writes them as it does.
/// A border that spans the whole frame does not crop or resize the output and is allowed.
pub(crate) fn unsupported_scene(eng: &NativeEngine) -> Option<&'static str> {
    if rna_bool(eng, "scene.render.use_multiview") == Some(true) {
        return Some("multiview");
    }
    if super::window::border(eng).is_some_and(|bounds| bounds != [0., 0., 1., 1.]) {
        return Some("border");
    }
    None
}

// The native sequence writer preserves depth and planes. Contact sheets
// use our own RGBA8 encoder, independently of these scene settings.
fn sequence_png(depth: Option<&str>, mode: Option<&str>) -> Result<(), &'static str> {
    if !matches!(depth, Some("8" | "16")) || !matches!(mode, Some("RGB" | "RGBA")) {
        return Err("png_settings");
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SequencePng {
    depth: u8,
    color_type: u8,
    mode: &'static str,
}

fn sequence_png_profile(eng: &NativeEngine) -> Result<SequencePng, &'static str> {
    let depth = rna_str(eng, "scene.render.image_settings.color_depth");
    let mode = rna_str(eng, "scene.render.image_settings.color_mode");
    sequence_png(depth.as_deref(), mode.as_deref())?;
    Ok(SequencePng {
        depth: if depth.as_deref() == Some("16") {
            16
        } else {
            8
        },
        color_type: if mode.as_deref() == Some("RGBA") {
            6
        } else {
            2
        },
        mode: if mode.as_deref() == Some("RGBA") {
            "RGBA"
        } else {
            "RGB"
        },
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SequenceProfile {
    Png(SequencePng),
    Exr {
        format: ba_data_abi::frames::FrameFormat,
        depth: &'static str,
        mode: &'static str,
    },
}

impl SequenceProfile {
    pub(crate) fn format(self) -> ba_data_abi::frames::FrameFormat {
        match self {
            Self::Png(_) => ba_data_abi::frames::FrameFormat::Png,
            Self::Exr { format, .. } => format,
        }
    }

    pub(crate) fn color_mode(self) -> &'static str {
        match self {
            Self::Png(png) => png.mode,
            Self::Exr { mode, .. } => mode,
        }
    }

    pub(crate) fn color_depth(self) -> &'static str {
        match self {
            Self::Png(png) => {
                if png.depth == 16 {
                    "16"
                } else {
                    "8"
                }
            }
            Self::Exr { depth, .. } => depth,
        }
    }
}

pub(super) fn sequence_profile_from_meta(
    meta: &RemoteSceneMeta,
) -> Result<SequenceProfile, &'static str> {
    if meta.is_exr() {
        let format = if meta.is_multilayer_exr() {
            ba_data_abi::frames::FrameFormat::OpenExrMultilayer
        } else {
            ba_data_abi::frames::FrameFormat::OpenExr
        };
        let depth = if meta.color_depth == "16" { "16" } else { "32" };
        let mode = match meta.color_mode.as_str() {
            "BW" => "BW",
            "RGB" => "RGB",
            _ => "RGBA",
        };
        return Ok(SequenceProfile::Exr {
            format,
            depth,
            mode,
        });
    }
    if meta.file_format != "PNG" {
        return Err("png_settings");
    }
    sequence_png(Some(meta.color_depth.as_str()), Some(meta.color_mode.as_str()))?;
    Ok(SequenceProfile::Png(SequencePng {
        depth: if meta.color_depth == "16" { 16 } else { 8 },
        color_type: if meta.color_mode == "RGBA" { 6 } else { 2 },
        mode: if meta.color_mode == "RGBA" { "RGBA" } else { "RGB" },
    }))
}

pub(crate) fn sequence_profile(eng: &NativeEngine) -> Result<SequenceProfile, &'static str> {
    let fmt = rna_str(eng, "scene.render.image_settings.file_format");
    match fmt.as_deref() {
        Some("OPEN_EXR") | Some("OPEN_EXR_MULTILAYER") => {
            let format = if fmt.as_deref() == Some("OPEN_EXR_MULTILAYER") {
                ba_data_abi::frames::FrameFormat::OpenExrMultilayer
            } else {
                ba_data_abi::frames::FrameFormat::OpenExr
            };
            let depth = match rna_str(eng, "scene.render.image_settings.color_depth").as_deref() {
                Some("16") => "16",
                _ => "32",
            };
            let mode = match rna_str(eng, "scene.render.image_settings.color_mode").as_deref() {
                Some("BW") => "BW",
                Some("RGB") => "RGB",
                _ => "RGBA",
            };
            Ok(SequenceProfile::Exr {
                format,
                depth,
                mode,
            })
        }
        _ => sequence_png_profile(eng).map(SequenceProfile::Png),
    }
}

fn png_ihdr_profile(png: &[u8]) -> Option<(u8, u8)> {
    (png.len() > 25 && &png[..8] == b"\x89PNG\r\n\x1a\n" && &png[12..16] == b"IHDR")
        .then(|| (png[24], png[25]))
}

fn png_color_name(color_type: u8) -> &'static str {
    match color_type {
        0 => "grayscale",
        2 => "RGB",
        3 => "palette",
        4 => "grayscale+alpha",
        6 => "RGBA",
        _ => "unknown",
    }
}

#[test]
fn sequence_png_accepts_rgb_rgba_at_8_and_16_bits_only() {
    for depth in ["8", "16"] {
        for mode in ["RGB", "RGBA"] {
            assert!(sequence_png(Some(depth), Some(mode)).is_ok());
        }
    }
    for (depth, mode) in [
        (Some("8"), Some("BW")),
        (Some("16"), Some("BW")),
        (Some("32"), Some("RGB")),
        (Some("16"), Some("GRAY")),
        (None, Some("RGBA")),
    ] {
        assert_eq!(sequence_png(depth, mode), Err("png_settings"));
    }
}

/// Frame container a farm unit is expected to produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FarmFrameFormat {
    Png,
    OpenExr,
    OpenExrMultilayer,
}

/// Frame format one farm unit will produce for the scene's current output settings.
/// Contact-sheet tiles always encode lossless RGBA8 PNG; sequence frames follow
/// `scene.render.image_settings.file_format`.
pub fn farm_unit_format(eng: &NativeEngine, product: Product) -> FarmFrameFormat {
    if product == Product::Tile {
        return FarmFrameFormat::Png;
    }
    match rna_str(eng, "scene.render.image_settings.file_format").as_deref() {
        Some("OPEN_EXR") => FarmFrameFormat::OpenExr,
        Some("OPEN_EXR_MULTILAYER") => FarmFrameFormat::OpenExrMultilayer,
        _ => FarmFrameFormat::Png,
    }
}

/// Render one indivisible farm unit and return its encoded PNG or OpenEXR frame bytes.
///
/// A [`Product::Sequence`] frame is written by Blender's own native writer through
/// `ba_render_frames` into the fresh, private `dir` (never a user path) and read back as the exact
/// PNG the local sequence path would write, so `frame_####` names, colour modes, frame-dependent
/// settings and negative frames need no re-encoding. A [`Product::Tile`] renders through the
/// pixel path and is encoded as a lossless RGBA PNG.
///
/// This is the primitive the daemon's render child calls: no session state, no user output path,
/// no camera override and no format written to the scene beyond the shim's own guard.
pub fn render_farm_unit(
    eng: &mut NativeEngine,
    recipe: Recipe,
    unit: Unit,
    dir: &Path,
) -> Result<Vec<u8>, CommandError> {
    let Some(dims) = recipe.dimensions() else {
        return Err(invalid(
            "The farm recipe is not renderable",
            "Width, height, percentage and samples must all be inside Blender's range.",
        ));
    };
    let engine = rna_str(eng, "scene.render.engine").unwrap_or_default();
    if engine != "CYCLES" {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "A farm unit renders Cycles frames, but this scene's engine is {}",
                if engine.is_empty() {
                    "unknown"
                } else {
                    engine.as_str()
                }
            ),
        )
        .with_hint("Farm rendering handles Cycles only; render other engines locally."));
    }
    if jobs::is_cancelled() {
        return Err(cancelled_render());
    }
    std::fs::create_dir_all(dir).map_err(|e| {
        io_err(
            format!(
                "Could not create the farm scratch directory {}: {}",
                dir.display(),
                e
            ),
            "Check free space and permissions in the session scratch directory.",
        )
    })?;
    let _compositor = super::CpuCompositor::apply(eng, Some("CYCLES"))?;
    let before = super::denoise::fallbacks();
    let rendered = super::denoise::render(eng, Some("CYCLES"), |eng| match recipe.product {
        Product::Sequence => render_sequence_unit(eng, recipe, dims, unit.frame),
        Product::Tile => render_tile_unit(eng, recipe, dims, unit.frame),
    });
    // One slot per unit: give it back before the next unit queues, never across transfer.
    gpu::release_slot();
    let png = rendered?;
    if before != super::denoise::fallbacks() {
        return Err(CommandError::new(
            ErrorCode::BlenderError,
            "GPU denoising failed; a CPU retry cannot satisfy this exact farm recipe",
        ));
    }
    let Some(used) = effective_device(eng) else {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "The farm rendered on a Cycles backend ba does not recognise",
        )
        .with_hint("Render with device CPU or a supported Cycles GPU backend."));
    };
    if recipe.device == Device::Cpu {
        // A CPU recipe may run in a session that has a GPU resolved; it must not have opened it.
        if super::cycles_uses_gpu(eng) {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                "The farm unit's recipe is CPU, but this render used the GPU: one job never \
                 mixes Cycles backends",
            )
            .with_hint(
                "Render with device CPU, or with the device the farm matched the scene to.",
            ));
        }
    } else if used != recipe.device {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "The farm unit rendered on {}, but its recipe is {}: one job never mixes Cycles \
                 backends",
                used.backend(),
                recipe.device.backend()
            ),
        )
        .with_hint("Render with device CPU, or with the device the farm matched the scene to."));
    }
    Ok(png)
}

/// One sequence frame through Blender's native writer into `dir`.
///
/// The recipe's width and height are pre-scale and go with its percentage, exactly as the local
/// chunked path passes them; [`Recipe::dimensions`] is only the resulting pixel size.
fn render_sequence_unit(
    eng: &mut NativeEngine,
    recipe: Recipe,
    [width, height]: [u32; 2],
    frame: i32,
) -> Result<Vec<u8>, CommandError> {
    let profile = sequence_profile(eng).map_err(|_| {
        invalid(
            "Farm sequences require 8- or 16-bit RGB or RGBA PNG output, or OPEN_EXR / OPEN_EXR_MULTILAYER",
            "Set scene.render.image_settings.color_depth to 8 or 16 and color_mode to RGB or RGBA, or choose OPEN_EXR / OPEN_EXR_MULTILAYER.",
        )
    })?;
    let (display_view, wb_active) = scene_display_view(eng);
    match profile {
        SequenceProfile::Png(png_profile) => {
            let out = native_render_one(
                eng,
                Some("CYCLES"),
                Some(frame),
                width as i32,
                height as i32,
                100,
                recipe.samples as i32,
                Some(recipe.device.backend()),
            )?;
            on_farm_frame(frame, 1, 1, 1.0);
            let depth = if png_profile.depth == 16 { "16" } else { "8" };
            let compression =
                rna_i32(eng, "scene.render.image_settings.compression").unwrap_or(15);
            encode_render_output(
                &out,
                &EncodeSettings {
                    format: "PNG",
                    color_mode: png_profile.mode,
                    color_depth: depth,
                    jpeg_quality: 90,
                    png_compression: compression,
                    exr_codec: "ZIP",
                    uncropped_exr_border: None,
                    display_view: &display_view,
                    extra_exr_passes: &[],
                },
            )
        }
        SequenceProfile::Exr {
            format,
            depth,
            mode,
        } => {
            let explicit = super::scene_exr_passes_override(eng)?;
            let (vl_name, requested) = match format {
                ba_data_abi::frames::FrameFormat::OpenExrMultilayer => {
                    super::resolve_exr_aov_passes(eng, explicit.as_deref())
                }
                ba_data_abi::frames::FrameFormat::OpenExr => match explicit {
                    Some(list) => (super::active_view_layer_aov_passes(eng).0, list),
                    None => (String::new(), Vec::new()),
                },
                ba_data_abi::frames::FrameFormat::Png => unreachable!(),
            };
            let exr_codec = rna_str(eng, "scene.render.image_settings.exr_codec")
                .unwrap_or_else(|| "ZIP".into());
            let can_single_pass = !requested.is_empty()
                && !super::bloom::is_active()
                && !(super::compositor_io::is_active() && eng.has_active_compositor())
                && !wb_active;
            let (out, extra_exr_passes) = if can_single_pass {
                super::render_cycles_exr_single_pass(
                    eng,
                    frame,
                    width,
                    height,
                    recipe.samples as i32,
                    -1,
                    Some(recipe.device.backend()),
                    true,
                    None,
                    &vl_name,
                    &requested,
                    &display_view,
                )?
            } else {
                let out = native_render_one(
                    eng,
                    Some("CYCLES"),
                    Some(frame),
                    width as i32,
                    height as i32,
                    100,
                    recipe.samples as i32,
                    Some(recipe.device.backend()),
                )?;
                let extra = super::collect_extra_exr_passes(
                    eng,
                    &out,
                    width,
                    height,
                    recipe.samples as i32,
                    None,
                    &vl_name,
                    &requested,
                    Some(recipe.device.backend()),
                )?;
                (out, extra)
            };
            on_farm_frame(frame, 1, 1, 1.0);
            encode_render_output(
                &out,
                &EncodeSettings {
                    format: format.as_str(),
                    color_mode: mode,
                    color_depth: depth,
                    jpeg_quality: 90,
                    png_compression: 15,
                    exr_codec: &exr_codec,
                    uncropped_exr_border: None,
                    display_view: &display_view,
                    extra_exr_passes: &extra_exr_passes,
                },
            )
        }
    }
}

/// One contact-sheet tile through the pixel path, encoded as a lossless RGBA PNG.
fn render_tile_unit(
    eng: &mut NativeEngine,
    recipe: Recipe,
    [width, height]: [u32; 2],
    frame: i32,
) -> Result<Vec<u8>, CommandError> {
    if recipe.percentage != 100 || [recipe.width, recipe.height] != [width, height] {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "A farm tile recipe must render at 100% of its pixel size",
        )
        .with_hint("This is a farm protocol mismatch; the unit stayed uncommitted."));
    }
    let (mut images, _) = render_tiles_cb(
        eng,
        None,
        std::slice::from_ref(&frame),
        recipe.width as i32,
        recipe.height as i32,
        recipe.samples as i32,
        -1,
        on_farm_frame as FrameCb,
    )?;
    let Some(image) = images.pop() else {
        return Err(CommandError::new(
            ErrorCode::BlenderError,
            format!("The farm render returned no tile for frame {frame}"),
        )
        .with_hint("Check the Blender console for render errors and retry the unit."));
    };
    if (image.width, image.height) != (width, height) {
        return Err(CommandError::new(
            ErrorCode::BlenderError,
            format!(
                "The rendered tile is {}x{}, expected {}x{}",
                image.width, image.height, width, height
            ),
        )
        .with_hint("Keep the tile size fixed for every unit of one sheet."));
    }
    ba_imaging::encode_png_rgba8(
        image.width,
        image.height,
        &image.data,
        ba_imaging::PngChannels::Rgba,
    )
    .map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Could not encode the farm tile PNG: {e}"),
        )
    })
}

// --------------------------------------------------------------------------- //
// The home lane: this actor renders local slices of the same run
// --------------------------------------------------------------------------- //

/// This thread as a render lane. `render` produces one indivisible unit through
/// [`render_farm_unit`]; `verified` accepts a unit's checked PNG (local or remote). A unit is
/// staged by ordinal in a fresh private directory, so no pre-existing file can satisfy it.
pub(crate) struct FarmLane<'a> {
    bundle: Option<&'a Bundle>,
    eng: &'a mut NativeEngine,
    recipe: Recipe,
    dims: [u32; 2],
    /// Requested sequence output profile (PNG or EXR); Tile stays on its own RGBA8 encoder/check.
    expected: Option<SequenceProfile>,
    frames: Vec<i32>,
    dir: PathBuf,
    /// When set (`render.sequence`), every verified frame is immediately
    /// committed atomically (`frame_NNNN.ext.part` -> rename) into this final
    /// `--out_dir` so zero verified frames are ever lost on cancel or failure.
    live_out_dir: Option<PathBuf>,
    elapsed_ms: Vec<u64>,
    staged: Vec<bool>,
    committed: i32,
    /// Whether this actor's lane rendered at least one unit here (the home GPU is only "warm"
    /// if it did).
    rendered_here: bool,
    /// Hard guard preventing any local Home render on remote-only / `--cloud-only` runs.
    forbid_local: bool,
}

impl<'a> FarmLane<'a> {
    fn from_parts(
        eng: &'a mut NativeEngine,
        recipe: Recipe,
        frames: Vec<i32>,
        dir: PathBuf,
        expected: Option<SequenceProfile>,
        forbid_local: bool,
    ) -> Result<Self, CommandError> {
        let Some(dims) = recipe.dimensions() else {
            return Err(invalid(
                "The farm recipe is not renderable",
                "Width, height, percentage and samples must all be inside Blender's range.",
            ));
        };
        std::fs::create_dir_all(&dir).map_err(|e| {
            io_err(
                format!(
                    "Could not create the farm staging directory {}: {}",
                    dir.display(),
                    e
                ),
                "Check free space in the session scratch directory.",
            )
        })?;
        let count = frames.len();
        Ok(Self {
            bundle: None,
            eng,
            recipe,
            dims,
            expected,
            frames,
            dir,
            live_out_dir: None,
            elapsed_ms: vec![0; count],
            staged: vec![false; count],
            committed: 0,
            rendered_here: false,
            forbid_local,
        })
    }

    fn new(
        eng: &'a mut NativeEngine,
        recipe: Recipe,
        frames: Vec<i32>,
        dir: PathBuf,
    ) -> Result<Self, CommandError> {
        let expected = if recipe.product == Product::Sequence {
            Some(sequence_profile(eng).map_err(|_| {
                invalid(
                    "Farm sequences require 8- or 16-bit RGB or RGBA PNG output, or OPEN_EXR / OPEN_EXR_MULTILAYER",
                    "Select RGB or RGBA with 8- or 16-bit depth for PNG, or choose OPEN_EXR / OPEN_EXR_MULTILAYER.",
                )
            })?)
        } else {
            None
        };
        Self::from_parts(eng, recipe, frames, dir, expected, false)
    }

    fn from_meta(
        eng: &'a mut NativeEngine,
        recipe: Recipe,
        frames: Vec<i32>,
        dir: PathBuf,
        meta: &RemoteSceneMeta,
    ) -> Result<Self, CommandError> {
        let expected = if recipe.product == Product::Sequence {
            Some(sequence_profile_from_meta(meta).map_err(|_| {
                invalid(
                    "Farm sequences require 8- or 16-bit RGB or RGBA PNG output, or OPEN_EXR / OPEN_EXR_MULTILAYER",
                    "Select RGB or RGBA with 8- or 16-bit depth for PNG, or choose OPEN_EXR / OPEN_EXR_MULTILAYER.",
                )
            })?)
        } else {
            None
        };
        Self::from_parts(eng, recipe, frames, dir, expected, true)
    }

    /// The ordinal this run holds for `unit`, refusing anything it does not expect.
    fn index(&self, unit: &Unit) -> Result<usize, CommandError> {
        let ordinal = unit.ordinal as usize;
        if unit.recipe_index != 0
            || ordinal >= self.frames.len()
            || self.frames[ordinal] != unit.frame
        {
            return Err(CommandError::new(
                ErrorCode::InternalError,
                format!(
                    "The farm asked for unit {} (frame {}, recipe {}), which this run does not \
                     hold",
                    unit.ordinal, unit.frame, unit.recipe_index
                ),
            )
            .with_hint("This is a farm protocol mismatch; the unit stayed uncommitted."));
        }
        Ok(ordinal)
    }

    fn ext(&self) -> &'static str {
        self.expected
            .map_or("png", |p| p.format().extension())
    }

    /// Check `bytes` and stage it as the unit's image. Only checked bytes are staged.
    fn stage(&mut self, ordinal: usize, bytes: &[u8]) -> Result<(), CommandError> {
        if bytes.is_empty() {
            return Err(CommandError::new(
                ErrorCode::ValidationError,
                "A farm result is empty (0 bytes)",
            ));
        }
        match self.expected {
            Some(SequenceProfile::Exr { format, .. }) => {
                render_plan::checked_exr(
                    bytes,
                    self.dims,
                    format == ba_data_abi::frames::FrameFormat::OpenExrMultilayer,
                )
                .map_err(|e| {
                    CommandError::new(
                        ErrorCode::ValidationError,
                        format!(
                            "A farm result for frame {} is not a valid EXR: {e}",
                            self.frames[ordinal]
                        ),
                    )
                    .with_hint("The unit was not committed; the farm retries it or fails the run.")
                })?;
            }
            other => {
                render_plan::checked_png(bytes, self.dims).map_err(|e| {
                    CommandError::new(
                        ErrorCode::ValidationError,
                        format!(
                            "A farm result for frame {} is not a valid image: {e}",
                            self.frames[ordinal]
                        ),
                    )
                    .with_hint("The unit was not committed; the farm retries it or fails the run.")
                })?;
                if let Some(SequenceProfile::Png(expected)) = other {
                    let Some((depth, color_type)) = png_ihdr_profile(bytes) else {
                        return Err(CommandError::new(
                            ErrorCode::ValidationError,
                            format!(
                                "A farm result for frame {} has no readable PNG header",
                                self.frames[ordinal]
                            ),
                        )
                        .with_hint(
                            "The unit was not committed; the farm retries it or fails the run.",
                        ));
                    };
                    if depth != expected.depth || color_type != expected.color_type {
                        return Err(CommandError::new(
                            ErrorCode::ValidationError,
                            format!(
                                "A farm result for frame {} is {}-bit {} PNG, but the scene requests {}-bit {} output",
                                self.frames[ordinal],
                                depth,
                                png_color_name(color_type),
                                expected.depth,
                                expected.mode
                            ),
                        )
                        .with_hint(
                            "The unit was not committed; render with the scene's PNG bit depth and colour mode, or keep it local.",
                        ));
                    }
                }
            }
        }
        write_bytes(
            &self.dir.join(format!("{ordinal:010}.{}", self.ext())),
            bytes,
        )?;
        if let Some(out_dir) = &self.live_out_dir {
            let format = self
                .expected
                .map_or(ba_data_abi::frames::FrameFormat::Png, |p| p.format());
            commit_frame_atomic(out_dir, self.frames[ordinal], format, bytes)?;
        }
        self.staged[ordinal] = true;
        Ok(())
    }

    #[cfg(test)]
    fn read(&self, ordinal: usize) -> Result<Vec<u8>, CommandError> {
        let path = self.dir.join(format!("{ordinal:010}.{}", self.ext()));
        std::fs::read(&path).map_err(|e| {
            io_err(
                format!(
                    "Could not read the staged farm frame {}: {}",
                    path.display(),
                    e
                ),
                "Check free space in the session scratch directory.",
            )
        })
    }

    /// Every unit of the run was staged and checked; nothing else may be published.
    fn verify_all(&self) -> Result<(), CommandError> {
        let missing: Vec<i32> = self
            .frames
            .iter()
            .enumerate()
            .filter(|(ordinal, _)| !self.staged[*ordinal])
            .map(|(_, frame)| *frame)
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        Err(CommandError::new(
            ErrorCode::BlenderError,
            format!(
                "The farm run finished with {} uncommitted frame(s)",
                missing.len()
            ),
        )
        .with_hint("Only verified frames are published; retry the render.")
        .with_details(json!({"missing": missing})))
    }
}

impl RenderLane for FarmLane<'_> {
    fn scene_label(&self) -> Option<String> {
        let path = self.eng.file_path();
        let leaf = path.rsplit(['/', '\\']).next()?;
        (leaf.len() <= 64 && leaf.ends_with(".blend")).then(|| leaf.to_owned())
    }
    /// Render one unit here. The unit's scratch directory is freshly created under the run's
    /// private staging directory, so a stale file can never count as this unit's output.
    fn render(&mut self, unit: Unit) -> Result<Vec<u8>, CommandError> {
        if self.forbid_local {
            return Err(cloud_only_error(
                "local_render_forbidden",
                Some("local Home rendering is forbidden for remote-only/cloud-only runs"),
                Some(self.recipe.device),
            ));
        }
        let ordinal = self.index(&unit)?;
        if jobs::is_cancelled() {
            return Err(cancelled_render());
        }
        let dir = unique_path(&self.dir, &format!("unit-{ordinal:010}"));
        std::fs::create_dir(&dir).map_err(|e| {
            io_err(
                format!(
                    "Could not create the farm unit directory {}: {}",
                    dir.display(),
                    e
                ),
                "Check free space in the session scratch directory.",
            )
        })?;
        let started = Instant::now();
        let bound = self
            .bundle
            .map(|b| b.bind(self.eng, unit.frame, &dir))
            .transpose()
            .map_err(|e| {
                CommandError::new(ErrorCode::InvalidState, format!("Farm fluid input: {e}"))
            })?;
        let rendered = super::retry_cold_metal(self.recipe.device == Device::Metal, || {
            render_farm_unit(self.eng, self.recipe, unit, &dir)
        });
        if let Some(bound) = bound {
            bound.finish(self.eng)?;
        }
        let _ = std::fs::remove_dir_all(&dir);
        let png = rendered?;
        self.rendered_here = true;
        self.elapsed_ms[ordinal] = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok(png)
    }

    /// A committed unit's checked PNG: stage exactly the bytes that were verified.
    fn verified(&mut self, unit: Unit, png: &[u8], elapsed_ms: u64) -> Result<(), CommandError> {
        let ordinal = self.index(&unit)?;
        if self.staged[ordinal] {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                "Duplicate farm receipt",
            ));
        }
        self.stage(ordinal, png)?;
        self.committed += 1;
        if let Some(scope) = jobs::current_scope() {
            // The span includes verified cache hits and earlier repair passes.
            let (base, total) = super::PROGRESS_SPAN.get();
            if self.recipe.product == Product::Sequence && total > 0 {
                let done = (base + self.committed).min(total);
                scope.record_frame(unit.frame, done, total, done as f32 / total as f32);
            } else {
                let total = self.frames.len() as i32;
                scope.record_frame(
                    unit.frame,
                    self.committed,
                    total,
                    0.95 * self.committed as f32 / total as f32,
                );
            }
        }
        if elapsed_ms > 0 {
            self.elapsed_ms[ordinal] = elapsed_ms;
        }
        Ok(())
    }
}

/// A farm worker's Cycles log stays on that machine; this one holds the same shaders.
fn note_remote_shader_limits(eng: &NativeEngine) {
    if let Ok(worker) = super::discover_cycles_worker() {
        super::render_console::note_warnings(&eng.remote_shader_limit_warnings(&worker));
    }
}

/// Per-invocation receipt: never infer a job's reason from a shared broker snapshot.
#[derive(Default)]
pub(crate) struct Report {
    pub warnings: Vec<String>,
    pub ineligibility: Option<serde_json::Value>,
}

impl Report {
    fn local(&mut self, reason: &'static str, warning: String) {
        self.ineligibility
            .get_or_insert_with(|| json!({"reason":reason}));
        self.warnings.push(warning);
    }

    fn local_export(&mut self, err: &crate::render_export::ExportError) {
        let detail = err.local_detail();
        self.ineligibility.get_or_insert_with(|| match &detail {
            Some(detail) => json!({"reason": err.reason, "detail": detail}),
            None => json!({"reason": err.reason}),
        });
        self.warnings.push(render_plan::export_warning_detail(
            err.reason,
            detail.as_deref(),
        ));
    }

    fn home_only(&mut self, detail: serde_json::Value) {
        let reason = detail["reason"].as_str().unwrap_or("worker_unavailable");
        if let (Some(required), Some(available)) = (
            detail["required_bytes"].as_u64(),
            detail["available_bytes"].as_u64(),
        ) {
            self.warnings.push(format!("Rendered locally ({reason}): worker requires {required} bytes, {available} available."));
        } else {
            self.warnings.push(render_plan::local_warning(reason));
        }
        self.ineligibility.get_or_insert(detail);
    }

    fn ready(&mut self, session: &str, product: Product) -> bool {
        if let Some(reason) = render_plan::with_client(|c| c.ineligible(session, product))
            .unwrap_or(Some("broker_unavailable"))
        {
            self.local(reason, render_plan::local_warning(reason));
            false
        } else {
            true
        }
    }
}

/// A render class the farm leaves on the ordinary local path, reported to the client and to
/// the caller with an actionable warning.
fn stay_local(session: &str, reason: &'static str, report: &mut Report) {
    render_plan::local_only(session, reason);
    report.local(reason, render_plan::skip_warning(reason));
}

// --------------------------------------------------------------------------- //
// render.sequence
// --------------------------------------------------------------------------- //

/// A single checked export for a take. ba_frames still owns cache lookup,
/// run splitting, repair and verification. The broker sees the entire pending
/// list once per attempt, even if the public chunk cap is one.
pub(super) enum SequenceScene {
    Local(Bundle),
    Remote(Box<RemoteScenePin>),
}

pub(super) struct SequenceFarm {
    pub worker: Option<Worker>,
    pub scene: SequenceScene,
    recipe: Recipe,
    format: ba_data_abi::frames::FrameFormat,
    session: String,
    stage: TempDir,
    /// Optional final `--out_dir` where verified frames are atomically
    /// streamed as soon as they arrive so cancellation/failure never loses work.
    pub live_out_dir: Option<PathBuf>,
    pub audio: Option<PathBuf>,
    batch: Option<Batch>,
    pub mixed: bool,
    pub remote_device: Option<Device>,
    pub provenance: ba_data_abi::frames::Provenance,
    pub rendered_here: bool,
    /// Captured before `Client::run` consumes the one-shot thread-local cloud permit.
    pub skip_home: bool,
    wait_for_worker: bool,
    wait_ticket: Option<WaitTicket>,
    extensions: crate::farm_abi::ext::ExtRunSpec,
}

struct Batch {
    stage: TempDir,
    frames: Vec<i32>,
    elapsed_ms: Vec<u64>,
}

/// Packed binary resume sidecar (`BARS0001`, zero JSON) written into `out_dir`
/// only when a sequence farm run exits with partial verified frames, and deleted
/// on full completion. Allows an interrupted run to skip already-committed
/// verified frames cleanly on retry while invalidating automatically whenever
/// the scene, recipe, or format changes.
const RESUME_SIDECAR: &str = ".baku-farm-resume.bin";
const RESUME_MAGIC: &[u8; 8] = b"BARS0001";

fn atomic_write_file(dir: &Path, dst: &Path, bytes: &[u8]) -> Result<(), CommandError> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(1);
    std::fs::create_dir_all(dir).map_err(|e| {
        io_err(
            format!("Could not create output directory {}: {e}", dir.display()),
            "Check output directory permissions and free space.",
        )
    })?;
    let name = dst
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("frame.bin");
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let part = dir.join(format!(".{name}.part.{}.{seq}", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::File::create(&part)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        std::fs::rename(&part, dst)?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&part);
        return Err(io_err(
            format!("Could not commit verified frame {}: {e}", dst.display()),
            "Check output directory permissions and free space.",
        ));
    }
    Ok(())
}

fn commit_frame_atomic(
    out_dir: &Path,
    frame: i32,
    format: ba_data_abi::frames::FrameFormat,
    bytes: &[u8],
) -> Result<(), CommandError> {
    let dst = ba_data_abi::frames::path_for(out_dir, frame, format);
    atomic_write_file(out_dir, &dst, bytes)
}

fn resume_key(
    scene_bytes: Option<&[u8]>,
    pin: Option<&RemoteScenePin>,
    recipe: Recipe,
    format: ba_data_abi::frames::FrameFormat,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(RESUME_MAGIC);
    match (scene_bytes, pin) {
        (Some(bytes), _) => {
            h.update(b"local");
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(blake3::hash(bytes).as_bytes());
        }
        (None, Some(pin)) => {
            h.update(b"remote");
            h.update(&pin.manifest_sha256);
            h.update(&pin.logical_bytes.to_le_bytes());
        }
        (None, None) => {
            h.update(b"empty");
        }
    }
    h.update(&recipe.width.to_le_bytes());
    h.update(&recipe.height.to_le_bytes());
    h.update(&recipe.percentage.to_le_bytes());
    h.update(&recipe.samples.to_le_bytes());
    h.update(recipe.device.backend().as_bytes());
    h.update(format.extension().as_bytes());
    *h.finalize().as_bytes()
}

fn save_resume_sidecar(out_dir: &Path, key: &[u8; 32], frames: &[i32]) {
    if frames.is_empty() {
        return;
    }
    let mut buf = Vec::with_capacity(8 + 32 + 4 + frames.len() * 4);
    buf.extend_from_slice(RESUME_MAGIC);
    buf.extend_from_slice(key);
    buf.extend_from_slice(&(frames.len() as u32).to_le_bytes());
    for &f in frames {
        buf.extend_from_slice(&f.to_le_bytes());
    }
    let _ = atomic_write_file(out_dir, &out_dir.join(RESUME_SIDECAR), &buf);
}

fn load_resume_sidecar(out_dir: &Path, expected_key: &[u8; 32]) -> std::collections::BTreeSet<i32> {
    let mut out = std::collections::BTreeSet::new();
    let Ok(bytes) = std::fs::read(out_dir.join(RESUME_SIDECAR)) else {
        return out;
    };
    if bytes.len() < 44 || &bytes[0..8] != RESUME_MAGIC || &bytes[8..40] != expected_key {
        return out;
    }
    let count = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;
    if bytes.len() != 44 + count.saturating_mul(4) {
        return out;
    }
    for &chunk in bytes[44..].as_chunks::<4>().0 {
        out.insert(i32::from_le_bytes(chunk));
    }
    out
}

pub(super) fn clear_resume_sidecar(out_dir: &Path) {
    let _ = std::fs::remove_file(out_dir.join(RESUME_SIDECAR));
}

impl SequenceFarm {
    pub fn directory(&self) -> &Path {
        self.stage.path()
    }

    pub fn set_live_out_dir(&mut self, dir: &Path) {
        self.live_out_dir = Some(dir.to_path_buf());
    }

    pub fn publish(
        &self,
        frames: &[i32],
        dir: &Path,
        video: Option<&str>,
    ) -> Result<Option<serde_json::Value>, CommandError> {
        let mut files: Vec<_> = frames
            .iter()
            .map(|&frame| {
                (
                    ba_data_abi::frames::path_for(self.directory(), frame, self.format),
                    ba_data_abi::frames::path_for(dir, frame, self.format),
                )
            })
            .collect();
        let cached_json = self.directory().join("frames.json").is_file();
        let cached_bin = self
            .directory()
            .join(ba_data_abi::frames::binary::MANIFEST_FILE)
            .is_file();
        let cached = cached_json || cached_bin;
        if cached_json {
            for name in ["frame-report.json", "frames.json"] {
                files.push((self.directory().join(name), dir.join(name)));
            }
        }
        if cached_bin {
            for name in [
                ba_data_abi::frames::binary::REPORT_FILE,
                ba_data_abi::frames::binary::MANIFEST_FILE,
            ] {
                files.push((self.directory().join(name), dir.join(name)));
            }
        }
        if let Some(video) = video {
            files.push((self.directory().join("video.mp4"), PathBuf::from(video)));
        }
        jobs::stage(super::PUBLISH_STAGE);
        publish_with_retirement(
            &ba_core::engine_abi::platform::runtime_dir(),
            &files,
            || {
                if cached {
                    Ok(Vec::new())
                } else {
                    ba_data_abi::frames::delivery_sidecars(dir)
                }
            },
            jobs::is_cancelled,
        )
        .map_err(|e| {
            if jobs::is_cancelled() {
                cancelled_render()
            } else {
                io_err(
                    format!("Could not publish the farm render: {e}"),
                    "Check output permissions and free space, then retry.",
                )
            }
        })?;
        clear_resume_sidecar(dir);
        crate::render_plan::published()
    }

    pub fn dispatch(
        &mut self,
        eng: &mut NativeEngine,
        missing: Vec<i32>,
        chunk_size: usize,
        calibration: Calibration,
        report: &mut Report,
    ) -> Result<(), CommandError> {
        self.batch = None;
        let skip_home = self.skip_home || render_plan::skip_home();
        self.skip_home = skip_home;
        let is_remote = matches!(&self.scene, SequenceScene::Remote(_));
        if self.worker.is_none() && !skip_home && missing.len() < 2 && !is_remote {
            stay_local(&self.session, "single_frame", report);
            self.rendered_here = true;
            return Ok(());
        }
        let pinned_id = self.worker.as_ref().map(|w| w.id.clone());
        let completed = match match &self.scene {
            SequenceScene::Local(bundle) => run_with_worker_retry(
                eng,
                self.stage.path(),
                self.live_out_dir.as_deref(),
                self.format,
                self.recipe,
                &missing,
                chunk_size as u32,
                calibration,
                &self.session,
                pinned_id.as_deref(),
                skip_home,
                self.wait_for_worker,
                self.wait_ticket.as_mut(),
                &self.extensions,
                Some(&bundle.bytes[..]),
                Some(bundle),
                None,
            ),
            SequenceScene::Remote(pin) => run_with_worker_retry(
                eng,
                self.stage.path(),
                self.live_out_dir.as_deref(),
                self.format,
                self.recipe,
                &missing,
                chunk_size as u32,
                calibration,
                &self.session,
                pinned_id.as_deref(),
                skip_home,
                self.wait_for_worker,
                self.wait_ticket.as_mut(),
                &self.extensions,
                None,
                None,
                Some(pin.as_ref()),
            ),
        }? {
            DispatchResult::Local(reason) => {
                self.wait_ticket.take();
                render_plan::local_only(&self.session, reason);
                report.local(reason, render_plan::local_warning(reason));
                self.rendered_here = true;
                return Ok(());
            }
            DispatchResult::Completed(done) => {
                // Release the FIFO ticket as soon as all remote frames are
                // verified so the next waiter does not wait on local publish/mux.
                self.wait_ticket.take();
                done
            }
        };
        if self.worker.is_none() && matches!(completed.outcome, Outcome::Mixed(_)) {
            self.provenance = ba_data_abi::frames::Provenance::Mixed;
        }
        match completed.outcome {
            Outcome::Complete => {}
            Outcome::Mixed(device) if self.worker.is_some() => {
                // A different native profile rendered the entire take. Report
                // the verified backend even if it changed after preflight.
                if let Some(worker) = &mut self.worker {
                    worker.device = device;
                }
            }
            Outcome::HomeOnly(detail) => report.home_only(detail),
            Outcome::Mixed(other) => {
                let (mixed, remote_device, warning) = classify_mixed_outcome(
                    self.recipe.device,
                    other,
                    calibration,
                    skip_home && !completed.rendered_here,
                );
                self.mixed = mixed;
                self.remote_device = remote_device;
                if let Some(warning) = warning {
                    report.warnings.push(warning);
                }
            }
            Outcome::Local(_) => unreachable!("handled by DispatchResult::Local"),
        }
        self.rendered_here |= completed.rendered_here;
        if !is_remote {
            note_remote_shader_limits(eng);
        }
        self.batch = Some(Batch {
            stage: completed.stage,
            frames: missing,
            elapsed_ms: completed.elapsed_ms,
        });
        Ok(())
    }

    /// Transfer only the requested run into ba_frames' fresh stage. It
    /// can be on a different filesystem from the actor's scratch.
    pub fn supply(&self, run: &[i32], stage: &Path) -> anyhow::Result<Option<Vec<f64>>> {
        let Some(batch) = &self.batch else {
            return Ok(None);
        };
        let mut times = Vec::with_capacity(run.len());
        for &frame in run {
            let index = batch
                .frames
                .binary_search(&frame)
                .map_err(|_| anyhow::anyhow!("frame {frame} outside the pending farm plan"))?;
            std::fs::copy(
                batch
                    .stage
                    .path()
                    .join(format!("{index:010}.{}", self.format.extension())),
                ba_data_abi::frames::path_for(stage, frame, self.format),
            )?;
            times.push(batch.elapsed_ms[index] as f64);
        }
        Ok(Some(times))
    }

    /// Copy the single verified frame at `frame` directly to `dest`.
    fn supply_single(&self, frame: i32, dest: &Path) -> Result<Option<f64>, CommandError> {
        let Some(batch) = &self.batch else {
            return Ok(None);
        };
        let index = batch.frames.binary_search(&frame).map_err(|_| {
            io_err(
                format!("frame {frame} outside the pending farm plan"),
                "Retry the farm render.",
            )
        })?;
        let src = batch
            .stage
            .path()
            .join(format!("{index:010}.{}", self.format.extension()));
        std::fs::copy(&src, dest).map_err(|e| {
            io_err(
                format!("Could not stage the farm render to {}: {e}", dest.display()),
                "Check that the output directory is writable and has free space.",
            )
        })?;
        Ok(Some(batch.elapsed_ms[index] as f64))
    }
}

/// Completed single-still farm dispatch for `render.frame`.
pub(super) struct FrameFarmResult {
    pub render_ms: f64,
    pub device: Option<String>,
    pub rendered_here: bool,
}

/// Dispatch one still frame through the exact same `prepare_sequence` +
/// `SequenceFarm::dispatch` pipeline (single-upload + P2P scene & extension
/// sharing) used by `render.sequence`.
///
/// Returns `Ok(None)` only when `selector` explicitly names `home`/`local`
/// (or neither `selector` nor `use_farm` requested remote dispatch).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_frame(
    ctx: &mut CommandContext<'_>,
    frame: i32,
    resolution: [i32; 3],
    samples: Option<i32>,
    selector: Option<&str>,
    use_farm: bool,
    wait_for_worker: bool,
    calibration: Calibration,
    ext_sources: &[crate::farm_abi::ext::ExtSource],
    bake_actors: bool,
    dest: &Path,
    report: &mut Report,
) -> Result<Option<FrameFarmResult>, CommandError> {
    let skip_home = render_plan::skip_home();
    let active_remote = ctx.state.active_remote_scene(ctx.engine).cloned();
    let chosen_id: Option<String>;
    let effective_selector = match selector {
        Some(sel) if crate::farm_abi::is_home(sel) => {
            if let Some(pin) = &active_remote {
                return Err(remote_only_local_error(&ctx.state.session_id, pin));
            }
            return Ok(None);
        }
        Some(sel) => Some(sel),
        None if active_remote.is_some() && !use_farm && !skip_home => {
            if !ctx.config.farm {
                return Err(remote_only_local_error(
                    &ctx.state.session_id,
                    active_remote.as_ref().unwrap(),
                ));
            }
            None
        }
        None if !use_farm && !skip_home => return Ok(None),
        None if skip_home => None,
        None => {
            let preferred = effective_device(ctx.engine);
            let mut waiter = WorkerWaiter::new();
            let picked_id = loop {
                if jobs::is_cancelled() {
                    return Err(cancelled_render());
                }
                let peers = roster()
                    .map_err(|reason| Roster::default().error(json!({"reason": reason})))?;
                if !ctx.config.farm {
                    return Err(peers.error(json!({"reason": "farm_disabled"})));
                }
                let idle: Vec<&Worker> = peers
                    .workers
                    .iter()
                    .filter(|w| w.state == "idle")
                    .collect();
                if let Some(picked) = idle
                    .iter()
                    .copied()
                    .find(|w| Some(w.device) == preferred)
                    .or_else(|| idle.iter().copied().find(|w| w.device != Device::Cpu))
                    .or_else(|| idle.first().copied())
                {
                    break picked.id.clone();
                }
                let any_busy = peers
                    .workers
                    .iter()
                    .any(|w| is_transient_worker_state(&w.state));
                if !any_busy {
                    return Err(peers.error(json!({"reason": "worker_unavailable"})));
                }
                if !wait_for_worker {
                    return Err(peers.error(json!({"reason": "worker_busy"})));
                }
                waiter.step()?;
            };
            chosen_id = Some(picked_id);
            chosen_id.as_deref()
        }
    };
    let Some(mut farm) = prepare_sequence(
        ctx,
        &[frame],
        resolution,
        samples,
        None,
        effective_selector,
        wait_for_worker,
        ext_sources,
        bake_actors,
        report,
    )?
    else {
        if skip_home {
            let reason = report
                .ineligibility
                .as_ref()
                .and_then(|d| d["reason"].as_str())
                .unwrap_or("worker_unavailable");
            return Err(cloud_only_error(reason, None, effective_device(ctx.engine)));
        }
        return Err(worker_error(
            report
                .ineligibility
                .clone()
                .unwrap_or_else(|| json!({"reason": "worker_unavailable"})),
        ));
    };
    farm.dispatch(ctx.engine, vec![frame], 1, calibration, report)?;
    let Some(render_ms) = farm.supply_single(frame, dest)? else {
        if skip_home {
            let reason = report
                .ineligibility
                .as_ref()
                .and_then(|d| d["reason"].as_str())
                .unwrap_or("worker_unavailable");
            return Err(cloud_only_error(reason, None, Some(farm.recipe.device)));
        }
        return Err(worker_error(
            report
                .ineligibility
                .clone()
                .unwrap_or_else(|| json!({"reason": "worker_unavailable"})),
        ));
    };
    let device = farm
        .worker
        .as_ref()
        .map(|w| w.device)
        .or(farm.remote_device)
        .map(|d| d.backend().to_owned());
    Ok(Some(FrameFarmResult {
        render_ms,
        device,
        rendered_here: farm.rendered_here,
    }))
}

fn roster() -> Result<Roster, &'static str> {
    roster_for(None)
}

fn roster_for(waiter: Option<[u8; 16]>) -> Result<Roster, &'static str> {
    render_plan::with_client(|c| c.roster_for(waiter)).unwrap_or(Err("broker_unavailable"))
}

/// RAII FIFO admission ticket for a single pinned `--worker` invocation.
/// Kept alive across `resolve_worker_waiting`, scene sealing, and all
/// mid-batch preemption retries so the oldest waiting caller is strictly
/// admitted first; dropped (and withdrawn on Home) immediately on completion,
/// error, or cancellation.
struct WaitTicket {
    id: [u8; 16],
    worker_id: Option<String>,
}

impl WaitTicket {
    fn new() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let mut h = blake3::Hasher::new();
        h.update(b"baku/farm/waiter/1");
        h.update(&std::process::id().to_le_bytes());
        h.update(&seq.to_le_bytes());
        h.update(&nanos.to_le_bytes());
        let digest = h.finalize();
        let mut id = [0u8; 16];
        id.copy_from_slice(&digest.as_bytes()[..16]);
        Self {
            id,
            worker_id: None,
        }
    }

    fn refresh(&mut self, worker_id: &str) -> Result<usize, &'static str> {
        if self.worker_id.as_deref() != Some(worker_id) {
            if let Some(prev) = self.worker_id.take() {
                render_plan::with_client(|c| c.release_worker_waiter(&prev, self.id));
            }
            self.worker_id = Some(worker_id.to_owned());
        }
        render_plan::with_client(|c| c.queue_worker(worker_id, self.id)).unwrap_or(Ok(0))
    }
}

impl Drop for WaitTicket {
    fn drop(&mut self) {
        if let Some(worker_id) = self.worker_id.take() {
            render_plan::with_client(|c| c.release_worker_waiter(&worker_id, self.id));
        }
    }
}

pub(super) fn worker_error(detail: serde_json::Value) -> CommandError {
    roster().unwrap_or_default().error(detail)
}

/// Fail-fast, actionable refusal for `--cloud-only` (`skip_home`) runs whenever
/// no compatible cloud worker can execute the render. Never falls back to Home.
pub(super) fn cloud_only_error(
    reason: &str,
    detail: Option<&str>,
    requested: Option<Device>,
) -> CommandError {
    const PREFIX: &str = "cloud-only render refused: ";
    let message = if let Some(d) = detail.filter(|s| !s.is_empty()) {
        if d.starts_with(PREFIX) {
            d.to_owned()
        } else {
            format!("{PREFIX}{d}")
        }
    } else {
        match reason {
            "no_compatible_worker" => match requested {
                Some(Device::Cpu) => {
                    format!(
                        "{PREFIX}no compatible cloud worker (scene requested CPU; if targeting a GPU cloud worker, pass --device GPU)"
                    )
                }
                Some(dev) => {
                    format!(
                        "{PREFIX}no compatible cloud worker for requested {} device",
                        dev.backend()
                    )
                }
                None => format!("{PREFIX}no compatible cloud worker"),
            },
            "farm_disabled" => format!("{PREFIX}farm rendering is disabled in session config"),
            "broker_offline" | "broker_unavailable" => {
                format!("{PREFIX}Home farm broker is unavailable ({reason})")
            }
            "session_not_granted" => {
                format!("{PREFIX}no active cloud permit or session grant ({reason})")
            }
            "worker_unavailable" | "worker_offline" | "worker_busy" => {
                format!("{PREFIX}no compatible cloud worker is available ({reason})")
            }
            "scene_unavailable" => {
                format!("{PREFIX}scene could not be sealed for cloud rendering")
            }
            "not_cycles" => {
                format!("{PREFIX}only Cycles renders can run on cloud workers (not_cycles)")
            }
            "unknown_device" => {
                format!("{PREFIX}the Cycles compute backend could not be identified (unknown_device)")
            }
            "local_render_forbidden" => {
                format!("{PREFIX}local Home rendering is forbidden when --cloud-only is set")
            }
            _ => {
                let raw = render_plan::skip_warning(reason);
                let stripped = raw.strip_prefix("Rendered locally: ").unwrap_or(&raw);
                format!("{PREFIX}{stripped} ({reason})")
            }
        }
    };
    let hint = match reason {
        "no_compatible_worker" if requested == Some(Device::Cpu) => {
            "Pass --device GPU (or set scene.cycles.device = 'GPU') for GPU cloud workers, or check `ba status` for worker compatibility."
        }
        "not_cycles" => {
            "Set scene.render.engine = 'CYCLES' or pass --engine CYCLES for cloud-only renders."
        }
        "farm_disabled" => "Enable farm rendering in config before running with --cloud-only.",
        _ => {
            "Local fallback is disabled by --cloud-only. Check `ba status` and fix the reported issue, or omit --cloud-only to allow local rendering."
        }
    };
    let mut details = json!({ "reason": reason });
    if let Some(d) = detail.filter(|s| !s.is_empty()) {
        details["detail"] = json!(d);
    }
    CommandError::new(ErrorCode::InvalidState, message)
        .with_hint(hint)
        .with_details(details)
}

fn is_transient_worker_state(state: &str) -> bool {
    matches!(
        state,
        "rendering" | "staging" | "reserved" | "yielded" | "warming" | "calibrating" | "reconnecting"
    ) || crate::farm_abi::remote_run::RemoteRunStage::is_active_worker_state(state)
}

fn is_retryable_worker_reason(reason: &str) -> bool {
    matches!(
        reason,
        "worker_busy"
            | "local_priority"
            | "warming"
            | "broker_busy"
            | "worker_offline"
            | "broker_offline"
            | "daemon_restarting"
    )
}

struct VerifiedBatch {
    stage: TempDir,
    elapsed_ms: Vec<u64>,
    rendered_here: bool,
    outcome: Outcome,
}

enum DispatchResult {
    Completed(VerifiedBatch),
    Local(&'static str),
}

/// Move every verified unit staged during one attempt into the persistent
/// `batch_dir` at its original index so subsequent retries after `worker_busy`
/// or `local_priority` only request the still-missing frames.
fn harvest_verified_frames(
    lane: &FarmLane<'_>,
    remaining_indices: &[usize],
    batch_dir: &Path,
    done: &mut [bool],
    elapsed_ms: &mut [u64],
) -> Result<(), CommandError> {
    let ext = lane.ext();
    for (attempt_ord, &orig_idx) in remaining_indices.iter().enumerate() {
        if !lane.staged[attempt_ord] || done[orig_idx] {
            continue;
        }
        let src = lane.dir.join(format!("{attempt_ord:010}.{ext}"));
        let dst = batch_dir.join(format!("{orig_idx:010}.{ext}"));
        if std::fs::rename(&src, &dst).is_err() {
            std::fs::copy(&src, &dst).map_err(|e| {
                io_err(
                    format!(
                        "Could not preserve verified farm frame {}: {e}",
                        dst.display()
                    ),
                    "Check free space in the session scratch directory.",
                )
            })?;
        }
        done[orig_idx] = true;
        elapsed_ms[orig_idx] = lane.elapsed_ms[attempt_ord];
    }
    Ok(())
}

/// Decide whether a pinned-worker refusal should wait & retry or fail fast with
/// its exact unredacted reason (`worker_busy`, `local_priority`, etc.).
fn pinned_retry_or_error(
    worker_id: &str,
    detail: serde_json::Value,
    wait_for_worker: bool,
    all_done: bool,
    waiter: &mut WorkerWaiter,
    mut ticket: Option<&mut WaitTicket>,
) -> Result<bool, CommandError> {
    let reason = detail["reason"].as_str().unwrap_or("worker_unavailable");
    let waiter_id = ticket.as_deref().map(|t| t.id);
    let transient_race = matches!(reason, "no_compatible_worker" | "worker_unavailable")
        .then(|| pinned_worker_transient_status(worker_id, waiter_id))
        .flatten();
    if wait_for_worker && (is_retryable_worker_reason(reason) || transient_race.is_some()) {
        if all_done {
            return Ok(true);
        }
        if let Some(t) = ticket.as_deref_mut() {
            // Refresh immediately on preemption so our original head-of-line
            // FIFO position stays live across the backoff step.
            let _ = t.refresh(worker_id);
        }
        waiter.step()?;
        wait_for_pinned_worker_idle(worker_id, waiter, ticket)?;
        waiter.reset();
        return Ok(false);
    }
    if let Some(transient_reason) = transient_race {
        return Err(worker_error(
            json!({"reason": transient_reason, "worker": worker_id}),
        ));
    }
    Err(worker_error(detail))
}

/// Shared farm dispatch loop for `render.sequence`, `render.frame`, and
/// `render.contact_sheet`. Enforces strict zero-local-fallback for pinned
/// `--worker <remote>` and `--cloud-only` (`skip_home`) runs, waits politely
/// and retries on transient `worker_busy` / `local_priority` / `warming` /
/// `broker_busy` (unless `wait_for_worker` is false), and preserves any
/// already-verified frames across retries.
#[allow(clippy::too_many_arguments)]
fn run_with_worker_retry(
    eng: &mut NativeEngine,
    parent_dir: &Path,
    live_out_dir: Option<&Path>,
    format: ba_data_abi::frames::FrameFormat,
    recipe: Recipe,
    frames: &[i32],
    chunk_size: u32,
    calibration: Calibration,
    session: &str,
    pinned_id: Option<&str>,
    skip_home: bool,
    wait_for_worker: bool,
    mut ticket: Option<&mut WaitTicket>,
    extensions: &crate::farm_abi::ext::ExtRunSpec,
    scene_bytes: Option<&[u8]>,
    bundle: Option<&Bundle>,
    pin: Option<&RemoteScenePin>,
) -> Result<DispatchResult, CommandError> {
    let forbid_local = skip_home || pinned_id.is_some() || pin.is_some();
    let batch_stage = TempDir(unique_path(parent_dir, "pending"));
    std::fs::create_dir_all(batch_stage.path()).map_err(|e| {
        io_err(
            format!("Cannot stage farm frames: {e}"),
            "Check the session scratch directory.",
        )
    })?;
    let mut done = vec![false; frames.len()];
    let mut elapsed_ms = vec![0u64; frames.len()];
    let mut rendered_here = false;
    let mut waiter = WorkerWaiter::new();
    let rkey = resume_key(scene_bytes, pin, recipe, format);
    // Resume cleanly from any previously committed verified frames matching
    // this exact scene + recipe + format in `live_out_dir`.
    if let Some(out_dir) = live_out_dir {
        let resumable = load_resume_sidecar(out_dir, &rkey);
        if !resumable.is_empty()
            && let Some(dims) = recipe.dimensions()
        {
            for (idx, &frame) in frames.iter().enumerate() {
                if !resumable.contains(&frame) {
                    continue;
                }
                let path = ba_data_abi::frames::path_for(out_dir, frame, format);
                let Ok(bytes) = std::fs::read(&path) else {
                    continue;
                };
                let valid = if format.is_exr() {
                    render_plan::checked_exr(
                        &bytes,
                        dims,
                        format == ba_data_abi::frames::FrameFormat::OpenExrMultilayer,
                    )
                    .is_ok()
                } else {
                    render_plan::checked_png(&bytes, dims).is_ok()
                };
                if valid {
                    let dst = batch_stage
                        .path()
                        .join(format!("{idx:010}.{}", format.extension()));
                    if std::fs::write(&dst, &bytes).is_ok() {
                        done[idx] = true;
                    }
                }
            }
        }
    }
    let persist_partial = |done: &[bool]| {
        if let Some(out_dir) = live_out_dir {
            let committed: Vec<i32> = frames
                .iter()
                .enumerate()
                .filter_map(|(i, &f)| done[i].then_some(f))
                .collect();
            save_resume_sidecar(out_dir, &rkey, &committed);
        }
    };
    loop {
        if jobs::is_cancelled() {
            return Err(cancelled_render());
        }
        let remaining_indices: Vec<usize> = (0..frames.len()).filter(|&i| !done[i]).collect();
        if remaining_indices.is_empty() {
            return Ok(DispatchResult::Completed(VerifiedBatch {
                stage: batch_stage,
                elapsed_ms,
                rendered_here,
                outcome: Outcome::Complete,
            }));
        }
        let remaining_frames: Vec<i32> = remaining_indices.iter().map(|&i| frames[i]).collect();
        let attempt_stage = TempDir(unique_path(parent_dir, "attempt"));
        let mut lane = match pin {
            Some(pin) => FarmLane::from_meta(
                eng,
                recipe,
                remaining_frames,
                attempt_stage.path().to_owned(),
                &pin.meta,
            )?,
            None => FarmLane::new(
                eng,
                recipe,
                remaining_frames,
                attempt_stage.path().to_owned(),
            )?,
        };
        lane.bundle = bundle;
        lane.forbid_local = forbid_local;
        lane.live_out_dir = live_out_dir.map(Path::to_path_buf);
        let spec = RunSpec {
            worker: pinned_id.map(str::to_owned),
            calibration,
            session: session.to_owned(),
            job: jobs::current_job_id(),
            recipe,
            frames: lane.frames.clone(),
            chunk_size,
            extensions: extensions.clone(),
        };
        let waiter_id = ticket.as_deref().map(|t| t.id);
        let run_res = match pin {
            Some(pin) => render_plan::run_pinned(&spec, pin, &mut lane, waiter_id),
            None => render_plan::run_as_waiter(
                &spec,
                scene_bytes.unwrap_or(&[]),
                &mut lane,
                waiter_id,
            ),
        };
        if forbid_local && lane.rendered_here {
            return Err(if skip_home || pin.is_some() {
                cloud_only_error(
                    "local_render_forbidden",
                    Some("local Home frame was produced during a --cloud-only run"),
                    Some(recipe.device),
                )
            } else {
                worker_error(json!({
                    "reason": "local_render_forbidden",
                    "detail": "local Home frame was produced during a pinned --worker run",
                }))
            });
        }
        let outcome = match run_res {
            Ok(outcome) => outcome,
            Err(e) => {
                let _ = harvest_verified_frames(
                    &lane,
                    &remaining_indices,
                    batch_stage.path(),
                    &mut done,
                    &mut elapsed_ms,
                );
                persist_partial(&done);
                let Some(worker_id) = pinned_id else {
                    return Err(e);
                };
                if e.code == ErrorCode::JobCancelled {
                    return Err(e);
                }
                let detail = e
                    .details
                    .unwrap_or_else(|| json!({"reason": "worker_unavailable"}));
                let all_done = done.iter().all(|&d| d);
                if pinned_retry_or_error(
                    worker_id,
                    detail,
                    wait_for_worker,
                    all_done,
                    &mut waiter,
                    ticket.as_deref_mut(),
                )?
                {
                    return Ok(DispatchResult::Completed(VerifiedBatch {
                        stage: batch_stage,
                        elapsed_ms,
                        rendered_here,
                        outcome: Outcome::Complete,
                    }));
                }
                continue;
            }
        };
        match outcome {
            Outcome::Local(reason) if pin.is_some() => {
                return Err(cloud_only_error(reason, None, Some(recipe.device)));
            }
            Outcome::HomeOnly(detail) if pin.is_some() => {
                let reason = detail["reason"].as_str().unwrap_or("worker_unavailable");
                let extra = detail["detail"].as_str();
                return Err(cloud_only_error(reason, extra, Some(recipe.device)));
            }
            Outcome::Local(reason) if pinned_id.is_some() => {
                let worker_id = pinned_id.unwrap_or_default();
                harvest_verified_frames(
                    &lane,
                    &remaining_indices,
                    batch_stage.path(),
                    &mut done,
                    &mut elapsed_ms,
                )?;
                let all_done = done.iter().all(|&d| d);
                if pinned_retry_or_error(
                    worker_id,
                    json!({"reason": reason}),
                    wait_for_worker,
                    all_done,
                    &mut waiter,
                    ticket.as_deref_mut(),
                )? {
                    return Ok(DispatchResult::Completed(VerifiedBatch {
                        stage: batch_stage,
                        elapsed_ms,
                        rendered_here,
                        outcome: Outcome::Complete,
                    }));
                }
                continue;
            }
            Outcome::HomeOnly(detail) if pinned_id.is_some() => {
                let worker_id = pinned_id.unwrap_or_default();
                harvest_verified_frames(
                    &lane,
                    &remaining_indices,
                    batch_stage.path(),
                    &mut done,
                    &mut elapsed_ms,
                )?;
                let all_done = done.iter().all(|&d| d);
                if pinned_retry_or_error(
                    worker_id,
                    detail,
                    wait_for_worker,
                    all_done,
                    &mut waiter,
                    ticket.as_deref_mut(),
                )?
                {
                    return Ok(DispatchResult::Completed(VerifiedBatch {
                        stage: batch_stage,
                        elapsed_ms,
                        rendered_here,
                        outcome: Outcome::Complete,
                    }));
                }
                continue;
            }
            Outcome::Local(reason) if skip_home => {
                return Err(cloud_only_error(reason, None, Some(recipe.device)));
            }
            Outcome::HomeOnly(detail) if skip_home => {
                let reason = detail["reason"].as_str().unwrap_or("worker_unavailable");
                let extra = detail["detail"].as_str();
                return Err(cloud_only_error(reason, extra, Some(recipe.device)));
            }
            Outcome::Local(reason) => return Ok(DispatchResult::Local(reason)),
            other => {
                lane.verify_all()?;
                harvest_verified_frames(
                    &lane,
                    &remaining_indices,
                    batch_stage.path(),
                    &mut done,
                    &mut elapsed_ms,
                )?;
                if jobs::is_cancelled() {
                    return Err(cancelled_render());
                }
                rendered_here |= lane.rendered_here;
                return Ok(DispatchResult::Completed(VerifiedBatch {
                    stage: batch_stage,
                    elapsed_ms,
                    rendered_here,
                    outcome: other,
                }));
            }
        }
    }
}

fn error_reason(err: &CommandError) -> Option<&str> {
    err.details.as_ref()?.get("reason")?.as_str()
}

fn pinned_worker_transient_status(
    worker_id: &str,
    waiter_id: Option<[u8; 16]>,
) -> Option<&'static str> {
    match roster_for(waiter_id) {
        Err("broker_offline" | "broker_unavailable") => Some("broker_offline"),
        Err(_) => None,
        Ok(peers) => {
            if let Some(w) = peers.workers.iter().find(|w| w.id == worker_id) {
                return is_transient_worker_state(&w.state).then_some("worker_busy");
            }
            if peers.offline.iter().any(|w| w.id == worker_id) {
                return Some("worker_offline");
            }
            None
        }
    }
}

/// Polite, cancel-responsive backoff helper that emits periodic
/// `waiting_for_worker` job stage heartbeats while queued behind a busy,
/// locally-preempted, or briefly disconnected/restarting farm worker.
struct WorkerWaiter {
    delay: std::time::Duration,
    last_stage: Option<std::time::Instant>,
}

impl WorkerWaiter {
    const MIN_DELAY: std::time::Duration = std::time::Duration::from_millis(50);
    const MAX_DELAY: std::time::Duration = std::time::Duration::from_secs(1);
    const CANCEL_SLICE: std::time::Duration = std::time::Duration::from_millis(25);
    const HEARTBEAT: std::time::Duration = std::time::Duration::from_secs(2);

    fn new() -> Self {
        Self {
            delay: Self::MIN_DELAY,
            last_stage: None,
        }
    }

    fn reset(&mut self) {
        self.delay = Self::MIN_DELAY;
    }

    fn step(&mut self) -> Result<(), CommandError> {
        if jobs::is_cancelled() {
            return Err(cancelled_render());
        }
        let now = std::time::Instant::now();
        if self
            .last_stage
            .is_none_or(|prev| now.duration_since(prev) >= Self::HEARTBEAT)
        {
            jobs::stage("waiting_for_worker");
            self.last_stage = Some(now);
        }
        let mut remaining = self.delay;
        while !remaining.is_zero() {
            let slice = remaining.min(Self::CANCEL_SLICE);
            std::thread::sleep(slice);
            if jobs::is_cancelled() {
                return Err(cancelled_render());
            }
            remaining = remaining.saturating_sub(slice);
        }
        self.delay = (self.delay * 2).min(Self::MAX_DELAY);
        Ok(())
    }
}

fn resolve_worker_waiting(
    selector: &str,
    farm_enabled: bool,
    wait: bool,
) -> Result<(Option<Worker>, Option<WaitTicket>), CommandError> {
    let mut waiter = WorkerWaiter::new();
    let mut ticket = wait.then(WaitTicket::new);
    loop {
        if jobs::is_cancelled() {
            return Err(cancelled_render());
        }
        let waiter_id = ticket.as_ref().map(|t| t.id);
        let peers = match roster_for(waiter_id) {
            Ok(peers) => peers,
            Err("broker_offline") if wait && farm_enabled => {
                waiter.step()?;
                continue;
            }
            Err(reason) => {
                return Err(Roster::default().error(json!({"reason": reason})));
            }
        };
        match peers.resolve(selector) {
            Ok(Some(worker)) => {
                if !farm_enabled {
                    return Err(peers.error(json!({"reason": "farm_disabled"})));
                }
                if let Some(t) = ticket.as_mut() {
                    match t.refresh(&worker.id) {
                        Ok(0) => {}
                        Ok(_) | Err("broker_offline" | "broker_unavailable") => {
                            waiter.step()?;
                            continue;
                        }
                        Err(reason) => {
                            return Err(peers.error(json!({"reason": reason})));
                        }
                    }
                }
                return Ok((Some(worker.clone()), ticket));
            }
            Ok(None) => {
                if !farm_enabled {
                    return Err(peers.error(json!({"reason": "farm_disabled"})));
                }
                return Ok((None, None));
            }
            Err(err) => {
                if !farm_enabled {
                    return Err(peers.error(json!({"reason": "farm_disabled"})));
                }
                let reason = error_reason(&err);
                if !wait || !reason.is_some_and(is_retryable_worker_reason) {
                    return Err(err);
                }
                let matched_id = err
                    .details
                    .as_ref()
                    .and_then(|d| d.get("worker"))
                    .and_then(serde_json::Value::as_str);
                let transient = matched_id.is_some_and(|id| {
                    if reason == Some("worker_offline") {
                        peers.offline.iter().any(|w| w.id == id)
                    } else {
                        peers
                            .workers
                            .iter()
                            .find(|w| w.id == id)
                            .is_some_and(|w| is_transient_worker_state(&w.state))
                    }
                });
                if !transient {
                    return Err(err);
                }
                if let (Some(t), Some(id)) = (ticket.as_mut(), matched_id) {
                    let _ = t.refresh(id);
                }
                waiter.step()?;
            }
        }
    }
}

fn wait_for_pinned_worker_idle(
    worker_id: &str,
    waiter: &mut WorkerWaiter,
    mut ticket: Option<&mut WaitTicket>,
) -> Result<(), CommandError> {
    loop {
        if jobs::is_cancelled() {
            return Err(cancelled_render());
        }
        let mut head = true;
        if let Some(t) = ticket.as_deref_mut() {
            match t.refresh(worker_id) {
                Ok(pos) => head = pos == 0,
                Err("broker_offline" | "broker_unavailable") => {
                    waiter.step()?;
                    continue;
                }
                Err(reason) => {
                    return Err(Roster::default().error(json!({"reason": reason})));
                }
            }
        }
        let waiter_id = ticket.as_deref().map(|t| t.id);
        let peers = match roster_for(waiter_id) {
            Ok(peers) => peers,
            Err("broker_offline" | "broker_unavailable") => {
                waiter.step()?;
                continue;
            }
            Err(reason) => {
                return Err(Roster::default().error(json!({"reason": reason})));
            }
        };
        match peers.resolve(worker_id) {
            Ok(Some(_)) if head => return Ok(()),
            Ok(Some(_)) => waiter.step()?,
            Ok(None) => return Err(peers.error(json!({"reason": "worker_unavailable"}))),
            Err(err) => {
                let reason = error_reason(&err);
                if !reason.is_some_and(is_retryable_worker_reason) {
                    return Err(err);
                }
                let transient = if reason == Some("worker_offline") {
                    peers.offline.iter().any(|w| w.id == worker_id)
                } else {
                    peers
                        .workers
                        .iter()
                        .find(|w| w.id == worker_id)
                        .is_some_and(|w| is_transient_worker_state(&w.state))
                };
                if !transient {
                    return Err(err);
                }
                waiter.step()?;
            }
        }
    }
}

/// Append absolute local `ExtSource` entries discovered from this session's
/// standard `ba_ext` search directories (`BA_EXTENSIONS_DIR`, `BAKU_EXTENSIONS`,
/// `BAKU_SESSION_EXTENSIONS`, `<cwd>/.baku/extensions`, and the user data dir)
/// plus `extensions_project`.
///
/// The home farm broker runs as a separate daemon process and does not inherit
/// a session's `BA_EXTENSIONS_DIR` or working directory; forwarding discovered
/// paths as `ExtSource` entries lets each session ship its own loaded extension
/// build without requiring a redundant `--ext-source` flag. Explicit
/// `--ext-source` overrides stay first and always win.
pub(crate) fn augment_ext_sources_from_session(
    required: &[crate::farm_abi::ext::ExtRequirement],
    explicit: &[crate::farm_abi::ext::ExtSource],
    extensions_project: Option<&Path>,
) -> Vec<crate::farm_abi::ext::ExtSource> {
    let mut out = explicit.to_vec();
    if required.is_empty() {
        return out;
    }
    let mut extra_dirs = Vec::new();
    if let Some(proj) = extensions_project {
        extra_dirs.push(proj.to_path_buf());
        extra_dirs.push(proj.join(".baku").join("extensions"));
    }
    let cwd = std::env::current_dir().ok();
    let (discovered, _) = ba_data_abi::ext::native_v2::discover_manifests(&extra_dirs, cwd.as_deref());
    for req in required {
        if out.iter().any(|s| s.id == req.id && s.target.is_none()) {
            continue;
        }
        if let Some(manifest) = discovered.iter().find(|m| m.id == req.id) {
            let abs = std::path::absolute(&manifest.root_dir)
                .unwrap_or_else(|_| manifest.root_dir.clone());
            out.push(crate::farm_abi::ext::ExtSource {
                id: manifest.id.clone(),
                source: abs.to_string_lossy().into_owned(),
                target: None,
            });
        }
    }
    out
}

pub(super) fn parse_ext_options(
    params: &serde_json::Value,
) -> Result<(Vec<crate::farm_abi::ext::ExtSource>, bool), CommandError> {
    let bake_actors = params
        .get("bake_actors")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let require_explicit = params
        .get("require_extensions")
        .and_then(serde_json::Value::as_bool);
    if bake_actors && require_explicit == Some(true) {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "--require-extensions and --bake-actors are mutually exclusive",
        )
        .with_hint("Omit --bake-actors to run live native extensions on workers, or omit --require-extensions to bake actor geometry."));
    }
    let mut sources = Vec::new();
    if let Some(arr) = params.get("ext_sources").and_then(serde_json::Value::as_array) {
        for item in arr {
            let Some(raw) = item.as_str() else {
                return Err(CommandError::new(
                    ErrorCode::ValidationError,
                    "ext_sources entries must be strings of the form <ID>=<PATH|URL>",
                ));
            };
            let parsed = crate::farm_abi::ext::parse_ext_source_flag(raw).map_err(|msg| {
                CommandError::new(ErrorCode::ValidationError, msg)
                    .with_hint("Use --ext-source <ID>=<PATH|URL> or --ext-source <ID>@<TARGET>=<PATH|URL>.")
            })?;
            sources.push(parsed);
        }
    }
    Ok((sources, bake_actors))
}

fn check_extensions_for_targets(
    required: &[crate::farm_abi::ext::ExtRequirement],
    sources: &[crate::farm_abi::ext::ExtSource],
    targets: &[crate::farm_abi::ext::ExtCaps],
) -> Result<(), CommandError> {
    if required.is_empty() || targets.is_empty() {
        return Ok(());
    }
    if let Some(res) =
        render_plan::with_client(|c| c.preflight_extensions(required, sources, targets))
    {
        res?;
    }
    Ok(())
}

/// Fail-loud refusal when a session holds a remote-only pinned scene but the
/// caller requested local rendering or did not enable any remote dispatch path.
pub(super) fn remote_only_local_error(session: &str, pin: &RemoteScenePin) -> CommandError {
    CommandError::new(
        ErrorCode::InvalidState,
        format!(
            "Session '{}' holds a remote-only pinned scene (manifest {}, seeder {}); render with --provider ... --cloud-only (or --worker {}), or re-run with --pull-scene <path>.",
            session,
            pin.manifest_hex(),
            pin.seeder_hex(),
            pin.seeder_hex()
        ),
    )
    .with_hint(
        "Use --provider <provider> --cloud-only (or --worker <seeder>) to render against the pinned remote scene, or re-run the run with --pull-scene <path> to download it locally.",
    )
    .with_details(json!({
        "reason": "remote_only_scene",
        "manifest_sha256": pin.manifest_hex(),
        "seeder": pin.seeder_hex(),
    }))
}

/// Resolve the requested output format for a pinned remote scene and refuse
/// explicit changes that the sealed scene cannot honour.
pub(super) fn remote_file_format(
    params: &serde_json::Value,
    pin: &RemoteScenePin,
) -> Result<ba_data_abi::frames::FrameFormat, CommandError> {
    let meta = &pin.meta;
    let explicit = super::get_str(params, "file_format")?;
    let format = match explicit {
        Some(raw) => ba_data_abi::frames::FrameFormat::parse(raw).map_err(|_| {
            super::invalid(
                format!("Unsupported file_format '{raw}'"),
                "Use one of: PNG, OPEN_EXR, OPEN_EXR_MULTILAYER.",
            )
        })?,
        None => ba_data_abi::frames::FrameFormat::parse(&meta.file_format).map_err(|_| {
            CommandError::new(
                ErrorCode::InternalError,
                format!(
                    "Pinned remote scene has unsupported file_format '{}'",
                    meta.file_format
                ),
            )
        })?,
    };
    if format.as_str() != meta.file_format {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Pinned remote scene '{}' was sealed with file_format {}, but this request passed '{}': file_format is baked into the sealed remote scene.",
                pin.manifest_hex(),
                meta.file_format,
                format.as_str()
            ),
        )
        .with_hint(
            "Re-run the scene with `ba run ... --cloud-only --file_format <FORMAT>` or a warm edit `ba run - --session S ... --file_format <FORMAT>` so the sealed remote scene matches the requested format.",
        )
        .with_details(json!({
            "reason": "remote_format_mismatch",
            "sealed": meta.file_format.clone(),
            "requested": format.as_str(),
        })));
    }
    if let Err(reason) = sequence_profile_from_meta(meta) {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!("Pinned remote scene has invalid output profile ({reason})"),
        )
        .with_hint(
            "Re-seal the remote scene with 8- or 16-bit RGB/RGBA PNG or OPEN_EXR / OPEN_EXR_MULTILAYER output.",
        )
        .with_details(json!({"reason": reason})));
    }
    Ok(format)
}

/// Resolve `film_transparent` for a pinned remote scene, refusing explicit
/// changes against the sealed metadata.
pub(super) fn remote_film_transparent(
    params: &serde_json::Value,
    pin: &RemoteScenePin,
) -> Result<bool, CommandError> {
    let meta = &pin.meta;
    if let Some(value) = super::get_bool(params, "film_transparent")?
        && value != meta.film_transparent
    {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Pinned remote scene '{}' was sealed with film_transparent {}, but this request passed {}: film_transparent is baked into the sealed remote scene.",
                pin.manifest_hex(),
                meta.film_transparent,
                value
            ),
        )
        .with_hint(
            "Re-run the scene with `ba run ... --cloud-only --film_transparent <true|false>` or a warm edit `ba run - --session S ... --film_transparent <true|false>` so the sealed remote scene matches the requested setting.",
        )
        .with_details(json!({
            "reason": "remote_film_transparent_mismatch",
            "sealed": meta.film_transparent,
            "requested": value,
        })));
    }
    Ok(meta.film_transparent)
}

/// Verify every requested frame has packed simulation data when the sealed
/// remote scene carries a simulation bundle.
pub(super) fn validate_remote_frames(
    pin: &RemoteScenePin,
    frames: &[i32],
) -> Result<(), CommandError> {
    let meta = &pin.meta;
    if !meta.has_sim_bundle {
        return Ok(());
    }
    let missing: Vec<i32> = frames
        .iter()
        .copied()
        .filter(|f| !meta.packed_frames.contains(f))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let list = missing
        .iter()
        .map(i32::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let packed = meta
        .packed_frames
        .iter()
        .map(i32::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    Err(CommandError::new(
        ErrorCode::InvalidState,
        format!(
            "Pinned remote scene '{}' does not contain simulation data for frame(s) {list}; it was sealed with frames [{packed}].",
            pin.manifest_hex()
        ),
    )
    .with_hint(
        "Re-run `ba run ... --cloud-only` (or a warm edit `ba run - --session S ...`) with --frame_start/--frame_end/--frames including the missing frame(s) so they are packed into the remote scene.",
    )
    .with_details(json!({
        "reason": "remote_missing_frames",
        "missing": missing,
        "packed_frames": meta.packed_frames.clone(),
    })))
}

fn pinned_config_error(
    has_worker: bool,
    skip_home: bool,
    device: Device,
    reason: &'static str,
) -> CommandError {
    if has_worker {
        worker_error(json!({"reason": reason}))
    } else if skip_home {
        cloud_only_error(reason, None, Some(device))
    } else {
        CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Pinned remote scene cannot be rendered: {}",
                render_plan::skip_warning(reason)
            ),
        )
        .with_hint("Fix the render settings or re-seal the scene with `ba run ... --cloud-only`.")
        .with_details(json!({"reason": reason}))
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_sequence_remote(
    ctx: &CommandContext<'_>,
    pin: &RemoteScenePin,
    frames: &[i32],
    [width, height, percentage]: [i32; 3],
    samples: Option<i32>,
    audio: Option<&Path>,
    selector: Option<&str>,
    wait_for_worker: bool,
    ext_sources: &[crate::farm_abi::ext::ExtSource],
    bake_actors: bool,
    report: &mut Report,
) -> Result<SequenceFarm, CommandError> {
    let session = &ctx.state.session_id;
    let skip_home = render_plan::skip_home();
    if selector.is_some_and(crate::farm_abi::is_home) {
        return Err(remote_only_local_error(session, pin));
    }
    if selector.is_none() && !skip_home && !ctx.config.farm {
        return Err(remote_only_local_error(session, pin));
    }
    let (worker, wait_ticket) = if let Some(selector) = selector {
        resolve_worker_waiting(selector, ctx.config.farm, wait_for_worker)?
    } else {
        if !ctx.config.farm && skip_home {
            return Err(cloud_only_error("farm_disabled", None, Some(pin.meta.device)));
        }
        if !report.ready(session, Product::Sequence) {
            let detail = report.ineligibility.clone().unwrap_or_else(|| {
                json!({"reason": "broker_unavailable"})
            });
            if skip_home {
                let reason = detail["reason"].as_str().unwrap_or("broker_unavailable");
                return Err(cloud_only_error(reason, None, Some(pin.meta.device)));
            }
            return Err(worker_error(detail));
        }
        (None, None)
    };
    validate_remote_frames(pin, frames)?;
    if pin.meta.engine != "CYCLES" {
        return Err(pinned_config_error(
            worker.is_some(),
            skip_home,
            pin.meta.device,
            "not_cycles",
        ));
    }
    let profile = sequence_profile_from_meta(&pin.meta).map_err(|reason| {
        pinned_config_error(worker.is_some(), skip_home, pin.meta.device, reason)
    })?;
    let effective_samples = samples.unwrap_or(pin.meta.samples as i32);
    let recipe = render_plan::recipe(
        Product::Sequence,
        pin.meta.device,
        width,
        height,
        percentage,
        effective_samples,
    )
    .ok_or_else(|| {
        pinned_config_error(worker.is_some(), skip_home, pin.meta.device, "settings")
    })?;
    let required = if bake_actors {
        Vec::new()
    } else {
        pin.meta.required_extensions.clone()
    };
    let resolved_ext_sources = augment_ext_sources_from_session(
        &required,
        ext_sources,
        ctx.state.extensions_project.as_deref(),
    );
    if !required.is_empty() {
        let targets: Vec<crate::farm_abi::ext::ExtCaps> = if let Some(w) = &worker {
            vec![crate::farm_abi::ext::ExtCaps {
                target: w.target.clone(),
                has_blood: w.has_blood,
                installed: w.extensions.clone(),
            }]
        } else {
            roster()
                .map(|r| {
                    r.workers
                        .into_iter()
                        .map(|w| crate::farm_abi::ext::ExtCaps {
                            target: w.target,
                            has_blood: w.has_blood,
                            installed: w.extensions,
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        check_extensions_for_targets(&required, &resolved_ext_sources, &targets)?;
    }
    let extensions = crate::farm_abi::ext::ExtRunSpec {
        required,
        sources: resolved_ext_sources,
        bake_actors,
    };
    let stage = TempDir(unique_path(&ctx.state.scratch_dir, "ba-farm-seq"));
    std::fs::create_dir_all(stage.path()).map_err(|e| {
        io_err(
            format!("Cannot stage farm sequence: {e}"),
            "Check the session scratch directory.",
        )
    })?;
    let audio = audio
        .map(|source| {
            let file = stage.path().join("soundtrack");
            std::fs::copy(source, &file).map_err(|e| {
                io_err(
                    format!("Cannot freeze the soundtrack: {e}"),
                    "Check the audio file and scratch space.",
                )
            })?;
            Ok::<_, CommandError>(file)
        })
        .transpose()?;
    Ok(SequenceFarm {
        worker,
        scene: SequenceScene::Remote(Box::new(pin.clone())),
        recipe,
        format: profile.format(),
        session: session.clone(),
        stage,
        live_out_dir: None,
        audio,
        batch: None,
        mixed: false,
        remote_device: None,
        provenance: ba_data_abi::frames::Provenance::Exact,
        rendered_here: false,
        skip_home,
        wait_for_worker,
        wait_ticket,
        extensions,
    })
}
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_sequence(
    ctx: &CommandContext<'_>,
    frames: &[i32],
    [width, height, percentage]: [i32; 3],
    samples: Option<i32>,
    audio: Option<&Path>,
    selector: Option<&str>,
    wait_for_worker: bool,
    ext_sources: &[crate::farm_abi::ext::ExtSource],
    bake_actors: bool,
    report: &mut Report,
) -> Result<Option<SequenceFarm>, CommandError> {
    if let Some(pin) = ctx.state.active_remote_scene(ctx.engine).cloned() {
        return prepare_sequence_remote(
            ctx,
            &pin,
            frames,
            [width, height, percentage],
            samples,
            audio,
            selector,
            wait_for_worker,
            ext_sources,
            bake_actors,
            report,
        )
        .map(Some);
    }
    let session = &ctx.state.session_id;
    let skip_home = render_plan::skip_home();
    let (worker, wait_ticket) = if let Some(selector) = selector {
        if crate::farm_abi::is_home(selector) {
            return Ok(None);
        }
        resolve_worker_waiting(selector, ctx.config.farm, wait_for_worker)?
    } else {
        if !ctx.config.farm {
            if skip_home {
                return Err(cloud_only_error("farm_disabled", None, None));
            }
            return Ok(None);
        }
        if !report.ready(session, Product::Sequence) {
            if skip_home {
                let reason = report
                    .ineligibility
                    .as_ref()
                    .and_then(|d| d["reason"].as_str())
                    .unwrap_or("broker_unavailable");
                return Err(cloud_only_error(reason, None, None));
            }
            return Ok(None);
        }
        (None, None)
    };
    let recipe = (|| {
        let eng: &NativeEngine = ctx.engine;
        if worker.is_none() && !skip_home && frames.len() < 2 {
            return Err("single_frame");
        }
        if rna_str(eng, "scene.render.engine").as_deref() != Some("CYCLES") {
            return Err("not_cycles");
        }
        if let Some(reason) = unsupported_scene(eng) {
            return Err(reason);
        }
        sequence_profile(eng)?;
        let device = effective_device(eng).ok_or("unknown_device")?;
        let recipe = render_plan::recipe(
            Product::Sequence,
            device,
            width,
            height,
            percentage,
            samples.unwrap_or(0),
        )
        .ok_or("settings")?;
        let [w, h] = recipe.dimensions().ok_or("settings")?;
        if worker.is_none() && !skip_home && u64::from(w) * u64::from(h) < MIN_FARM_UNIT_PIXELS {
            return Err("small");
        }
        Ok(recipe)
    })();
    let recipe = match recipe {
        Ok(recipe) => recipe,
        Err(reason) if worker.is_some() => return Err(worker_error(json!({"reason":reason}))),
        Err(reason) if skip_home => {
            return Err(cloud_only_error(reason, None, effective_device(ctx.engine)));
        }
        Err(reason) => {
            stay_local(session, reason, report);
            return Ok(None);
        }
    };
    prepare_export(ctx)?;
    report
        .warnings
        .extend(crate::render_export::metal_texture_warnings(ctx.engine));
    let required = if bake_actors {
        Vec::new()
    } else {
        ba_ffi::actor::required_extensions(ctx.engine)
    };
    let resolved_ext_sources = augment_ext_sources_from_session(
        &required,
        ext_sources,
        ctx.state.extensions_project.as_deref(),
    );
    if !required.is_empty() {
        let targets: Vec<crate::farm_abi::ext::ExtCaps> = if let Some(w) = &worker {
            vec![crate::farm_abi::ext::ExtCaps {
                target: w.target.clone(),
                has_blood: w.has_blood,
                installed: w.extensions.clone(),
            }]
        } else {
            roster()
                .map(|r| {
                    r.workers
                        .into_iter()
                        .map(|w| crate::farm_abi::ext::ExtCaps {
                            target: w.target,
                            has_blood: w.has_blood,
                            installed: w.extensions,
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        check_extensions_for_targets(&required, &resolved_ext_sources, &targets)?;
    }
    let extensions = crate::farm_abi::ext::ExtRunSpec {
        required,
        sources: resolved_ext_sources,
        bake_actors,
    };
    let scene = match Bundle::capture_reporting_with_actors(
        ctx.engine,
        &ctx.state.scratch_dir,
        frames,
        true,
        bake_actors,
        &mut report.warnings,
    ) {
        Ok(Some(bytes)) => SequenceScene::Local(bytes),
        Ok(None) if worker.is_some() => {
            return Err(worker_error(json!({"reason":"scene_unavailable"})));
        }
        Ok(None) if skip_home => {
            return Err(cloud_only_error(
                "scene_unavailable",
                None,
                Some(recipe.device),
            ));
        }
        Err(err) if worker.is_some() => {
            let mut detail = json!({"reason": err.reason});
            if let Some(path) = err.local_detail() {
                detail["detail"] = json!(path);
            }
            return Err(worker_error(detail));
        }
        Err(err) if skip_home => {
            return Err(cloud_only_error(
                err.reason,
                err.local_detail().as_deref(),
                Some(recipe.device),
            ));
        }
        Ok(None) => return Ok(None),
        Err(err) => {
            render_plan::local_only(session, err.reason);
            report.local_export(&err);
            return Ok(None);
        }
    };
    let stage = TempDir(unique_path(&ctx.state.scratch_dir, "ba-farm-seq"));
    std::fs::create_dir_all(stage.path()).map_err(|e| {
        io_err(
            format!("Cannot stage farm sequence: {e}"),
            "Check the session scratch directory.",
        )
    })?;
    // Mux audio stays at home; freeze it before dispatch.
    let audio = audio
        .map(|source| {
            let file = stage.path().join("soundtrack");
            std::fs::copy(source, &file).map_err(|e| {
                io_err(
                    format!("Cannot freeze the soundtrack: {e}"),
                    "Check the audio file and scratch space.",
                )
            })?;
            Ok::<_, CommandError>(file)
        })
        .transpose()?;
    let format = sequence_profile(ctx.engine)
        .map(SequenceProfile::format)
        .unwrap_or(ba_data_abi::frames::FrameFormat::Png);
    Ok(Some(SequenceFarm {
        worker,
        scene,
        recipe,
        format,
        session: session.clone(),
        stage,
        live_out_dir: None,
        audio,
        batch: None,
        mixed: false,
        remote_device: None,
        provenance: ba_data_abi::frames::Provenance::Exact,
        rendered_here: false,
        skip_home,
        wait_for_worker,
        wait_ticket,
        extensions,
    }))
}

// --------------------------------------------------------------------------- //
// render.contact_sheet
// --------------------------------------------------------------------------- //

/// A completed sheet farm run: one decoded tile per entry of the requested missing frames.
pub(crate) struct SheetFarm {
    images: Vec<RgbaImage>,
    elapsed_ms: Vec<f64>,
    rendered_here: bool,
}

impl SheetFarm {
    /// The tiles in requested order, their elapsed ms, and whether this actor rendered any.
    pub(crate) fn into_parts(self) -> (Vec<RgbaImage>, Vec<f64>, bool) {
        (self.images, self.elapsed_ms, self.rendered_here)
    }
}

/// Try the farm for a sheet's missing tiles, in grid order. `None` means the ordinary local
/// path renders them; `Some` holds one decoded tile per entry of `frames` plus its elapsed ms.
///
/// Only a full-quality (`preset scene`) Cycles sheet with no per-cell camera override is
/// distributed: preview presets and per-camera cells stay local, and so does a warm-up render.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sheet(
    ctx: &mut CommandContext<'_>,
    mode: &str,
    engine: Option<&str>,
    cameras: &[String],
    warmup: bool,
    frames: &[i32],
    (tile_width, tile_height): (u32, u32),
    samples: i32,
    selector: Option<&str>,
    wait_for_worker: bool,
    report: &mut Report,
) -> Result<Option<SheetFarm>, CommandError> {
    // A sheet with only cache hits never probes the broker.
    if frames.is_empty() {
        return Ok(None);
    }
    let skip_home = render_plan::skip_home();
    let (worker, mut wait_ticket) = if let Some(selector) = selector {
        if crate::farm_abi::is_home(selector) {
            return Ok(None);
        }
        resolve_worker_waiting(selector, ctx.config.farm, wait_for_worker)?
    } else {
        if !ctx.config.farm {
            if skip_home {
                return Err(cloud_only_error("farm_disabled", None, None));
            }
            return Ok(None);
        }
        if !report.ready(&ctx.state.session_id, Product::Tile) {
            if skip_home {
                let reason = report
                    .ineligibility
                    .as_ref()
                    .and_then(|d| d["reason"].as_str())
                    .unwrap_or("broker_unavailable");
                return Err(cloud_only_error(reason, None, None));
            }
            return Ok(None);
        }
        (None, None)
    };
    let pinned = worker.is_some();
    let session = ctx.state.session_id.clone();
    let refuse_or_local = |reason: &'static str,
                           requested: Option<Device>,
                           report: &mut Report|
     -> Result<Option<SheetFarm>, CommandError> {
        if pinned {
            Err(worker_error(json!({"reason": reason})))
        } else if skip_home {
            Err(cloud_only_error(reason, None, requested))
        } else {
            stay_local(&session, reason, report);
            Ok(None)
        }
    };
    let eng: &NativeEngine = ctx.engine;
    let unsupported = if mode != "scene" {
        Some("preview")
    } else if warmup {
        Some("warmup")
    } else if !cameras.is_empty() {
        Some("cameras")
    } else {
        None
    };
    if let Some(reason) = unsupported {
        return refuse_or_local(reason, None, report);
    }
    let effective = engine
        .map(str::to_string)
        .or_else(|| rna_str(eng, "scene.render.engine"))
        .unwrap_or_default();
    if effective != "CYCLES" {
        return refuse_or_local("not_cycles", None, report);
    }
    if let Some(reason) = unsupported_scene(eng) {
        return refuse_or_local(reason, None, report);
    }
    let samples = if samples != 0 {
        samples
    } else {
        rna_i32(eng, "scene.cycles.samples").unwrap_or(0)
    };
    let Some(device) = effective_device(eng) else {
        return refuse_or_local("unknown_device", None, report);
    };
    let Some(recipe) = render_plan::recipe(
        Product::Tile,
        device,
        tile_width as i32,
        tile_height as i32,
        100,
        samples,
    ) else {
        return refuse_or_local("settings", Some(device), report);
    };
    let Some([w, h]) = recipe.dimensions() else {
        return refuse_or_local("settings", Some(device), report);
    };
    if !pinned && !skip_home && u64::from(w) * u64::from(h) < MIN_FARM_UNIT_PIXELS {
        stay_local(&session, "small", report);
        return Ok(None);
    }
    report
        .warnings
        .extend(crate::render_export::metal_texture_warnings(ctx.engine));
    prepare_export(ctx)?;
    let required_exts = ba_ffi::actor::required_extensions(ctx.engine);
    let ext_sources = augment_ext_sources_from_session(
        &required_exts,
        &[],
        ctx.state.extensions_project.as_deref(),
    );
    let scene = match seal(ctx.engine, &ctx.state.scratch_dir) {
        Ok(bytes) => bytes,
        Err(err) if pinned => {
            let mut detail = json!({"reason": err.reason});
            if let Some(path) = err.local_detail() {
                detail["detail"] = json!(path);
            }
            return Err(worker_error(detail));
        }
        Err(err) if skip_home => {
            return Err(cloud_only_error(
                err.reason,
                err.local_detail().as_deref(),
                Some(device),
            ));
        }
        Err(err) => {
            render_plan::local_only(&session, err.reason);
            report.local_export(&err);
            return Ok(None);
        }
    };
    let sheet_root = TempDir(unique_path(&ctx.state.scratch_dir, "ba-farm-sheet"));
    std::fs::create_dir_all(sheet_root.path()).map_err(|e| {
        io_err(
            format!("Cannot stage farm sheet: {e}"),
            "Check the session scratch directory.",
        )
    })?;
    let extensions = crate::farm_abi::ext::ExtRunSpec {
        required: required_exts,
        sources: ext_sources,
        bake_actors: false,
    };
    let pinned_id = worker.as_ref().map(|w| w.id.as_str());
    let completed = match run_with_worker_retry(
        ctx.engine,
        sheet_root.path(),
        None,
        ba_data_abi::frames::FrameFormat::Png,
        recipe,
        frames,
        TILE_CHUNK,
        Calibration::Default,
        &session,
        pinned_id,
        skip_home,
        wait_for_worker,
        wait_ticket.as_mut(),
        &extensions,
        Some(&scene[..]),
        None,
        None,
    )? {
        DispatchResult::Local(reason) => {
            drop(wait_ticket);
            render_plan::local_only(&session, reason);
            report.local(reason, render_plan::local_warning(reason));
            return Ok(None);
        }
        DispatchResult::Completed(done) => {
            drop(wait_ticket);
            done
        }
    };
    match completed.outcome {
        Outcome::Complete => {}
        Outcome::HomeOnly(detail) => report.home_only(detail),
        Outcome::Mixed(_) if pinned => {}
        Outcome::Mixed(_) => {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                "Unapproved mixed sheet",
            ));
        }
        Outcome::Local(_) => unreachable!("handled by DispatchResult::Local"),
    }
    note_remote_shader_limits(ctx.engine);
    let mut images = Vec::with_capacity(frames.len());
    for (ordinal, frame) in frames.iter().enumerate() {
        let path = completed.stage.path().join(format!("{ordinal:010}.png"));
        let png = std::fs::read(&path).map_err(|e| {
            io_err(
                format!("Could not read the staged farm frame {}: {e}", path.display()),
                "Check free space in the session scratch directory.",
            )
        })?;
        let (width, height, data) = ba_imaging::decode_rgba8(&png).map_err(|e| {
            CommandError::new(
                ErrorCode::BlenderError,
                format!("Could not decode the farm tile for frame {frame}: {e}"),
            )
            .with_hint("The unit was verified before staging; retry the sheet.")
        })?;
        if (width, height) != (w, h) {
            return Err(CommandError::new(
                ErrorCode::BlenderError,
                format!("The farm tile for frame {frame} is {width}x{height}, expected {w}x{h}"),
            )
            .with_hint("Keep the tile size fixed for every unit of one sheet."));
        }
        images.push(RgbaImage {
            width,
            height,
            data,
        });
    }
    Ok(Some(SheetFarm {
        images,
        elapsed_ms: completed.elapsed_ms.iter().map(|ms| *ms as f64).collect(),
        rendered_here: completed.rendered_here,
    }))
}

// --------------------------------------------------------------------------- //
// Publishing
// --------------------------------------------------------------------------- //

/// Both products need live override rules, even when rendering on a warm
/// replica. CPU Cycles bypasses the replica's author-side input checks.
pub(crate) fn prepare_export(ctx: &CommandContext<'_>) -> Result<(), CommandError> {
    crate::render_flush::prepare(ctx.engine)?;
    if !ctx.state.render_replica
        && (std::env::var_os("BAKU_FARM_FLUID_ROOT").is_some()
            || crate::render_export::project_root(Path::new(&ctx.engine.file_path())).is_some())
    {
        let mut inputs = ctx.state.inputs.clone();
        inputs.refresh(ctx.engine)?;
        inputs.verify_render()?;
    }
    Ok(())
}

/// Seal the scene for a worker; the one place this crate names the exporter.
fn seal(
    eng: &NativeEngine,
    scratch: &Path,
) -> Result<memmap2::Mmap, crate::render_export::ExportError> {
    crate::render_export::seal_detailed(eng, scratch)
}

/// Fail-fast farm eligibility preflight called BEFORE cloud pods are
/// provisioned (`ba render.sequence --provider ...`). Runs read-only checks
/// against the live session without saving `.sealed.blend`, copying assets,
/// or contacting any cloud provider.
#[allow(clippy::too_many_arguments)]
fn preflight_refuse(reason: &'static str) -> CommandError {
    let message = if reason == "cpu_only_device" {
        "Farm preflight refused render (cpu_only_device): cloud GPU preset requires Cycles GPU, but this scene resolves to CPU".to_owned()
    } else {
        format!(
            "Farm preflight refused render ({reason}): {}",
            render_plan::skip_warning(reason)
        )
    };
    let hint = if reason == "cpu_only_device" {
        "Set scene.cycles.device = 'GPU' or pass --device GPU before renting cloud GPU workers."
    } else if reason == "not_cycles" {
        "Set scene.render.engine = 'CYCLES' or pass --engine CYCLES before renting cloud workers."
    } else {
        "Fix the scene or render parameters before renting cloud workers."
    };
    CommandError::new(ErrorCode::InvalidState, message)
        .with_hint(hint)
        .with_details(json!({"reason": reason}))
}

#[allow(clippy::too_many_arguments)]
fn preflight_sequence_remote(
    ctx: &CommandContext<'_>,
    pin: &RemoteScenePin,
    frames: &[i32],
    [width, height, percentage]: [i32; 3],
    samples: Option<i32>,
    require_gpu: bool,
    cloud_only: bool,
    selected_device: Option<Device>,
    ext_sources: &[crate::farm_abi::ext::ExtSource],
    bake_actors: bool,
    extra_targets: &[String],
) -> Result<(Vec<String>, Device, [u32; 2], u32), CommandError> {
    validate_remote_frames(pin, frames)?;
    if !cloud_only && frames.len() < 2 {
        return Err(preflight_refuse("single_frame"));
    }
    if pin.meta.engine != "CYCLES" {
        return Err(preflight_refuse("not_cycles"));
    }
    sequence_profile_from_meta(&pin.meta).map_err(preflight_refuse)?;
    let local_device = selected_device.unwrap_or(pin.meta.device);
    if !cloud_only && require_gpu && local_device == Device::Cpu {
        return Err(preflight_refuse("cpu_only_device"));
    }
    let recipe_device = if cloud_only && require_gpu && local_device == Device::Cpu {
        Device::Optix
    } else {
        local_device
    };
    let recipe = render_plan::recipe(
        Product::Sequence,
        recipe_device,
        width,
        height,
        percentage,
        samples.unwrap_or(pin.meta.samples as i32),
    )
    .ok_or_else(|| preflight_refuse("settings"))?;
    let [w, h] = recipe.dimensions().ok_or_else(|| preflight_refuse("settings"))?;
    if !cloud_only && u64::from(w) * u64::from(h) < MIN_FARM_UNIT_PIXELS {
        return Err(preflight_refuse("small"));
    }
    let required = if bake_actors {
        Vec::new()
    } else {
        pin.meta.required_extensions.clone()
    };
    if !required.is_empty() {
        let mut targets: Vec<crate::farm_abi::ext::ExtCaps> = extra_targets
            .iter()
            .map(|t| crate::farm_abi::ext::ExtCaps {
                target: t.clone(),
                has_blood: false,
                installed: Vec::new(),
            })
            .collect();
        if !cloud_only
            && let Ok(r) = roster()
        {
            for w in r.workers {
                targets.push(crate::farm_abi::ext::ExtCaps {
                    target: w.target,
                    has_blood: w.has_blood,
                    installed: w.extensions,
                });
            }
        }
        let resolved_ext_sources = augment_ext_sources_from_session(
            &required,
            ext_sources,
            ctx.state.extensions_project.as_deref(),
        );
        check_extensions_for_targets(&required, &resolved_ext_sources, &targets)?;
    }
    Ok((pin.meta.warnings.clone(), local_device, [w, h], recipe.samples))
}
#[allow(clippy::too_many_arguments)]
pub(super) fn preflight_sequence(
    ctx: &CommandContext<'_>,
    frames: &[i32],
    [width, height, percentage]: [i32; 3],
    samples: Option<i32>,
    require_gpu: bool,
    cloud_only: bool,
    selected_device: Option<Device>,
    ext_sources: &[crate::farm_abi::ext::ExtSource],
    bake_actors: bool,
    extra_targets: &[String],
) -> Result<(Vec<String>, Device, [u32; 2], u32), CommandError> {
    if let Some(pin) = ctx.state.active_remote_scene(ctx.engine).cloned() {
        return preflight_sequence_remote(
            ctx,
            &pin,
            frames,
            [width, height, percentage],
            samples,
            require_gpu,
            cloud_only,
            selected_device,
            ext_sources,
            bake_actors,
            extra_targets,
        );
    }
    let eng: &NativeEngine = ctx.engine;
    let check_recipe = || -> Result<(Recipe, Device, [u32; 2]), &'static str> {
        if !cloud_only && frames.len() < 2 {
            return Err("single_frame");
        }
        if rna_str(eng, "scene.render.engine").as_deref() != Some("CYCLES") {
            return Err("not_cycles");
        }
        if let Some(reason) = unsupported_scene(eng) {
            return Err(reason);
        }
        sequence_profile(eng)?;
        let local_device = match selected_device {
            Some(device) => device,
            None => effective_device(eng).ok_or("unknown_device")?,
        };
        if !cloud_only && require_gpu && local_device == Device::Cpu {
            return Err("cpu_only_device");
        }
        let recipe_device = if cloud_only && require_gpu && local_device == Device::Cpu {
            Device::Optix
        } else {
            local_device
        };
        let recipe = render_plan::recipe(
            Product::Sequence,
            recipe_device,
            width,
            height,
            percentage,
            samples.unwrap_or(0),
        )
        .ok_or("settings")?;
        let [w, h] = recipe.dimensions().ok_or("settings")?;
        if !cloud_only && u64::from(w) * u64::from(h) < MIN_FARM_UNIT_PIXELS {
            return Err("small");
        }
        Ok((recipe, local_device, [w, h]))
    };
    let (recipe, local_device, dims) = match check_recipe() {
        Ok(ok) => ok,
        Err(reason) => {
        let message = if reason == "cpu_only_device" {
            "Farm preflight refused render (cpu_only_device): cloud GPU preset requires Cycles GPU, but this scene resolves to CPU".to_owned()
        } else {
            format!(
                "Farm preflight refused render ({reason}): {}",
                render_plan::skip_warning(reason)
            )
        };
        let hint = if reason == "cpu_only_device" {
            "Set scene.cycles.device = 'GPU' or pass --device GPU before renting cloud GPU workers."
        } else if reason == "not_cycles" {
            "Set scene.render.engine = 'CYCLES' or pass --engine CYCLES before renting cloud workers."
        } else {
            "Fix the scene or render parameters before renting cloud workers."
        };
            return Err(CommandError::new(ErrorCode::InvalidState, message)
                .with_hint(hint)
                .with_details(json!({"reason": reason})));
        }
    };
    crate::render_flush::prepare(ctx.engine)?;
    let warnings = crate::render_export::preflight_home(eng, frames).map_err(|err| {
        let local_detail = err.local_detail();
        let warning = render_plan::export_warning_detail(err.reason, local_detail.as_deref());
        let mut details = json!({"reason": err.reason});
        if let Some(detail) = &local_detail {
            details["detail"] = json!(detail);
        }
        CommandError::new(
            ErrorCode::InvalidState,
            format!("Farm preflight refused render ({}): {warning}", err.reason),
        )
        .with_hint("Resolve the ineligible scene dependency before renting cloud workers.")
        .with_details(details)
    })?;
    prepare_export(ctx)?;
    if !bake_actors {
        let required = ba_ffi::actor::required_extensions(eng);
        if !required.is_empty() {
            let mut targets: Vec<crate::farm_abi::ext::ExtCaps> = extra_targets
                .iter()
                .map(|t| crate::farm_abi::ext::ExtCaps {
                    target: t.clone(),
                    has_blood: false,
                    installed: Vec::new(),
                })
                .collect();
            if !cloud_only
                && let Ok(r) = roster()
            {
                for w in r.workers {
                    targets.push(crate::farm_abi::ext::ExtCaps {
                        target: w.target,
                        has_blood: w.has_blood,
                        installed: w.extensions,
                    });
                }
            }
            let resolved_ext_sources = augment_ext_sources_from_session(
                &required,
                ext_sources,
                ctx.state.extensions_project.as_deref(),
            );
            check_extensions_for_targets(&required, &resolved_ext_sources, &targets)?;
        }
    }
    Ok((warnings, local_device, dims, recipe.samples))
}

#[cfg(test)]
fn with_farm_plan(test: impl FnOnce(&mut CommandContext<'_>)) {
    struct Ready;
    impl crate::farm_abi::FarmClient for Ready {
        fn available(&self, _: &str) -> bool {
            true
        }
        fn local_only(&self, _: &str, _: &'static str) {}
        fn run(
            &self,
            _: &RunSpec,
            _: &[u8],
            _: &mut dyn RenderLane,
        ) -> Result<Outcome, CommandError> {
            unreachable!()
        }
    }
    let bytes = ba_core::dom::ResetSpec {
        width: 256,
        height: 256,
        samples: 1,
        fps: 24,
        factory: true,
    }
    .encode()
    .unwrap();
    let mut engine = NativeEngine::from_bytes(&bytes).unwrap();
    engine.rna_set_str("scene.render.engine", "CYCLES").unwrap();
    engine
        .rna_set_str("scene.render.image_settings.file_format", "PNG")
        .unwrap();
    let mut state = crate::SessionState::new("farm-png");
    let mut config = ba_core::engine_abi::BaConfig {
        farm: true,
        ..Default::default()
    };
    let specs = crate::spec_abi::SpecRegistry::load_all();
    let mut ctx = CommandContext {
        engine: &mut engine,
        state: &mut state,
        config: &mut config,
        registry: &specs,
        registered_commands: &[],
    };
    render_plan::install(Some(Box::new(Ready)));
    test(&mut ctx);
    render_plan::install(None);
}


#[test]
fn augment_ext_sources_discovers_ba_extensions_dir_and_keeps_explicit_first() {
    const CHILD_ENV: &str = "BA_TEST_CMD_EXT_ENV_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let dir = tempfile::tempdir().unwrap();
        let ext_root = dir.path().join("exts");
        let ext_dir = ext_root.join("demo");
        std::fs::create_dir_all(&ext_dir).unwrap();
        std::fs::write(
            ext_dir.join("extension.toml"),
            "[extension]\nid = \"baku.env_demo\"\nversion = \"1.0.0\"\n\n[native]\nabi_version = 3\nlibrary = \"env_demo\"\n",
        )
        .unwrap();
        let empty = dir.path().join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("handlers::render::farm::augment_ext_sources_discovers_ba_extensions_dir_and_keeps_explicit_first")
            .arg("--nocapture")
            .current_dir(dir.path())
            .env(CHILD_ENV, &ext_dir)
            // Use a relative BA_EXTENSIONS_DIR to verify we absolutize before sending to the broker.
            .env("BA_EXTENSIONS_DIR", "exts")
            .env("HOME", &empty)
            .env("XDG_DATA_HOME", &empty)
            .env_remove("BAKU_EXTENSIONS")
            .env_remove("BAKU_SESSION_EXTENSIONS")
            .status()
            .unwrap();
        assert!(status.success(), "child test failed: {status}");
        return;
    }

    let expected_dir = PathBuf::from(std::env::var_os(CHILD_ENV).unwrap());
    let req = vec![crate::farm_abi::ext::ExtRequirement {
        id: "baku.env_demo".into(),
        eval_ids: vec!["baku.env_demo.eval".into()],
        provenance: None,
    }];
    let discovered = augment_ext_sources_from_session(&req, &[], None);
    assert_eq!(discovered.len(), 1);
    assert_eq!(discovered[0].id, "baku.env_demo");
    assert_eq!(discovered[0].target, None);
    let src_path = PathBuf::from(&discovered[0].source);
    assert!(src_path.is_absolute());
    assert_eq!(
        std::fs::canonicalize(&src_path).unwrap(),
        std::fs::canonicalize(&expected_dir).unwrap()
    );

    // Explicit untargeted --ext-source wins and is not duplicated.
    let explicit = vec![crate::farm_abi::ext::ExtSource {
        id: "baku.env_demo".into(),
        source: "/custom/override".into(),
        target: None,
    }];
    let kept = augment_ext_sources_from_session(&req, &explicit, None);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].source, "/custom/override");
}

#[test]
fn unsupported_png_settings_stay_local_before_export() {
    with_farm_plan(|ctx| {
        for (depth, mode) in [("8", "BW"), ("16", "BW")] {
            ctx.engine
                .rna_set_str("scene.render.image_settings.color_depth", depth)
                .unwrap();
            ctx.engine
                .rna_set_str("scene.render.image_settings.color_mode", mode)
                .unwrap();
            let mut report = Report::default();
            let plan = prepare_sequence(
                ctx,
                &[1, 2],
                [256, 256, 100],
                Some(1),
                None,
                None,
                true,
                &[],
                false,
                &mut report,
            )
            .unwrap();
            assert!(plan.is_none());
            assert_eq!(report.ineligibility.unwrap()["reason"], "png_settings");
        }
    });
}

#[test]
fn sequence_lane_rejects_silent_png_bit_depth_or_mode_downconversion() {
    with_farm_plan(|ctx| {
        let dir = tempfile::tempdir().unwrap();
        let rgba = vec![10u8; 8 * 8 * 4];
        let rgb8 = ba_imaging::encode_png_rgba8(8, 8, &rgba, ba_imaging::PngChannels::Rgb).unwrap();
        let rgba8 =
            ba_imaging::encode_png_rgba8(8, 8, &rgba, ba_imaging::PngChannels::Rgba).unwrap();
        let recipe = |product| Recipe {
            product,
            device: Device::Cpu,
            width: 8,
            height: 8,
            percentage: 100,
            samples: 1,
        };
        let unit = |ordinal| Unit {
            ordinal,
            frame: 1,
            recipe_index: 0,
        };
        ctx.engine
            .rna_set_str("scene.render.image_settings.color_depth", "16")
            .unwrap();
        ctx.engine
            .rna_set_str("scene.render.image_settings.color_mode", "RGB")
            .unwrap();
        {
            let mut lane = FarmLane::new(
                ctx.engine,
                recipe(Product::Sequence),
                vec![1],
                dir.path().join("seq16"),
            )
            .unwrap();
            let err = lane.verified(unit(0), &rgb8, 1).unwrap_err();
            assert!(
                err.message.contains("8-bit RGB") && err.message.contains("16-bit RGB"),
                "{err:?}"
            );
            assert!(lane.read(0).is_err(), "mismatched bytes must not be staged");
        }
        ctx.engine
            .rna_set_str("scene.render.image_settings.color_depth", "8")
            .unwrap();
        ctx.engine
            .rna_set_str("scene.render.image_settings.color_mode", "RGBA")
            .unwrap();
        {
            let mut lane = FarmLane::new(
                ctx.engine,
                recipe(Product::Sequence),
                vec![1],
                dir.path().join("seq-rgba"),
            )
            .unwrap();
            let err = lane.verified(unit(0), &rgb8, 1).unwrap_err();
            assert!(
                err.message.contains("8-bit RGB") && err.message.contains("8-bit RGBA"),
                "{err:?}"
            );
        }
        ctx.engine
            .rna_set_str("scene.render.image_settings.color_depth", "8")
            .unwrap();
        ctx.engine
            .rna_set_str("scene.render.image_settings.color_mode", "RGB")
            .unwrap();
        {
            let mut lane = FarmLane::new(
                ctx.engine,
                recipe(Product::Sequence),
                vec![1],
                dir.path().join("seq-ok"),
            )
            .unwrap();
            lane.verified(unit(0), &rgb8, 1).unwrap();
            assert_eq!(lane.read(0).unwrap(), rgb8);
        }
        ctx.engine
            .rna_set_str("scene.render.image_settings.color_depth", "16")
            .unwrap();
        {
            let mut tile = FarmLane::new(
                ctx.engine,
                recipe(Product::Tile),
                vec![1],
                dir.path().join("tile"),
            )
            .unwrap();
            tile.verified(unit(0), &rgba8, 1).unwrap();
            assert_eq!(tile.read(0).unwrap(), rgba8);
        }
    });
}

#[test]
fn sequence_lane_accepts_valid_exr_and_rejects_png_or_unnamed_multilayer() {
    with_farm_plan(|ctx| {
        let dir = tempfile::tempdir().unwrap();
        let px = vec![[0.5f32, 0.25, 0.1, 1.0]; 8 * 8];
        let single_exr = ba_imaging::encode_exr_single(
            &px,
            ba_imaging::ExrOptions {
                depth: ba_imaging::ExrDepth::Half,
                channels: ba_imaging::ExrChannels::Rgba,
                codec: ba_imaging::ExrCodec::Zip,
                window: ba_imaging::ExrWindow::full(8, 8),
            },
        )
        .unwrap();
        let multi_exr = ba_imaging::encode_exr_multilayer(
            &[ba_imaging::ExrPass {
                name: "ViewLayer.Combined",
                channels: vec![
                    ("R", vec![0.5; 64]),
                    ("G", vec![0.25; 64]),
                    ("B", vec![0.1; 64]),
                    ("A", vec![1.0; 64]),
                ],
            }],
            ba_imaging::ExrDepth::Half,
            ba_imaging::ExrCodec::Zip,
            ba_imaging::ExrWindow::full(8, 8),
        )
        .unwrap();
        let png = ba_imaging::encode_png_rgba8(
            8,
            8,
            &vec![10u8; 8 * 8 * 4],
            ba_imaging::PngChannels::Rgba,
        )
        .unwrap();
        let recipe = Recipe {
            product: Product::Sequence,
            device: Device::Cpu,
            width: 8,
            height: 8,
            percentage: 100,
            samples: 1,
        };
        let unit = Unit {
            ordinal: 0,
            frame: 1,
            recipe_index: 0,
        };
        ctx.engine
            .rna_set_str("scene.render.image_settings.file_format", "OPEN_EXR")
            .unwrap();
        let mut lane =
            FarmLane::new(ctx.engine, recipe, vec![1], dir.path().join("exr")).unwrap();
        assert!(lane.verified(unit, &png, 1).is_err());
        assert!(lane.verified(unit, &single_exr[..single_exr.len() - 1], 1).is_err());
        lane.verified(unit, &single_exr, 1).unwrap();
        assert_eq!(lane.read(0).unwrap(), single_exr);

        ctx.engine
            .rna_set_str(
                "scene.render.image_settings.file_format",
                "OPEN_EXR_MULTILAYER",
            )
            .unwrap();
        let mut ml_lane =
            FarmLane::new(ctx.engine, recipe, vec![1], dir.path().join("ml")).unwrap();
        assert!(ml_lane.verified(unit, &single_exr, 1).is_err());
        ml_lane.verified(unit, &multi_exr, 1).unwrap();
        assert_eq!(ml_lane.read(0).unwrap(), multi_exr);
    });
}

#[test]
fn sequence_farm_unit_keeps_the_scene_png_bit_depth_and_mode() {
    if std::env::var_os("BA_CYCLES_WORKER").is_none() {
        return;
    }
    with_farm_plan(|ctx| {
        ctx.engine.rna_set_str("scene.cycles.device", "CPU").unwrap();
        ctx.engine
            .rna_set_bool("scene.cycles.use_denoising", false)
            .unwrap();
        ctx.engine
            .rna_set_str("scene.render.image_settings.color_depth", "16")
            .unwrap();
        let recipe = Recipe {
            product: Product::Sequence,
            device: Device::Cpu,
            width: 8,
            height: 8,
            percentage: 100,
            samples: 1,
        };
        for (mode, color_type) in [("RGB", 2u8), ("RGBA", 6u8)] {
            ctx.engine
                .rna_set_str("scene.render.image_settings.color_mode", mode)
                .unwrap();
            let dir = tempfile::tempdir().unwrap();
            let png = render_farm_unit(
                ctx.engine,
                recipe,
                Unit {
                    ordinal: 0,
                    frame: 1,
                    recipe_index: 0,
                },
                dir.path(),
            )
            .unwrap();
            assert_eq!(
                png_ihdr_profile(&png),
                Some((16, color_type)),
                "worker sequence PNG lost its requested 16-bit {mode} profile"
            );
        }
    });
}

#[test]
fn cloud_only_renders_never_fall_back_to_local_home() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    #[derive(Clone, Copy)]
    enum Mode {
        LocalNoCompat,
        HomeOnly,
        TryLocalLaneRender,
        Ineligible,
    }

    struct CloudOnlyStub {
        mode: Mode,
        local_only_calls: Arc<AtomicUsize>,
        run_calls: Arc<AtomicUsize>,
    }

    impl crate::farm_abi::FarmClient for CloudOnlyStub {
        fn skip_home(&self) -> bool {
            true
        }
        fn available(&self, _: &str) -> bool {
            !matches!(self.mode, Mode::Ineligible)
        }
        fn ineligible(&self, _: &str, _: Product) -> Option<&'static str> {
            matches!(self.mode, Mode::Ineligible).then_some("broker_offline")
        }
        fn local_only(&self, _: &str, _: &'static str) {
            self.local_only_calls.fetch_add(1, Ordering::SeqCst);
        }
        fn run(
            &self,
            spec: &RunSpec,
            _: &[u8],
            lane: &mut dyn RenderLane,
        ) -> Result<Outcome, CommandError> {
            self.run_calls.fetch_add(1, Ordering::SeqCst);
            match self.mode {
                Mode::LocalNoCompat => Ok(Outcome::Local("no_compatible_worker")),
                Mode::HomeOnly => Ok(Outcome::HomeOnly(json!({
                    "reason": "no_compatible_worker",
                    "detail": "no compatible cloud worker (scene requested CPU, connected cloud worker offers OPTIX/GPU — pass --device GPU)",
                }))),
                Mode::TryLocalLaneRender => {
                    let _ = lane.render(Unit {
                        ordinal: 0,
                        frame: spec.frames[0],
                        recipe_index: 0,
                    })?;
                    Ok(Outcome::Complete)
                }
                Mode::Ineligible => unreachable!("ineligible must fail before run()"),
            }
        }
    }

    let make_ctx = |farm_enabled: bool| {
        let bytes = ba_core::dom::ResetSpec {
            width: 256,
            height: 256,
            samples: 1,
            fps: 24,
            factory: true,
        }
        .encode()
        .unwrap();
        let mut engine = NativeEngine::from_bytes(&bytes).unwrap();
        engine.rna_set_str("scene.render.engine", "CYCLES").unwrap();
        engine.rna_set_str("scene.cycles.device", "CPU").unwrap();
        engine
            .rna_set_str("scene.render.image_settings.file_format", "PNG")
            .unwrap();
        let state = crate::SessionState::new("cloud-only-guard");
        let config = ba_core::engine_abi::BaConfig {
            farm: farm_enabled,
            ..Default::default()
        };
        (engine, state, config)
    };

    let specs = crate::spec_abi::SpecRegistry::load_all();
    for (mode, farm_enabled, expected_reason) in [
        (Mode::LocalNoCompat, true, "no_compatible_worker"),
        (Mode::HomeOnly, true, "no_compatible_worker"),
        (Mode::TryLocalLaneRender, true, "local_render_forbidden"),
        (Mode::Ineligible, true, "broker_offline"),
        (Mode::LocalNoCompat, false, "farm_disabled"),
    ] {
        let (mut engine, mut state, mut config) = make_ctx(farm_enabled);
        let mut ctx = CommandContext {
            engine: &mut engine,
            state: &mut state,
            config: &mut config,
            registry: &specs,
            registered_commands: &[],
        };
        let local_only_calls = Arc::new(AtomicUsize::new(0));
        let run_calls = Arc::new(AtomicUsize::new(0));
        render_plan::install(Some(Box::new(CloudOnlyStub {
            mode,
            local_only_calls: local_only_calls.clone(),
            run_calls: run_calls.clone(),
        })));
        let out_dir = tempfile::tempdir().unwrap();
        let params = json!({
            "out_dir": out_dir.path().to_string_lossy(),
            "frames": [1, 2, 3, 4],
            "width": 256,
            "height": 256,
            "samples": 1,
        });
        let err = super::handle_sequence(&mut ctx, &params)
            .expect_err("cloud-only render.sequence must fail instead of rendering locally");
        render_plan::install(None);

        assert_eq!(err.code, ErrorCode::InvalidState, "{err:?}");
        assert_eq!(
            err.details.as_ref().unwrap()["reason"],
            expected_reason,
            "{err:?}"
        );
        assert_eq!(
            local_only_calls.load(Ordering::SeqCst),
            0,
            "cloud-only must never record a local-only fallback"
        );
        let written: Vec<_> = std::fs::read_dir(out_dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert!(
            written.is_empty(),
            "cloud-only refusal must write 0 local frames, found: {written:?}"
        );
        if matches!(mode, Mode::LocalNoCompat) && farm_enabled {
            assert_eq!(run_calls.load(Ordering::SeqCst), 1);
            assert!(
                err.message.contains("CPU") && err.message.contains("--device GPU"),
                "expected actionable CPU/--device GPU message, got: {}",
                err.message
            );
        }
    }

    // Also verify run_frame and run_sheet refuse Outcome::Local under skip_home.
    let (mut engine, mut state, mut config) = make_ctx(true);
    let mut ctx = CommandContext {
        engine: &mut engine,
        state: &mut state,
        config: &mut config,
        registry: &specs,
        registered_commands: &[],
    };
    let local_only_calls = Arc::new(AtomicUsize::new(0));
    render_plan::install(Some(Box::new(CloudOnlyStub {
        mode: Mode::LocalNoCompat,
        local_only_calls: local_only_calls.clone(),
        run_calls: Arc::new(AtomicUsize::new(0)),
    })));
    let tmp = tempfile::tempdir().unwrap();
    let dest = tmp.path().join("still.png");
    let mut report = Report::default();
    let frame_err = run_frame(
        &mut ctx,
        1,
        [256, 256, 100],
        Some(1),
        None,
        true,
        false,
        Calibration::Default,
        &[],
        false,
        &dest,
        &mut report,
    )
    .err().expect("cloud-only run_frame must refuse local fallback");
    assert_eq!(frame_err.code, ErrorCode::InvalidState);
    assert!(!dest.exists(), "cloud-only run_frame must write 0 files");

    let mut sheet_report = Report::default();
    let sheet_err = run_sheet(
        &mut ctx,
        "scene",
        Some("CYCLES"),
        &[],
        false,
        &[1, 2],
        (256, 256),
        1,
        None,
        false,
        &mut sheet_report,
    )
    .err().expect("cloud-only run_sheet must refuse local fallback");
    assert_eq!(sheet_err.code, ErrorCode::InvalidState);
    assert_eq!(local_only_calls.load(Ordering::SeqCst), 0);
    render_plan::install(None);
}

#[test]
fn pinned_worker_sequence_and_sheet_never_fall_back_and_reuse_verified() {
    use crate::render_executor::{self, Outcome as ExecOutcome, RenderExecutor, Task};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    struct ForbiddenExecutor {
        calls: Arc<AtomicUsize>,
    }
    impl RenderExecutor for ForbiddenExecutor {
        fn reserve(&mut self, _: &ba_core::engine_abi::BaConfig) -> Result<bool, CommandError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(CommandError::new(
                ErrorCode::InvalidState,
                "CUDA: ba-cycles-worker: requested device unavailable: HIP",
            ))
        }
        fn configure(&mut self, _: &str) -> Result<(), CommandError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(CommandError::new(
                ErrorCode::InvalidState,
                "unexpected local configure",
            ))
        }
        fn execute(&mut self, _: Task) -> Result<ExecOutcome, CommandError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(CommandError::new(
                ErrorCode::InvalidState,
                "unexpected local execute",
            ))
        }
        fn tick(&mut self) {}
        fn supports_direct_cycles(&self) -> bool {
            true
        }
        fn prepare_direct_cycles(
            &mut self,
            _: &mut NativeEngine,
            _: &ba_core::engine_abi::BaConfig,
        ) -> Result<String, CommandError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(CommandError::new(
                ErrorCode::InvalidState,
                "CUDA: ba-cycles-worker: requested device unavailable: HIP",
            ))
        }
        fn identity(&self) -> Option<serde_json::Value> {
            None
        }
    }

    struct ResetGuards;
    impl Drop for ResetGuards {
        fn drop(&mut self) {
            render_plan::install(None);
            render_executor::install(None);
        }
    }

    #[derive(Clone, Copy)]
    enum Step {
        BusyLocal,
        YieldAfterFirst,
        TryLocalLaneRender,
        CompleteAll,
    }

    struct PinnedStub {
        worker_id: String,
        device: Device,
        steps: Arc<Mutex<std::collections::VecDeque<Step>>>,
        seen_frames: Arc<Mutex<Vec<Vec<i32>>>>,
        seen_devices: Arc<Mutex<Vec<Device>>>,
        local_only_calls: Arc<AtomicUsize>,
    }

    fn frame_png(frame: i32) -> Vec<u8> {
        let r = (frame.unsigned_abs() as u8).wrapping_mul(37).wrapping_add(11);
        let rgba = [r, 120, 200, 255].repeat(16 * 16);
        ba_imaging::encode_png_rgba8(16, 16, &rgba, ba_imaging::PngChannels::Rgba).unwrap()
    }

    impl crate::farm_abi::FarmClient for PinnedStub {
        fn roster(&self) -> Result<Roster, &'static str> {
            Ok(Roster {
                workers: vec![Worker {
                    id: self.worker_id.clone(),
                    hostname: "linux".into(),
                    label: "gpu-node".into(),
                    state: "idle".into(),
                    device: self.device,
                    target: String::new(),
                    has_blood: false,
                    extensions: Vec::new(),
                }],
                aliases: Default::default(),
                offline: Vec::new(),
            })
        }
        fn available(&self, _: &str) -> bool {
            true
        }
        fn local_only(&self, _: &str, _: &'static str) {
            self.local_only_calls.fetch_add(1, Ordering::SeqCst);
        }
        fn run(
            &self,
            spec: &RunSpec,
            _: &[u8],
            lane: &mut dyn RenderLane,
        ) -> Result<Outcome, CommandError> {
            assert_eq!(spec.worker.as_deref(), Some(self.worker_id.as_str()));
            self.seen_frames.lock().unwrap().push(spec.frames.clone());
            self.seen_devices.lock().unwrap().push(spec.recipe.device);
            let step = self
                .steps
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(Step::CompleteAll);
            match step {
                Step::BusyLocal => Ok(Outcome::Local("worker_busy")),
                Step::YieldAfterFirst => {
                    let first = spec.frames[0];
                    lane.verified(
                        Unit {
                            ordinal: 0,
                            frame: first,
                            recipe_index: 0,
                        },
                        &frame_png(first),
                        42,
                    )?;
                    Err(
                        CommandError::new(ErrorCode::BlenderError, "worker refused: local_priority")
                            .with_details(json!({
                                "reason": "local_priority",
                                "worker": self.worker_id,
                            })),
                    )
                }
                Step::TryLocalLaneRender => {
                    let _ = lane.render(Unit {
                        ordinal: 0,
                        frame: spec.frames[0],
                        recipe_index: 0,
                    })?;
                    Ok(Outcome::Complete)
                }
                Step::CompleteAll => {
                    for (ord, &frame) in spec.frames.iter().enumerate() {
                        lane.verified(
                            Unit {
                                ordinal: ord as u32,
                                frame,
                                recipe_index: 0,
                            },
                            &frame_png(frame),
                            55,
                        )?;
                    }
                    Ok(Outcome::Complete)
                }
            }
        }
    }

    let make_ctx = || {
        let bytes = ba_core::dom::ResetSpec {
            width: 16,
            height: 16,
            samples: 1,
            fps: 24,
            factory: true,
        }
        .encode()
        .unwrap();
        let mut engine = NativeEngine::from_bytes(&bytes).unwrap();
        engine.rna_set_str("scene.render.engine", "CYCLES").unwrap();
        engine
            .rna_set_str("scene.render.image_settings.file_format", "PNG")
            .unwrap();
        engine
            .rna_set_str("scene.render.image_settings.color_mode", "RGBA")
            .unwrap();
        engine.set_gpu_enabled(false);
        let state = crate::SessionState::new("pinned-worker-guard");
        let config = ba_core::engine_abi::BaConfig {
            farm: true,
            ..Default::default()
        };
        (engine, state, config)
    };

    let expected_gpu = if cfg!(target_os = "macos") {
        Device::Metal
    } else {
        Device::Optix
    };
    let worker_id = "cd".repeat(32);
    let specs = crate::spec_abi::SpecRegistry::load_all();
    let mut reg = crate::HandlerRegistry::new();
    super::register(&mut reg);
    let _guards = ResetGuards;

    // 1. render.sequence --worker linux --device GPU:
    //    worker_busy -> partial frame 1 + local_priority -> completes only [2, 3],
    //    never calls the local RenderExecutor, restores gpu_enabled() == false.
    {
        let exec_calls = Arc::new(AtomicUsize::new(0));
        let local_only = Arc::new(AtomicUsize::new(0));
        let seen_frames = Arc::new(Mutex::new(Vec::new()));
        let seen_devices = Arc::new(Mutex::new(Vec::new()));
        render_executor::install(Some(Box::new(ForbiddenExecutor {
            calls: exec_calls.clone(),
        })));
        render_plan::install(Some(Box::new(PinnedStub {
            worker_id: worker_id.clone(),
            device: expected_gpu,
            steps: Arc::new(Mutex::new(
                [Step::BusyLocal, Step::YieldAfterFirst, Step::CompleteAll].into(),
            )),
            seen_frames: seen_frames.clone(),
            seen_devices: seen_devices.clone(),
            local_only_calls: local_only.clone(),
        })));
        let (mut engine, mut state, mut config) = make_ctx();
        let out_dir = tempfile::tempdir().unwrap();
        let params = json!({
            "out_dir": out_dir.path().to_string_lossy(),
            "frames": [1, 2, 3],
            "width": 16,
            "height": 16,
            "samples": 1,
            "engine": "CYCLES",
            "device": "GPU",
            "worker": "linux",
        });
        let res = reg
            .dispatch("render.sequence", &params, &mut engine, &mut state, &mut config, &specs)
            .expect("pinned render.sequence must wait, retry, and complete");
        assert_eq!(res["frame_count"], 3);
        assert_eq!(exec_calls.load(Ordering::SeqCst), 0);
        assert_eq!(local_only.load(Ordering::SeqCst), 0);
        assert!(!engine.gpu_enabled(), "author gpu_enabled must be restored");
        assert_eq!(
            *seen_frames.lock().unwrap(),
            vec![vec![1, 2, 3], vec![1, 2, 3], vec![2, 3]],
            "already-verified frame 1 must be reused and not re-requested"
        );
        assert!(seen_devices.lock().unwrap().iter().all(|&d| d == expected_gpu));
        for f in [1, 2, 3] {
            let p = ba_data_abi::frames::path_for(out_dir.path(), f, ba_data_abi::frames::FrameFormat::Png);
            assert_eq!(std::fs::read(&p).unwrap(), frame_png(f));
        }
    }

    // 2. render.sequence --worker linux --device GPU --no-wait fails fast with exact
    //    worker_busy / local_priority / local_render_forbidden (never missing-GPU error).
    for (step, expected_reason) in [
        (Step::BusyLocal, "worker_busy"),
        (Step::YieldAfterFirst, "local_priority"),
        (Step::TryLocalLaneRender, "local_render_forbidden"),
    ] {
        let exec_calls = Arc::new(AtomicUsize::new(0));
        render_executor::install(Some(Box::new(ForbiddenExecutor {
            calls: exec_calls.clone(),
        })));
        render_plan::install(Some(Box::new(PinnedStub {
            worker_id: worker_id.clone(),
            device: expected_gpu,
            steps: Arc::new(Mutex::new([step].into())),
            seen_frames: Arc::new(Mutex::new(Vec::new())),
            seen_devices: Arc::new(Mutex::new(Vec::new())),
            local_only_calls: Arc::new(AtomicUsize::new(0)),
        })));
        let (mut engine, mut state, mut config) = make_ctx();
        let out_dir = tempfile::tempdir().unwrap();
        let params = json!({
            "out_dir": out_dir.path().to_string_lossy(),
            "frames": [1, 2],
            "width": 16,
            "height": 16,
            "samples": 1,
            "engine": "CYCLES",
            "device": "GPU",
            "worker": "linux",
            "no_wait": true,
        });
        let err = reg
            .dispatch("render.sequence", &params, &mut engine, &mut state, &mut config, &specs)
            .expect_err("pinned --no-wait must fail fast");
        assert_eq!(err.code, ErrorCode::InvalidState, "{err:?}");
        assert_eq!(err.details.as_ref().unwrap()["reason"], expected_reason, "{err:?}");
        assert_eq!(exec_calls.load(Ordering::SeqCst), 0);
        assert!(!engine.gpu_enabled(), "author gpu_enabled must be restored on error");
        if matches!(step, Step::YieldAfterFirst) {
            // Streaming atomic commit preserves already-verified frame 1 on failure
            // while never writing unverified frame 2.
            let f1 = ba_data_abi::frames::path_for(out_dir.path(), 1, ba_data_abi::frames::FrameFormat::Png);
            let f2 = ba_data_abi::frames::path_for(out_dir.path(), 2, ba_data_abi::frames::FrameFormat::Png);
            assert_eq!(std::fs::read(&f1).unwrap(), frame_png(1));
            assert!(!f2.exists(), "unverified frame 2 must not be written");
        } else {
            let written: Vec<_> = std::fs::read_dir(out_dir.path())
                .unwrap()
                .filter_map(Result::ok)
                .collect();
            assert!(written.is_empty(), "failed pinned sequence with 0 verified frames must write 0 files: {written:?}");
        }
    }

    // 3. render.contact_sheet --worker linux --device GPU retries on local_priority,
    //    reuses verified tile 1, honors --no-wait, and refuses unsupported views
    //    without spawning a local renderer or falling back to Home.
    {
        let exec_calls = Arc::new(AtomicUsize::new(0));
        let seen_frames = Arc::new(Mutex::new(Vec::new()));
        render_executor::install(Some(Box::new(ForbiddenExecutor {
            calls: exec_calls.clone(),
        })));
        render_plan::install(Some(Box::new(PinnedStub {
            worker_id: worker_id.clone(),
            device: expected_gpu,
            steps: Arc::new(Mutex::new(
                [Step::YieldAfterFirst, Step::CompleteAll].into(),
            )),
            seen_frames: seen_frames.clone(),
            seen_devices: Arc::new(Mutex::new(Vec::new())),
            local_only_calls: Arc::new(AtomicUsize::new(0)),
        })));
        let (mut engine, mut state, mut config) = make_ctx();
        let tmp = tempfile::tempdir().unwrap();
        let sheet_path = tmp.path().join("sheet.png");
        let params = json!({
            "path": sheet_path.to_string_lossy(),
            "frames": [1, 2],
            "tile_width": 16,
            "tile_height": 16,
            "samples": 1,
            "device": "GPU",
            "worker": "linux",
        });
        let res = reg
            .dispatch("render.contact_sheet", &params, &mut engine, &mut state, &mut config, &specs)
            .expect("pinned contact_sheet must retry and succeed");
        assert!(sheet_path.is_file() && res["path"].is_string());
        assert_eq!(exec_calls.load(Ordering::SeqCst), 0);
        assert_eq!(*seen_frames.lock().unwrap(), vec![vec![1, 2], vec![2]]);
        assert!(!engine.gpu_enabled());

        // --no-wait returns exact local_priority.
        render_plan::install(Some(Box::new(PinnedStub {
            worker_id: worker_id.clone(),
            device: expected_gpu,
            steps: Arc::new(Mutex::new([Step::YieldAfterFirst].into())),
            seen_frames: Arc::new(Mutex::new(Vec::new())),
            seen_devices: Arc::new(Mutex::new(Vec::new())),
            local_only_calls: Arc::new(AtomicUsize::new(0)),
        })));
        let fail_path = tmp.path().join("fail.png");
        let err = reg
            .dispatch(
                "render.contact_sheet",
                &json!({
                    "path": fail_path.to_string_lossy(),
                    "frames": [1, 2],
                    "tile_width": 16,
                    "tile_height": 16,
                    "samples": 1,
                    "device": "GPU",
                    "worker": "linux",
                    "no_wait": true,
                }),
                &mut engine,
                &mut state,
                &mut config,
                &specs,
            )
            .expect_err("pinned contact_sheet --no-wait must fail fast");
        assert_eq!(err.code, ErrorCode::InvalidState, "{err:?}");
        assert_eq!(err.details.as_ref().unwrap()["reason"], "local_priority", "{err:?}");
        assert!(!fail_path.exists());
        assert_eq!(exec_calls.load(Ordering::SeqCst), 0);

        // Unsupported views with --worker fails closed instead of rendering locally.
        let views_path = tmp.path().join("views.png");
        let views_err = reg
            .dispatch(
                "render.contact_sheet",
                &json!({
                    "path": views_path.to_string_lossy(),
                    "views": [{"label": "Front", "location": [0, -5, 2], "target": [0, 0, 0]}],
                    "tile_width": 16,
                    "tile_height": 16,
                    "samples": 1,
                    "device": "GPU",
                    "worker": "linux",
                }),
                &mut engine,
                &mut state,
                &mut config,
                &specs,
            )
            .expect_err("pinned contact_sheet with views must refuse local fallback");
        assert_eq!(views_err.code, ErrorCode::InvalidState, "{views_err:?}");
        assert_eq!(
            views_err.details.as_ref().unwrap()["reason"],
            "unsupported_sheet",
            "{views_err:?}"
        );
        assert!(!views_path.exists());
        assert_eq!(exec_calls.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn pinned_worker_survives_broker_restart_and_offline_but_rejects_unknown_and_revoked() {
    use crate::farm_abi::OfflineWorker;
    use std::collections::VecDeque;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    #[derive(Clone, Copy)]
    enum RosterState {
        Idle,
        Offline,
        BrokerOffline,
        Revoked,
    }

    #[derive(Clone, Copy)]
    enum RunStep {
        VerifyFirstThen(&'static str),
        Fail(&'static str),
        CompleteAll,
    }

    struct ReconnectStub {
        worker_id: String,
        rosters: Arc<Mutex<VecDeque<RosterState>>>,
        runs: Arc<Mutex<VecDeque<RunStep>>>,
        seen_frames: Arc<Mutex<Vec<Vec<i32>>>>,
        local_only_calls: Arc<AtomicUsize>,
    }

    fn png_for(frame: i32) -> Vec<u8> {
        let r = (frame.unsigned_abs() as u8).wrapping_mul(19).wrapping_add(5);
        let rgba = [r, 90, 180, 255].repeat(16 * 16);
        ba_imaging::encode_png_rgba8(16, 16, &rgba, ba_imaging::PngChannels::Rgba).unwrap()
    }

    impl crate::farm_abi::FarmClient for ReconnectStub {
        fn roster(&self) -> Result<Roster, &'static str> {
            let state = {
                let mut q = self.rosters.lock().unwrap();
                if q.len() > 1 {
                    q.pop_front().unwrap()
                } else {
                    q.front().copied().unwrap_or(RosterState::Idle)
                }
            };
            match state {
                RosterState::Idle => Ok(Roster {
                    workers: vec![Worker {
                        id: self.worker_id.clone(),
                        hostname: "studio-node".into(),
                        label: "linux".into(),
                        state: "idle".into(),
                        device: Device::Cpu,
                        target: String::new(),
                        has_blood: false,
                        extensions: Vec::new(),
                    }],
                    aliases: Default::default(),
                    offline: Vec::new(),
                }),
                RosterState::Offline => Ok(Roster {
                    workers: Vec::new(),
                    aliases: Default::default(),
                    offline: vec![OfflineWorker {
                        id: self.worker_id.clone(),
                        hostname: "studio-node".into(),
                        label: "linux".into(),
                    }],
                }),
                RosterState::BrokerOffline => Err("broker_offline"),
                RosterState::Revoked => Ok(Roster::default()),
            }
        }
        fn available(&self, _: &str) -> bool {
            true
        }
        fn local_only(&self, _: &str, _: &'static str) {
            self.local_only_calls.fetch_add(1, Ordering::SeqCst);
        }
        fn run(
            &self,
            spec: &RunSpec,
            _: &[u8],
            lane: &mut dyn RenderLane,
        ) -> Result<Outcome, CommandError> {
            self.seen_frames.lock().unwrap().push(spec.frames.clone());
            let step = self
                .runs
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(RunStep::CompleteAll);
            match step {
                RunStep::VerifyFirstThen(reason) => {
                    let first = spec.frames[0];
                    lane.verified(
                        Unit {
                            ordinal: 0,
                            frame: first,
                            recipe_index: 0,
                        },
                        &png_for(first),
                        30,
                    )?;
                    Err(CommandError::new(ErrorCode::BlenderError, reason)
                        .with_details(json!({"reason": reason, "worker": self.worker_id})))
                }
                RunStep::Fail(reason) => Err(CommandError::new(ErrorCode::BlenderError, reason)
                    .with_details(json!({"reason": reason, "worker": self.worker_id}))),
                RunStep::CompleteAll => {
                    for (ord, &frame) in spec.frames.iter().enumerate() {
                        lane.verified(
                            Unit {
                                ordinal: ord as u32,
                                frame,
                                recipe_index: 0,
                            },
                            &png_for(frame),
                            40,
                        )?;
                    }
                    Ok(Outcome::Complete)
                }
            }
        }
    }

    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            render_plan::install(None);
        }
    }
    let _reset = Reset;

    let make_ctx = || {
        let bytes = ba_core::dom::ResetSpec {
            width: 16,
            height: 16,
            samples: 1,
            fps: 24,
            factory: true,
        }
        .encode()
        .unwrap();
        let mut engine = NativeEngine::from_bytes(&bytes).unwrap();
        engine.rna_set_str("scene.render.engine", "CYCLES").unwrap();
        engine
            .rna_set_str("scene.render.image_settings.file_format", "PNG")
            .unwrap();
        engine
            .rna_set_str("scene.render.image_settings.color_mode", "RGBA")
            .unwrap();
        let state = crate::SessionState::new("reconnect-guard");
        let config = ba_core::engine_abi::BaConfig {
            farm: true,
            ..Default::default()
        };
        (engine, state, config)
    };

    let worker_id = "ef".repeat(32);
    let specs = crate::spec_abi::SpecRegistry::load_all();
    let mut reg = crate::HandlerRegistry::new();
    super::register(&mut reg);

    // 1. Survives daemon_restarting -> broker_offline -> worker_offline while
    //    reusing verified frame 10 and never falling back to Home.
    {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let local_only = Arc::new(AtomicUsize::new(0));
        render_plan::install(Some(Box::new(ReconnectStub {
            worker_id: worker_id.clone(),
            rosters: Arc::new(Mutex::new(
                [
                    RosterState::Idle,
                    RosterState::BrokerOffline,
                    RosterState::Offline,
                    RosterState::Idle,
                ]
                .into(),
            )),
            runs: Arc::new(Mutex::new(
                [
                    RunStep::VerifyFirstThen("daemon_restarting"),
                    RunStep::Fail("broker_offline"),
                    RunStep::Fail("worker_offline"),
                    RunStep::CompleteAll,
                ]
                .into(),
            )),
            seen_frames: seen.clone(),
            local_only_calls: local_only.clone(),
        })));
        let (mut engine, mut state, mut config) = make_ctx();
        let out_dir = tempfile::tempdir().unwrap();
        let res = reg
            .dispatch(
                "render.sequence",
                &json!({
                    "out_dir": out_dir.path().to_string_lossy(),
                    "frames": [10, 11, 12],
                    "width": 16,
                    "height": 16,
                    "samples": 1,
                    "engine": "CYCLES",
                    "device": "CPU",
                    "worker": "linux",
                }),
                &mut engine,
                &mut state,
                &mut config,
                &specs,
            )
            .expect("pinned sequence must survive transient restart/offline");
        assert_eq!(res["frame_count"], 3);
        assert_eq!(local_only.load(Ordering::SeqCst), 0);
        assert_eq!(
            *seen.lock().unwrap(),
            vec![vec![10, 11, 12], vec![11, 12], vec![11, 12], vec![11, 12]]
        );
        for f in [10, 11, 12] {
            let p = ba_data_abi::frames::path_for(out_dir.path(), f, ba_data_abi::frames::FrameFormat::Png);
            assert_eq!(std::fs::read(&p).unwrap(), png_for(f));
        }
    }

    // 2. --no-wait fails immediately with exact worker_offline / broker_offline / daemon_restarting.
    for reason in ["worker_offline", "broker_offline", "daemon_restarting"] {
        render_plan::install(Some(Box::new(ReconnectStub {
            worker_id: worker_id.clone(),
            rosters: Arc::new(Mutex::new([RosterState::Idle].into())),
            runs: Arc::new(Mutex::new([RunStep::Fail(reason)].into())),
            seen_frames: Arc::new(Mutex::new(Vec::new())),
            local_only_calls: Arc::new(AtomicUsize::new(0)),
        })));
        let (mut engine, mut state, mut config) = make_ctx();
        let out_dir = tempfile::tempdir().unwrap();
        let err = reg
            .dispatch(
                "render.sequence",
                &json!({
                    "out_dir": out_dir.path().to_string_lossy(),
                    "frames": [1, 2],
                    "width": 16,
                    "height": 16,
                    "samples": 1,
                    "engine": "CYCLES",
                    "device": "CPU",
                    "worker": "linux",
                    "no_wait": true,
                }),
                &mut engine,
                &mut state,
                &mut config,
                &specs,
            )
            .expect_err("--no-wait must fail fast");
        assert_eq!(err.details.as_ref().unwrap()["reason"], reason, "{err:?}");
        assert!(std::fs::read_dir(out_dir.path()).unwrap().next().is_none());
    }

    // 3. Unknown/typo worker fails immediately even when wait is enabled.
    {
        render_plan::install(Some(Box::new(ReconnectStub {
            worker_id: worker_id.clone(),
            rosters: Arc::new(Mutex::new([RosterState::Offline].into())),
            runs: Arc::new(Mutex::new(VecDeque::new())),
            seen_frames: Arc::new(Mutex::new(Vec::new())),
            local_only_calls: Arc::new(AtomicUsize::new(0)),
        })));
        let (mut engine, mut state, mut config) = make_ctx();
        let out_dir = tempfile::tempdir().unwrap();
        let err = reg
            .dispatch(
                "render.sequence",
                &json!({
                    "out_dir": out_dir.path().to_string_lossy(),
                    "frames": [1],
                    "width": 16,
                    "height": 16,
                    "samples": 1,
                    "engine": "CYCLES",
                    "device": "CPU",
                    "worker": "linxu-typo",
                }),
                &mut engine,
                &mut state,
                &mut config,
                &specs,
            )
            .expect_err("unknown worker must fail immediately");
        assert_eq!(
            err.details.as_ref().unwrap()["reason"],
            "unknown_offline_or_unauthorized"
        );
    }

    // 4. A worker revoked while offline stops waiting immediately.
    {
        render_plan::install(Some(Box::new(ReconnectStub {
            worker_id: worker_id.clone(),
            rosters: Arc::new(Mutex::new(
                [RosterState::Idle, RosterState::Offline, RosterState::Revoked].into(),
            )),
            runs: Arc::new(Mutex::new([RunStep::Fail("worker_offline")].into())),
            seen_frames: Arc::new(Mutex::new(Vec::new())),
            local_only_calls: Arc::new(AtomicUsize::new(0)),
        })));
        let (mut engine, mut state, mut config) = make_ctx();
        let out_dir = tempfile::tempdir().unwrap();
        let err = reg
            .dispatch(
                "render.sequence",
                &json!({
                    "out_dir": out_dir.path().to_string_lossy(),
                    "frames": [1, 2],
                    "width": 16,
                    "height": 16,
                    "samples": 1,
                    "engine": "CYCLES",
                    "device": "CPU",
                    "worker": "linux",
                }),
                &mut engine,
                &mut state,
                &mut config,
                &specs,
            )
            .expect_err("revoked worker must stop waiting immediately");
        assert_eq!(
            err.details.as_ref().unwrap()["reason"],
            "unknown_offline_or_unauthorized"
        );
    }
}

#[test]
fn streaming_atomic_commit_preserves_verified_frames_on_failure_and_resumes_cleanly() {
    use std::sync::{Arc, Mutex};

    struct ClearClient;
    impl Drop for ClearClient {
        fn drop(&mut self) {
            render_plan::install(None);
        }
    }
    let _clear = ClearClient;

    let worker_id = "ab".repeat(32);
    fn png_for_frame(frame: i32) -> Vec<u8> {
        let r = (frame.unsigned_abs() as u8).wrapping_mul(37).wrapping_add(11);
        let rgba = [r, 110, 200, 255].repeat(32 * 32);
        ba_imaging::encode_png_rgba8(32, 32, &rgba, ba_imaging::PngChannels::Rgba).unwrap()
    }

    struct PartialFailStub {
        worker_id: String,
        attempt: Arc<Mutex<usize>>,
        dispatched: Arc<Mutex<Vec<Vec<i32>>>>,
    }
    impl crate::farm_abi::FarmClient for PartialFailStub {
        fn roster(&self) -> Result<Roster, &'static str> {
            Ok(Roster {
                workers: vec![Worker {
                    id: self.worker_id.clone(),
                    hostname: "pod0".into(),
                    label: "linux".into(),
                    state: "idle".into(),
                    device: Device::Cpu,
                    target: String::new(),
                    has_blood: false,
                    extensions: Vec::new(),
                }],
                aliases: Default::default(),
                offline: Vec::new(),
            })
        }
        fn available(&self, _: &str) -> bool {
            true
        }
        fn local_only(&self, _: &str, _: &'static str) {}
        fn run(
            &self,
            spec: &RunSpec,
            _: &[u8],
            lane: &mut dyn RenderLane,
        ) -> Result<Outcome, CommandError> {
            self.dispatched.lock().unwrap().push(spec.frames.clone());
            let mut att = self.attempt.lock().unwrap();
            *att += 1;
            if *att == 1 {
                // Verify frames 1 and 2, then fail mid-run (simulating worker_offline / cancel)!
                for (ord, &frame) in spec.frames.iter().take(2).enumerate() {
                    lane.verified(
                        Unit {
                            ordinal: ord as u32,
                            frame,
                            recipe_index: 0,
                        },
                        &png_for_frame(frame),
                        15,
                    )?;
                }
                return Err(CommandError::new(
                    ErrorCode::BlenderError,
                    "Render broker lost the run before publication: worker refused: worker_offline",
                )
                .with_details(json!({"reason": "worker_offline", "worker": self.worker_id})));
            }
            for (ord, &frame) in spec.frames.iter().enumerate() {
                lane.verified(
                    Unit {
                        ordinal: ord as u32,
                        frame,
                        recipe_index: 0,
                    },
                    &png_for_frame(frame),
                    15,
                )?;
            }
            Ok(Outcome::Complete)
        }
    }

    let dispatched = Arc::new(Mutex::new(Vec::new()));
    render_plan::install(Some(Box::new(PartialFailStub {
        worker_id: worker_id.clone(),
        attempt: Arc::new(Mutex::new(0)),
        dispatched: dispatched.clone(),
    })));

    let mut engine = NativeEngine::init_default(false).unwrap();
    engine
        .reset(ba_core::dom::ResetSpec {
            width: 32,
            height: 32,
            samples: 1,
            fps: 24,
            factory: true,
        })
        .unwrap();
    engine.rna_set_str("scene.render.engine", "CYCLES").unwrap();
    engine.rna_set_str("scene.cycles.device", "CPU").unwrap();
    engine
        .rna_set_str("scene.render.image_settings.color_mode", "RGBA")
        .unwrap();
    engine
        .rna_set_str("scene.render.image_settings.color_depth", "8")
        .unwrap();

    let mut state = crate::SessionState::new("partial-commit");
    let mut config = ba_core::engine_abi::BaConfig {
        farm: true,
        ..Default::default()
    };
    let out_dir = tempfile::tempdir().unwrap();
    let specs = crate::spec_abi::SpecRegistry::load_all();
    let mut reg = crate::HandlerRegistry::new();
    super::register(&mut reg);

    // Run 1: fails after verifying frames 1 & 2 (with no_wait so it returns Err immediately).
    let err = reg
        .dispatch(
            "render.sequence",
            &json!({
                "out_dir": out_dir.path(),
                "frame_start": 1,
                "frame_end": 4,
                "width": 32,
                "height": 32,
                "samples": 1,
                "device": "CPU",
                "worker": worker_id,
                "no_wait": true,
            }),
            &mut engine,
            &mut state,
            &mut config,
            &specs,
        )
        .unwrap_err();
    assert!(
        err.message.contains("worker_offline"),
        "expected worker_offline error, got: {err}"
    );

    // Assert frames 1 & 2 are ALREADY atomically committed on disk in --out_dir!
    for f in [1, 2] {
        let p = ba_data_abi::frames::path_for(out_dir.path(), f, ba_data_abi::frames::FrameFormat::Png);
        assert!(
            p.is_file(),
            "verified frame {f} must be committed immediately to out_dir even when run fails"
        );
        assert_eq!(std::fs::read(&p).unwrap(), png_for_frame(f));
    }
    assert!(
        !ba_data_abi::frames::path_for(out_dir.path(), 3, ba_data_abi::frames::FrameFormat::Png).exists(),
        "unverified frame 3 must not exist yet"
    );
    // Ensure zero stray .part files were left behind.
    for entry in std::fs::read_dir(out_dir.path()).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.contains(".part."), "stray partial file left behind: {name}");
    }

    // Run 2: retry the exact same 1..=4 sequence into the same out_dir -> skips frames 1 & 2!
    let ok = reg
        .dispatch(
            "render.sequence",
            &json!({
                "out_dir": out_dir.path(),
                "frame_start": 1,
                "frame_end": 4,
                "width": 32,
                "height": 32,
                "samples": 1,
                "device": "CPU",
                "worker": worker_id,
                "no_wait": true,
            }),
            &mut engine,
            &mut state,
            &mut config,
            &specs,
        )
        .unwrap();
    assert_eq!(ok["frames_rendered"], 4);
    assert_eq!(
        *dispatched.lock().unwrap(),
        vec![vec![1, 2, 3, 4], vec![3, 4]],
        "resume must dispatch ONLY missing frames [3, 4] and reuse committed [1, 2]"
    );
    for f in 1..=4 {
        let p = ba_data_abi::frames::path_for(out_dir.path(), f, ba_data_abi::frames::FrameFormat::Png);
        assert_eq!(std::fs::read(&p).unwrap(), png_for_frame(f));
    }
    assert!(
        !out_dir.path().join(RESUME_SIDECAR).exists(),
        "resume sidecar must be removed once all frames are published"
    );
}

#[test]
fn pinned_worker_wait_ticket_enqueues_reuses_and_releases() {
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    struct TicketStub {
        worker_id: String,
        queued: Arc<Mutex<Vec<[u8; 16]>>>,
        released: Arc<Mutex<Vec<[u8; 16]>>>,
        run_waiters: Arc<Mutex<Vec<Option<[u8; 16]>>>>,
        queue_calls: Arc<AtomicUsize>,
        fail_first_run: bool,
        runs: AtomicUsize,
    }

    impl crate::farm_abi::FarmClient for TicketStub {
        fn roster(&self) -> Result<Roster, &'static str> {
            Ok(Roster {
                workers: vec![Worker {
                    id: self.worker_id.clone(),
                    hostname: "studio-node".into(),
                    label: "linux".into(),
                    state: "idle".into(),
                    device: Device::Cpu,
                    target: String::new(),
                    has_blood: false,
                    extensions: Vec::new(),
                }],
                aliases: Default::default(),
                offline: Vec::new(),
            })
        }
        fn queue_worker(&self, worker_id: &str, waiter: [u8; 16]) -> Result<usize, &'static str> {
            assert_eq!(worker_id, self.worker_id);
            self.queued.lock().unwrap().push(waiter);
            // First poll sees position 1 (someone ahead); subsequent polls see 0.
            let n = self.queue_calls.fetch_add(1, Ordering::SeqCst);
            Ok(usize::from(n == 0))
        }
        fn release_worker_waiter(&self, worker_id: &str, waiter: [u8; 16]) {
            assert_eq!(worker_id, self.worker_id);
            self.released.lock().unwrap().push(waiter);
        }
        fn available(&self, _: &str) -> bool {
            true
        }
        fn local_only(&self, _: &str, _: &'static str) {}
        fn run(
            &self,
            spec: &RunSpec,
            scene: &[u8],
            lane: &mut dyn RenderLane,
        ) -> Result<Outcome, CommandError> {
            self.run_as_waiter(spec, scene, lane, None)
        }
        fn run_as_waiter(
            &self,
            spec: &RunSpec,
            _: &[u8],
            lane: &mut dyn RenderLane,
            waiter: Option<[u8; 16]>,
        ) -> Result<Outcome, CommandError> {
            self.run_waiters.lock().unwrap().push(waiter);
            let attempt = self.runs.fetch_add(1, Ordering::SeqCst);
            if self.fail_first_run && attempt == 0 {
                return Err(CommandError::new(ErrorCode::BlenderError, "local_priority")
                    .with_details(json!({"reason": "local_priority", "worker": self.worker_id})));
            }
            let rgba = [80u8, 120, 160, 255].repeat(16 * 16);
            let png =
                ba_imaging::encode_png_rgba8(16, 16, &rgba, ba_imaging::PngChannels::Rgba).unwrap();
            for (ord, &frame) in spec.frames.iter().enumerate() {
                lane.verified(
                    Unit {
                        ordinal: ord as u32,
                        frame,
                        recipe_index: 0,
                    },
                    &png,
                    10,
                )?;
            }
            Ok(Outcome::Complete)
        }
    }

    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            render_plan::install(None);
        }
    }
    let _reset = Reset;

    let make_ctx = || {
        let bytes = ba_core::dom::ResetSpec {
            width: 16,
            height: 16,
            samples: 1,
            fps: 24,
            factory: true,
        }
        .encode()
        .unwrap();
        let mut engine = NativeEngine::from_bytes(&bytes).unwrap();
        engine.rna_set_str("scene.render.engine", "CYCLES").unwrap();
        engine
            .rna_set_str("scene.render.image_settings.file_format", "PNG")
            .unwrap();
        engine
            .rna_set_str("scene.render.image_settings.color_mode", "RGBA")
            .unwrap();
        (
            engine,
            crate::SessionState::new("fifo-ticket"),
            ba_core::engine_abi::BaConfig {
                farm: true,
                ..Default::default()
            },
        )
    };

    let worker_id = "12".repeat(32);
    let specs = crate::spec_abi::SpecRegistry::load_all();
    let mut reg = crate::HandlerRegistry::new();
    super::register(&mut reg);

    // 1. Default wait=true keeps ONE stable waiter ID across initial queue wait
    //    and mid-batch local_priority retry, and releases it once on finish.
    let queued = Arc::new(Mutex::new(Vec::new()));
    let released = Arc::new(Mutex::new(Vec::new()));
    let run_waiters = Arc::new(Mutex::new(Vec::new()));
    render_plan::install(Some(Box::new(TicketStub {
        worker_id: worker_id.clone(),
        queued: queued.clone(),
        released: released.clone(),
        run_waiters: run_waiters.clone(),
        queue_calls: Arc::new(AtomicUsize::new(0)),
        fail_first_run: true,
        runs: AtomicUsize::new(0),
    })));
    let (mut engine, mut state, mut config) = make_ctx();
    let out_dir = tempfile::tempdir().unwrap();
    reg.dispatch(
        "render.sequence",
        &json!({
            "out_dir": out_dir.path().to_string_lossy(),
            "frames": [1],
            "width": 16,
            "height": 16,
            "samples": 1,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": "linux",
        }),
        &mut engine,
        &mut state,
        &mut config,
        &specs,
    )
    .expect("sequence should succeed after waiting for head-of-line and retry");
    let q = queued.lock().unwrap().clone();
    assert!(q.len() >= 3, "expected initial pos=1, pos=0, and retry refresh: {q:?}");
    let ticket_id = q[0];
    assert!(q.iter().all(|&id| id == ticket_id), "ticket ID must stay stable");
    assert_eq!(*run_waiters.lock().unwrap(), vec![Some(ticket_id), Some(ticket_id)]);
    assert_eq!(*released.lock().unwrap(), vec![ticket_id]);

    // 2. --no-wait never enqueues a FIFO ticket and passes waiter = None.
    let queued2 = Arc::new(Mutex::new(Vec::new()));
    let released2 = Arc::new(Mutex::new(Vec::new()));
    let run_waiters2 = Arc::new(Mutex::new(Vec::new()));
    render_plan::install(Some(Box::new(TicketStub {
        worker_id,
        queued: queued2.clone(),
        released: released2.clone(),
        run_waiters: run_waiters2.clone(),
        queue_calls: Arc::new(AtomicUsize::new(0)),
        fail_first_run: false,
        runs: AtomicUsize::new(0),
    })));
    let out_dir2 = tempfile::tempdir().unwrap();
    reg.dispatch(
        "render.sequence",
        &json!({
            "out_dir": out_dir2.path().to_string_lossy(),
            "frames": [2],
            "width": 16,
            "height": 16,
            "samples": 1,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": "linux",
            "no_wait": true,
        }),
        &mut engine,
        &mut state,
        &mut config,
        &specs,
    )
    .expect("no_wait on idle worker succeeds");
    assert!(queued2.lock().unwrap().is_empty());
    assert!(released2.lock().unwrap().is_empty());
    assert_eq!(*run_waiters2.lock().unwrap(), vec![None]);
}

/// Classify `Outcome::Mixed(other)` into `(mixed_flag, remote_device, warning)`.
/// When `remote_only` is true (`skip_home` and Home rendered 0 frames), report
/// the remote backend directly instead of claiming a mixed CPU+GPU run.
fn classify_mixed_outcome(
    recipe_device: Device,
    other: Device,
    calibration: Calibration,
    remote_only: bool,
) -> (bool, Option<Device>, Option<String>) {
    if remote_only {
        let warning = (calibration == Calibration::Off).then(|| {
            format!(
                "{} contributed frames with farm calibration off. Pixels may differ.",
                other.backend()
            )
        });
        return (false, Some(other), warning);
    }
    if calibration == Calibration::Off {
        return (
            recipe_device != other,
            None,
            Some(format!(
                "{} contributed frames with farm calibration off. Pixels may differ.",
                other.backend()
            )),
        );
    }
    if recipe_device == other {
        return (
            false,
            None,
            Some(format!(
                "Mixed Cycles preview: different {} profiles passed a common frame comparison. Pixels can vary across machines.",
                other.backend()
            )),
        );
    }
    (
        true,
        None,
        Some(format!(
            "Mixed Cycles preview: {} and {} passed a common frame comparison. Pixels can vary across devices.",
            recipe_device.backend(),
            other.backend()
        )),
    )
}

#[test]
fn cloud_only_single_gpu_backend_is_not_reported_as_mixed() {
    let (mixed, remote, warn) =
        classify_mixed_outcome(Device::Cpu, Device::Optix, Calibration::Default, true);
    assert!(!mixed);
    assert_eq!(remote, Some(Device::Optix));
    assert!(warn.is_none());

    let (mixed_hybrid, remote_hybrid, warn_hybrid) =
        classify_mixed_outcome(Device::Cpu, Device::Optix, Calibration::Default, false);
    assert!(mixed_hybrid);
    assert_eq!(remote_hybrid, None);
    assert!(warn_hybrid.is_some());
}
