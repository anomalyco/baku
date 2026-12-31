//! Post-render wiring between `ba_core::compositor`, Cycles AOV decoding,
//! OCIO `DisplayView` tonemapping, and `CompositorNodeOutputFile` writing.

use ba_core::compositor::{
    CompositorGraph, EvalContext, FileOutputFormat, FileOutputRequest, FloatImage, RenderPasses,
    SocketKind, linear_to_srgb_f32,
};
use ba_core::dom::NativeEngine;
use ba_core::dom::render::RenderOutput;
use ba_imaging::exr_io::{
    ExrChannels, ExrCodec, ExrDepth, ExrOptions, ExrPass, ExrWindow, encode_exr_multilayer,
    encode_exr_single,
};
use ba_imaging::view::DisplayView;
use ba_core::engine_abi::CommandError;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// RAII guard enabling scene compositor evaluation during a render command
/// (mirrors `bloom::Bloom`).
pub(super) struct CpuCompositor(bool);

impl Drop for CpuCompositor {
    fn drop(&mut self) {
        ACTIVE.with(|slot| slot.set(self.0));
    }
}

impl CpuCompositor {
    pub(super) fn apply(
        _eng: &NativeEngine,
        _engine: Option<&str>,
    ) -> Result<Option<Self>, CommandError> {
        let prev = ACTIVE.with(|slot| slot.replace(true));
        Ok(Some(Self(prev)))
    }
}

pub(super) fn is_active() -> bool {
    ACTIVE.with(Cell::get)
}

/// Decode a `ba-cycles-worker --aovs` OpenEXR payload into `RenderPasses`.
pub(super) fn decode_aov_exr_into_passes(
    aov_bytes: &[u8],
    full_w: usize,
    full_h: usize,
    crop_rect: Option<[u32; 4]>,
    passes: &mut RenderPasses,
) -> Result<(), String> {
    use exr::prelude::{ReadChannels, ReadLayers};
    let img = exr::prelude::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .from_buffered(std::io::Cursor::new(aov_bytes))
        .map_err(|e| format!("compositor AOV EXR decode: {e}"))?;

    let (out_w, out_h) = match crop_rect {
        Some([_, _, cw, ch]) => (cw as usize, ch as usize),
        None => (full_w, full_h),
    };
    let crop_vals = |vals: Vec<f32>| -> Vec<f32> {
        let Some([cx, cy, cw, ch]) = crop_rect else {
            return vals;
        };
        if vals.len() != full_w * full_h {
            return vals;
        }
        let (cx, cy, cw, ch) = (cx as usize, cy as usize, cw as usize, ch as usize);
        let mut out = Vec::with_capacity(cw * ch);
        for row in cy..(cy + ch).min(full_h) {
            let start = row * full_w + cx;
            out.extend_from_slice(&vals[start..(start + cw).min(row * full_w + full_w)]);
        }
        out
    };

    let mut by_pass: BTreeMap<String, BTreeMap<String, Vec<f32>>> = BTreeMap::new();
    for ch in &img.layer_data.channel_data.list {
        let full = ch.name.to_string();
        let vals = crop_vals(ch.sample_data.values_as_f32().collect());
        if vals.len() != out_w * out_h {
            continue;
        }
        if let Some((pass, comp)) = full.rsplit_once('.') {
            by_pass
                .entry(pass.to_owned())
                .or_default()
                .insert(comp.to_owned(), vals);
        } else {
            by_pass
                .entry(full)
                .or_default()
                .insert("V".to_owned(), vals);
        }
    }

    let n = out_w * out_h;
    for (raw_name, chans) in by_pass {
        let blender_name = match raw_name.as_str() {
            "depth" => "Depth",
            "normal" => "Normal",
            "albedo" => "DiffCol",
            "emission" => "Emit",
            "diffuse_direct" => "DiffDir",
            "glossy_direct" => "GlossDir",
            "alpha" => "Alpha",
            "beauty" => continue,
            other => other,
        };
        if chans.len() == 1
            && let Some(v) = chans
                .get("V")
                .or_else(|| chans.get("v"))
                .or_else(|| chans.get("Z"))
                .or_else(|| chans.get("z"))
                .or_else(|| chans.get("Y"))
        {
            passes.insert(blender_name, FloatImage::from_scalar(out_w, out_h, v));
        } else {
            let r = chans.get("R").or_else(|| chans.get("r")).or_else(|| chans.get("X"));
            let g = chans.get("G").or_else(|| chans.get("g")).or_else(|| chans.get("Y"));
            let b = chans.get("B").or_else(|| chans.get("b")).or_else(|| chans.get("Z"));
            let a = chans.get("A").or_else(|| chans.get("a"));
            let mut px = vec![[0.0f32; 4]; n];
            for (i, dst) in px.iter_mut().enumerate() {
                *dst = [
                    r.map_or(0.0, |s| s[i]),
                    g.map_or(0.0, |s| s[i]),
                    b.map_or(0.0, |s| s[i]),
                    a.map_or(1.0, |s| s[i]),
                ];
            }
            passes.insert(blender_name, FloatImage::from_pixels(out_w, out_h, px));
        }
    }
    Ok(())
}

/// Evaluate `graph` on `out` in scene-referred linear `f32` RGBA, write any
/// `File Output` nodes, and re-tonemap `out.rgba` using `display_view` unless
/// `skip_tonemap` is set (when `bloom::process` will run immediately after).
/// Returns `(did_replace_composite, warnings)`.
pub(super) fn apply_to_output(
    graph: &CompositorGraph,
    out: &mut RenderOutput,
    mut passes: RenderPasses,
    already_denoised: bool,
    display_view: &DisplayView,
    skip_tonemap: bool,
) -> (bool, Vec<String>) {
    let w = out.width as usize;
    let h = out.height as usize;
    if w == 0 || h == 0 {
        return (false, Vec::new());
    }
    let combined = if out.linear.len() == w * h {
        FloatImage::from_pixels(w, h, out.linear.clone())
    } else {
        FloatImage::from_srgb_rgba8(w, h, &out.rgba)
    };
    passes.combined = Some(Arc::new(combined));
    if out.depth.len() == w * h && passes.get("Depth").is_none() {
        passes.insert("Depth", FloatImage::from_scalar(w, h, &out.depth));
    }

    let ctx = EvalContext {
        width: w,
        height: h,
        frame: out.frame,
        passes: &passes,
        already_denoised,
        blend_dir: None,
        camera: None,
    };
    let mut res = graph.evaluate(&ctx);

    for req in &res.file_outputs {
        if let Err(err) = write_file_output(req, display_view) {
            res.warnings
                .push(format!("Compositor File Output failed: {err}"));
        }
    }

    let mut replaced = false;
    if let Some(comp) = res.composite {
        let cw = comp.width;
        let ch = comp.height;
        out.width = cw as u32;
        out.height = ch as u32;
        out.linear = comp.pixels;
        if !skip_tonemap {
            out.rgba = tonemap_to_rgba8(&out.linear, display_view);
        } else if out.rgba.len() != cw * ch * 4 {
            out.rgba.resize(cw * ch * 4, 0);
        }
        replaced = true;
    }
    (replaced, res.warnings)
}

fn tonemap_to_rgba8(linear: &[[f32; 4]], display_view: &DisplayView) -> Vec<u8> {
    let mut flat = Vec::with_capacity(linear.len() * 4);
    for px in linear {
        flat.extend_from_slice(px);
    }
    display_view.apply_rgba(&mut flat, true);
    let mut rgba = vec![0u8; linear.len() * 4];
    for (i, &v) in flat.iter().enumerate() {
        rgba[i] = if v.is_nan() {
            0
        } else {
            (v.clamp(0.0, 1.0) * 255.0).round() as u8
        };
    }
    rgba
}

fn srgb_to_rgba8(linear: &[[f32; 4]]) -> Vec<u8> {
    let mut rgba = vec![0u8; linear.len() * 4];
    for (i, p) in linear.iter().enumerate() {
        let a = p[3].clamp(0.0, 1.0);
        let (r, g, b) = if a > 1e-6 && a < 1.0 {
            (p[0] / a, p[1] / a, p[2] / a)
        } else {
            (p[0], p[1], p[2])
        };
        rgba[i * 4] = (linear_to_srgb_f32(r).clamp(0.0, 1.0) * 255.0).round() as u8;
        rgba[i * 4 + 1] = (linear_to_srgb_f32(g).clamp(0.0, 1.0) * 255.0).round() as u8;
        rgba[i * 4 + 2] = (linear_to_srgb_f32(b).clamp(0.0, 1.0) * 255.0).round() as u8;
        rgba[i * 4 + 3] = (a * 255.0).round() as u8;
    }
    rgba
}

fn exr_depth(depth: u8) -> ExrDepth {
    if depth == 16 {
        ExrDepth::Half
    } else {
        ExrDepth::Float
    }
}

fn exr_channels(planes: u8) -> ExrChannels {
    match planes {
        8 => ExrChannels::Grey,
        24 => ExrChannels::Rgb,
        _ => ExrChannels::Rgba,
    }
}

fn write_file_output(req: &FileOutputRequest, display_view: &DisplayView) -> Result<(), String> {
    if req.slots.is_empty() {
        return Ok(());
    }
    std::fs::create_dir_all(&req.directory)
        .map_err(|e| format!("create dir {}: {e}", req.directory.display()))?;

    if req.format == FileOutputFormat::OpenExrMultilayer {
        let first = &req.slots[0].image;
        let (w, h) = (first.width, first.height);
        let mut passes = Vec::with_capacity(req.slots.len());
        for slot in &req.slots {
            let img = if slot.image.width == w && slot.image.height == h {
                Arc::clone(&slot.image)
            } else {
                Arc::new(slot.image.realize_to(w, h))
            };
            let name = if slot.name.is_empty() {
                "Image"
            } else {
                slot.name.as_str()
            };
            let channels = if slot.socket_kind == SocketKind::Float {
                vec![("V", img.pixels.iter().map(|p| p[0]).collect())]
            } else {
                vec![
                    ("R", img.pixels.iter().map(|p| p[0]).collect()),
                    ("G", img.pixels.iter().map(|p| p[1]).collect()),
                    ("B", img.pixels.iter().map(|p| p[2]).collect()),
                    ("A", img.pixels.iter().map(|p| p[3]).collect()),
                ]
            };
            passes.push(ExrPass { name, channels });
        }
        let bytes = encode_exr_multilayer(
            &passes,
            exr_depth(req.color_depth),
            ExrCodec::Zip,
            ExrWindow::full(w as u32, h as u32),
        )?;
        let path = req.resolve_path("", &req.format);
        std::fs::write(&path, bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
        return Ok(());
    }

    for slot in &req.slots {
        let path = req.resolve_path(&slot.name, &slot.format);
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let (w, h) = (slot.image.width as u32, slot.image.height as u32);
        match slot.format {
            FileOutputFormat::OpenExr | FileOutputFormat::OpenExrMultilayer => {
                let bytes = encode_exr_single(
                    &slot.image.pixels,
                    ExrOptions {
                        depth: exr_depth(slot.color_depth),
                        channels: exr_channels(slot.color_mode),
                        codec: ExrCodec::Zip,
                        window: ExrWindow::full(w, h),
                    },
                )?;
                std::fs::write(&path, bytes)
                    .map_err(|e| format!("write {}: {e}", path.display()))?;
            }
            FileOutputFormat::Png => {
                let rgba = if slot.save_as_render {
                    tonemap_to_rgba8(&slot.image.pixels, display_view)
                } else {
                    srgb_to_rgba8(&slot.image.pixels)
                };
                image::save_buffer(&path, &rgba, w, h, image::ColorType::Rgba8)
                    .map_err(|e| format!("write {}: {e}", path.display()))?;
            }
            FileOutputFormat::Jpeg => {
                let rgba = if slot.save_as_render {
                    tonemap_to_rgba8(&slot.image.pixels, display_view)
                } else {
                    srgb_to_rgba8(&slot.image.pixels)
                };
                let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
                for px in rgba.as_chunks::<4>().0 {
                    rgb.extend_from_slice(&px[..3]);
                }
                image::save_buffer(&path, &rgb, w, h, image::ColorType::Rgb8)
                    .map_err(|e| format!("write {}: {e}", path.display()))?;
            }
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use ba_core::compositor::{
        CameraParams, CompNode, FileOutputItemSpec, FileOutputSpec, InputSocket, LinkSource,
        NodeData, NodeTreeIr, OutputSocket,
    };

    #[test]
    fn apply_to_output_runs_before_agx_and_writes_file_outputs() {
        let dir = tempfile::tempdir().unwrap();
        let fo = FileOutputSpec {
            directory: dir.path().to_string_lossy().into_owned(),
            file_name: "out_".into(),
            format: FileOutputFormat::OpenExr,
            color_depth: 32,
            color_mode: 32,
            save_as_render: true,
            use_file_extension: true,
            items: vec![
                FileOutputItemSpec {
                    socket_identifier: "Item_0".into(),
                    name: "lin".into(),
                    socket_kind: SocketKind::Color,
                    format: FileOutputFormat::OpenExr,
                    color_depth: 32,
                    color_mode: 32,
                    save_as_render: true,
                },
                FileOutputItemSpec {
                    socket_identifier: "Item_1".into(),
                    name: "agx".into(),
                    socket_kind: SocketKind::Color,
                    format: FileOutputFormat::Png,
                    color_depth: 8,
                    color_mode: 32,
                    save_as_render: true,
                },
            ],
        };
        let tree = NodeTreeIr {
            name: "Comp".into(),
            nodes: vec![
                CompNode {
                    name: "RL".into(),
                    idname: "CompositorNodeRLayers".into(),
                    muted: false,
                    is_active_output: false,
                    custom1: 0,
                    custom2: 0,
                    custom3: 0.0,
                    custom4: 0.0,
                    inputs: vec![],
                    outputs: vec![OutputSocket {
                        identifier: "Image".into(),
                        name: "Image".into(),
                        kind: SocketKind::Color,
                        default: [0.0; 4],
                    }],
                    data: NodeData::RenderLayers { layer_name: "ViewLayer".into() },
                },
                CompNode {
                    name: "Exp".into(),
                    idname: "CompositorNodeExposure".into(),
                    muted: false,
                    is_active_output: false,
                    custom1: 0,
                    custom2: 0,
                    custom3: 0.0,
                    custom4: 0.0,
                    inputs: vec![
                        InputSocket {
                            identifier: "Image".into(),
                            name: "Image".into(),
                            kind: SocketKind::Color,
                            default: [0.0; 4],
                            link: Some(LinkSource { node: 0, output: 0 }),
                        },
                        InputSocket {
                            identifier: "Exposure".into(),
                            name: "Exposure".into(),
                            kind: SocketKind::Float,
                            default: [1.0; 4],
                            link: None,
                        },
                    ],
                    outputs: vec![OutputSocket {
                        identifier: "Image".into(),
                        name: "Image".into(),
                        kind: SocketKind::Color,
                        default: [0.0; 4],
                    }],
                    data: NodeData::None,
                },
                CompNode {
                    name: "Out".into(),
                    idname: "NodeGroupOutput".into(),
                    muted: false,
                    is_active_output: true,
                    custom1: 0,
                    custom2: 0,
                    custom3: 0.0,
                    custom4: 0.0,
                    inputs: vec![InputSocket {
                        identifier: "Image".into(),
                        name: "Image".into(),
                        kind: SocketKind::Color,
                        default: [0.0; 4],
                        link: Some(LinkSource { node: 1, output: 0 }),
                    }],
                    outputs: vec![],
                    data: NodeData::None,
                },
                CompNode {
                    name: "FO".into(),
                    idname: "CompositorNodeOutputFile".into(),
                    muted: false,
                    is_active_output: false,
                    custom1: 0,
                    custom2: 0,
                    custom3: 0.0,
                    custom4: 0.0,
                    inputs: vec![
                        InputSocket {
                            identifier: "Item_0".into(),
                            name: "lin".into(),
                            kind: SocketKind::Color,
                            default: [0.0; 4],
                            link: Some(LinkSource { node: 1, output: 0 }),
                        },
                        InputSocket {
                            identifier: "Item_1".into(),
                            name: "agx".into(),
                            kind: SocketKind::Color,
                            default: [0.0; 4],
                            link: Some(LinkSource { node: 1, output: 0 }),
                        },
                    ],
                    outputs: vec![],
                    data: NodeData::FileOutput(fo),
                },
            ],
        };
        let graph = CompositorGraph {
            roots: vec![0],
            trees: vec![tree],
            camera: CameraParams::default(),
            blend_dir: None,
            blend_name: "t".into(),
            fps: 24.0,
        };
        let mut out = RenderOutput {
            width: 4,
            height: 4,
            rgba: vec![0u8; 4 * 4 * 4],
            depth: Vec::new(),
            linear: vec![[0.25, 0.25, 0.25, 1.0]; 16],
            frame: 1,
            revision: 1,
            samples: 1,
            render_ms: 1.0,
            elapsed_ms: 1.0,
            engine: "CYCLES".into(),
            preview_backend: None,
        };
        let view = DisplayView::new("AgX", "None", 0.0, 1.0).unwrap();
        let (replaced, warnings) = apply_to_output(
            &graph,
            &mut out,
            RenderPasses::default(),
            true,
            &view,
            false,
        );
        assert!(replaced);
        assert!(warnings.is_empty(), "{warnings:?}");
        assert!((out.linear[0][0] - 0.5).abs() < 1e-6);
        assert!(out.rgba[0] > 100, "expected AgX tonemapped pixel, got {}", out.rgba[0]);
        assert!(dir.path().join("out_lin.exr").is_file());
        assert!(dir.path().join("out_agx.png").is_file());
    }
}
