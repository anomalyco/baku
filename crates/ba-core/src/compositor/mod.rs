//! Pure-Rust linear-float32 RGBA Blender 5.3 compositor node graph evaluator.
//!
//! Reads a scene's compositor node tree (`compositor_effects`,
//! `compositing_node_group`, or legacy `nodetree` when `use_nodes` is set),
//! resolves nested `CompositorNodeGroup` subtrees, and evaluates the DAG in
//! parallel with `rayon` in scene-referred linear `f32` RGBA prior to the
//! final OCIO display transform and PNG/EXR encoding.

pub mod color;
mod eval;
pub mod filter;
pub mod image;
mod loader;
pub mod matte;
pub mod transform;
#[cfg(test)]
mod tests;

pub use color::{BakedCurve, BakedCurveMapping, BlendMode, ColorRampData, ToneMapParams};
pub use filter::{BlurType, CameraParams, DefocusParams, GlareKind, GlareParams};
pub use image::{
    CompValue, ExtensionMode, FloatImage, Interpolation, SocketKind, decode_image_bytes,
    linear_to_srgb_f32, resolve_blender_path, srgb_to_linear_f32,
};
pub use loader::{extract_scene_compositor, scene_has_active_compositor};
pub use matte::{
    KeyingParams, cryptomatte_hash_to_float, cryptomatte_name_to_float, murmur_hash3_32,
    parse_cryptomatte_matte_id,
};

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A reference to an upstream node's output socket within the same `NodeTreeIr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LinkSource {
    pub node: usize,
    pub output: usize,
}

/// One input socket on a `CompNode`.
#[derive(Debug, Clone)]
pub struct InputSocket {
    pub identifier: String,
    pub name: String,
    pub kind: SocketKind,
    pub default: [f32; 4],
    pub link: Option<LinkSource>,
}

/// One output socket on a `CompNode`.
#[derive(Debug, Clone)]
pub struct OutputSocket {
    pub identifier: String,
    pub name: String,
    pub kind: SocketKind,
    pub default: [f32; 4],
}

/// Output image format for a `CompositorNodeOutputFile` node or slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileOutputFormat {
    Png,
    Jpeg,
    OpenExr,
    OpenExrMultilayer,
}

impl FileOutputFormat {
    pub fn from_imtype(imtype: i32) -> Self {
        match imtype {
            4 => Self::Jpeg,
            23 => Self::OpenExr,
            28 => Self::OpenExrMultilayer,
            _ => Self::Png,
        }
    }

    pub fn extension(&self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::OpenExr | Self::OpenExrMultilayer => "exr",
        }
    }
}

/// Metadata for one slot of a `CompositorNodeOutputFile` node.
#[derive(Debug, Clone)]
pub struct FileOutputItemSpec {
    pub socket_identifier: String,
    pub name: String,
    pub socket_kind: SocketKind,
    pub format: FileOutputFormat,
    pub color_depth: u8,
    pub color_mode: u8,
    pub save_as_render: bool,
}

/// Metadata for a `CompositorNodeOutputFile` node.
#[derive(Debug, Clone)]
pub struct FileOutputSpec {
    pub directory: String,
    pub file_name: String,
    pub format: FileOutputFormat,
    pub color_depth: u8,
    pub color_mode: u8,
    pub save_as_render: bool,
    pub use_file_extension: bool,
    pub items: Vec<FileOutputItemSpec>,
}

/// Source data for a `CompositorNodeImage`.
#[derive(Debug, Clone)]
pub struct ImageNodeSpec {
    pub name: String,
    pub filepath: String,
    pub packed: Option<Arc<Vec<u8>>>,
    pub colorspace: String,
    pub alpha_mode: i32,
}

/// Node-specific parsed parameters from DNA `storage` / `custom1..4`.
#[derive(Debug, Clone, Default)]
pub enum NodeData {
    #[default]
    None,
    Group {
        tree_index: usize,
    },
    Image(ImageNodeSpec),
    RenderLayers {
        layer_name: String,
    },
    FileOutput(FileOutputSpec),
    ShaderMix {
        /// 0 = Float, 1 = Vector, 2 = RGBA.
        data_type: i32,
        non_uniform: bool,
        clamp_factor: bool,
        clamp_result: bool,
        blend_mode: BlendMode,
    },
    LegacyMixRgb {
        blend_mode: BlendMode,
        use_alpha: bool,
        clamp_result: bool,
    },
    LegacyAlphaOver {
        use_premultiply: bool,
        premul: f32,
    },
    LegacyColorBalance {
        method: i32,
        lift: [f32; 3],
        gamma: [f32; 3],
        gain: [f32; 3],
        offset: [f32; 3],
        power: [f32; 3],
        slope: [f32; 3],
        in_temp: f32,
        in_tint: f32,
        out_temp: f32,
        out_tint: f32,
    },
    Curves(Box<BakedCurveMapping>),
    ColorRamp(ColorRampData),
    CombSepColor {
        mode: u8,
        ycc_mode: u8,
    },
    ConvertColorSpace {
        from: String,
        to: String,
    },
    LegacyBlur {
        sizex: f32,
        sizey: f32,
        relative: bool,
        percentx: f32,
        percenty: f32,
        filter_type: BlurType,
        bokeh: bool,
        extend_bounds: bool,
    },
    LegacyGlare(GlareParams),
    Defocus {
        params: DefocusParams,
        camera: Option<CameraParams>,
    },
    LegacyToneMap(ToneMapParams),
    LegacyLensDist {
        projector: bool,
        fit: bool,
    },
    LegacyShapeMask {
        op: i32,
        pos: [f32; 2],
        size: [f32; 2],
        rotation: f32,
    },
    LegacyDBlur {
        samples: i32,
        center: [f32; 2],
        rotation: f32,
        scale: f32,
        amount: f32,
        direction: f32,
    },
    LegacyBilateral {
        size: i32,
        threshold: f32,
    },
    LegacyChroma {
        t1: f32,
        t2: f32,
        t3: f32,
    },
    LegacyKeying(KeyingParams),
    Cryptomatte {
        /// 0 = Render, 1 = Image.
        source: i32,
        layer_name: String,
        /// Encoded IEEE-754 float bit patterns to match.
        target_bits: Vec<u32>,
    },
    MapRange {
        is_vector: bool,
        interpolation: u8,
        clamp: bool,
    },
    Math {
        op: i32,
        clamp: bool,
    },
    VectorMath {
        op: i32,
    },
    Clamp {
        range_mode: bool,
    },
    RelativeToPixel {
        is_vector: bool,
        ref_dim: i32,
    },
}

/// One node in a parsed compositor node tree.
#[derive(Debug, Clone)]
pub struct CompNode {
    pub name: String,
    pub idname: String,
    pub muted: bool,
    pub is_active_output: bool,
    pub custom1: i32,
    pub custom2: i32,
    pub custom3: f32,
    pub custom4: f32,
    pub inputs: Vec<InputSocket>,
    pub outputs: Vec<OutputSocket>,
    pub data: NodeData,
}

impl CompNode {
    pub fn find_input(&self, key: &str) -> Option<usize> {
        self.inputs
            .iter()
            .position(|s| s.identifier == key)
            .or_else(|| self.inputs.iter().position(|s| s.name == key))
    }

    pub fn find_output(&self, key: &str) -> Option<usize> {
        self.outputs
            .iter()
            .position(|s| s.identifier == key)
            .or_else(|| self.outputs.iter().position(|s| s.name == key))
    }
}

/// One parsed `bNodeTree` (either a root compositor tree or a nested group).
#[derive(Debug, Clone)]
pub struct NodeTreeIr {
    pub name: String,
    pub nodes: Vec<CompNode>,
}

/// Complete scene compositor graph ready for evaluation.
#[derive(Debug, Clone)]
pub struct CompositorGraph {
    /// Root trees executed in order (multiple when `compositor_effects` has >1 enabled effect).
    pub roots: Vec<usize>,
    /// All parsed trees (roots + nested `CompositorNodeGroup` subtrees).
    pub trees: Vec<NodeTreeIr>,
    /// Active scene camera parameters (used by `Defocus`).
    pub camera: CameraParams,
    /// Directory containing the `.blend` file, for resolving `//` paths.
    pub blend_dir: Option<PathBuf>,
    /// Stem of the `.blend` file (for `{blend_name}` in File Output).
    pub blend_name: String,
    /// Scene FPS (for `CompositorNodeSceneTime`).
    pub fps: f32,
}

/// Render passes requested by reachable `Render Layers` and `Cryptomatte V2` nodes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequiredPasses {
    pub names: BTreeSet<String>,
    pub depth: bool,
    pub mist: bool,
    pub normal: bool,
    pub vector: bool,
    pub diff_dir: bool,
    pub diff_ind: bool,
    pub diff_col: bool,
    pub gloss_dir: bool,
    pub gloss_ind: bool,
    pub gloss_col: bool,
    pub trans_dir: bool,
    pub trans_ind: bool,
    pub trans_col: bool,
    pub emit: bool,
    pub env: bool,
    pub ao: bool,
    pub index_ob: bool,
    pub index_ma: bool,
    pub crypto_object: bool,
    pub crypto_material: bool,
    pub crypto_asset: bool,
}

impl RequiredPasses {
    pub fn record_socket(&mut self, name: &str) {
        self.names.insert(name.to_owned());
        match name {
            "Depth" | "Z" => self.depth = true,
            "Mist" => self.mist = true,
            "Normal" => self.normal = true,
            "Vector" | "Speed" => self.vector = true,
            "DiffDir" | "Diffuse Direct" => self.diff_dir = true,
            "DiffInd" | "Diffuse Indirect" => self.diff_ind = true,
            "DiffCol" | "Diffuse Color" => self.diff_col = true,
            "GlossDir" | "Glossy Direct" => self.gloss_dir = true,
            "GlossInd" | "Glossy Indirect" => self.gloss_ind = true,
            "GlossCol" | "Glossy Color" => self.gloss_col = true,
            "TransDir" | "Transmission Direct" => self.trans_dir = true,
            "TransInd" | "Transmission Indirect" => self.trans_ind = true,
            "TransCol" | "Transmission Color" => self.trans_col = true,
            "Emit" | "Emission" => self.emit = true,
            "Env" | "Environment" => self.env = true,
            "AO" | "Ambient Occlusion" => self.ao = true,
            "IndexOB" | "Object Index" => self.index_ob = true,
            "IndexMA" | "Material Index" => self.index_ma = true,
            s if s.starts_with("CryptoObject") => self.crypto_object = true,
            s if s.starts_with("CryptoMaterial") => self.crypto_material = true,
            s if s.starts_with("CryptoAsset") => self.crypto_asset = true,
            _ => {}
        }
    }

    /// Return the subset of requested passes supported by `ba-cycles-worker --aovs`.
    pub fn cycles_aov_names(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.depth || self.mist {
            out.push("depth");
        }
        if self.normal {
            out.push("normal");
        }
        if self.diff_col {
            out.push("albedo");
        }
        if self.emit {
            out.push("emission");
        }
        if self.diff_dir {
            out.push("diffuse_direct");
        }
        if self.gloss_dir {
            out.push("glossy_direct");
        }
        out
    }

    /// Return `true` if any pass beyond Combined/Alpha is required.
    pub fn needs_extra_passes(&self) -> bool {
        self.depth
            || self.mist
            || self.normal
            || self.vector
            || self.diff_dir
            || self.diff_ind
            || self.diff_col
            || self.gloss_dir
            || self.gloss_ind
            || self.gloss_col
            || self.trans_dir
            || self.trans_ind
            || self.trans_col
            || self.emit
            || self.env
            || self.ao
            || self.index_ob
            || self.index_ma
            || self.crypto_object
            || self.crypto_material
            || self.crypto_asset
    }
}

impl CompositorGraph {
    /// Inspect all connected `Render Layers` outputs and `Cryptomatte V2` nodes
    /// (including nested `CompositorNodeGroup`s) to determine required passes.
    pub fn required_passes(&self) -> RequiredPasses {
        let mut req = RequiredPasses::default();
        let mut visited_trees = HashSet::new();
        let mut stack = self.roots.clone();
        while let Some(ti) = stack.pop() {
            if !visited_trees.insert(ti) {
                continue;
            }
            let Some(tree) = self.trees.get(ti) else {
                continue;
            };
            // Collect all linked (node, output) pairs in this tree.
            let mut used_outputs: HashSet<(usize, usize)> = HashSet::new();
            for node in &tree.nodes {
                for inp in &node.inputs {
                    if let Some(src) = inp.link {
                        used_outputs.insert((src.node, src.output));
                    }
                }
            }
            for (ni, node) in tree.nodes.iter().enumerate() {
                if node.muted {
                    continue;
                }
                match &node.data {
                    NodeData::Group { tree_index } => stack.push(*tree_index),
                    NodeData::RenderLayers { .. } => {
                        for (oi, out) in node.outputs.iter().enumerate() {
                            if used_outputs.contains(&(ni, oi)) {
                                req.record_socket(&out.name);
                            }
                        }
                    }
                    NodeData::Cryptomatte {
                        source: 0,
                        layer_name,
                        ..
                    } => {
                        if layer_name.contains("CryptoMaterial") {
                            req.crypto_material = true;
                        } else if layer_name.contains("CryptoAsset") {
                            req.crypto_asset = true;
                        } else {
                            req.crypto_object = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        req
    }

    /// Evaluate the compositor graph against `ctx`.
    pub fn evaluate(&self, ctx: &EvalContext<'_>) -> EvalResult {
        eval::evaluate_graph(self, ctx)
    }
}

/// Named scene-linear render passes supplied to `CompositorNodeRLayers` and
/// `CompositorNodeCryptomatteV2`.
#[derive(Debug, Clone, Default)]
pub struct RenderPasses {
    /// Combined (beauty) RGBA pass.
    pub combined: Option<Arc<FloatImage>>,
    /// Additional named passes (e.g. `"Depth"`, `"Normal"`, `"DiffDir"`,
    /// `"CryptoObject00"`, `"CryptoObject01"`, `"CryptoMaterial00"`, etc.).
    pub extra: BTreeMap<String, Arc<FloatImage>>,
}

impl RenderPasses {
    pub fn new(combined: FloatImage) -> Self {
        Self {
            combined: Some(Arc::new(combined)),
            extra: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, name: impl Into<String>, img: FloatImage) {
        self.extra.insert(name.into(), Arc::new(img));
    }

    pub fn get(&self, name: &str) -> Option<&Arc<FloatImage>> {
        if let Some(p) = self.extra.get(name) {
            return Some(p);
        }
        let alias = match name {
            "Z" => "Depth",
            "Depth" => "Z",
            "Speed" => "Vector",
            "Diffuse Direct" => "DiffDir",
            "Diffuse Indirect" => "DiffInd",
            "Diffuse Color" => "DiffCol",
            "Glossy Direct" => "GlossDir",
            "Glossy Indirect" => "GlossInd",
            "Glossy Color" => "GlossCol",
            "Transmission Direct" => "TransDir",
            "Transmission Indirect" => "TransInd",
            "Transmission Color" => "TransCol",
            "Emission" => "Emit",
            "Environment" => "Env",
            "Ambient Occlusion" => "AO",
            "Object Index" => "IndexOB",
            "Material Index" => "IndexMA",
            _ => return None,
        };
        self.extra.get(alias)
    }

    /// Collect all Cryptomatte rank-pair passes matching `layer_name` (e.g.
    /// `"ViewLayer.CryptoObject"` or `"CryptoObject"` -> `CryptoObject00`, `01`, ...).
    pub fn cryptomatte_layers(&self, layer_name: &str) -> Vec<&FloatImage> {
        let short = layer_name.rsplit('.').next().unwrap_or(layer_name);
        let prefix = if short.is_empty() {
            "CryptoObject"
        } else {
            short
        };
        self.extra
            .iter()
            .filter(|(k, _)| {
                let ks = k.rsplit('.').next().unwrap_or(k.as_str());
                ks.starts_with(prefix)
            })
            .map(|(_, v)| v.as_ref())
            .collect()
    }
}

/// Evaluation inputs for a single rendered frame.
pub struct EvalContext<'a> {
    pub width: usize,
    pub height: usize,
    pub frame: i32,
    pub passes: &'a RenderPasses,
    /// `true` when Cycles already ran OIDN/OptiX denoising on the beauty pass.
    pub already_denoised: bool,
    /// Optional override for the `.blend` directory.
    pub blend_dir: Option<&'a Path>,
    /// Optional override for camera parameters.
    pub camera: Option<CameraParams>,
}

/// One evaluated slot belonging to a `FileOutputRequest`.
#[derive(Debug, Clone)]
pub struct FileOutputSlot {
    pub name: String,
    pub socket_kind: SocketKind,
    pub format: FileOutputFormat,
    pub color_depth: u8,
    pub color_mode: u8,
    pub save_as_render: bool,
    pub image: Arc<FloatImage>,
}

/// One evaluated `CompositorNodeOutputFile` ready to be written to disk.
#[derive(Debug, Clone)]
pub struct FileOutputRequest {
    pub directory: PathBuf,
    pub file_name: String,
    pub format: FileOutputFormat,
    pub color_depth: u8,
    pub color_mode: u8,
    pub save_as_render: bool,
    pub use_file_extension: bool,
    pub frame: i32,
    pub slots: Vec<FileOutputSlot>,
}

impl FileOutputRequest {
    /// Resolve the output path for a single-layer slot (or multi-layer file when `suffix` is empty).
    pub fn resolve_path(&self, suffix: &str, format: &FileOutputFormat) -> PathBuf {
        let mut stem = format!("{}{}", self.file_name, suffix);
        if stem.is_empty() {
            stem = format!("Image{:04}", self.frame);
        } else if stem.contains('#') {
            let hashes = stem.chars().filter(|&c| c == '#').count();
            let num = format!("{:0width$}", self.frame, width = hashes);
            let mut replaced = String::new();
            let mut done = false;
            for ch in stem.chars() {
                if ch == '#' {
                    if !done {
                        replaced.push_str(&num);
                        done = true;
                    }
                } else {
                    replaced.push(ch);
                }
            }
            stem = replaced;
        } else if !self.file_name.is_empty() || !suffix.is_empty() {
            // Blender appends 4-digit frame number only when saving animations or legacy paths;
            // keep exact stem when caller did not request `#`, matching Blender 5.3 still renders.
        }
        if self.use_file_extension {
            let ext = format.extension();
            if !stem.to_ascii_lowercase().ends_with(&format!(".{ext}")) {
                stem.push('.');
                stem.push_str(ext);
            }
        }
        self.directory.join(stem)
    }
}

/// Result of evaluating a `CompositorGraph`.
#[derive(Debug, Clone, Default)]
pub struct EvalResult {
    /// Final composited scene-linear RGBA32F image (from `NodeGroupOutput` or `CompositorNodeComposite`).
    pub composite: Option<FloatImage>,
    /// Optional `CompositorNodeViewer` output.
    pub viewer: Option<FloatImage>,
    /// Evaluated `CompositorNodeOutputFile` requests.
    pub file_outputs: Vec<FileOutputRequest>,
    /// Non-fatal warnings (e.g. unrecognized exotic nodes or missing passes).
    pub warnings: Vec<String>,
}

/// Write `FileOutputRequest`s directly using linear EXR and standard sRGB PNG
/// (used by standalone callers and tests; `ba-commands` applies the scene's
/// full OCIO `DisplayView` when `save_as_render` is true).
pub fn write_file_outputs_basic(requests: &[FileOutputRequest]) -> Result<Vec<PathBuf>, String> {
    let mut written = Vec::new();
    for req in requests {
        if req.slots.is_empty() {
            continue;
        }
        std::fs::create_dir_all(&req.directory)
            .map_err(|e| format!("create dir {}: {e}", req.directory.display()))?;
        if req.format == FileOutputFormat::OpenExrMultilayer {
            let path = req.resolve_path("", &req.format);
            write_multilayer_exr(&path, &req.slots)?;
            written.push(path);
            continue;
        }
        for slot in &req.slots {
            let path = req.resolve_path(&slot.name, &slot.format);
            match slot.format {
                FileOutputFormat::OpenExr | FileOutputFormat::OpenExrMultilayer => {
                    write_single_exr(&path, &slot.image)?;
                }
                FileOutputFormat::Png | FileOutputFormat::Jpeg => {
                    write_srgb_png(&path, &slot.image)?;
                }
            }
            written.push(path);
        }
    }
    Ok(written)
}

fn write_single_exr(path: &Path, img: &FloatImage) -> Result<(), String> {
    use exr::prelude::*;
    let (w, h) = (img.width, img.height);
    let r: Vec<f32> = img.pixels.iter().map(|p| p[0]).collect();
    let g: Vec<f32> = img.pixels.iter().map(|p| p[1]).collect();
    let b: Vec<f32> = img.pixels.iter().map(|p| p[2]).collect();
    let a: Vec<f32> = img.pixels.iter().map(|p| p[3]).collect();
    let channels = AnyChannels::sort(SmallVec::from_vec(vec![
        AnyChannel::new("R", FlatSamples::F32(r)),
        AnyChannel::new("G", FlatSamples::F32(g)),
        AnyChannel::new("B", FlatSamples::F32(b)),
        AnyChannel::new("A", FlatSamples::F32(a)),
    ]));
    let layer = Layer::new(
        (w, h),
        LayerAttributes::named("Combined"),
        Encoding::FAST_LOSSLESS,
        channels,
    );
    let image = Image::from_layer(layer);
    image
        .write()
        .to_file(path)
        .map_err(|e| format!("write EXR {}: {e}", path.display()))
}

fn write_multilayer_exr(path: &Path, slots: &[FileOutputSlot]) -> Result<(), String> {
    use exr::prelude::*;
    let first = &slots[0].image;
    let (w, h) = (first.width, first.height);
    let mut list = Vec::new();
    for slot in slots {
        let img = if slot.image.width == w && slot.image.height == h {
            Arc::clone(&slot.image)
        } else {
            Arc::new(slot.image.realize_to(w, h))
        };
        let prefix = if slot.name.is_empty() {
            "Image".to_owned()
        } else {
            slot.name.clone()
        };
        if slot.socket_kind == SocketKind::Float {
            let v: Vec<f32> = img.pixels.iter().map(|p| p[0]).collect();
            let cname = format!("{prefix}.V");
            list.push(AnyChannel::new(cname.as_str(), FlatSamples::F32(v)));
        } else {
            for (ch, idx) in [("R", 0), ("G", 1), ("B", 2), ("A", 3)] {
                let v: Vec<f32> = img.pixels.iter().map(|p| p[idx]).collect();
                let cname = format!("{prefix}.{ch}");
                list.push(AnyChannel::new(cname.as_str(), FlatSamples::F32(v)));
            }
        }
    }
    let layer = Layer::new(
        (w, h),
        LayerAttributes::named("ViewLayer"),
        Encoding::FAST_LOSSLESS,
        AnyChannels::sort(SmallVec::from_vec(list)),
    );
    Image::from_layer(layer)
        .write()
        .to_file(path)
        .map_err(|e| format!("write multilayer EXR {}: {e}", path.display()))
}

fn write_srgb_png(path: &Path, img: &FloatImage) -> Result<(), String> {
    let mut rgba = vec![0u8; img.pixels.len() * 4];
    for (i, p) in img.pixels.iter().enumerate() {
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
    ::image::save_buffer(
        path,
        &rgba,
        img.width as u32,
        img.height as u32,
        ::image::ColorType::Rgba8,
    )
    .map_err(|e| format!("write PNG {}: {e}", path.display()))
}