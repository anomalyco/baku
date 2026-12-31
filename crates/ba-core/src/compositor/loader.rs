//! Reads Blender 5.3 compositor node trees (`compositor_effects`,
//! `compositing_node_group`, and legacy `nodetree`) from `ba_data_abi::blend::Blend`,
//! including nested `CompositorNodeGroup` subtrees and both 5.3 socket-based
//! and legacy DNA `storage` parameters.

use super::color::{BakedCurve, BakedCurveMapping, BlendMode, ColorRampData, ToneMapParams};
use super::filter::{BlurType, CameraParams, DefocusParams, GlareKind, GlareParams};
use super::image::SocketKind;
use super::matte::{KeyingParams, cryptomatte_name_to_float, parse_cryptomatte_matte_id};
use super::{
    CompNode, CompositorGraph, FileOutputFormat, FileOutputItemSpec, FileOutputSpec, ImageNodeSpec,
    InputSocket, LinkSource, NodeData, NodeTreeIr, OutputSocket,
};
use ba_data_abi::blend::{Blend, Value};
use glam::Vec2;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

const R_DOCOMP: i64 = 1 << 6;
const NODE_DO_OUTPUT: i64 = 1 << 6;
const NODE_MUTED: i64 = 1 << 9;
const NODE_LINK_MUTED: i64 = 1 << 4;
const EFFECT_ENABLE_FOR_RENDER: i64 = 1 << 0;

/// Fast zero-allocation check: does `scene` have an active compositor tree?
pub fn scene_has_active_compositor(scene: Value<'_>) -> bool {
    if scene.int("r.scemode") & R_DOCOMP == 0 {
        return false;
    }
    if scene.list("compositor_effects").any(|eff| {
        (eff.int("flags") & EFFECT_ENABLE_FOR_RENDER != 0) && eff.ptr("node_group") != 0
    }) {
        return true;
    }
    if scene.ptr("compositing_node_group") != 0 {
        return true;
    }
    if scene.ptr("nodetree") != 0 {
        return scene.field("use_nodes").is_none_or(|_| scene.int("use_nodes") != 0);
    }
    false
}

/// Extract the active scene compositor graph, or `None` if compositing is
/// disabled or no compositor tree is bound.
pub fn extract_scene_compositor(
    file: &Blend<'_>,
    scene: Value<'_>,
    blend_path: Option<&Path>,
) -> Option<CompositorGraph> {
    if !scene_has_active_compositor(scene) {
        return None;
    }
    let mut root_values: Vec<Value<'_>> = Vec::new();
    let mut seen_roots = HashSet::new();
    for eff in scene.list("compositor_effects") {
        if eff.int("flags") & EFFECT_ENABLE_FOR_RENDER == 0 {
            continue;
        }
        if let Some(tree) = eff.follow("node_group")
            && tree.ty() == "bNodeTree"
            && seen_roots.insert(tree.old())
        {
            root_values.push(tree);
        }
    }
    if root_values.is_empty()
        && let Some(tree) = scene.follow("compositing_node_group")
        && tree.ty() == "bNodeTree"
    {
        root_values.push(tree);
    }
    if root_values.is_empty()
        && scene.field("use_nodes").is_none_or(|_| scene.int("use_nodes") != 0)
        && let Some(tree) = scene.follow("nodetree")
        && tree.ty() == "bNodeTree"
    {
        root_values.push(tree);
    }
    if root_values.is_empty() {
        return None;
    }

    let mut loader = Loader {
        file,
        trees: Vec::new(),
        by_addr: HashMap::new(),
        active: HashSet::new(),
    };
    let mut roots = Vec::with_capacity(root_values.len());
    for rv in root_values {
        if let Some(idx) = loader.load_tree(rv) {
            roots.push(idx);
        }
    }
    if roots.is_empty() {
        return None;
    }
    let camera = read_scene_camera(scene).unwrap_or_default();
    let fps_num = scene.int("r.frs_sec").max(1) as f32;
    let fps_base = scene.float("r.frs_sec_base");
    let fps = if fps_base > 0.0 {
        fps_num / fps_base
    } else {
        fps_num
    };
    let (blend_dir, blend_name) = match blend_path {
        Some(p) if !p.as_os_str().is_empty() => (
            p.parent().map(Path::to_path_buf),
            p.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("untitled")
                .to_owned(),
        ),
        _ => (None, "untitled".to_owned()),
    };
    Some(CompositorGraph {
        roots,
        trees: loader.trees,
        camera,
        blend_dir,
        blend_name,
        fps,
    })
}

struct Loader<'a> {
    file: &'a Blend<'a>,
    trees: Vec<NodeTreeIr>,
    by_addr: HashMap<u64, usize>,
    active: HashSet<u64>,
}

impl<'a> Loader<'a> {
    fn load_tree(&mut self, tree: Value<'a>) -> Option<usize> {
        let addr = tree.old();
        if let Some(&idx) = self.by_addr.get(&addr) {
            return Some(idx);
        }
        if !self.active.insert(addr) {
            // Cycle in nested node groups; break cleanly.
            return None;
        }
        let slot = self.trees.len();
        self.trees.push(NodeTreeIr {
            name: tree.id_name().to_owned(),
            nodes: Vec::new(),
        });
        self.by_addr.insert(addr, slot);

        let mut nodes = Vec::new();
        let mut out_map: HashMap<u64, (usize, usize)> = HashMap::new();
        let mut in_map: HashMap<u64, (usize, usize)> = HashMap::new();

        for nv in tree.list("nodes") {
            let ni = nodes.len();
            let idname = nv.string("idname").to_owned();
            let name = nv.string("name").to_owned();
            let flag = nv.int("flag");
            let custom1 = nv.int("custom1") as i32;
            let custom2 = nv.int("custom2") as i32;
            let custom3 = nv.float("custom3");
            let custom4 = nv.float("custom4");

            let mut inputs = Vec::new();
            let mut raw_inputs = Vec::new();
            for sv in nv.list("inputs") {
                let si = inputs.len();
                let s_id = sv.string("identifier").to_owned();
                let s_name = sv.string("name").to_owned();
                let s_idname = sv.string("idname");
                let kind = SocketKind::from_idname(s_idname, sv.int("type") as i32);
                let default = read_socket_default(sv, kind);
                in_map.insert(sv.old(), (ni, si));
                inputs.push(InputSocket {
                    identifier: s_id,
                    name: s_name,
                    kind,
                    default,
                    link: None,
                });
                raw_inputs.push(sv);
            }

            let mut outputs = Vec::new();
            for sv in nv.list("outputs") {
                let si = outputs.len();
                let s_id = sv.string("identifier").to_owned();
                let s_name = sv.string("name").to_owned();
                let s_idname = sv.string("idname");
                let kind = SocketKind::from_idname(s_idname, sv.int("type") as i32);
                let default = read_socket_default(sv, kind);
                out_map.insert(sv.old(), (ni, si));
                outputs.push(OutputSocket {
                    identifier: s_id,
                    name: s_name,
                    kind,
                    default,
                });
            }

            let data = self.read_node_data(tree, nv, &idname, custom1, custom2, &raw_inputs);
            nodes.push(CompNode {
                name,
                idname,
                muted: flag & NODE_MUTED != 0,
                is_active_output: flag & NODE_DO_OUTPUT != 0,
                custom1,
                custom2,
                custom3,
                custom4,
                inputs,
                outputs,
                data,
            });
        }

        for lv in tree.list("links") {
            if lv.int("flag") & NODE_LINK_MUTED != 0 {
                continue;
            }
            let from_sock = lv.ptr("fromsock");
            let to_sock = lv.ptr("tosock");
            if let (Some(&(fn_idx, fo_idx)), Some(&(tn_idx, ti_idx))) =
                (out_map.get(&from_sock), in_map.get(&to_sock))
            {
                nodes[tn_idx].inputs[ti_idx].link = Some(LinkSource {
                    node: fn_idx,
                    output: fo_idx,
                });
            }
        }

        self.trees[slot].nodes = nodes;
        self.active.remove(&addr);
        Some(slot)
    }

    fn read_node_data(
        &mut self,
        tree: Value<'a>,
        nv: Value<'a>,
        idname: &str,
        custom1: i32,
        custom2: i32,
        raw_inputs: &[Value<'a>],
    ) -> NodeData {
        let storage = nv.follow("storage");
        match idname {
            "CompositorNodeGroup" => {
                let id_ptr = nv.ptr("id");
                if id_ptr != 0
                    && let Some(sub) = nv.follow("id").or_else(|| tree.get(id_ptr))
                    && sub.ty() == "bNodeTree"
                    && let Some(tree_index) = self.load_tree(sub)
                {
                    return NodeData::Group { tree_index };
                }
                NodeData::None
            }
            "CompositorNodeRLayers" => {
                let layer_name = read_rlayers_name(nv, custom1);
                NodeData::RenderLayers { layer_name }
            }
            "CompositorNodeImage" => {
                if let Some(img) = nv.follow("id")
                    && img.ty() == "Image"
                {
                    return NodeData::Image(read_image_spec(self.file, img));
                }
                NodeData::None
            }
            "CompositorNodeOutputFile" => {
                if let Some(st) = storage {
                    return NodeData::FileOutput(read_file_output(st, raw_inputs));
                }
                NodeData::None
            }
            "ShaderNodeMix" => {
                if let Some(st) = storage
                    && st.ty() == "NodeShaderMix"
                {
                    NodeData::ShaderMix {
                        data_type: st.int("data_type") as i32,
                        non_uniform: st.int("factor_mode") != 0,
                        clamp_factor: st.int("clamp_factor") != 0,
                        clamp_result: st.int("clamp_result") != 0,
                        blend_mode: BlendMode::from_i32(st.int("blend_type") as i32),
                    }
                } else {
                    NodeData::ShaderMix {
                        data_type: 2,
                        non_uniform: false,
                        clamp_factor: true,
                        clamp_result: false,
                        blend_mode: BlendMode::from_i32(custom1),
                    }
                }
            }
            "CompositorNodeMixRGB" => NodeData::LegacyMixRgb {
                blend_mode: BlendMode::from_i32(custom1),
                use_alpha: custom2 & 1 != 0,
                clamp_result: custom2 & 2 != 0,
            },
            "CompositorNodeAlphaOver" => {
                if let Some(st) = storage
                    && st.ty() == "NodeTwoFloats"
                {
                    NodeData::LegacyAlphaOver {
                        use_premultiply: custom1 != 0,
                        premul: st.float("x"),
                    }
                } else {
                    NodeData::None
                }
            }
            "CompositorNodeColorBalance" => {
                if let Some(st) = storage
                    && st.ty() == "NodeColorBalance"
                {
                    NodeData::LegacyColorBalance {
                        method: custom1,
                        lift: st.floats::<3>("lift"),
                        gamma: st.floats::<3>("gamma"),
                        gain: st.floats::<3>("gain"),
                        offset: st.floats::<3>("offset"),
                        power: st.floats::<3>("power"),
                        slope: st.floats::<3>("slope"),
                        in_temp: st.float("input_temperature"),
                        in_tint: st.float("input_tint"),
                        out_temp: st.float("output_temperature"),
                        out_tint: st.float("output_tint"),
                    }
                } else {
                    NodeData::None
                }
            }
            "CompositorNodeCurveRGB"
            | "ShaderNodeRGBCurve"
            | "ShaderNodeFloatCurve"
            | "ShaderNodeVectorCurve" => {
                if let Some(st) = storage
                    && st.ty() == "CurveMapping"
                {
                    NodeData::Curves(Box::new(read_curve_mapping(st)))
                } else {
                    NodeData::Curves(Box::default())
                }
            }
            "ShaderNodeValToRGB" | "CompositorNodeValToRGB" => {
                if let Some(st) = storage
                    && st.ty() == "ColorBand"
                {
                    NodeData::ColorRamp(read_color_band(st))
                } else {
                    NodeData::ColorRamp(ColorRampData::default())
                }
            }
            "CompositorNodeSeparateColor" | "CompositorNodeCombineColor" => {
                if let Some(st) = storage {
                    NodeData::CombSepColor {
                        mode: st.int("mode") as u8,
                        ycc_mode: st.int("ycc_mode") as u8,
                    }
                } else {
                    NodeData::CombSepColor {
                        mode: custom1 as u8,
                        ycc_mode: custom2 as u8,
                    }
                }
            }
            "CompositorNodeConvertColorSpace" => {
                if let Some(st) = storage {
                    let from = non_empty_or(st.string("from_color_space"), st.string("from_interop_id"));
                    let to = non_empty_or(st.string("to_color_space"), st.string("to_interop_id"));
                    NodeData::ConvertColorSpace { from, to }
                } else {
                    NodeData::ConvertColorSpace {
                        from: String::new(),
                        to: String::new(),
                    }
                }
            }
            "CompositorNodeBlur" => {
                if let Some(st) = storage
                    && st.ty() == "NodeBlurData"
                {
                    NodeData::LegacyBlur {
                        sizex: st.int("sizex") as f32,
                        sizey: st.int("sizey") as f32,
                        relative: st.int("relative") != 0,
                        percentx: st.float("percentx"),
                        percenty: st.float("percenty"),
                        filter_type: BlurType::from_i32(st.int("filtertype") as i32),
                        bokeh: st.int("bokeh") != 0,
                        extend_bounds: custom1 != 0,
                    }
                } else {
                    NodeData::None
                }
            }
            "CompositorNodeGlare" => {
                if let Some(st) = storage
                    && st.ty() == "NodeGlare"
                {
                    let mix = st.float("mix");
                    let strength = if mix <= -1.0 { 0.0 } else { (mix + 1.0).max(0.0) };
                    let sz = st.int("size").clamp(1, 9) as f32;
                    NodeData::LegacyGlare(GlareParams {
                        kind: GlareKind::from_i32(st.int("type") as i32),
                        quality: st.int("quality") as i32,
                        threshold: st.float("threshold"),
                        smoothness: 0.1,
                        clamp_highlights: false,
                        max_highlights: 10.0,
                        strength,
                        saturation: 1.0,
                        tint: [1.0, 1.0, 1.0],
                        size: 2.0f32.powf(sz - 9.0),
                        streaks: st.int("streaks").max(1) as i32,
                        streaks_angle: st.float("angle_ofs"),
                        iterations: st.int("iter").max(1) as i32,
                        fade: st.float("fade"),
                        color_modulation: st.float("colmod"),
                        diagonal: st.int("star_45") != 0,
                    })
                } else {
                    NodeData::None
                }
            }
            "CompositorNodeDefocus" => {
                let params = if let Some(st) = storage
                    && st.ty() == "NodeDefocus"
                {
                    DefocusParams {
                        bokeh_type: st.int("bktype") as i32,
                        rotation: st.float("rotation"),
                        f_stop: st.float("fstop").max(1e-3),
                        max_blur: st.float("maxblur"),
                        use_zbuffer: st.int("no_zbuf") == 0,
                        z_scale: st.float("scale"),
                    }
                } else {
                    DefocusParams {
                        bokeh_type: 0,
                        rotation: 0.0,
                        f_stop: 128.0,
                        max_blur: 16.0,
                        use_zbuffer: false,
                        z_scale: 1.0,
                    }
                };
                let camera = nv
                    .follow("id")
                    .filter(|v| v.ty() == "Scene")
                    .and_then(read_scene_camera);
                NodeData::Defocus { params, camera }
            }
            "CompositorNodeTonemap" => {
                if let Some(st) = storage
                    && st.ty() == "NodeTonemap"
                {
                    NodeData::LegacyToneMap(ToneMapParams {
                        kind: st.int("type") as i32,
                        key: st.float("key"),
                        balance: st.float("offset"),
                        gamma: st.float("gamma"),
                        intensity: st.float("f"),
                        contrast: st.float("m"),
                        light_adaptation: st.float("a"),
                        chromatic_adaptation: st.float("c"),
                    })
                } else {
                    NodeData::None
                }
            }
            "CompositorNodeLensdist" => {
                if let Some(st) = storage
                    && st.ty() == "NodeLensDist"
                {
                    NodeData::LegacyLensDist {
                        projector: st.int("proj") != 0,
                        fit: st.int("fit") != 0,
                    }
                } else {
                    NodeData::None
                }
            }
            "CompositorNodeBoxMask" | "CompositorNodeEllipseMask" => {
                if let Some(st) = storage {
                    NodeData::LegacyShapeMask {
                        op: custom1,
                        pos: [st.float("x"), st.float("y")],
                        size: [st.float("width"), st.float("height")],
                        rotation: st.float("rotation"),
                    }
                } else {
                    NodeData::None
                }
            }
            "CompositorNodeDBlur" => {
                if let Some(st) = storage
                    && st.ty() == "NodeDBlurData"
                {
                    NodeData::LegacyDBlur {
                        samples: 1i32 << st.int("iter").clamp(0, 10),
                        center: [st.float("center_x"), st.float("center_y")],
                        rotation: st.float("spin"),
                        scale: st.float("zoom"),
                        amount: st.float("distance"),
                        direction: st.float("angle"),
                    }
                } else {
                    NodeData::None
                }
            }
            "CompositorNodeBilateralblur" => {
                if let Some(st) = storage
                    && st.ty() == "NodeBilateralBlurData"
                {
                    NodeData::LegacyBilateral {
                        size: st.float("sigma_space").round() as i32,
                        threshold: st.float("sigma_color"),
                    }
                } else {
                    NodeData::None
                }
            }
            "CompositorNodeColorMatte" | "CompositorNodeChromaMatte" | "CompositorNodeLumaMatte" => {
                if let Some(st) = storage
                    && st.ty() == "NodeChroma"
                {
                    NodeData::LegacyChroma {
                        t1: st.float("t1"),
                        t2: st.float("t2"),
                        t3: st.float("t3"),
                    }
                } else {
                    NodeData::None
                }
            }
            "CompositorNodeKeying" => {
                if let Some(st) = storage
                    && st.ty() == "NodeKeyingData"
                {
                    NodeData::LegacyKeying(KeyingParams {
                        pre_blur: st.int("blur_pre") as i32,
                        screen_balance: st.float("screen_balance"),
                        black_level: st.float("clip_black"),
                        white_level: st.float("clip_white"),
                        edge_size: st.int("edge_kernel_radius") as i32,
                        edge_tolerance: st.float("edge_kernel_tolerance"),
                        post_blur: st.int("blur_post") as i32,
                        dilate_size: st.int("dilate_distance") as i32,
                        feather_size: st.int("feather_distance") as i32,
                        feather_falloff: st.int("feather_falloff") as i32,
                        despill_strength: st.float("despill_factor"),
                        despill_balance: st.float("despill_balance"),
                    })
                } else {
                    NodeData::None
                }
            }
            "CompositorNodeCryptomatteV2" | "CompositorNodeCryptomatte" => {
                let mut target_bits = Vec::new();
                let mut layer_name = String::new();
                if let Some(st) = storage
                    && st.ty() == "NodeCryptomatte"
                {
                    layer_name = st.string("layer_name").to_owned();
                    for entry in st.list("entries") {
                        let eh = entry.float("encoded_hash");
                        let name = entry.string("name");
                        if eh.to_bits() != 0 {
                            target_bits.push(eh.to_bits());
                        } else if !name.is_empty() {
                            target_bits.push(cryptomatte_name_to_float(name).to_bits());
                        }
                    }
                    if target_bits.is_empty() {
                        let mid = st.string("matte_id");
                        if !mid.is_empty() {
                            target_bits = parse_cryptomatte_matte_id(mid);
                        }
                    }
                }
                NodeData::Cryptomatte {
                    source: custom1,
                    layer_name,
                    target_bits,
                }
            }
            "ShaderNodeMapRange" | "CompositorNodeMapRange" => {
                if let Some(st) = storage
                    && st.ty() == "NodeMapRange"
                {
                    // CD_PROP_FLOAT3 = 1 in Blender eCustomDataType.
                    let dt = st.int("data_type");
                    NodeData::MapRange {
                        is_vector: dt == 1 || dt == 16,
                        interpolation: st.int("interpolation_type") as u8,
                        clamp: st.int("clamp") != 0,
                    }
                } else {
                    NodeData::MapRange {
                        is_vector: false,
                        interpolation: 0,
                        clamp: custom1 != 0,
                    }
                }
            }
            "ShaderNodeMath" | "CompositorNodeMath" => NodeData::Math {
                op: custom1,
                clamp: custom2 != 0,
            },
            "ShaderNodeVectorMath" => NodeData::VectorMath { op: custom1 },
            "ShaderNodeClamp" => NodeData::Clamp {
                range_mode: custom1 == 1,
            },
            "CompositorNodeRelativeToPixel" => NodeData::RelativeToPixel {
                is_vector: custom1 == 1,
                ref_dim: custom2,
            },
            _ => NodeData::None,
        }
    }
}

fn non_empty_or(a: &str, b: &str) -> String {
    if !a.is_empty() {
        a.to_owned()
    } else {
        b.to_owned()
    }
}

fn read_socket_default(sv: Value<'_>, kind: SocketKind) -> [f32; 4] {
    let Some(block) = sv.follow("default_value") else {
        return match kind {
            SocketKind::Color => [0.0, 0.0, 0.0, 1.0],
            SocketKind::Vector => [0.0; 4],
            _ => [0.0, 0.0, 0.0, 1.0],
        };
    };
    match block.ty() {
        "bNodeSocketValueFloat" => {
            let v = block.float("value");
            [v, v, v, 1.0]
        }
        "bNodeSocketValueInt" | "bNodeSocketValueMenu" => {
            let v = block.int("value") as f32;
            [v, v, v, 1.0]
        }
        "bNodeSocketValueBoolean" => {
            let v = if block.int("value") != 0 { 1.0 } else { 0.0 };
            [v, v, v, 1.0]
        }
        "bNodeSocketValueVector" | "bNodeSocketValueRGBA" => block.floats::<4>("value"),
        "bNodeSocketValueIntVector" => {
            if let Some(f) = block.field("value") {
                let x = f.at(0).map_or(0, |v| v.int("")) as f32;
                let y = f.at(1).map_or(0, |v| v.int("")) as f32;
                let z = f.at(2).map_or(0, |v| v.int("")) as f32;
                [x, y, z, 0.0]
            } else {
                [0.0; 4]
            }
        }
        _ => [0.0, 0.0, 0.0, 1.0],
    }
}

fn read_rlayers_name(nv: Value<'_>, index: i32) -> String {
    if let Some(sc) = nv.follow("id")
        && sc.ty() == "Scene"
        && let Some(vl) = sc.list("view_layers").nth(index.max(0) as usize)
    {
        return vl.string("name").to_owned();
    }
    String::new()
}

fn read_image_spec(_file: &Blend<'_>, img: Value<'_>) -> ImageNodeSpec {
    let name = img.id_name().to_owned();
    let filepath = non_empty_or(img.string("filepath"), img.string("name"));
    let colorspace = img.string("colorspace_settings.name").to_owned();
    let alpha_mode = img.int("alpha_mode") as i32;
    let packed = img
        .list("packedfiles")
        .next()
        .and_then(|ipf| ipf.follow("packedfile"))
        .or_else(|| img.follow("packedfile"))
        .and_then(|pf| {
            let size = usize::try_from(pf.int("size")).ok()?;
            let data = pf.data("data")?;
            Some(Arc::new(data.get(..size).unwrap_or(data).to_vec()))
        });
    ImageNodeSpec {
        name,
        filepath,
        packed,
        colorspace,
        alpha_mode,
    }
}

fn read_file_output(st: Value<'_>, raw_inputs: &[Value<'_>]) -> FileOutputSpec {
    if st.ty() == "NodeCompositorFileOutput" || st.field("items_count").is_some() {
        let directory = non_empty_or(st.string("directory"), st.string("base_path"));
        let file_name = st.string("file_name").to_owned();
        let format = FileOutputFormat::from_imtype(st.int("format.imtype") as i32);
        let color_depth = st.int("format.depth") as u8;
        let color_mode = st.int("format.planes") as u8;
        let save_as_render = st.int("save_as_render") != 0;
        let use_file_extension = st.int("use_file_extension") != 0;
        let count = usize::try_from(st.int("items_count")).unwrap_or(0);
        let mut items = Vec::with_capacity(count);
        for item in st.array("items").take(count) {
            let ident = item.int("identifier");
            let name = item.string("name").to_owned();
            let socket_kind = SocketKind::from_type_code(item.int("socket_type") as i32);
            let ovr = item.int("override_node_format") != 0;
            let (ifmt, idepth, imode, isave) = if ovr {
                (
                    FileOutputFormat::from_imtype(item.int("format.imtype") as i32),
                    item.int("format.depth") as u8,
                    item.int("format.planes") as u8,
                    item.int("save_as_render") != 0,
                )
            } else {
                (format.clone(), color_depth, color_mode, save_as_render)
            };
            items.push(FileOutputItemSpec {
                socket_identifier: format!("Item_{ident}"),
                name,
                socket_kind,
                format: ifmt,
                color_depth: idepth,
                color_mode: imode,
                save_as_render: isave,
            });
        }
        return FileOutputSpec {
            directory,
            file_name,
            format,
            color_depth,
            color_mode,
            save_as_render,
            use_file_extension,
            items,
        };
    }
    // Legacy NodeImageMultiFile fallback.
    let directory = st.string("base_path").to_owned();
    let format = FileOutputFormat::from_imtype(st.int("format.imtype") as i32);
    let color_depth = st.int("format.depth") as u8;
    let color_mode = st.int("format.planes") as u8;
    let mut items = Vec::new();
    for sv in raw_inputs {
        let ident = sv.string("identifier").to_owned();
        if ident == "__extend__" {
            continue;
        }
        let mut name = sv.string("name").to_owned();
        let mut ifmt = format.clone();
        let mut idepth = color_depth;
        let mut imode = color_mode;
        let mut isave = true;
        if let Some(sst) = sv.follow("storage") {
            let p = sst.string("path");
            if !p.is_empty() {
                name = p.to_owned();
            }
            isave = sst.int("save_as_render") != 0;
            if sst.int("use_node_format") == 0 {
                ifmt = FileOutputFormat::from_imtype(sst.int("format.imtype") as i32);
                idepth = sst.int("format.depth") as u8;
                imode = sst.int("format.planes") as u8;
            }
        }
        items.push(FileOutputItemSpec {
            socket_identifier: ident,
            name,
            socket_kind: SocketKind::from_idname(sv.string("idname"), sv.int("type") as i32),
            format: ifmt,
            color_depth: idepth,
            color_mode: imode,
            save_as_render: isave,
        });
    }
    FileOutputSpec {
        directory,
        file_name: String::new(),
        format,
        color_depth,
        color_mode,
        save_as_render: true,
        use_file_extension: true,
        items,
    }
}

fn read_curve_mapping(map: Value<'_>) -> BakedCurveMapping {
    let flag = map.int("flag");
    let extend = flag & 16 != 0;
    let use_clip = flag & 1 != 0;
    let clip_x = [map.float("clipr.xmin"), map.float("clipr.xmax")];
    let clip_x = if clip_x[1] > clip_x[0] {
        clip_x
    } else {
        [0.0, 1.0]
    };
    let read_ch = |idx: usize| -> BakedCurve {
        let Some(cm) = map.field("cm").and_then(|f| f.at(idx)) else {
            return BakedCurve::default();
        };
        let Ok(n) = usize::try_from(cm.int("totpoint")) else {
            return BakedCurve::default();
        };
        if n < 2 {
            return BakedCurve::default();
        }
        let pts: Vec<_> = cm
            .array("curve")
            .take(n)
            .map(|p| (Vec2::new(p.float("x"), p.float("y")), p.int("flag")))
            .collect();
        if pts.len() != n {
            return BakedCurve::default();
        }
        BakedCurve::bake(&pts, clip_x, extend).unwrap_or_default()
    };
    BakedCurveMapping {
        channels: [read_ch(0), read_ch(1), read_ch(2), read_ch(3)],
        film_like: map.int("tone") == 2,
        use_clip,
        clip_min_y: map.float("clipr.ymin"),
        clip_max_y: map.float("clipr.ymax"),
    }
}

fn read_color_band(cb: Value<'_>) -> ColorRampData {
    let tot = usize::try_from(cb.int("tot")).unwrap_or(0);
    let mut stops = Vec::with_capacity(tot);
    if let Some(data) = cb.field("data") {
        for i in 0..tot {
            if let Some(el) = data.at(i) {
                stops.push((
                    el.float("pos"),
                    [el.float("r"), el.float("g"), el.float("b"), el.float("a")],
                ));
            }
        }
    }
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    if stops.is_empty() {
        return ColorRampData::default();
    }
    ColorRampData {
        stops,
        interpolation: cb.int("ipotype") as u8,
        hue_interpolation: cb.int("ipotype_hue") as u8,
        color_mode: cb.int("color_mode") as u8,
    }
}

fn read_scene_camera(scene: Value<'_>) -> Option<CameraParams> {
    let cam_ob = scene.follow("camera")?;
    let cam = cam_ob.follow("data")?;
    if cam.ty() != "Camera" {
        return None;
    }
    let lens = cam.float("lens");
    let sensor_x = cam.float("sensor_x");
    let sensor_y = cam.float("sensor_y");
    let sensor_fit = cam.int("sensor_fit") as i32;
    let mut focus_dist = cam.float("dof.focus_distance");
    if let Some(fob) = cam.follow("dof.focus_object") {
        let cp = cam_ob.floats::<3>("loc");
        let fp = fob.floats::<3>("loc");
        let dx = cp[0] - fp[0];
        let dy = cp[1] - fp[1];
        let dz = cp[2] - fp[2];
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        if d > 0.0 {
            focus_dist = d;
        }
    }
    Some(CameraParams {
        focal_length_m: if lens > 0.0 { lens / 1000.0 } else { 0.05 },
        sensor_width_m: if sensor_x > 0.0 { sensor_x / 1000.0 } else { 0.036 },
        sensor_height_m: if sensor_y > 0.0 { sensor_y / 1000.0 } else { 0.024 },
        sensor_fit,
        focus_distance_m: if focus_dist > 0.0 { focus_dist } else { 10.0 },
    })
}