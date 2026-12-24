//! Demand-driven, memoized DAG evaluator for `CompositorGraph`.

use super::color::{
    self, BlendMode, ToneMapParams, eval_alpha_convert, eval_alpha_over, eval_bright_contrast,
    eval_color_balance_cdl, eval_color_balance_lgg, eval_color_balance_whitepoint,
    eval_color_ramp, eval_combine_color, eval_convert_color_space, eval_exposure,
    eval_float_curve, eval_gamma, eval_hue_sat, eval_invert, eval_mix_color, eval_mix_float,
    eval_mix_vector, eval_posterize, eval_rgb_curves, eval_rgb_to_bw, eval_separate_color,
    eval_set_alpha, eval_tone_map, eval_vector_curve,
};
use super::filter::{
    BlurType, GlareKind, GlareParams, eval_bilateral_blur, eval_blur, eval_bokeh_blur,
    eval_defocus, eval_denoise, eval_dilate_erode, eval_directional_blur, eval_filter, eval_glare,
    eval_lens_distortion, eval_pixelate, make_bokeh_kernel,
};
use super::image::{
    CompValue, ExtensionMode, FloatImage, Interpolation, SocketKind, decode_image_bytes, map1,
    resolve_blender_path,
};
use super::matte::{
    KeyingParams, eval_chroma_key, eval_color_key, eval_cryptomatte, eval_id_mask, eval_keying,
    eval_luma_key, eval_shape_mask,
};
use super::transform::{
    eval_clamp, eval_combine_xyz, eval_crop, eval_displace, eval_flip, eval_image_coordinates,
    eval_levels, eval_map_range, eval_map_uv, eval_math, eval_normalize, eval_relative_to_pixel,
    eval_scale, eval_separate_xyz, eval_split, eval_switch, eval_transform, eval_vector_math,
    eval_z_combine,
};
use super::{
    CompNode, CompositorGraph, EvalContext, EvalResult, FileOutputRequest, FileOutputSlot,
    NodeData, NodeTreeIr, RenderPasses,
};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

pub(super) fn evaluate_graph(graph: &CompositorGraph, ctx: &EvalContext<'_>) -> EvalResult {
    let mut result = EvalResult::default();
    let mut current_passes: Option<RenderPasses> = None;
    let mut prev_image: Option<CompValue> = None;

    for &root_idx in &graph.roots {
        let passes_ref = current_passes.as_ref().unwrap_or(ctx.passes);
        let mut group_inputs: HashMap<String, CompValue> = HashMap::new();
        if let Some(ref img) = prev_image {
            group_inputs.insert("Image".to_owned(), img.clone());
        } else if let Some(ref comb) = passes_ref.combined {
            group_inputs.insert("Image".to_owned(), CompValue::Image(Arc::clone(comb)));
        }
        let mut active_trees = HashSet::new();
        active_trees.insert(root_idx);
        let mut te = TreeEval {
            graph,
            tree_idx: root_idx,
            ctx,
            passes: passes_ref,
            group_inputs: &group_inputs,
            cache: HashMap::new(),
            visiting: HashSet::new(),
            active_trees: &mut active_trees,
            warnings: &mut result.warnings,
            file_outputs: &mut result.file_outputs,
        };
        let (comp, viewer) = te.eval_root();
        if let Some(v) = viewer {
            result.viewer = Some(v);
        }
        if let Some(c) = comp {
            let arc = Arc::new(c.clone());
            prev_image = Some(CompValue::Image(Arc::clone(&arc)));
            if graph.roots.len() > 1 {
                let mut next = passes_ref.clone();
                next.combined = Some(arc);
                current_passes = Some(next);
            }
            result.composite = Some(c);
        }
    }
    result
}

struct TreeEval<'a> {
    graph: &'a CompositorGraph,
    tree_idx: usize,
    ctx: &'a EvalContext<'a>,
    passes: &'a RenderPasses,
    group_inputs: &'a HashMap<String, CompValue>,
    cache: HashMap<usize, Vec<CompValue>>,
    visiting: HashSet<usize>,
    active_trees: &'a mut HashSet<usize>,
    warnings: &'a mut Vec<String>,
    file_outputs: &'a mut Vec<FileOutputRequest>,
}

impl<'a> TreeEval<'a> {
    fn tree(&self) -> &'a NodeTreeIr {
        &self.graph.trees[self.tree_idx]
    }

    fn blend_dir(&self) -> Option<&Path> {
        self.ctx.blend_dir.or(self.graph.blend_dir.as_deref())
    }

    fn default_dims(&self) -> (usize, usize) {
        (self.ctx.width, self.ctx.height)
    }

    fn warn(&mut self, msg: String) {
        if !self.warnings.contains(&msg) {
            self.warnings.push(msg);
        }
    }

    fn eval_root(&mut self) -> (Option<FloatImage>, Option<FloatImage>) {
        let nodes = &self.tree().nodes;
        // Find active output node (Blender 5.3 NodeGroupOutput or legacy CompositorNodeComposite).
        let pick_output = |idname: &str| -> Option<usize> {
            nodes
                .iter()
                .enumerate()
                .find(|(_, n)| !n.muted && n.idname == idname && n.is_active_output)
                .or_else(|| {
                    nodes
                        .iter()
                        .enumerate()
                        .find(|(_, n)| !n.muted && n.idname == idname)
                })
                .map(|(i, _)| i)
        };
        let out_idx = pick_output("NodeGroupOutput")
            .or_else(|| pick_output("CompositorNodeComposite"));
        let viewer_idx = pick_output("CompositorNodeViewer");
        let file_out_indices: Vec<usize> = nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| !n.muted && n.idname == "CompositorNodeOutputFile")
            .map(|(i, _)| i)
            .collect();

        let (dw, dh) = self.default_dims();
        let composite = out_idx.and_then(|oi| {
            let node = &self.tree().nodes[oi];
            let inp_idx = node
                .find_input("Image")
                .or_else(|| node.inputs.iter().position(|s| s.identifier != "__extend__"))?;
            let val = self.eval_input(oi, inp_idx);
            // If legacy Composite has a linked Alpha socket and ignore-alpha is not set, apply it.
            let val = if node.idname == "CompositorNodeComposite"
                && (node.custom2 & 1) == 0
                && let Some(ai) = node.find_input("Alpha")
                && node.inputs[ai].link.is_some()
            {
                let a = self.eval_input(oi, ai);
                eval_set_alpha(&val, &a, 1)
            } else {
                val
            };
            Some(val.to_image(dw, dh))
        });

        let viewer = viewer_idx.and_then(|vi| {
            let node = &self.tree().nodes[vi];
            let inp_idx = node.find_input("Image")?;
            node.inputs[inp_idx].link?;
            let val = self.eval_input(vi, inp_idx);
            Some(val.to_image(dw, dh))
        });

        for fi in file_out_indices {
            self.eval_file_output(fi);
        }

        (composite, viewer)
    }

    fn eval_file_output(&mut self, node_idx: usize) {
        let node = &self.tree().nodes[node_idx];
        let NodeData::FileOutput(spec) = &node.data else {
            return;
        };
        let mut slots = Vec::new();
        for item in &spec.items {
            let Some(ii) = node
                .find_input(&item.socket_identifier)
                .or_else(|| node.find_input(&item.name))
            else {
                continue;
            };
            if node.inputs[ii].link.is_none() {
                continue;
            }
            let val = self.eval_input(node_idx, ii);
            let CompValue::Image(img) = val else {
                // Blender skips single-value (unlinked/constant) inputs on File Output.
                continue;
            };
            slots.push(FileOutputSlot {
                name: item.name.clone(),
                socket_kind: item.socket_kind,
                format: item.format.clone(),
                color_depth: item.color_depth,
                color_mode: item.color_mode,
                save_as_render: item.save_as_render,
                image: img,
            });
        }
        if slots.is_empty() {
            return;
        }
        let dir = resolve_blender_path(&spec.directory, self.blend_dir());
        let file_name = spec
            .file_name
            .replace("{blend_name}", &self.graph.blend_name)
            .replace("{frame}", &format!("{:04}", self.ctx.frame));
        self.file_outputs.push(FileOutputRequest {
            directory: dir,
            file_name,
            format: spec.format.clone(),
            color_depth: spec.color_depth,
            color_mode: spec.color_mode,
            save_as_render: spec.save_as_render,
            use_file_extension: spec.use_file_extension,
            frame: self.ctx.frame,
            slots,
        });
    }

    fn eval_input(&mut self, node_idx: usize, inp_idx: usize) -> CompValue {
        let inp = &self.tree().nodes[node_idx].inputs[inp_idx];
        let Some(src) = inp.link else {
            return CompValue::Single(inp.default);
        };
        let to_kind = inp.kind;
        let from_kind = self
            .tree()
            .nodes
            .get(src.node)
            .and_then(|n| n.outputs.get(src.output))
            .map_or(to_kind, |o| o.kind);
        let outs = self.eval_node(src.node);
        let raw = outs
            .get(src.output)
            .cloned()
            .unwrap_or(CompValue::Single(inp.default));
        raw.convert(from_kind, to_kind)
    }

    fn inp(&mut self, node_idx: usize, key: &str, fallback: CompValue) -> CompValue {
        if let Some(ii) = self.tree().nodes[node_idx].find_input(key) {
            self.eval_input(node_idx, ii)
        } else {
            fallback
        }
    }

    fn inp_idx(&mut self, node_idx: usize, idx: usize, fallback: CompValue) -> CompValue {
        if idx < self.tree().nodes[node_idx].inputs.len() {
            self.eval_input(node_idx, idx)
        } else {
            fallback
        }
    }

    fn has_inp(&self, node_idx: usize, key: &str) -> bool {
        self.tree().nodes[node_idx].find_input(key).is_some()
    }

    fn eval_node(&mut self, node_idx: usize) -> Vec<CompValue> {
        if let Some(cached) = self.cache.get(&node_idx) {
            return cached.clone();
        }
        let node = &self.tree().nodes[node_idx];
        if !self.visiting.insert(node_idx) {
            self.warn(format!(
                "Compositor cycle detected at node '{}' ({}); breaking link",
                node.name, node.idname
            ));
            return node
                .outputs
                .iter()
                .map(|o| CompValue::Single(o.default))
                .collect();
        }
        let outs = if node.muted {
            self.eval_muted(node_idx)
        } else {
            self.eval_node_inner(node_idx)
        };
        self.visiting.remove(&node_idx);
        self.cache.insert(node_idx, outs.clone());
        outs
    }

    fn eval_muted(&mut self, node_idx: usize) -> Vec<CompValue> {
        let node = &self.tree().nodes[node_idx];
        let mut outs = Vec::with_capacity(node.outputs.len());
        for out in &node.outputs {
            let match_in = node
                .inputs
                .iter()
                .position(|i| i.kind == out.kind && i.link.is_some())
                .or_else(|| node.inputs.iter().position(|i| i.link.is_some()))
                .or_else(|| node.inputs.iter().position(|i| i.kind == out.kind));
            if let Some(ii) = match_in {
                let v = self.eval_input(node_idx, ii);
                let fk = self.tree().nodes[node_idx].inputs[ii].kind;
                outs.push(v.convert(fk, out.kind));
            } else {
                outs.push(CompValue::Single(out.default));
            }
        }
        outs
    }

    fn fill_outputs(
        node: &CompNode,
        pairs: &[(&str, CompValue)],
        default_first: Option<CompValue>,
    ) -> Vec<CompValue> {
        let mut outs: Vec<CompValue> = node
            .outputs
            .iter()
            .map(|o| CompValue::Single(o.default))
            .collect();
        for (k, v) in pairs {
            if let Some(oi) = node.find_output(k) {
                outs[oi] = v.clone();
            }
        }
        if let Some(df) = default_first
            && !outs.is_empty()
            && pairs.is_empty()
        {
            outs[0] = df;
        }
        outs
    }

    fn eval_node_inner(&mut self, ni: usize) -> Vec<CompValue> {
        let node = &self.tree().nodes[ni];
        let id = node.idname.as_str();
        let dims = self.default_dims();
        match id {
            "NodeReroute" => {
                let v = self.inp_idx(ni, 0, CompValue::color([0.0; 4]));
                vec![v]
            }
            "NodeGroupInput" => {
                let mut outs = Vec::with_capacity(node.outputs.len());
                for o in &node.outputs {
                    if let Some(v) = self
                        .group_inputs
                        .get(&o.identifier)
                        .or_else(|| self.group_inputs.get(&o.name))
                    {
                        outs.push(v.clone());
                    } else {
                        outs.push(CompValue::Single(o.default));
                    }
                }
                outs
            }
            "CompositorNodeGroup" => self.eval_group(ni),
            "CompositorNodeRLayers" => self.eval_render_layers(ni),
            "CompositorNodeImage" => self.eval_image_node(ni),
            "CompositorNodeRGB" | "ShaderNodeRGB" => {
                let c = node.outputs.first().map_or([0.5, 0.5, 0.5, 1.0], |o| o.default);
                vec![CompValue::color(c)]
            }
            "CompositorNodeValue" | "ShaderNodeValue" => {
                let v = node.outputs.first().map_or(0.5, |o| o.default[0]);
                vec![CompValue::scalar(v)]
            }
            "CompositorNodeNormal" => {
                let v = node.outputs.first().map_or([0.0, 0.0, 1.0, 0.0], |o| o.default);
                vec![CompValue::Single(v)]
            }
            "CompositorNodeBlankImage" => {
                let col = self.inp(ni, "Color", CompValue::color([0.0, 0.0, 0.0, 1.0])).as_single();
                let sz = self.inp(ni, "Size", CompValue::vector([dims.0 as f32, dims.1 as f32, 0.0])).as_single();
                let w = (sz[0].round() as isize).max(1) as usize;
                let h = (sz[1].round() as isize).max(1) as usize;
                vec![CompValue::image(FloatImage::filled(w, h, col))]
            }
            "CompositorNodeSceneTime" => {
                let frame = self.ctx.frame as f32;
                let secs = frame / self.graph.fps.max(1e-3);
                Self::fill_outputs(
                    node,
                    &[("Seconds", CompValue::scalar(secs)), ("Frame", CompValue::scalar(frame))],
                    None,
                )
            }
            "CompositorNodeImageCoordinates" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let (u, n, p) = eval_image_coordinates(&img);
                Self::fill_outputs(
                    node,
                    &[("Uniform", u), ("Normalized", n), ("Pixel", p)],
                    None,
                )
            }
            "CompositorNodeImageInfo" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let (w, h) = img.dims().unwrap_or((0, 0));
                let dv = CompValue::vector([w as f32, h as f32, 0.0]);
                Self::fill_outputs(
                    node,
                    &[
                        ("Dimensions", dv.clone()),
                        ("Resolution", dv),
                        ("Location", CompValue::vector([0.0; 3])),
                        ("Rotation", CompValue::scalar(0.0)),
                        ("Scale", CompValue::vector([1.0, 1.0, 1.0])),
                    ],
                    None,
                )
            }

            // ---- Color ----
            "ShaderNodeMix" => {
                let (data_type, non_uniform, clamp_factor, clamp_result, blend_mode) =
                    match node.data {
                        NodeData::ShaderMix {
                            data_type,
                            non_uniform,
                            clamp_factor,
                            clamp_result,
                            blend_mode,
                        } => (data_type, non_uniform, clamp_factor, clamp_result, blend_mode),
                        _ => (2, false, true, false, BlendMode::Mix),
                    };
                let mut outs: Vec<CompValue> = node
                    .outputs
                    .iter()
                    .map(|o| CompValue::Single(o.default))
                    .collect();
                match data_type {
                    0 => {
                        let f = self.inp(ni, "Factor_Float", CompValue::scalar(0.5));
                        let a = self.inp(ni, "A_Float", CompValue::scalar(0.0));
                        let b = self.inp(ni, "B_Float", CompValue::scalar(0.0));
                        let r = eval_mix_float(&f, &a, &b, clamp_factor);
                        if let Some(oi) = node.find_output("Result_Float").or(Some(0))
                            && oi < outs.len()
                        {
                            outs[oi] = r;
                        }
                    }
                    1 => {
                        let f = if non_uniform {
                            self.inp(ni, "Factor_Vector", CompValue::vector([0.5; 3]))
                        } else {
                            self.inp(ni, "Factor_Float", CompValue::scalar(0.5))
                        };
                        let a = self.inp(ni, "A_Vector", CompValue::vector([0.0; 3]));
                        let b = self.inp(ni, "B_Vector", CompValue::vector([0.0; 3]));
                        let r = eval_mix_vector(&f, &a, &b, non_uniform, clamp_factor);
                        if let Some(oi) = node.find_output("Result_Vector").or(Some(0))
                            && oi < outs.len()
                        {
                            outs[oi] = r;
                        }
                    }
                    _ => {
                        let f = self.inp(ni, "Factor_Float", CompValue::scalar(0.5));
                        let a = self.inp(ni, "A_Color", CompValue::color([0.5, 0.5, 0.5, 1.0]));
                        let b = self.inp(ni, "B_Color", CompValue::color([0.5, 0.5, 0.5, 1.0]));
                        let r = eval_mix_color(
                            &f,
                            &a,
                            &b,
                            blend_mode,
                            false,
                            clamp_factor,
                            clamp_result,
                            false,
                        );
                        if let Some(oi) = node.find_output("Result_Color").or(Some(0))
                            && oi < outs.len()
                        {
                            outs[oi] = r;
                        }
                    }
                }
                outs
            }
            "CompositorNodeMixRGB" => {
                let (blend_mode, use_alpha, clamp_result) = match node.data {
                    NodeData::LegacyMixRgb {
                        blend_mode,
                        use_alpha,
                        clamp_result,
                    } => (blend_mode, use_alpha, clamp_result),
                    _ => (BlendMode::from_i32(node.custom1), false, false),
                };
                let f = self.inp_idx(ni, 0, CompValue::scalar(1.0));
                let a = self.inp_idx(ni, 1, CompValue::color([0.0, 0.0, 0.0, 1.0]));
                let b = self.inp_idx(ni, 2, CompValue::color([0.0, 0.0, 0.0, 1.0]));
                vec![eval_mix_color(
                    &f,
                    &a,
                    &b,
                    blend_mode,
                    use_alpha,
                    true,
                    clamp_result,
                    true,
                )]
            }
            "CompositorNodeAlphaOver" => {
                if self.has_inp(ni, "Background") {
                    let bg = self.inp(ni, "Background", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                    let fg = self.inp(ni, "Foreground", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                    let fac = self.inp(ni, "Fac", CompValue::scalar(1.0));
                    let op = self.inp(ni, "Type", CompValue::scalar(0.0)).as_i32();
                    let straight = self.inp(ni, "Straight Alpha", CompValue::scalar(0.0)).as_bool();
                    vec![eval_alpha_over(&bg, &fg, &fac, op, straight)]
                } else {
                    // Legacy socket order: Fac, Image (bg), Image (fg).
                    let fac = self.inp_idx(ni, 0, CompValue::scalar(1.0));
                    let bg = self.inp_idx(ni, 1, CompValue::color([0.0, 0.0, 0.0, 1.0]));
                    let fg = self.inp_idx(ni, 2, CompValue::color([0.0, 0.0, 0.0, 1.0]));
                    let straight = match node.data {
                        NodeData::LegacyAlphaOver {
                            use_premultiply,
                            premul,
                        } => use_premultiply || premul > 0.5,
                        _ => node.custom1 != 0,
                    };
                    vec![eval_alpha_over(&bg, &fg, &fac, 0, straight)]
                }
            }
            "CompositorNodePremulKey" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let mode = if self.has_inp(ni, "Type") {
                    self.inp(ni, "Type", CompValue::scalar(0.0)).as_i32()
                } else {
                    node.custom1
                };
                vec![eval_alpha_convert(&img, mode)]
            }
            "CompositorNodeColorBalance" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                let fac = self.inp(ni, "Fac", CompValue::scalar(1.0));
                if self.has_inp(ni, "Type") {
                    let method = self.inp(ni, "Type", CompValue::scalar(0.0)).as_i32();
                    let res = match method {
                        1 => {
                            let bo = self.inp(ni, "Base Offset", CompValue::scalar(0.0));
                            let co = self.inp(ni, "Color Offset", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                            let bp = self.inp(ni, "Base Power", CompValue::scalar(1.0));
                            let cp = self.inp(ni, "Color Power", CompValue::color([1.0, 1.0, 1.0, 1.0]));
                            let bs = self.inp(ni, "Base Slope", CompValue::scalar(1.0));
                            let cs = self.inp(ni, "Color Slope", CompValue::color([1.0, 1.0, 1.0, 1.0]));
                            eval_color_balance_cdl(&img, &fac, &bo, &co, &bp, &cp, &bs, &cs)
                        }
                        2 => {
                            let it = self.inp(ni, "Input Temperature", CompValue::scalar(6500.0)).as_f32();
                            let ii = self.inp(ni, "Input Tint", CompValue::scalar(10.0)).as_f32();
                            let ot = self.inp(ni, "Output Temperature", CompValue::scalar(6500.0)).as_f32();
                            let oi = self.inp(ni, "Output Tint", CompValue::scalar(10.0)).as_f32();
                            eval_color_balance_whitepoint(&img, &fac, it, ii, ot, oi)
                        }
                        _ => {
                            let bl = self.inp(ni, "Base Lift", CompValue::scalar(0.0));
                            let cl = self.inp(ni, "Color Lift", CompValue::color([1.0, 1.0, 1.0, 1.0]));
                            let bg = self.inp(ni, "Base Gamma", CompValue::scalar(1.0));
                            let cg = self.inp(ni, "Color Gamma", CompValue::color([1.0, 1.0, 1.0, 1.0]));
                            let bn = self.inp(ni, "Base Gain", CompValue::scalar(1.0));
                            let cn = self.inp(ni, "Color Gain", CompValue::color([1.0, 1.0, 1.0, 1.0]));
                            eval_color_balance_lgg(&img, &fac, &bl, &cl, &bg, &cg, &bn, &cn)
                        }
                    };
                    vec![res]
                } else if let NodeData::LegacyColorBalance {
                    method,
                    lift,
                    gamma,
                    gain,
                    offset,
                    power,
                    slope,
                    in_temp,
                    in_tint,
                    out_temp,
                    out_tint,
                } = node.data
                {
                    let res = match method {
                        1 => eval_color_balance_cdl(
                            &img,
                            &fac,
                            &CompValue::scalar(0.0),
                            &CompValue::color([offset[0], offset[1], offset[2], 1.0]),
                            &CompValue::scalar(1.0),
                            &CompValue::color([power[0], power[1], power[2], 1.0]),
                            &CompValue::scalar(1.0),
                            &CompValue::color([slope[0], slope[1], slope[2], 1.0]),
                        ),
                        2 => eval_color_balance_whitepoint(&img, &fac, in_temp, in_tint, out_temp, out_tint),
                        _ => eval_color_balance_lgg(
                            &img,
                            &fac,
                            &CompValue::scalar(0.0),
                            &CompValue::color([lift[0], lift[1], lift[2], 1.0]),
                            &CompValue::scalar(1.0),
                            &CompValue::color([gamma[0], gamma[1], gamma[2], 1.0]),
                            &CompValue::scalar(1.0),
                            &CompValue::color([gain[0], gain[1], gain[2], 1.0]),
                        ),
                    };
                    vec![res]
                } else {
                    vec![img]
                }
            }
            "CompositorNodeHueSat" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                let h = self.inp(ni, "Hue", CompValue::scalar(0.5));
                let s = self.inp(ni, "Saturation", CompValue::scalar(1.0));
                let v = self.inp(ni, "Value", CompValue::scalar(1.0));
                let f = self.inp(ni, "Fac", CompValue::scalar(1.0));
                vec![eval_hue_sat(&img, &h, &s, &v, &f)]
            }
            "CompositorNodeBrightContrast" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                let b = self.inp(ni, "Bright", CompValue::scalar(0.0));
                let c = self.inp(ni, "Contrast", CompValue::scalar(0.0));
                vec![eval_bright_contrast(&img, &b, &c)]
            }
            "CompositorNodeCurveRGB" | "ShaderNodeRGBCurve" => {
                let img = if self.has_inp(ni, "Image") {
                    self.inp(ni, "Image", CompValue::color([0.0, 0.0, 0.0, 1.0]))
                } else {
                    self.inp(ni, "Color", CompValue::color([0.0, 0.0, 0.0, 1.0]))
                };
                let fac = self.inp(ni, "Fac", CompValue::scalar(1.0));
                let black = self.inp(ni, "Black Level", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                let white = self.inp(ni, "White Level", CompValue::color([1.0, 1.0, 1.0, 1.0]));
                let default_cm = color::BakedCurveMapping::default();
                let cm = match &node.data {
                    NodeData::Curves(c) => c.as_ref(),
                    _ => &default_cm,
                };
                vec![eval_rgb_curves(&img, &fac, &black, &white, cm)]
            }
            "ShaderNodeFloatCurve" => {
                let fac = self.inp(ni, "Factor", CompValue::scalar(1.0));
                let val = self.inp(ni, "Value", CompValue::scalar(0.0));
                let default_cm = color::BakedCurveMapping::default();
                let cm = match &node.data {
                    NodeData::Curves(c) => c.as_ref(),
                    _ => &default_cm,
                };
                vec![eval_float_curve(&val, &fac, &cm.channels[0])]
            }
            "ShaderNodeVectorCurve" => {
                let fac = self.inp(ni, "Fac", CompValue::scalar(1.0));
                let val = self.inp(ni, "Vector", CompValue::vector([0.0; 3]));
                let default_cm = color::BakedCurveMapping::default();
                let cm = match &node.data {
                    NodeData::Curves(c) => c.as_ref(),
                    _ => &default_cm,
                };
                vec![eval_vector_curve(&val, &fac, cm)]
            }
            "CompositorNodeExposure" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                let exp = self.inp(ni, "Exposure", CompValue::scalar(0.0));
                vec![eval_exposure(&img, &exp)]
            }
            "ShaderNodeGamma" | "CompositorNodeGamma" => {
                let img = if self.has_inp(ni, "Color") {
                    self.inp(ni, "Color", CompValue::color([0.0, 0.0, 0.0, 1.0]))
                } else {
                    self.inp(ni, "Image", CompValue::color([0.0, 0.0, 0.0, 1.0]))
                };
                let g = self.inp(ni, "Gamma", CompValue::scalar(1.0));
                vec![eval_gamma(&img, &g)]
            }
            "CompositorNodeInvert" => {
                let img = self.inp(ni, "Color", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                let fac = self.inp(ni, "Fac", CompValue::scalar(1.0));
                let (ic, ia) = if self.has_inp(ni, "Invert Color") {
                    (
                        self.inp(ni, "Invert Color", CompValue::scalar(1.0)).as_bool(),
                        self.inp(ni, "Invert Alpha", CompValue::scalar(0.0)).as_bool(),
                    )
                } else {
                    (node.custom1 & 1 != 0 || node.custom1 == 0, node.custom1 & 2 != 0)
                };
                vec![eval_invert(&img, &fac, ic, ia)]
            }
            "CompositorNodeTonemap" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                let p = if self.has_inp(ni, "Type") {
                    ToneMapParams {
                        kind: self.inp(ni, "Type", CompValue::scalar(0.0)).as_i32(),
                        key: self.inp(ni, "Key", CompValue::scalar(0.18)).as_f32(),
                        balance: self.inp(ni, "Balance", CompValue::scalar(1.0)).as_f32(),
                        gamma: self.inp(ni, "Gamma", CompValue::scalar(1.0)).as_f32(),
                        intensity: self.inp(ni, "Intensity", CompValue::scalar(0.0)).as_f32(),
                        contrast: self.inp(ni, "Contrast", CompValue::scalar(0.0)).as_f32(),
                        light_adaptation: self.inp(ni, "Light Adaptation", CompValue::scalar(1.0)).as_f32(),
                        chromatic_adaptation: self.inp(ni, "Chromatic Adaptation", CompValue::scalar(0.0)).as_f32(),
                    }
                } else if let NodeData::LegacyToneMap(tp) = node.data {
                    tp
                } else {
                    ToneMapParams {
                        kind: 0,
                        key: 0.18,
                        balance: 1.0,
                        gamma: 1.0,
                        intensity: 0.0,
                        contrast: 0.0,
                        light_adaptation: 1.0,
                        chromatic_adaptation: 0.0,
                    }
                };
                vec![eval_tone_map(&img, p)]
            }
            "CompositorNodeSetAlpha" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                let a = self.inp(ni, "Alpha", CompValue::scalar(1.0));
                let mode = if self.has_inp(ni, "Type") {
                    self.inp(ni, "Type", CompValue::scalar(0.0)).as_i32()
                } else {
                    node.custom1
                };
                vec![eval_set_alpha(&img, &a, mode)]
            }
            "CompositorNodeSeparateColor"
            | "CompositorNodeSepRGBA"
            | "CompositorNodeSepHSVA"
            | "CompositorNodeSepYCCA"
            | "CompositorNodeSepYUVA" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                let (mode, ycc) = match id {
                    "CompositorNodeSepRGBA" => (0, 0),
                    "CompositorNodeSepHSVA" => (1, 0),
                    "CompositorNodeSepYCCA" => (3, node.custom1 as u8),
                    "CompositorNodeSepYUVA" => (4, 0),
                    _ => match node.data {
                        NodeData::CombSepColor { mode, ycc_mode } => (mode, ycc_mode),
                        _ => (0, 0),
                    },
                };
                eval_separate_color(&img, mode, ycc).to_vec()
            }
            "CompositorNodeCombineColor"
            | "CompositorNodeCombRGBA"
            | "CompositorNodeCombHSVA"
            | "CompositorNodeCombYCCA"
            | "CompositorNodeCombYUVA" => {
                let c0 = self.inp_idx(ni, 0, CompValue::scalar(0.0));
                let c1 = self.inp_idx(ni, 1, CompValue::scalar(0.0));
                let c2 = self.inp_idx(ni, 2, CompValue::scalar(0.0));
                let a = self.inp_idx(ni, 3, CompValue::scalar(1.0));
                let (mode, ycc) = match id {
                    "CompositorNodeCombRGBA" => (0, 0),
                    "CompositorNodeCombHSVA" => (1, 0),
                    "CompositorNodeCombYCCA" => (3, node.custom1 as u8),
                    "CompositorNodeCombYUVA" => (4, 0),
                    _ => match node.data {
                        NodeData::CombSepColor { mode, ycc_mode } => (mode, ycc_mode),
                        _ => (0, 0),
                    },
                };
                vec![eval_combine_color(&c0, &c1, &c2, &a, mode, ycc)]
            }
            "CompositorNodeRGBToBW" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                vec![eval_rgb_to_bw(&img)]
            }
            "CompositorNodeConvertColorSpace" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                let (from, to) = match &node.data {
                    NodeData::ConvertColorSpace { from, to } => (from.as_str(), to.as_str()),
                    _ => ("", ""),
                };
                vec![eval_convert_color_space(&img, from, to)]
            }
            "CompositorNodePosterize" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0, 0.0, 0.0, 1.0]));
                let steps = self.inp(ni, "Steps", CompValue::scalar(8.0));
                vec![eval_posterize(&img, &steps)]
            }
            "ShaderNodeValToRGB" | "CompositorNodeValToRGB" => {
                let fac = self.inp(ni, "Fac", CompValue::scalar(0.5));
                let default_r = color::ColorRampData::default();
                let ramp = match &node.data {
                    NodeData::ColorRamp(r) => r,
                    _ => &default_r,
                };
                let (c, a) = eval_color_ramp(&fac, ramp);
                vec![c, a]
            }

            // ---- Filter & Lens ----
            "CompositorNodeBlur" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                if self.has_inp(ni, "Type") {
                    let size = self.inp(ni, "Size", CompValue::vector([0.0; 3]));
                    let kind = BlurType::from_i32(self.inp(ni, "Type", CompValue::scalar(5.0)).as_i32());
                    let ext = self.inp(ni, "Extend Bounds", CompValue::scalar(0.0)).as_bool();
                    let sep = self.inp(ni, "Separable", CompValue::scalar(1.0)).as_bool();
                    vec![eval_blur(&img, &size, kind, ext, sep)]
                } else if let NodeData::LegacyBlur {
                    sizex,
                    sizey,
                    relative,
                    percentx,
                    percenty,
                    filter_type,
                    bokeh,
                    extend_bounds,
                } = node.data
                {
                    let (w, h) = img.dims().unwrap_or(dims);
                    let (bx, by) = if relative {
                        (w as f32 * percentx * 0.01, h as f32 * percenty * 0.01)
                    } else {
                        (sizex, sizey)
                    };
                    let sf = self.inp(ni, "Size", CompValue::scalar(1.0));
                    let size = map1(&sf, |p| [bx * p[0], by * p[0], 0.0, 0.0]);
                    vec![eval_blur(&img, &size, filter_type, extend_bounds, !bokeh)]
                } else {
                    vec![img]
                }
            }
            "CompositorNodeBokehImage" => {
                let flaps = self.inp(ni, "Flaps", CompValue::scalar(5.0)).as_i32();
                let angle = self.inp(ni, "Angle", CompValue::scalar(0.0)).as_f32();
                let round = self.inp(ni, "Roundness", CompValue::scalar(0.0)).as_f32();
                let cat = self.inp(ni, "Catadioptric Size", CompValue::scalar(0.0)).as_f32();
                let shift = self.inp(ni, "Color Shift", CompValue::scalar(0.0)).as_f32();
                vec![CompValue::image(make_bokeh_kernel(
                    129, flaps, angle, round, cat, shift,
                ))]
            }
            "CompositorNodeBokehBlur" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let bokeh = self.inp(ni, "Bokeh", CompValue::color([1.0; 4]));
                let size = self.inp(ni, "Size", CompValue::scalar(1.0));
                let mask = self.inp(ni, "Mask", CompValue::scalar(1.0));
                let ext = self.inp(ni, "Extend Bounds", CompValue::scalar(0.0)).as_bool();
                vec![eval_bokeh_blur(&img, &bokeh, &size, &mask, ext)]
            }
            "CompositorNodeGlare" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let p = if self.has_inp(ni, "Type") {
                    let tint = self.inp(ni, "Tint", CompValue::color([1.0; 4])).as_single();
                    GlareParams {
                        kind: GlareKind::from_i32(self.inp(ni, "Type", CompValue::scalar(4.0)).as_i32()),
                        quality: self.inp(ni, "Quality", CompValue::scalar(1.0)).as_i32(),
                        threshold: self.inp(ni, "Highlights Threshold", CompValue::scalar(1.0)).as_f32(),
                        smoothness: self.inp(ni, "Highlights Smoothness", CompValue::scalar(0.1)).as_f32(),
                        clamp_highlights: self.inp(ni, "Clamp Highlights", CompValue::scalar(0.0)).as_bool(),
                        max_highlights: self.inp(ni, "Maximum Highlights", CompValue::scalar(10.0)).as_f32(),
                        strength: self.inp(ni, "Strength", CompValue::scalar(1.0)).as_f32(),
                        saturation: self.inp(ni, "Saturation", CompValue::scalar(1.0)).as_f32(),
                        tint: [tint[0], tint[1], tint[2]],
                        size: self.inp(ni, "Size", CompValue::scalar(0.5)).as_f32(),
                        streaks: self.inp(ni, "Streaks", CompValue::scalar(4.0)).as_i32(),
                        streaks_angle: self.inp(ni, "Streaks Angle", CompValue::scalar(0.0)).as_f32(),
                        iterations: self.inp(ni, "Iterations", CompValue::scalar(3.0)).as_i32(),
                        fade: self.inp(ni, "Fade", CompValue::scalar(0.9)).as_f32(),
                        color_modulation: self.inp(ni, "Color Modulation", CompValue::scalar(0.25)).as_f32(),
                        diagonal: self.inp(ni, "Diagonal Star", CompValue::scalar(0.0)).as_bool(),
                    }
                } else if let NodeData::LegacyGlare(gp) = node.data {
                    gp
                } else {
                    GlareParams::default()
                };
                let (comb, glare, hl) = eval_glare(&img, &p);
                Self::fill_outputs(
                    node,
                    &[("Image", comb), ("Glare", glare), ("Highlights", hl)],
                    None,
                )
            }
            "CompositorNodeDefocus" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let z = self.inp(ni, "Z", CompValue::scalar(1.0));
                if let NodeData::Defocus { params, camera } = &node.data {
                    let cam = self
                        .ctx
                        .camera
                        .or(*camera)
                        .unwrap_or(self.graph.camera);
                    vec![eval_defocus(&img, &z, params, &cam)]
                } else {
                    vec![img]
                }
            }
            "CompositorNodeLensdist" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let (proj, fit) = if self.has_inp(ni, "Type") {
                    (
                        self.inp(ni, "Type", CompValue::scalar(0.0)).as_i32() == 1,
                        self.inp(ni, "Fit", CompValue::scalar(0.0)).as_bool(),
                    )
                } else if let NodeData::LegacyLensDist { projector, fit } = node.data {
                    (projector, fit)
                } else {
                    (false, false)
                };
                let dist = if self.has_inp(ni, "Distortion") {
                    self.inp(ni, "Distortion", CompValue::scalar(0.0)).as_f32()
                } else {
                    self.inp(ni, "Distort", CompValue::scalar(0.0)).as_f32()
                };
                let disp = self.inp(ni, "Dispersion", CompValue::scalar(0.0)).as_f32();
                vec![eval_lens_distortion(&img, proj, dist, disp, fit)]
            }
            "CompositorNodeDenoise" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let alb = self.inp(ni, "Albedo", CompValue::color([0.0; 4]));
                let nrm = self.inp(ni, "Normal", CompValue::vector([0.0; 3]));
                vec![eval_denoise(&img, &alb, &nrm, self.ctx.already_denoised)]
            }
            "CompositorNodeFilter" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let fac = self.inp(ni, "Fac", CompValue::scalar(1.0));
                let ft = if self.has_inp(ni, "Type") {
                    self.inp(ni, "Type", CompValue::scalar(0.0)).as_i32()
                } else {
                    node.custom1
                };
                vec![eval_filter(&img, &fac, ft)]
            }
            "CompositorNodeDilateErode" => {
                let mask = self.inp(ni, "Mask", CompValue::scalar(0.0));
                let (size, mode, fsize, falloff) = if self.has_inp(ni, "Type") {
                    (
                        self.inp(ni, "Size", CompValue::scalar(0.0)).as_i32(),
                        self.inp(ni, "Type", CompValue::scalar(0.0)).as_i32(),
                        self.inp(ni, "Falloff Size", CompValue::scalar(0.0)).as_f32(),
                        self.inp(ni, "Falloff", CompValue::scalar(0.0)).as_i32(),
                    )
                } else {
                    (node.custom2, node.custom1, node.custom3, 0)
                };
                vec![eval_dilate_erode(&mask, size, mode, fsize, falloff)]
            }
            "CompositorNodeBilateralblur" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let det = self.inp(ni, "Determinator", CompValue::color([0.0; 4]));
                let (size, thresh) = if self.has_inp(ni, "Size") {
                    (
                        self.inp(ni, "Size", CompValue::scalar(3.0)).as_i32(),
                        self.inp(ni, "Threshold", CompValue::scalar(0.1)).as_f32(),
                    )
                } else if let NodeData::LegacyBilateral { size, threshold } = node.data {
                    (size, threshold)
                } else {
                    (3, 0.1)
                };
                vec![eval_bilateral_blur(&img, &det, size, thresh)]
            }
            "CompositorNodeDBlur" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let (samples, center, rot, sc, amt, dir) = if self.has_inp(ni, "Samples") {
                    let c = self.inp(ni, "Center", CompValue::vector([0.5, 0.5, 0.0])).as_single();
                    (
                        self.inp(ni, "Samples", CompValue::scalar(1.0)).as_i32(),
                        [c[0], c[1]],
                        self.inp(ni, "Rotation", CompValue::scalar(0.0)).as_f32(),
                        self.inp(ni, "Scale", CompValue::scalar(0.0)).as_f32(),
                        self.inp(ni, "Translation Amount", CompValue::scalar(0.0)).as_f32(),
                        self.inp(ni, "Translation Direction", CompValue::scalar(0.0)).as_f32(),
                    )
                } else if let NodeData::LegacyDBlur {
                    samples,
                    center,
                    rotation,
                    scale,
                    amount,
                    direction,
                } = node.data
                {
                    (samples, center, rotation, scale, amount, direction)
                } else {
                    (1, [0.5, 0.5], 0.0, 0.0, 0.0, 0.0)
                };
                vec![eval_directional_blur(&img, samples, center, rot, sc, amt, dir)]
            }
            "CompositorNodePixelate" => {
                let img = self.inp(ni, "Color", CompValue::color([0.0; 4]));
                let sz = self.inp(ni, "Size", CompValue::scalar(1.0)).as_i32();
                vec![eval_pixelate(&img, sz)]
            }

            // ---- Matte & Keying ----
            "CompositorNodeCryptomatteV2" | "CompositorNodeCryptomatte" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let (layer_name, target_bits) = match &node.data {
                    NodeData::Cryptomatte {
                        layer_name,
                        target_bits,
                        ..
                    } => (layer_name.as_str(), target_bits.as_slice()),
                    _ => ("CryptoObject", &[][..]),
                };
                let (oi, om, op) = if id == "CompositorNodeCryptomatte" {
                    let mut owned = Vec::new();
                    for ii in 1..node.inputs.len() {
                        if let CompValue::Image(im) = self.eval_input(ni, ii) {
                            owned.push(im);
                        }
                    }
                    let refs: Vec<&FloatImage> = owned.iter().map(Arc::as_ref).collect();
                    eval_cryptomatte(&img, &refs, target_bits, dims)
                } else {
                    let layers = self.passes.cryptomatte_layers(layer_name);
                    if layers.is_empty() {
                        self.warn(format!(
                            "Compositor Cryptomatte node '{}' requested layer '{}' which is not present in render passes",
                            node.name, layer_name
                        ));
                    }
                    eval_cryptomatte(&img, &layers, target_bits, dims)
                };
                Self::fill_outputs(
                    node,
                    &[("Image", oi), ("Matte", om), ("Pick", op)],
                    None,
                )
            }
            "CompositorNodeIDMask" => {
                let idv = self.inp(ni, "ID value", CompValue::scalar(0.0));
                let (idx, aa) = if self.has_inp(ni, "Index") {
                    (
                        self.inp(ni, "Index", CompValue::scalar(0.0)).as_i32(),
                        self.inp(ni, "Anti-Alias", CompValue::scalar(0.0)).as_bool(),
                    )
                } else {
                    (node.custom1, node.custom2 != 0)
                };
                vec![eval_id_mask(&idv, idx, aa)]
            }
            "CompositorNodeColorMatte" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let key = self.inp(ni, "Key Color", CompValue::color([1.0; 4]));
                let (h, s, v) = if self.has_inp(ni, "Hue") {
                    (
                        self.inp(ni, "Hue", CompValue::scalar(0.01)),
                        self.inp(ni, "Saturation", CompValue::scalar(0.1)),
                        self.inp(ni, "Value", CompValue::scalar(0.1)),
                    )
                } else if let NodeData::LegacyChroma { t1, t2, t3 } = node.data {
                    (CompValue::scalar(t1), CompValue::scalar(t2), CompValue::scalar(t3))
                } else {
                    (CompValue::scalar(0.01), CompValue::scalar(0.1), CompValue::scalar(0.1))
                };
                let (oi, om) = eval_color_key(&img, &key, &h, &s, &v);
                vec![oi, om]
            }
            "CompositorNodeChromaMatte" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let key = self.inp(ni, "Key Color", CompValue::color([0.0, 1.0, 0.0, 1.0]));
                let (mn, mx, fo) = if self.has_inp(ni, "Minimum") {
                    (
                        self.inp(ni, "Minimum", CompValue::scalar(0.1)).as_f32(),
                        self.inp(ni, "Maximum", CompValue::scalar(0.3)).as_f32(),
                        self.inp(ni, "Falloff", CompValue::scalar(1.0)).as_f32(),
                    )
                } else if let NodeData::LegacyChroma { t1, t2, t3 } = node.data {
                    (t2.to_radians(), t1.to_radians(), t3)
                } else {
                    (0.1, 0.3, 1.0)
                };
                let (oi, om) = eval_chroma_key(&img, &key, mn, mx, fo);
                vec![oi, om]
            }
            "CompositorNodeLumaMatte" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let (mn, mx) = if self.has_inp(ni, "Minimum") {
                    (
                        self.inp(ni, "Minimum", CompValue::scalar(0.0)).as_f32(),
                        self.inp(ni, "Maximum", CompValue::scalar(1.0)).as_f32(),
                    )
                } else if let NodeData::LegacyChroma { t1, t2, .. } = node.data {
                    (t2, t1)
                } else {
                    (0.0, 1.0)
                };
                let (oi, om) = eval_luma_key(&img, mn, mx);
                vec![oi, om]
            }
            "CompositorNodeKeying" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let key = self.inp(ni, "Key Color", CompValue::color([0.0, 1.0, 0.0, 1.0]));
                let garb = self.inp(ni, "Garbage Matte", CompValue::scalar(0.0));
                let core = self.inp(ni, "Core Matte", CompValue::scalar(0.0));
                let p = if self.has_inp(ni, "Key Balance") {
                    KeyingParams {
                        pre_blur: self.inp(ni, "Preprocess Blur Size", CompValue::scalar(0.0)).as_i32(),
                        screen_balance: self.inp(ni, "Key Balance", CompValue::scalar(0.5)).as_f32(),
                        black_level: self.inp(ni, "Black Level", CompValue::scalar(0.0)).as_f32(),
                        white_level: self.inp(ni, "White Level", CompValue::scalar(1.0)).as_f32(),
                        edge_size: self.inp(ni, "Edge Search Size", CompValue::scalar(3.0)).as_i32(),
                        edge_tolerance: self.inp(ni, "Edge Tolerance", CompValue::scalar(0.1)).as_f32(),
                        post_blur: self.inp(ni, "Postprocess Blur Size", CompValue::scalar(0.0)).as_i32(),
                        dilate_size: self.inp(ni, "Postprocess Dilate Size", CompValue::scalar(0.0)).as_i32(),
                        feather_size: self.inp(ni, "Postprocess Feather Size", CompValue::scalar(0.0)).as_i32(),
                        feather_falloff: self.inp(ni, "Feather Falloff", CompValue::scalar(0.0)).as_i32(),
                        despill_strength: self.inp(ni, "Despill Strength", CompValue::scalar(1.0)).as_f32(),
                        despill_balance: self.inp(ni, "Despill Balance", CompValue::scalar(0.5)).as_f32(),
                    }
                } else if let NodeData::LegacyKeying(kp) = node.data {
                    kp
                } else {
                    KeyingParams {
                        pre_blur: 0,
                        screen_balance: 0.5,
                        black_level: 0.0,
                        white_level: 1.0,
                        edge_size: 3,
                        edge_tolerance: 0.1,
                        post_blur: 0,
                        dilate_size: 0,
                        feather_size: 0,
                        feather_falloff: 0,
                        despill_strength: 1.0,
                        despill_balance: 0.5,
                    }
                };
                let (oi, om, oe) = eval_keying(&img, &key, &garb, &core, &p);
                vec![oi, om, oe]
            }
            "CompositorNodeBoxMask" | "CompositorNodeEllipseMask" => {
                let is_ellipse = id == "CompositorNodeEllipseMask";
                let base = self.inp(ni, "Mask", CompValue::scalar(0.0));
                let val = self.inp(ni, "Value", CompValue::scalar(1.0));
                let (op, pos, size, rot) = if self.has_inp(ni, "Position") {
                    let p = self.inp(ni, "Position", CompValue::vector([0.5, 0.5, 0.0])).as_single();
                    let s = self.inp(ni, "Size", CompValue::vector([0.2, 0.1, 0.0])).as_single();
                    (
                        self.inp(ni, "Operation", CompValue::scalar(0.0)).as_i32(),
                        [p[0], p[1]],
                        [s[0], s[1]],
                        self.inp(ni, "Rotation", CompValue::scalar(0.0)).as_f32(),
                    )
                } else if let NodeData::LegacyShapeMask {
                    op,
                    pos,
                    size,
                    rotation,
                } = node.data
                {
                    (op, pos, size, rotation)
                } else {
                    (0, [0.5, 0.5], [0.2, 0.1], 0.0)
                };
                vec![eval_shape_mask(is_ellipse, op, &base, &val, pos, size, rot, dims)]
            }

            // ---- Transform & Math ----
            "CompositorNodeTranslate" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let x = self.inp(ni, "X", CompValue::scalar(0.0)).as_f32();
                let y = self.inp(ni, "Y", CompValue::scalar(0.0)).as_f32();
                let (interp, ex, ey) = self.read_sampling(ni);
                vec![eval_transform(&img, x, y, 0.0, 1.0, 1.0, interp, ex, ey, None)]
            }
            "CompositorNodeRotate" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let ang = if self.has_inp(ni, "Angle") {
                    self.inp(ni, "Angle", CompValue::scalar(0.0)).as_f32()
                } else {
                    self.inp(ni, "Degr", CompValue::scalar(0.0)).as_f32()
                };
                let (interp, ex, ey) = self.read_sampling(ni);
                vec![eval_transform(&img, 0.0, 0.0, ang, 1.0, 1.0, interp, ex, ey, None)]
            }
            "CompositorNodeScale" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let st = if self.has_inp(ni, "Type") {
                    self.inp(ni, "Type", CompValue::scalar(0.0)).as_i32()
                } else {
                    node.custom1
                };
                let x = self.inp(ni, "X", CompValue::scalar(1.0)).as_f32();
                let y = self.inp(ni, "Y", CompValue::scalar(1.0)).as_f32();
                let ft = if self.has_inp(ni, "Frame Type") {
                    self.inp(ni, "Frame Type", CompValue::scalar(0.0)).as_i32()
                } else {
                    node.custom2
                };
                let (interp, ex, ey) = self.read_sampling(ni);
                vec![eval_scale(&img, st, x, y, ft, interp, ex, ey, dims)]
            }
            "CompositorNodeTransform" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let x = self.inp(ni, "X", CompValue::scalar(0.0)).as_f32();
                let y = self.inp(ni, "Y", CompValue::scalar(0.0)).as_f32();
                let ang = self.inp(ni, "Angle", CompValue::scalar(0.0)).as_f32();
                let sc = self.inp(ni, "Scale", CompValue::scalar(1.0)).as_f32();
                let (interp, ex, ey) = self.read_sampling(ni);
                vec![eval_transform(&img, x, y, ang, sc, sc, interp, ex, ey, None)]
            }
            "CompositorNodeCrop" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let x = self.inp(ni, "X", CompValue::scalar(0.0)).as_i32();
                let y = self.inp(ni, "Y", CompValue::scalar(0.0)).as_i32();
                let w = self.inp(ni, "Width", CompValue::scalar(dims.0 as f32)).as_i32();
                let h = self.inp(ni, "Height", CompValue::scalar(dims.1 as f32)).as_i32();
                let ac = self.inp(ni, "Alpha Crop", CompValue::scalar(0.0)).as_bool();
                vec![eval_crop(&img, x, y, w, h, ac)]
            }
            "CompositorNodeFlip" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let (fx, fy) = if self.has_inp(ni, "Flip X") {
                    (
                        self.inp(ni, "Flip X", CompValue::scalar(0.0)).as_bool(),
                        self.inp(ni, "Flip Y", CompValue::scalar(0.0)).as_bool(),
                    )
                } else {
                    match node.custom1 {
                        0 => (true, false),
                        1 => (false, true),
                        _ => (true, true),
                    }
                };
                vec![eval_flip(&img, fx, fy)]
            }
            "CompositorNodeMapUV" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let uv = self.inp(ni, "UV", CompValue::vector([0.0; 3]));
                let (interp, ex, ey) = self.read_sampling(ni);
                vec![eval_map_uv(&img, &uv, interp, ex, ey)]
            }
            "CompositorNodeDisplace" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let disp = if self.has_inp(ni, "Displacement") {
                    self.inp(ni, "Displacement", CompValue::vector([0.0; 3]))
                } else {
                    let v = self.inp(ni, "Vector", CompValue::vector([0.0; 3]));
                    let xs = self.inp(ni, "X Scale", CompValue::scalar(0.0)).as_f32();
                    let ys = self.inp(ni, "Y Scale", CompValue::scalar(0.0)).as_f32();
                    map1(&v, |p| [p[0] * xs, p[1] * ys, 0.0, 0.0])
                };
                let (interp, ex, ey) = self.read_sampling(ni);
                vec![eval_displace(&img, &disp, interp, ex, ey)]
            }
            "ShaderNodeMath" | "CompositorNodeMath" => {
                let (op, clamp) = match node.data {
                    NodeData::Math { op, clamp } => (op, clamp),
                    _ => (node.custom1, node.custom2 != 0),
                };
                let a = self.inp_idx(ni, 0, CompValue::scalar(0.0));
                let b = self.inp_idx(ni, 1, CompValue::scalar(0.0));
                let c = self.inp_idx(ni, 2, CompValue::scalar(0.0));
                vec![eval_math(op, &a, &b, &c, clamp)]
            }
            "ShaderNodeVectorMath" => {
                let op = match node.data {
                    NodeData::VectorMath { op } => op,
                    _ => node.custom1,
                };
                let a = self.inp_idx(ni, 0, CompValue::vector([0.0; 3]));
                let b = self.inp_idx(ni, 1, CompValue::vector([0.0; 3]));
                let c = self.inp_idx(ni, 2, CompValue::vector([0.0; 3]));
                let s = self.inp(ni, "Scale", CompValue::scalar(1.0));
                let (v, f) = eval_vector_math(op, &a, &b, &c, &s);
                Self::fill_outputs(node, &[("Vector", v), ("Value", f)], None)
            }
            "ShaderNodeMapRange" | "CompositorNodeMapRange" => {
                let (is_vec, interp, clamp) = match node.data {
                    NodeData::MapRange {
                        is_vector,
                        interpolation,
                        clamp,
                    } => (is_vector, interpolation, clamp),
                    _ => (false, 0, true),
                };
                if is_vec {
                    let v = self.inp(ni, "Vector", CompValue::vector([0.0; 3]));
                    let fmin = self.inp(ni, "From_Min_FLOAT3", CompValue::vector([0.0; 3]));
                    let fmax = self.inp(ni, "From_Max_FLOAT3", CompValue::vector([1.0; 3]));
                    let tmin = self.inp(ni, "To_Min_FLOAT3", CompValue::vector([0.0; 3]));
                    let tmax = self.inp(ni, "To_Max_FLOAT3", CompValue::vector([1.0; 3]));
                    let steps = self.inp(ni, "Steps_FLOAT3", CompValue::vector([4.0; 3]));
                    let r = eval_map_range(&v, &fmin, &fmax, &tmin, &tmax, &steps, interp, clamp, true);
                    Self::fill_outputs(node, &[("Vector", r)], None)
                } else {
                    let v = self.inp(ni, "Value", CompValue::scalar(0.0));
                    let fmin = self.inp(ni, "From Min", CompValue::scalar(0.0));
                    let fmax = self.inp(ni, "From Max", CompValue::scalar(1.0));
                    let tmin = self.inp(ni, "To Min", CompValue::scalar(0.0));
                    let tmax = self.inp(ni, "To Max", CompValue::scalar(1.0));
                    let steps = self.inp(ni, "Steps", CompValue::scalar(4.0));
                    let r = eval_map_range(&v, &fmin, &fmax, &tmin, &tmax, &steps, interp, clamp, false);
                    Self::fill_outputs(node, &[("Result", r.clone()), ("Value", r)], None)
                }
            }
            "ShaderNodeClamp" => {
                let range_mode = matches!(node.data, NodeData::Clamp { range_mode: true });
                let v = self.inp(ni, "Value", CompValue::scalar(0.0));
                let mn = self.inp(ni, "Min", CompValue::scalar(0.0));
                let mx = self.inp(ni, "Max", CompValue::scalar(1.0));
                vec![eval_clamp(&v, &mn, &mx, range_mode)]
            }
            "CompositorNodeSwitch" => {
                let cond = if self.has_inp(ni, "Switch") {
                    self.inp(ni, "Switch", CompValue::scalar(0.0))
                } else {
                    CompValue::scalar(if node.custom1 != 0 { 1.0 } else { 0.0 })
                };
                if cond.is_single() {
                    // Lazy evaluation: only evaluate the chosen branch.
                    let key = if cond.as_bool() { "On" } else { "Off" };
                    vec![self.inp(ni, key, CompValue::color([0.0; 4]))]
                } else {
                    let off = self.inp(ni, "Off", CompValue::color([0.0; 4]));
                    let on = self.inp(ni, "On", CompValue::color([0.0; 4]));
                    vec![eval_switch(&cond, &off, &on)]
                }
            }
            "CompositorNodeLevels" => {
                let img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let ch = if self.has_inp(ni, "Channel") {
                    self.inp(ni, "Channel", CompValue::scalar(1.0)).as_i32()
                } else {
                    node.custom1
                };
                let [mean, std, mn, mx] = eval_levels(&img, ch);
                Self::fill_outputs(
                    node,
                    &[
                        ("Mean", mean),
                        ("Standard Deviation", std),
                        ("Minimum", mn),
                        ("Maximum", mx),
                    ],
                    None,
                )
            }
            "CompositorNodeNormalize" => {
                let v = self.inp(ni, "Value", CompValue::scalar(0.0));
                vec![eval_normalize(&v)]
            }
            "ShaderNodeSeparateXYZ" => {
                let v = self.inp(ni, "Vector", CompValue::vector([0.0; 3]));
                eval_separate_xyz(&v).to_vec()
            }
            "ShaderNodeCombineXYZ" => {
                let x = self.inp(ni, "X", CompValue::scalar(0.0));
                let y = self.inp(ni, "Y", CompValue::scalar(0.0));
                let z = self.inp(ni, "Z", CompValue::scalar(0.0));
                vec![eval_combine_xyz(&x, &y, &z)]
            }
            "CompositorNodeZcombine" => {
                let a = self.inp_idx(ni, 0, CompValue::color([0.0; 4]));
                let za = self.inp_idx(ni, 1, CompValue::scalar(1.0));
                let b = self.inp_idx(ni, 2, CompValue::color([0.0; 4]));
                let zb = self.inp_idx(ni, 3, CompValue::scalar(1.0));
                let ua = self.inp(ni, "Use Alpha", CompValue::scalar(0.0)).as_bool();
                let (c, d) = eval_z_combine(&a, &za, &b, &zb, ua);
                vec![c, d]
            }
            "CompositorNodeSplit" => {
                let pos = self.inp(ni, "Position", CompValue::vector([0.5, 0.5, 0.0])).as_single();
                let rot = self.inp(ni, "Rotation", CompValue::scalar(0.0)).as_f32();
                let a = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                let b = self.inp(ni, "Image_001", CompValue::color([0.0; 4]));
                vec![eval_split(&a, &b, [pos[0], pos[1]], rot, dims)]
            }
            "CompositorNodeRelativeToPixel" => {
                let (is_vec, ref_dim) = match node.data {
                    NodeData::RelativeToPixel { is_vector, ref_dim } => (is_vector, ref_dim),
                    _ => (false, 0),
                };
                let ref_img = self.inp(ni, "Image", CompValue::color([0.0; 4]));
                if is_vec {
                    let v = self.inp(ni, "Vector Value", CompValue::vector([0.0; 3]));
                    let r = eval_relative_to_pixel(&v, &ref_img, ref_dim, true, dims);
                    Self::fill_outputs(node, &[("Vector Value", r)], None)
                } else {
                    let v = self.inp(ni, "Float Value", CompValue::scalar(0.0));
                    let r = eval_relative_to_pixel(&v, &ref_img, ref_dim, false, dims);
                    Self::fill_outputs(node, &[("Float Value", r)], None)
                }
            }
            _ => {
                self.warn(format!(
                    "Unsupported compositor node '{}' ({}); passing through first input",
                    node.name, node.idname
                ));
                self.eval_muted(ni)
            }
        }
    }

    fn read_sampling(&mut self, ni: usize) -> (Interpolation, ExtensionMode, ExtensionMode) {
        let interp = if self.has_inp(ni, "Interpolation") {
            Interpolation::from_i32(self.inp(ni, "Interpolation", CompValue::scalar(1.0)).as_i32())
        } else {
            Interpolation::Bilinear
        };
        let ex = if self.has_inp(ni, "Extension X") {
            ExtensionMode::from_i32(self.inp(ni, "Extension X", CompValue::scalar(0.0)).as_i32())
        } else {
            ExtensionMode::Clip
        };
        let ey = if self.has_inp(ni, "Extension Y") {
            ExtensionMode::from_i32(self.inp(ni, "Extension Y", CompValue::scalar(0.0)).as_i32())
        } else {
            ExtensionMode::Clip
        };
        (interp, ex, ey)
    }

    fn eval_group(&mut self, ni: usize) -> Vec<CompValue> {
        let node = &self.tree().nodes[ni];
        let NodeData::Group { tree_index } = node.data else {
            self.warn(format!(
                "Compositor group node '{}' has no bound node tree",
                node.name
            ));
            return self.eval_muted(ni);
        };
        if !self.active_trees.insert(tree_index) {
            self.warn(format!(
                "Recursive compositor node group '{}' detected; skipping",
                node.name
            ));
            return self.eval_muted(ni);
        }
        let mut bindings = HashMap::new();
        for (ii, inp) in node.inputs.iter().enumerate() {
            if inp.identifier == "__extend__" {
                continue;
            }
            let val = self.eval_input(ni, ii);
            bindings.insert(inp.identifier.clone(), val.clone());
            bindings.entry(inp.name.clone()).or_insert(val);
        }
        let sub_tree = &self.graph.trees[tree_index];
        let out_node_idx = sub_tree
            .nodes
            .iter()
            .enumerate()
            .find(|(_, n)| !n.muted && n.idname == "NodeGroupOutput" && n.is_active_output)
            .or_else(|| {
                sub_tree
                    .nodes
                    .iter()
                    .enumerate()
                    .find(|(_, n)| !n.muted && n.idname == "NodeGroupOutput")
            })
            .map(|(i, _)| i);

        let mut sub_eval = TreeEval {
            graph: self.graph,
            tree_idx: tree_index,
            ctx: self.ctx,
            passes: self.passes,
            group_inputs: &bindings,
            cache: HashMap::new(),
            visiting: HashSet::new(),
            active_trees: self.active_trees,
            warnings: self.warnings,
            file_outputs: self.file_outputs,
        };
        let mut outs = Vec::with_capacity(node.outputs.len());
        if let Some(oni) = out_node_idx {
            let out_node = &sub_tree.nodes[oni];
            for o in &node.outputs {
                if let Some(ii) = out_node
                    .find_input(&o.identifier)
                    .or_else(|| out_node.find_input(&o.name))
                {
                    outs.push(sub_eval.eval_input(oni, ii));
                } else {
                    outs.push(CompValue::Single(o.default));
                }
            }
        } else {
            for o in &node.outputs {
                outs.push(CompValue::Single(o.default));
            }
        }
        // Also execute any File Output nodes inside the group.
        let file_outs: Vec<usize> = sub_tree
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| !n.muted && n.idname == "CompositorNodeOutputFile")
            .map(|(i, _)| i)
            .collect();
        for fi in file_outs {
            sub_eval.eval_file_output(fi);
        }
        self.active_trees.remove(&tree_index);
        outs
    }

    fn eval_render_layers(&mut self, ni: usize) -> Vec<CompValue> {
        let node = &self.tree().nodes[ni];
        let mut outs = Vec::with_capacity(node.outputs.len());
        for o in &node.outputs {
            let val = match o.name.as_str() {
                "Image" | "Combined" => match &self.passes.combined {
                    Some(c) => CompValue::Image(Arc::clone(c)),
                    None => CompValue::color([0.0, 0.0, 0.0, 0.0]),
                },
                "Alpha" => {
                    if let Some(a) = self.passes.get("Alpha") {
                        CompValue::Image(Arc::clone(a))
                    } else if let Some(c) = &self.passes.combined {
                        map1(&CompValue::Image(Arc::clone(c)), |p| {
                            [p[3], p[3], p[3], 1.0]
                        })
                    } else {
                        CompValue::scalar(0.0)
                    }
                }
                name => {
                    if let Some(p) = self.passes.get(name) {
                        CompValue::Image(Arc::clone(p))
                    } else {
                        // Only warn if this socket is actually linked somewhere.
                        let oi = outs.len();
                        let linked = self.tree().nodes.iter().any(|n| {
                            n.inputs.iter().any(|i| {
                                i.link.is_some_and(|l| l.node == ni && l.output == oi)
                            })
                        });
                        if linked {
                            self.warn(format!(
                                "Compositor Render Layers pass '{name}' is not available; defaulting to zero"
                            ));
                        }
                        if o.kind == SocketKind::Float {
                            CompValue::scalar(0.0)
                        } else {
                            CompValue::color([0.0, 0.0, 0.0, 0.0])
                        }
                    }
                }
            };
            outs.push(val);
        }
        outs
    }

    fn eval_image_node(&mut self, ni: usize) -> Vec<CompValue> {
        let node = &self.tree().nodes[ni];
        let NodeData::Image(spec) = &node.data else {
            return node
                .outputs
                .iter()
                .map(|o| CompValue::Single(o.default))
                .collect();
        };
        let bytes = if let Some(ref packed) = spec.packed {
            Some(packed.as_ref().clone())
        } else if !spec.filepath.is_empty() {
            let path = resolve_blender_path(&spec.filepath, self.blend_dir());
            match std::fs::read(&path) {
                Ok(b) => Some(b),
                Err(e) => {
                    self.warn(format!(
                        "Compositor Image node '{}' could not read '{}': {e}",
                        node.name,
                        path.display()
                    ));
                    None
                }
            }
        } else {
            None
        };
        let Some(bytes) = bytes else {
            return Self::fill_outputs(
                node,
                &[
                    ("Image", CompValue::color([0.0; 4])),
                    ("Alpha", CompValue::scalar(0.0)),
                ],
                None,
            );
        };
        match decode_image_bytes(&bytes, &spec.colorspace, spec.alpha_mode) {
            Ok(img) => {
                let cv = CompValue::image(img);
                let alpha = map1(&cv, |p| [p[3], p[3], p[3], 1.0]);
                Self::fill_outputs(node, &[("Image", cv), ("Alpha", alpha)], None)
            }
            Err(e) => {
                self.warn(format!(
                    "Compositor Image node '{}' could not decode '{}': {e}",
                    node.name, spec.name
                ));
                Self::fill_outputs(
                    node,
                    &[
                        ("Image", CompValue::color([0.0; 4])),
                        ("Alpha", CompValue::scalar(0.0)),
                    ],
                    None,
                )
            }
        }
    }
}