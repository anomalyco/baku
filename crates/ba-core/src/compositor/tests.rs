use super::*;
use crate::compositor::color::*;
use crate::compositor::filter::*;
use crate::compositor::matte::*;
use crate::compositor::transform::*;
use crate::dom::NativeEngine;
use glam::Vec2;

fn make_gradient(w: usize, h: usize) -> FloatImage {
    let mut img = FloatImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let u = x as f32 / (w - 1).max(1) as f32;
            let v = y as f32 / (h - 1).max(1) as f32;
            img.pixels[y * w + x] = [u, v, (u + v) * 0.5, 1.0];
        }
    }
    img
}

fn close(a: f32, b: f32, eps: f32, label: &str) {
    assert!(
        (a - b).abs() <= eps,
        "{label}: expected {b}, got {a} (diff {})",
        (a - b).abs()
    );
}

fn psnr_rgba(a: &FloatImage, b: &FloatImage, peak: f64) -> (f64, f32) {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let mut mse = 0.0f64;
    let mut max_err = 0.0f32;
    let n = (a.pixels.len() * 4) as f64;
    for (pa, pb) in a.pixels.iter().zip(b.pixels.iter()) {
        for c in 0..4 {
            let d = pa[c] - pb[c];
            max_err = max_err.max(d.abs());
            mse += (d as f64) * (d as f64);
        }
    }
    mse /= n;
    if mse <= 1e-20 {
        (f64::INFINITY, max_err)
    } else {
        (10.0 * (peak * peak / mse).log10(), max_err)
    }
}

fn inp(id: &str, kind: SocketKind, default: [f32; 4], link: Option<(usize, usize)>) -> InputSocket {
    InputSocket {
        identifier: id.to_owned(),
        name: id.to_owned(),
        kind,
        default,
        link: link.map(|(node, output)| LinkSource { node, output }),
    }
}

fn out(id: &str, kind: SocketKind, default: [f32; 4]) -> OutputSocket {
    OutputSocket {
        identifier: id.to_owned(),
        name: id.to_owned(),
        kind,
        default,
    }
}

fn node(
    name: &str,
    idname: &str,
    inputs: Vec<InputSocket>,
    outputs: Vec<OutputSocket>,
    data: NodeData,
) -> CompNode {
    CompNode {
        name: name.to_owned(),
        idname: idname.to_owned(),
        muted: false,
        is_active_output: false,
        custom1: 0,
        custom2: 0,
        custom3: 0.0,
        custom4: 0.0,
        inputs,
        outputs,
        data,
    }
}

#[test]
fn default_scene_has_no_active_compositor() {
    let eng = NativeEngine::new().expect("default engine");
    assert!(!eng.has_active_compositor());
    assert!(eng.scene_compositor().is_none());
}

#[test]
fn all_blend_modes_and_clamp_and_alpha() {
    let a = [0.25, 0.6, 0.8, 0.9];
    let b = [0.75, 0.2, 0.5, 0.5];
    for code in 0..=19 {
        let mode = BlendMode::from_i32(code);
        let r = blend_rgba(mode, a, b, 0.5);
        assert!(r.iter().all(|v| v.is_finite()), "mode {mode:?} non-finite: {r:?}");
    }
    let add = blend_rgba(BlendMode::Add, a, b, 1.0);
    close(add[0], 1.0, 1e-6, "add r");
    close(add[1], 0.8, 1e-6, "add g");
    let mul = blend_rgba(BlendMode::Multiply, a, b, 1.0);
    close(mul[0], 0.1875, 1e-6, "mul r");
    let scr = blend_rgba(BlendMode::Screen, a, b, 1.0);
    close(scr[0], 1.0 - 0.75 * 0.25, 1e-6, "screen r");
    let clamped = eval_mix_color(
        &CompValue::scalar(1.0),
        &CompValue::color([0.8, 0.8, 0.8, 1.0]),
        &CompValue::color([0.8, 0.8, 0.8, 0.5]),
        BlendMode::Add,
        true,
        true,
        true,
        true,
    )
    .as_single();
    close(clamped[0], 1.0, 1e-6, "clamped add");
    let unclamped = eval_mix_color(
        &CompValue::scalar(1.0),
        &CompValue::color([0.8, 0.8, 0.8, 1.0]),
        &CompValue::color([0.8, 0.8, 0.8, 0.5]),
        BlendMode::Add,
        true,
        true,
        false,
        true,
    )
    .as_single();
    close(unclamped[0], 1.2, 1e-6, "use_alpha add");
}

#[test]
fn alpha_over_premul_straight_disjoint_conjoint() {
    let bg = CompValue::color([0.2, 0.4, 0.6, 1.0]);
    let fg = CompValue::color([0.8, 0.2, 0.0, 0.5]);
    let fac = CompValue::scalar(1.0);
    let premul = eval_alpha_over(&bg, &fg, &fac, 0, false).as_single();
    close(premul[0], 0.8 + 0.2 * 0.5, 1e-6, "premul r");
    let straight = eval_alpha_over(&bg, &fg, &fac, 0, true).as_single();
    close(straight[0], 0.4 + 0.2 * 0.5, 1e-6, "straight r");
    let bg_half = CompValue::color([0.1, 0.1, 0.1, 0.25]);
    let disj = eval_alpha_over(&bg_half, &fg, &fac, 1, true).as_single();
    close(disj[3], 0.75, 1e-6, "disjoint a");
    let conj = eval_alpha_over(&bg_half, &fg, &fac, 2, true).as_single();
    close(conj[0], 0.4, 1e-6, "conjoint r");
}

#[test]
fn color_nodes_math_and_roundtrips() {
    let c = CompValue::color([0.3, 0.5, 0.7, 0.8]);
    // Exposure +1 doubles RGB, preserves A.
    let e = eval_exposure(&c, &CompValue::scalar(1.0)).as_single();
    close(e[0], 0.6, 1e-6, "exp r");
    close(e[3], 0.8, 1e-6, "exp a");
    // Gamma 2.0 squares RGB.
    let g = eval_gamma(&c, &CompValue::scalar(2.0)).as_single();
    close(g[1], 0.25, 1e-6, "gamma g");
    // Invert color only.
    let inv = eval_invert(&c, &CompValue::scalar(1.0), true, false).as_single();
    close(inv[0], 0.7, 1e-6, "inv r");
    close(inv[3], 0.8, 1e-6, "inv a");
    // Posterize 4 steps.
    let pos = eval_posterize(&c, &CompValue::scalar(4.0)).as_single();
    close(pos[0], 0.25, 1e-6, "posterize r");
    // Separate/Combine round-trips for RGB, HSV, HSL, YCbCr (JFIF), YUV.
    for (mode, ycc, eps) in [(0, 0, 1e-6), (1, 0, 1e-5), (2, 0, 1e-5), (3, 2, 1e-3), (4, 0, 2e-3)] {
        let [c0, c1, c2, ca] = eval_separate_color(&c, mode, ycc);
        let rt = eval_combine_color(&c0, &c1, &c2, &ca, mode, ycc).as_single();
        for (ch, &v) in rt.iter().enumerate() {
            close(v, c.as_single()[ch], eps, &format!("sep/comb mode {mode} ch {ch}"));
        }
    }
    // Convert Color Space round-trips.
    for space in ["sRGB", "Linear Rec.2020", "ACEScg", "ACES2065-1", "Display P3", "Linear CIE-XYZ D65"] {
        let to = eval_convert_color_space(&c, "Linear Rec.709", space);
        let back = eval_convert_color_space(&to, space, "Linear Rec.709").as_single();
        for (ch, &v) in back.iter().enumerate().take(3) {
            close(v, c.as_single()[ch], 1e-4, &format!("cs {space} ch {ch}"));
        }
    }
    // Color Balance LGG identity and CDL.
    let lgg = eval_color_balance_lgg(
        &c,
        &CompValue::scalar(1.0),
        &CompValue::scalar(0.0),
        &CompValue::color([1.0; 4]),
        &CompValue::scalar(1.0),
        &CompValue::color([1.0; 4]),
        &CompValue::scalar(1.0),
        &CompValue::color([1.0; 4]),
    )
    .as_single();
    close(lgg[0], 0.3, 1e-6, "lgg id");
    let cdl = eval_color_balance_cdl(
        &c,
        &CompValue::scalar(1.0),
        &CompValue::scalar(0.1),
        &CompValue::color([0.0, 0.0, 0.0, 1.0]),
        &CompValue::scalar(2.0),
        &CompValue::color([1.0; 4]),
        &CompValue::scalar(1.0),
        &CompValue::color([1.0; 4]),
    )
    .as_single();
    close(cdl[0], 0.16, 1e-6, "cdl r");
    // RGB Curves with midpoint boost.
    let mut cm = BakedCurveMapping::default();
    cm.channels[3] = BakedCurve::bake(
        &[(Vec2::new(0.0, 0.0), 0), (Vec2::new(0.5, 0.75), 0), (Vec2::new(1.0, 1.0), 0)],
        [0.0, 1.0],
        true,
    )
    .unwrap();
    let curved = eval_rgb_curves(
        &CompValue::color([0.5, 0.5, 0.5, 1.0]),
        &CompValue::scalar(1.0),
        &CompValue::color([0.0, 0.0, 0.0, 1.0]),
        &CompValue::color([1.0; 4]),
        &cm,
    )
    .as_single();
    close(curved[0], 0.75, 2e-3, "curve mid");
    // Tone map Simple & Photoreceptor.
    let hdr = CompValue::image(FloatImage::filled(8, 8, [4.0, 2.0, 1.0, 1.0]));
    let tm_s = eval_tone_map(
        &hdr,
        ToneMapParams {
            kind: 0,
            key: 0.18,
            balance: 1.0,
            gamma: 1.0,
            intensity: 0.0,
            contrast: 0.0,
            light_adaptation: 1.0,
            chromatic_adaptation: 0.0,
        },
    );
    assert!(tm_s.as_single()[0] < 1.0 && tm_s.as_single()[0] > 0.0);
    let tm_p = eval_tone_map(
        &hdr,
        ToneMapParams {
            kind: 1,
            key: 0.18,
            balance: 1.0,
            gamma: 1.0,
            intensity: 0.0,
            contrast: 0.0,
            light_adaptation: 0.5,
            chromatic_adaptation: 0.5,
        },
    );
    assert!(tm_p.as_single()[0] < 1.0 && tm_p.as_single()[0] > 0.0);
}

#[test]
fn cryptomatte_murmurhash3_and_multi_rank_decode() {
    // Known MurmurHash3_x86_32 (seed 0) vectors.
    assert_eq!(murmur_hash3_32(b"", 0), 0);
    assert_eq!(murmur_hash3_32(b"hello", 0), 0x248b_fa47);
    // Exponent clamping prevents NaN/Inf/subnormal.
    let f_hi = cryptomatte_hash_to_float(0x7fff_ffff);
    assert!(f_hi.is_finite() && f_hi.is_normal());
    let f_lo = cryptomatte_hash_to_float(0x0000_0001);
    assert!(f_lo.is_finite() && f_lo.is_normal());

    let cube_id = cryptomatte_name_to_float("Cube");
    let sphere_id = cryptomatte_name_to_float("Sphere");
    let other_id = cryptomatte_name_to_float("Plane");
    let mut c00 = FloatImage::new(2, 1);
    let mut c01 = FloatImage::new(2, 1);
    // Pixel 0: Cube 0.6 + Plane 0.4 in rank 0, Sphere 0.2 in rank 1 -> total 0.8 for "Cube, Sphere".
    c00.pixels[0] = [cube_id, 0.6, other_id, 0.4];
    c01.pixels[0] = [sphere_id, 0.2, 0.0, 0.0];
    // Pixel 1: Plane 1.0 -> 0.0.
    c00.pixels[1] = [other_id, 1.0, 0.0, 0.0];
    let img = CompValue::image(FloatImage::filled(2, 1, [1.0, 0.5, 0.25, 1.0]));
    let targets = parse_cryptomatte_matte_id("Cube, Sphere");
    let (oi, om, _op) = eval_cryptomatte(&img, &[&c00, &c01], &targets, (2, 1));
    let m = om.to_image(2, 1);
    let o = oi.to_image(2, 1);
    close(m.pixels[0][0], 0.8, 1e-6, "crypto matte px0");
    close(m.pixels[1][0], 0.0, 1e-6, "crypto matte px1");
    close(o.pixels[0][0], 0.8, 1e-6, "crypto img px0 r");
    close(o.pixels[0][1], 0.4, 1e-6, "crypto img px0 g");
}

#[test]
fn filters_glare_defocus_dilate_and_denoise() {
    // Non-square image catches transpose stride bugs.
    let mut src = FloatImage::new(48, 32);
    src.pixels[16 * 48 + 24] = [20.0, 10.0, 5.0, 1.0];
    let cv = CompValue::image(src.clone());

    for kind in [
        BlurType::Box,
        BlurType::Tent,
        BlurType::Quad,
        BlurType::Cubic,
        BlurType::Catrom,
        BlurType::Gauss,
        BlurType::Mitch,
        BlurType::FastGauss,
    ] {
        let b = blur_image(&src, 12.0, 12.0, kind, false, true);
        assert_eq!((b.width, b.height), (48, 32));
        assert!(b.pixels.iter().all(|p| p.iter().all(|v| v.is_finite())));
        assert!(b.get(24, 16)[0] < 20.0 && b.get(26, 16)[0] > 0.0, "blur {kind:?}");
    }
    // Constant image is preserved by FastGauss Deriche IIR.
    let flat = FloatImage::filled(64, 48, [0.42, 0.42, 0.42, 1.0]);
    let flat_b = blur_image(&flat, 18.0, 18.0, BlurType::FastGauss, false, true);
    close(flat_b.get(32, 24)[0], 0.42, 1e-3, "deriche dc gain");

    // All 5 glare kinds on non-square image.
    for (kind, diag) in [
        (GlareKind::Bloom, false),
        (GlareKind::FogGlow, false),
        (GlareKind::Streaks, false),
        (GlareKind::Ghosts, false),
        (GlareKind::SimpleStar, false),
        (GlareKind::SimpleStar, true),
    ] {
        let p = GlareParams {
            kind,
            quality: 0,
            threshold: 1.0,
            strength: 1.0,
            size: 0.5,
            diagonal: diag,
            ..Default::default()
        };
        let (comb, glare, hl) = eval_glare(&cv, &p);
        assert_eq!(comb.dims(), Some((48, 32)));
        assert_eq!(glare.dims(), Some((48, 32)));
        assert_eq!(hl.dims(), Some((48, 32)));
        let ci = comb.to_image(48, 32);
        assert!(ci.pixels.iter().all(|px| px.iter().all(|v| v.is_finite())));
    }

    // Defocus scale & Z-buffer.
    let df = eval_defocus(
        &cv,
        &CompValue::scalar(4.0),
        &DefocusParams {
            bokeh_type: 0,
            rotation: 0.0,
            f_stop: 2.8,
            max_blur: 8.0,
            use_zbuffer: false,
            z_scale: 1.0,
        },
        &CameraParams::default(),
    )
    .to_image(48, 32);
    assert!(df.get(24, 16)[0] < 20.0 && df.get(26, 16)[0] > 0.0);

    // Denoise pass-through when already denoised.
    let dn_pass = eval_denoise(&cv, &CompValue::color([0.0; 4]), &CompValue::vector([0.0; 3]), true)
        .to_image(48, 32);
    assert_eq!(dn_pass, src);

    // Dilate/Erode all 4 modes.
    let mut mask = FloatImage::new(16, 16);
    mask.pixels[8 * 16 + 8] = [1.0, 1.0, 1.0, 1.0];
    let mv = CompValue::image(mask);
    for mode in 0..=3 {
        let d = eval_dilate_erode(&mv, 3, mode, 1.0, 0).to_image(16, 16);
        assert!(d.get(9, 8)[0] > 0.0, "dilate mode {mode}");
    }

    // 3x3 Filter all 8 modes.
    let grad = CompValue::image(make_gradient(16, 16));
    for ft in 0..=7 {
        let r = eval_filter(&grad, &CompValue::scalar(1.0), ft).to_image(16, 16);
        assert!(r.pixels.iter().all(|p| p.iter().all(|v| v.is_finite())));
    }

    // Lens distortion, bilateral, directional, pixelate.
    assert_eq!(eval_lens_distortion(&grad, false, 0.2, 0.1, true).dims(), Some((16, 16)));
    assert_eq!(eval_lens_distortion(&grad, true, 0.0, 0.2, false).dims(), Some((16, 16)));
    assert_eq!(eval_bilateral_blur(&grad, &grad, 2, 0.2).dims(), Some((16, 16)));
    assert_eq!(eval_directional_blur(&grad, 4, [0.5, 0.5], 0.1, 0.05, 0.02, 0.0).dims(), Some((16, 16)));
    assert_eq!(eval_pixelate(&grad, 4).dims(), Some((16, 16)));
}

#[test]
fn nested_group_muted_unknown_warning_and_file_output() {
    let dir = tempfile::tempdir().unwrap();
    // Subtree: GroupInput -> Exposure(+1) -> GroupOutput
    let sub = NodeTreeIr {
        name: "SubGrade".into(),
        nodes: vec![
            node(
                "In",
                "NodeGroupInput",
                vec![],
                vec![out("Image", SocketKind::Color, [0.0; 4])],
                NodeData::None,
            ),
            node(
                "Exp",
                "CompositorNodeExposure",
                vec![
                    inp("Image", SocketKind::Color, [0.0; 4], Some((0, 0))),
                    inp("Exposure", SocketKind::Float, [1.0, 1.0, 1.0, 1.0], None),
                ],
                vec![out("Image", SocketKind::Color, [0.0; 4])],
                NodeData::None,
            ),
            node(
                "Out",
                "NodeGroupOutput",
                vec![inp("Image", SocketKind::Color, [0.0; 4], Some((1, 0)))],
                vec![],
                NodeData::None,
            ),
        ],
    };
    // Root: RLayers -> Group(SubGrade) -> Muted Invert -> ExoticUnknown -> GroupOutput + FileOutput
    let mut muted_inv = node(
        "MutedInv",
        "CompositorNodeInvert",
        vec![inp("Color", SocketKind::Color, [0.0; 4], Some((1, 0)))],
        vec![out("Color", SocketKind::Color, [0.0; 4])],
        NodeData::None,
    );
    muted_inv.muted = true;
    let fo_spec = FileOutputSpec {
        directory: dir.path().to_string_lossy().into_owned(),
        file_name: "shot_".into(),
        format: FileOutputFormat::OpenExr,
        color_depth: 32,
        color_mode: 32,
        save_as_render: true,
        use_file_extension: true,
        items: vec![
            FileOutputItemSpec {
                socket_identifier: "Item_0".into(),
                name: "beauty".into(),
                socket_kind: SocketKind::Color,
                format: FileOutputFormat::OpenExr,
                color_depth: 32,
                color_mode: 32,
                save_as_render: true,
            },
            FileOutputItemSpec {
                socket_identifier: "Item_1".into(),
                name: "preview".into(),
                socket_kind: SocketKind::Color,
                format: FileOutputFormat::Png,
                color_depth: 8,
                color_mode: 32,
                save_as_render: true,
            },
        ],
    };
    let root = NodeTreeIr {
        name: "Root".into(),
        nodes: vec![
            node(
                "RL",
                "CompositorNodeRLayers",
                vec![],
                vec![
                    out("Image", SocketKind::Color, [0.0; 4]),
                    out("Depth", SocketKind::Float, [0.0; 4]),
                ],
                NodeData::RenderLayers {
                    layer_name: "ViewLayer".into(),
                },
            ),
            node(
                "Grp",
                "CompositorNodeGroup",
                vec![inp("Image", SocketKind::Color, [0.0; 4], Some((0, 0)))],
                vec![out("Image", SocketKind::Color, [0.0; 4])],
                NodeData::Group { tree_index: 1 },
            ),
            muted_inv,
            node(
                "Exotic",
                "CompositorNodeFutureExotic",
                vec![inp("Image", SocketKind::Color, [0.0; 4], Some((2, 0)))],
                vec![out("Image", SocketKind::Color, [0.0; 4])],
                NodeData::None,
            ),
            node(
                "Out",
                "NodeGroupOutput",
                vec![inp("Image", SocketKind::Color, [0.0; 4], Some((3, 0)))],
                vec![],
                NodeData::None,
            ),
            node(
                "FO",
                "CompositorNodeOutputFile",
                vec![
                    inp("Item_0", SocketKind::Color, [0.0; 4], Some((3, 0))),
                    inp("Item_1", SocketKind::Color, [0.0; 4], Some((3, 0))),
                ],
                vec![],
                NodeData::FileOutput(fo_spec),
            ),
        ],
    };
    let graph = CompositorGraph {
        roots: vec![0],
        trees: vec![root, sub],
        camera: CameraParams::default(),
        blend_dir: None,
        blend_name: "test".into(),
        fps: 24.0,
    };
    // Depth is unlinked, so it must NOT be requested.
    assert!(!graph.required_passes().depth);

    let passes = RenderPasses::new(FloatImage::filled(8, 8, [0.25, 0.1, 0.05, 1.0]));
    let res = graph.evaluate(&EvalContext {
        width: 8,
        height: 8,
        frame: 1,
        passes: &passes,
        already_denoised: false,
        blend_dir: None,
        camera: None,
    });
    let comp = res.composite.expect("composite");
    close(comp.get(0, 0)[0], 0.5, 1e-6, "group exp r");
    assert!(
        res.warnings.iter().any(|w| w.contains("CompositorNodeFutureExotic")),
        "expected warning for exotic node, got {:?}",
        res.warnings
    );
    let written = write_file_outputs_basic(&res.file_outputs).expect("write file outputs");
    assert_eq!(written.len(), 2);
    assert!(dir.path().join("shot_beauty.exr").is_file());
    assert!(dir.path().join("shot_preview.png").is_file());
}

#[test]
fn transforms_masks_math_and_levels() {
    let grad = CompValue::image(make_gradient(16, 16));
    let flipped = eval_flip(&grad, true, true).to_image(16, 16);
    close(flipped.get(0, 0)[0], 1.0, 1e-6, "flip x");
    close(flipped.get(0, 0)[1], 1.0, 1e-6, "flip y");
    let tr = eval_transform(
        &grad,
        2.0,
        0.0,
        0.0,
        1.0,
        1.0,
        Interpolation::Nearest,
        ExtensionMode::Clip,
        ExtensionMode::Clip,
        None,
    )
    .to_image(16, 16);
    close(tr.get(0, 0)[3], 0.0, 1e-6, "translate clipped");
    close(tr.get(2, 0)[0], 0.0, 1e-6, "translate shifted");

    let [mean, std, mn, mx] = eval_levels(&grad, 2);
    close(mean.as_f32(), 0.5, 1e-5, "levels mean");
    assert!(std.as_f32() > 0.2);
    close(mn.as_f32(), 0.0, 1e-6, "levels min");
    close(mx.as_f32(), 1.0, 1e-6, "levels max");

    let norm = eval_normalize(&eval_math(
        36,
        &grad,
        &CompValue::scalar(10.0),
        &CompValue::scalar(5.0),
        false,
    ))
    .to_image(16, 16);
    close(norm.get(0, 0)[0], 0.0, 1e-6, "norm min");
    close(norm.get(15, 0)[0], 1.0, 1e-6, "norm max");

    let bm = eval_shape_mask(
        false,
        0,
        &CompValue::scalar(0.0),
        &CompValue::scalar(1.0),
        [0.5, 0.5],
        [0.5, 0.5],
        0.0,
        (17, 17),
    )
    .to_image(17, 17);
    close(bm.get(8, 8)[0], 1.0, 1e-6, "box center");
    close(bm.get(0, 0)[0], 0.0, 1e-6, "box corner");
}

fn read_exr_rgba(path: &std::path::Path) -> FloatImage {
    use exr::prelude::{ReadChannels, ReadLayers};
    let img = exr::prelude::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .from_file(path)
        .unwrap_or_else(|e| panic!("read EXR {}: {e}", path.display()));
    let w = img.layer_data.size.x();
    let h = img.layer_data.size.y();
    let mut r = vec![0.0f32; w * h];
    let mut g = vec![0.0f32; w * h];
    let mut b = vec![0.0f32; w * h];
    let mut a = vec![1.0f32; w * h];
    for ch in &img.layer_data.channel_data.list {
        let name = ch.name.to_string();
        let short = name.rsplit('.').next().unwrap_or(&name);
        let vals: Vec<f32> = ch.sample_data.values_as_f32().collect();
        match short {
            "R" | "r" => r = vals,
            "G" | "g" => g = vals,
            "B" | "b" => b = vals,
            "A" | "a" => a = vals,
            "V" | "v" | "Y" | "y" => {
                r = vals.clone();
                g = vals.clone();
                b = vals;
            }
            _ => {}
        }
    }
    let pixels = (0..w * h).map(|i| [r[i], g[i], b[i], a[i]]).collect();
    FloatImage::from_pixels(w, h, pixels)
}

/// Live parity test against stock Blender 5.3 EXR outputs generated into
/// `BA_COMP_PARITY_DIR` (each `<case>.blend` paired with `<case>_ref.exr`).
#[test]
#[ignore = "run with BA_COMP_PARITY_DIR pointing at Blender 5.3 fixtures"]
fn blender_53_compositor_psnr_parity() {
    let dir = std::path::PathBuf::from(
        std::env::var("BA_COMP_PARITY_DIR").expect("set BA_COMP_PARITY_DIR"),
    );
    let mut cases: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| {
            let p = e.ok()?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("blend") {
                Some(p.file_stem()?.to_str()?.to_owned())
            } else {
                None
            }
        })
        .collect();
    cases.sort();
    assert!(!cases.is_empty(), "no .blend cases in {}", dir.display());

    let mut failures = Vec::new();
    for case in &cases {
        let blend_path = dir.join(format!("{case}.blend"));
        let ref_path = dir.join(format!("{case}_ref.exr"));
        let ref_img = read_exr_rgba(&ref_path);
        let eng = NativeEngine::open(&blend_path)
            .unwrap_or_else(|e| panic!("open {}: {e}", blend_path.display()));
        let graph = eng
            .scene_compositor()
            .unwrap_or_else(|| panic!("no compositor in {case}"));

        let mut passes = RenderPasses::default();
        let in_path = dir.join(format!("{case}_in.exr"));
        if in_path.is_file() {
            passes.combined = Some(std::sync::Arc::new(read_exr_rgba(&in_path)));
        }
        // Optional cryptomatte/depth sidecar EXRs.
        for suffix in ["Depth", "CryptoObject00", "CryptoObject01", "CryptoObject02"] {
            let sp = dir.join(format!("{case}_{suffix}.exr"));
            if sp.is_file() {
                passes.insert(suffix, read_exr_rgba(&sp));
            }
        }
        let res = graph.evaluate(&EvalContext {
            width: ref_img.width,
            height: ref_img.height,
            frame: 1,
            passes: &passes,
            already_denoised: false,
            blend_dir: Some(&dir),
            camera: None,
        });
        if !res.file_outputs.is_empty() {
            let written = write_file_outputs_basic(&res.file_outputs).expect("file outputs");
            println!("  [{case}] wrote {} file output(s): {:?}", written.len(), written);
        }
        let got = res
            .composite
            .unwrap_or_else(|| panic!("{case}: missing composite output"));
        let peak = ref_img
            .pixels
            .iter()
            .flat_map(|p| p.iter())
            .copied()
            .fold(1.0f32, |a, b| a.max(b.abs())) as f64;
        let (psnr, max_err) = psnr_rgba(&got, &ref_img, peak);
        println!(
            "PARITY {case:36} PSNR={psnr:8.2} dB  max_err={max_err:.6}  peak={peak:.3}  warnings={:?}",
            res.warnings
        );
        if psnr < 45.0 {
            failures.push(format!("{case}: {psnr:.2} dB (max_err={max_err:.6})"));
        }
    }
    assert!(
        failures.is_empty(),
        "Cases below 45 dB PSNR:\n{}",
        failures.join("\n")
    );
}

/// 1080p (1920x1080) full multi-node compositor graph latency benchmark.
#[test]
#[ignore = "run in --release for 1080p latency measurement"]
fn bench_1080p_multi_node_graph() {
    let (w, h) = (1920, 1080);
    let mut src = make_gradient(w, h);
    // Add bright HDR highlights for Glare Bloom.
    for y in 520..560 {
        for x in 940..980 {
            src.pixels[y * w + x] = [8.0, 5.0, 2.0, 1.0];
        }
    }
    let mut depth = vec![10.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            depth[y * w + x] = 8.0 + 4.0 * (x as f32 / w as f32);
        }
    }
    let mut cm = BakedCurveMapping::default();
    cm.channels[3] = BakedCurve::bake(
        &[
            (Vec2::new(0.0, 0.0), 0),
            (Vec2::new(0.25, 0.2), 0),
            (Vec2::new(0.75, 0.82), 0),
            (Vec2::new(1.0, 1.0), 0),
        ],
        [0.0, 1.0],
        true,
    )
    .unwrap();

    // Sub-group: Color Balance (LGG) -> RGB Curves
    let sub = NodeTreeIr {
        name: "Grade".into(),
        nodes: vec![
            node("In", "NodeGroupInput", vec![], vec![out("Image", SocketKind::Color, [0.0; 4])], NodeData::None),
            node(
                "CB",
                "CompositorNodeColorBalance",
                vec![
                    inp("Image", SocketKind::Color, [0.0; 4], Some((0, 0))),
                    inp("Fac", SocketKind::Float, [1.0; 4], None),
                    inp("Type", SocketKind::Menu, [0.0; 4], None),
                    inp("Base Lift", SocketKind::Float, [0.0; 4], None),
                    inp("Color Lift", SocketKind::Color, [0.98, 1.0, 1.02, 1.0], None),
                    inp("Base Gamma", SocketKind::Float, [1.0; 4], None),
                    inp("Color Gamma", SocketKind::Color, [1.02, 1.0, 0.98, 1.0], None),
                    inp("Base Gain", SocketKind::Float, [1.0; 4], None),
                    inp("Color Gain", SocketKind::Color, [1.05, 1.0, 0.95, 1.0], None),
                ],
                vec![out("Image", SocketKind::Color, [0.0; 4])],
                NodeData::None,
            ),
            node(
                "Curves",
                "CompositorNodeCurveRGB",
                vec![
                    inp("Image", SocketKind::Color, [0.0; 4], Some((1, 0))),
                    inp("Fac", SocketKind::Float, [1.0; 4], None),
                    inp("Black Level", SocketKind::Color, [0.0, 0.0, 0.0, 1.0], None),
                    inp("White Level", SocketKind::Color, [1.0; 4], None),
                ],
                vec![out("Image", SocketKind::Color, [0.0; 4])],
                NodeData::Curves(Box::new(cm)),
            ),
            node("Out", "NodeGroupOutput", vec![inp("Image", SocketKind::Color, [0.0; 4], Some((2, 0)))], vec![], NodeData::None),
        ],
    };

    // Root: RLayers -> Group(Grade) -> Glare(Bloom, Medium) -> Blur(FastGauss r=6) -> AlphaOver -> Defocus(max=4) -> Out
    let root = NodeTreeIr {
        name: "Comp".into(),
        nodes: vec![
            node(
                "RL",
                "CompositorNodeRLayers",
                vec![],
                vec![
                    out("Image", SocketKind::Color, [0.0; 4]),
                    out("Depth", SocketKind::Float, [0.0; 4]),
                ],
                NodeData::RenderLayers { layer_name: "ViewLayer".into() },
            ),
            node(
                "Grade",
                "CompositorNodeGroup",
                vec![inp("Image", SocketKind::Color, [0.0; 4], Some((0, 0)))],
                vec![out("Image", SocketKind::Color, [0.0; 4])],
                NodeData::Group { tree_index: 1 },
            ),
            node(
                "Glare",
                "CompositorNodeGlare",
                vec![
                    inp("Image", SocketKind::Color, [0.0; 4], Some((1, 0))),
                    inp("Type", SocketKind::Menu, [4.0; 4], None),
                    inp("Quality", SocketKind::Menu, [1.0; 4], None),
                    inp("Highlights Threshold", SocketKind::Float, [1.0; 4], None),
                    inp("Strength", SocketKind::Float, [0.5; 4], None),
                    inp("Size", SocketKind::Float, [0.5; 4], None),
                ],
                vec![out("Image", SocketKind::Color, [0.0; 4])],
                NodeData::None,
            ),
            node(
                "Blur",
                "CompositorNodeBlur",
                vec![
                    inp("Image", SocketKind::Color, [0.0; 4], Some((2, 0))),
                    inp("Size", SocketKind::Vector, [6.0, 6.0, 0.0, 0.0], None),
                    inp("Type", SocketKind::Menu, [7.0; 4], None),
                    inp("Extend Bounds", SocketKind::Bool, [0.0; 4], None),
                    inp("Separable", SocketKind::Bool, [1.0; 4], None),
                ],
                vec![out("Image", SocketKind::Color, [0.0; 4])],
                NodeData::None,
            ),
            node(
                "AO",
                "CompositorNodeAlphaOver",
                vec![
                    inp("Background", SocketKind::Color, [0.0; 4], Some((2, 0))),
                    inp("Foreground", SocketKind::Color, [0.0; 4], Some((3, 0))),
                    inp("Fac", SocketKind::Float, [0.25; 4], None),
                    inp("Type", SocketKind::Menu, [0.0; 4], None),
                    inp("Straight Alpha", SocketKind::Bool, [0.0; 4], None),
                ],
                vec![out("Image", SocketKind::Color, [0.0; 4])],
                NodeData::None,
            ),
            node(
                "Defocus",
                "CompositorNodeDefocus",
                vec![
                    inp("Image", SocketKind::Color, [0.0; 4], Some((4, 0))),
                    inp("Z", SocketKind::Float, [10.0; 4], Some((0, 1))),
                ],
                vec![out("Image", SocketKind::Color, [0.0; 4])],
                NodeData::Defocus {
                    params: DefocusParams {
                        bokeh_type: 0,
                        rotation: 0.0,
                        f_stop: 4.0,
                        max_blur: 4.0,
                        use_zbuffer: true,
                        z_scale: 1.0,
                    },
                    camera: None,
                },
            ),
            node(
                "Out",
                "NodeGroupOutput",
                vec![inp("Image", SocketKind::Color, [0.0; 4], Some((5, 0)))],
                vec![],
                NodeData::None,
            ),
        ],
    };
    let graph = CompositorGraph {
        roots: vec![0],
        trees: vec![root, sub],
        camera: CameraParams::default(),
        blend_dir: None,
        blend_name: "bench".into(),
        fps: 24.0,
    };
    let mut passes = RenderPasses::new(src);
    passes.insert("Depth", FloatImage::from_scalar(w, h, &depth));
    let ctx = EvalContext {
        width: w,
        height: h,
        frame: 1,
        passes: &passes,
        already_denoised: true,
        blend_dir: None,
        camera: None,
    };
    // Warmup
    let _ = graph.evaluate(&ctx);
    let mut times = Vec::new();
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        let res = graph.evaluate(&ctx);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(res.composite.is_some());
        times.push(ms);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "BENCH 1920x1080 multi-node (GradeGroup[ColorBalance+RGBCurves] + GlareBloom + FastGaussBlur + AlphaOver + Defocus): min={:.2} ms  median={:.2} ms  max={:.2} ms  all={:?}",
        times[0], times[2], times[4], times
    );
}