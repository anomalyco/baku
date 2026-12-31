//! Tests for `ShaderNodeScript` (OSL) parsing, native SVM lowering,
//! `BAOSL001` Cycles OSL runtime encoding, and end-to-end Cycles rendering.

use ba_data_abi::blend::material::{
    Node as BlenderNode, SOCK_FLOAT, SOCK_RGBA, SOCK_VECTOR, Socket, SocketValue,
};
use ba_core::blend_bridge::osl::{
    BAOSL_MAGIC, LowerPath, OslDefault, OslType, ScriptSource, lower_script_source, parse_osl,
    prune_and_compact,
};
use ba_data_abi::scene_graph::{
    MaterialGraph, Scene,
    shader::{Link, Node, Value},
};
use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

fn mk_socket(old: u64, name: &str, type_code: i32, default: SocketValue) -> Socket {
    Socket {
        old,
        name: name.to_owned(),
        identifier: name.to_owned(),
        idname: String::new(),
        type_code,
        flag: 0,
        in_out: 0,
        is_input: true,
        is_output: false,
        linked: false,
        default,
    }
}

fn mk_node(name: &str, inputs: Vec<Socket>, outputs: Vec<Socket>) -> BlenderNode {
    BlenderNode {
        old: 100,
        name: name.to_owned(),
        idname: "ShaderNodeScript".to_owned(),
        label: String::new(),
        node_type: 0,
        identifier: 1,
        flag: 0,
        location: [0.0; 2],
        width: 140.0,
        height: 100.0,
        custom1: 0,
        custom2: 0,
        custom3: 0.0,
        custom4: 0.0,
        id: 0,
        inputs,
        outputs,
        principled: None,
        noise: None,
        wave: None,
        image: None,
        color_ramp: None,
        bump: None,
        mix: None,
        mapping: None,
        tex_coord: None,
    }
}

fn encode_as_surface(
    src: &str,
    out_name: &str,
    is_closure: bool,
    force_osl: bool,
) -> (LowerPath, MaterialGraph, Option<Vec<u8>>) {
    let source = ScriptSource::Osl {
        name: "test.osl".into(),
        filepath: String::new(),
        source: src.into(),
        bytecode_hash: String::new(),
        bytecode: String::new(),
    };
    let node = mk_node("Script", Vec::new(), Vec::new());
    let mut graph = MaterialGraph {
        nodes: BTreeMap::new(),
        links: Vec::new(),
    };
    let mut next_id = 1u32;
    let lowered = lower_script_source(
        &source,
        &node,
        &HashSet::new(),
        &mut graph,
        &mut next_id,
        force_osl,
    )
    .expect("lower_script_source");
    let (out_id, out_key) = lowered.outputs[out_name];
    if is_closure {
        graph.links.push(Link {
            src: out_id,
            out: out_key,
            dst: 0,
            inlet: "surface",
        });
    } else {
        let em = next_id;
        graph.nodes.insert(
            em,
            Node {
                ty: "emission",
                params: BTreeMap::from([("strength", Value::F32(1.0))]),
            },
        );
        graph.links.push(Link {
            src: out_id,
            out: out_key,
            dst: em,
            inlet: "color",
        });
        graph.links.push(Link {
            src: em,
            out: "emission",
            dst: 0,
            inlet: "surface",
        });
    }
    prune_and_compact(&mut graph);
    graph
        .encode()
        .unwrap_or_else(|e| panic!("BSG1 encode failed for {out_name}: {e:?}"));
    (lowered.path, graph, lowered.asset.map(|(_, b)| b))
}

#[test]
fn parses_all_osl_parameter_types_defaults_and_metadata() {
    let src = r#"
        #include "stdosl.h"
        #define TWO 2.0
        /* block comment */
        float sq(float x) { return x * x; } // line comment

        shader demo [[ string help = "demo" ]] (
            float Scale = 1.5 [[ float min = 0.0, float max = 10.0 ]],
            int Octaves = 4,
            color Tint = color(0.8, 0.2, 0.1),
            point Pos = P,
            vector Dir = vector(0.0, 0.0, 1.0),
            normal Norm = N,
            string Mode = "ggx",
            output color Col = 0.0,
            output closure color BSDF = 0
        ) {
            Col = Tint * sq(Scale) * TWO;
            BSDF = Col * diffuse(Norm);
        }
    "#;
    let sh = parse_osl(src).expect("parse_osl");
    assert_eq!(sh.kind, "shader");
    assert_eq!(sh.name, "demo");
    assert_eq!(sh.params.len(), 9);
    assert_eq!(sh.params[0].ty, OslType::Float);
    assert_eq!(sh.params[0].default, OslDefault::Float(1.5));
    assert_eq!(sh.params[1].ty, OslType::Int);
    assert_eq!(sh.params[1].default, OslDefault::Int(4));
    assert_eq!(sh.params[2].ty, OslType::Color);
    assert_eq!(sh.params[2].default, OslDefault::Vec3([0.8, 0.2, 0.1]));
    assert_eq!(sh.params[3].ty, OslType::Point);
    assert_eq!(sh.params[3].default, OslDefault::Global("P".into()));
    assert_eq!(sh.params[4].ty, OslType::Vector);
    assert_eq!(sh.params[5].ty, OslType::Normal);
    assert_eq!(sh.params[5].default, OslDefault::Global("N".into()));
    assert_eq!(sh.params[6].ty, OslType::String);
    assert_eq!(sh.params[6].default, OslDefault::String("ggx".into()));
    assert!(sh.params[7].is_output && sh.params[7].ty == OslType::Color);
    assert!(sh.params[8].is_output && sh.params[8].ty == OslType::Closure);
}

#[test]
fn svm_lowers_procedural_osl_shaders_to_valid_bsg1() {
    // 1. Checker with if/else, floor, mod, P
    let checker = r#"
        shader checker(point Pos = P, float Scale = 4.0, output color Col = 0) {
            float m = mod(floor(Pos[0] * Scale) + floor(Pos[1] * Scale), 2.0);
            if (m > 0.5) { Col = color(1, 0, 0); } else { Col = color(0, 1, 0); }
        }
    "#;
    let (path, g, asset) = encode_as_surface(checker, "Col", false, false);
    assert_eq!(path, LowerPath::Svm);
    assert!(asset.is_none());
    assert!(g.nodes.values().any(|n| n.ty == "geometry"));

    // 2. Stripes with helper function, sin, smoothstep, M_PI
    let stripes = r#"
        float wave(float x, float f) { return smoothstep(-0.2, 0.2, sin(x * f * M_PI)); }
        shader stripes(float Freq = 3.0, output color Col = 0) {
            Col = mix(color(0.1, 0.2, 0.9), color(0.9, 0.1, 0.1), wave(P.x, Freq));
        }
    "#;
    let (path, g, _) = encode_as_surface(stripes, "Col", false, false);
    assert_eq!(path, LowerPath::Svm);
    assert!(g.nodes.values().any(|n| n.ty == "map_range"));

    // 3. Fresnel with dot, normalize, cross, length, N, I, Ng, u, v
    let fresnel = r#"
        shader fresnel_s(output color Col = 0) {
            float ndoti = clamp(abs(dot(normalize(N), normalize(I))), 0.0, 1.0);
            float f = pow(1.0 - ndoti, 5.0);
            float t = length(cross(N, Ng)) + u * 0.1 + v * 0.1;
            Col = mix(color(0.04), color(1.0), clamp(f + t, 0.0, 1.0));
        }
    "#;
    let (path, _, _) = encode_as_surface(fresnel, "Col", false, false);
    assert_eq!(path, LowerPath::Svm);

    // 4. Noise / snoise / cellnoise / pnoise + constant-bounded for-loop fBM
    let noise_s = r#"
        shader noise_s(output color Col = 0) {
            float acc = 0.0;
            float amp = 0.5;
            for (int i = 0; i < 3; i++) {
                acc += amp * noise(P * (i + 1));
                amp *= 0.5;
            }
            float sn = snoise(P * 2.0) * 0.5 + 0.5;
            float cn = cellnoise(P * 4.0);
            float pn = pnoise(P, point(2.0, 2.0, 2.0));
            Col = color(acc, sn, mix(cn, pn, 0.5));
        }
    "#;
    let (path, g, _) = encode_as_surface(noise_s, "Col", false, false);
    assert_eq!(path, LowerPath::Svm);
    assert!(g.nodes.values().any(|n| n.ty == "noise_texture"));
    assert!(g.nodes.values().any(|n| n.ty == "white_noise_texture"));

    // 5. Closures: diffuse, microfacet, emission, transparent, mix & add
    let closures = r#"
        shader layered(color Base = color(0.7, 0.3, 0.2), float Rough = 0.2, output closure color BSDF = 0) {
            closure color d = Base * diffuse(N);
            closure color g = color(1.0) * microfacet("ggx", N, Rough * Rough, 1.5, 0);
            closure color e = 0.1 * color(0.0, 1.0, 0.5) * emission();
            closure color tr = transparent();
            BSDF = mix(d + e, g, 0.25) + 0.05 * tr;
        }
    "#;
    let (path, g, _) = encode_as_surface(closures, "BSDF", true, false);
    assert_eq!(path, LowerPath::Svm);
    assert!(g.nodes.values().any(|n| n.ty == "diffuse_bsdf"));
    assert!(g.nodes.values().any(|n| n.ty == "glossy_bsdf"));
    assert!(g.nodes.values().any(|n| n.ty == "emission"));
    assert!(g.nodes.values().any(|n| n.ty == "transparent_bsdf"));
}

#[test]
fn complex_osl_and_oso_route_to_baosl001_runtime_path() {
    let complex = r#"
        shader attr_shader(float Gain = 1.0, output color Col = 0) {
            point g = 0;
            getattribute("geom:generated", g);
            Col = color(g[0], g[1], g[2]) * Gain;
        }
    "#;
    let (path, g, asset) = encode_as_surface(complex, "Col", false, false);
    assert_eq!(path, LowerPath::OslRuntime);
    let bytes = asset.expect("BAOSL001 asset");
    assert!(bytes.starts_with(BAOSL_MAGIC));
    assert!(g.nodes.values().any(|n| n.ty == "environment_texture"));

    // Precompiled .oso with linked numeric input
    let oso = ScriptSource::Oso {
        name: "precompiled.oso".into(),
        filepath: "/tmp/precompiled.oso".into(),
        bytecode_hash: "deadbeef".into(),
        bytecode: "OpenShadingLanguage 1.00\nshader precompiled\nendop\n".into(),
    };
    let in_f = mk_socket(1, "Scale", SOCK_FLOAT, SocketValue::Float(2.0));
    let in_v = mk_socket(2, "Pos", SOCK_VECTOR, SocketValue::Vector([0.0; 4]));
    let out_c = mk_socket(3, "Col", SOCK_RGBA, SocketValue::Color([0.0; 4]));
    let node = mk_node("Oso", vec![in_f, in_v], vec![out_c]);
    let mut graph = MaterialGraph {
        nodes: BTreeMap::new(),
        links: Vec::new(),
    };
    let mut next_id = 1u32;
    let linked = HashSet::from([1u64, 2u64]);
    let lowered = lower_script_source(&oso, &node, &linked, &mut graph, &mut next_id, false)
        .expect("lower oso");
    assert_eq!(lowered.path, LowerPath::OslRuntime);
    assert_eq!(lowered.input_sinks.len(), 2);
    assert!(lowered.asset.unwrap().1.starts_with(BAOSL_MAGIC));
}

fn write_snapshot_files(snapshot: &ba_data_abi::scene_graph::Snapshot, dir: &Path) -> (PathBuf, PathBuf) {
    let bsg = dir.join("scene.bsg");
    let arena = dir.join("scene.bin");
    std::fs::write(&bsg, snapshot.descriptor()).expect("write bsg");
    let mut w = std::io::BufWriter::new(std::fs::File::create(&arena).expect("create arena"));
    let zeros = [0u8; 64];
    for slab in snapshot.slabs() {
        let bytes = slab.bytes();
        w.write_all(bytes).expect("write slab");
        let pad = if bytes.is_empty() {
            64
        } else {
            (64 - bytes.len() % 64) % 64
        };
        if pad > 0 {
            w.write_all(&zeros[..pad]).expect("pad slab");
        }
    }
    w.flush().expect("flush arena");
    (bsg, arena)
}

fn mean_abs_diff(a: &Path, b: &Path) -> f64 {
    let ia = image::open(a).expect("open a").to_rgb8();
    let ib = image::open(b).expect("open b").to_rgb8();
    assert_eq!(ia.dimensions(), ib.dimensions());
    let mut sum = 0.0f64;
    let n = (ia.width() * ia.height() * 3) as f64;
    for (pa, pb) in ia.pixels().zip(ib.pixels()) {
        for c in 0..3 {
            sum += (f64::from(pa[c]) - f64::from(pb[c])).abs() / 255.0;
        }
    }
    sum / n
}

#[test]
fn end_to_end_cycles_renders_osl_blend_scenes() {
    let Some(test_dir) = std::env::var_os("BA_OSL_TEST_DIR").map(PathBuf::from) else {
        eprintln!("BA_OSL_TEST_DIR not set; skipping live Cycles OSL render test");
        return;
    };
    let worker = std::env::var_os("BA_CYCLES_WORKER")
        .map(PathBuf::from)
        .expect("BA_CYCLES_WORKER must be set with BA_OSL_TEST_DIR");
    let cases = [
        ("checker_internal", false, 0.02),
        ("stripes_external", false, 0.02),
        ("fresnel_internal", false, 0.02),
        ("noise_internal", false, 0.25), // SVM noise_texture vs OSL uperlin/cellnoise hash
        ("runtime_osl", true, 0.02),     // Full Cycles OSL runtime (BAOSL001)
    ];
    let forced = std::env::var_os("BAKU_FORCE_OSL").is_some_and(|v| v == "1");
    for (name, expect_baosl, max_mae) in cases {
        let expect_baosl = expect_baosl || forced;
        let max_mae = if forced { 0.02 } else { max_mae };
        let blend_path = test_dir.join(format!("{name}.blend"));
        let ref_png = test_dir.join(format!("{name}_ref.png"));
        let mut store = ba_core::SceneStore::new(Scene::default().build().unwrap());
        let loaded = ba_core::blend_bridge::load_blend_to_store(&blend_path, &mut store)
            .unwrap_or_else(|e| panic!("load {name}: {e:#}"));
        let _ = loaded;
        let snap = store.head();
        let has_baosl = snap
            .slabs()
            .any(|s| s.entry.kind == 13 && s.bytes().starts_with(BAOSL_MAGIC));
        assert_eq!(
            has_baosl, expect_baosl,
            "{name}: expected has_baosl={expect_baosl}, got {has_baosl}"
        );
        let tmp = tempfile::tempdir().unwrap();
        let (bsg, arena) = write_snapshot_files(&snap, tmp.path());
        let out_png = test_dir.join(format!("{name}_baku.png"));
        let status = std::process::Command::new(&worker)
            .args([
                "--scene",
                bsg.to_str().unwrap(),
                "--arena",
                arena.to_str().unwrap(),
                "--device",
                "CPU",
                "--out-png",
                out_png.to_str().unwrap(),
            ])
            .output()
            .expect("spawn ba-cycles-worker");
        assert!(
            status.status.success(),
            "{name}: worker failed ({}):\nstdout: {}\nstderr: {}",
            status.status,
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );
        let mae = mean_abs_diff(&out_png, &ref_png);
        let img = image::open(&out_png).unwrap().to_rgb8();
        let mean_luma: f64 = img
            .pixels()
            .map(|p| (f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / (3.0 * 255.0))
            .sum::<f64>()
            / f64::from(img.width() * img.height());
        eprintln!(
            "osl_render {name}: path={} mean_luma={mean_luma:.4} mae_vs_blender={mae:.5}",
            if has_baosl { "OSL_RUNTIME" } else { "SVM" }
        );
        assert!(mean_luma > 0.05, "{name}: rendered black image");
        assert!(
            mae <= max_mae,
            "{name}: MAE {mae:.5} exceeded threshold {max_mae}"
        );
    }
}
