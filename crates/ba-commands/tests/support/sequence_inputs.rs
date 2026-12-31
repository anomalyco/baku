//! Native CPU oracle shared with Tear. Compare the actual raster produced
//! after a mutation to an empty-store render, not just the cache statistics.
use ba_commands::{HandlerRegistry, NativeEngine, SessionState};
use ba_core::dom::{Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues};
use ba_core::engine_abi::{BaConfig, GpuMode};
use ba_commands::spec_abi::SpecRegistry;
use serde_json::json;
use std::{fs, path::PathBuf, process::Command};

const CUBE_VERTS: [f32; 24] = [
    -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0,
];
const CUBE_FACES: [i32; 24] = [
    0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7,
];

/// Keep BAKU_FRAME_STORE local to a fresh test process. Tests in that process
/// reuse a single CPU engine, never initialize graphics or race on set_var.
pub fn isolated(run: impl FnOnce(&mut NativeEngine)) {
    if ba_core::cycles_live::discover_worker(&[]).is_err() {
        eprintln!("skipping sequence_inputs: ba-cycles-worker not configured");
        return;
    }
    let thread = std::thread::current();
    let name = thread.name().unwrap();
    if std::env::var("BA_TEST_SCENE").as_deref() == Ok(name) {
        let mut engine = NativeEngine::init_default(false).unwrap();
        run(&mut engine);
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let status = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture"])
        .env("BA_TEST_SCENE", name)
        .env("BAKU_FRAME_STORE", dir.path().join("store"))
        .status()
        .unwrap();
    assert!(status.success(), "{name}: CPU comparison failed");
}

struct Probe<'a> {
    eng: &'a mut NativeEngine,
    root: tempfile::TempDir,
    store: PathBuf,
    specs: SpecRegistry,
    handlers: HandlerRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Probe<'a> {
    fn new(eng: &'a mut NativeEngine) -> Self {
        ba_commands::BUILD.get_or_init(|| ("test", "sequence-inputs", "2026-12-14"));
        Self::unstamped(eng)
    }
    fn unstamped(eng: &'a mut NativeEngine) -> Self {
        eng.file_reset(64, 40, 1, 24).unwrap();
        eng.mesh_upload("Cube", &CUBE_VERTS, &CUBE_FACES, &[4; 6], false)
            .unwrap();
        let cam_data = eng.create(Kind::Camera, "Camera").unwrap();
        let cam_obj = eng.create_object("Camera", Some(cam_data)).unwrap();
        let scene = eng.active_scene().unwrap();
        eng.set_vec(cam_obj, "location", &[0.0, 0.0, 6.0]).unwrap();
        eng.set_ptr(scene, "camera", Some(cam_obj)).unwrap();
        for (path, value) in [
            ("render.engine", json!("CYCLES")),
            ("cycles.use_denoising", json!(false)),
            ("render.film_transparent", json!(true)),
            ("render.image_settings.color_mode", json!("RGBA")),
        ] {
            eng.rna_set_any_json(&format!("scene.{path}"), &value.to_string())
                .unwrap();
        }
        eng.depsgraph_update().unwrap();
        let store = PathBuf::from(std::env::var_os("BAKU_FRAME_STORE").unwrap());
        let root = tempfile::tempdir_in(store.parent().unwrap()).unwrap();
        Self {
            eng,
            root,
            store,
            specs: SpecRegistry::load_all(),
            handlers: HandlerRegistry::new(),
            state: SessionState::new("input-proof"),
            cfg: BaConfig {
                gpu: GpuMode::Off,
                cycles_device: "CPU".into(),
                ..Default::default()
            },
        }
    }
    fn fresh(&self) {
        if self.store.exists() {
            let retired = tempfile::tempdir_in(self.root.path()).unwrap();
            fs::rename(&self.store, retired.path().join("old")).unwrap();
        }
    }
    fn render(&mut self, step: i32) -> Vec<String> {
        let out = self.root.path().join("plates");
        let params = json!({"out_dir":out,"frame_start":1,"frame_end":3,
            "frame_step":step,"device":"CPU","samples":1,"detail":true});
        let result = self
            .handlers
            .dispatch(
                "render.sequence",
                &params,
                self.eng,
                &mut self.state,
                &mut self.cfg,
                &self.specs,
            )
            .unwrap();
        eprintln!(
            "step {step}: rendered {} warnings {}",
            result["frames_rendered"], result["warnings"]
        );
        (1..=3)
            .step_by(step as usize)
            .map(|frame| {
                let pixels = image::open(ba_data_abi::frames::path(&out, frame))
                    .unwrap()
                    .into_rgba8();
                ba_data_abi::frames::sha256(pixels.as_raw())
            })
            .collect()
    }
    fn delivery(&self) -> (ba_data_abi::frames::Manifest, ba_data_abi::frames::Report) {
        let read = |name| fs::read(self.root.path().join("plates").join(name)).unwrap();
        (
            serde_json::from_slice(&read("frames.json")).unwrap(),
            serde_json::from_slice(&read("frame-report.json")).unwrap(),
        )
    }

    /// Exercise the same sparse schedule with two independent observers.
    /// A cold-only fallback must not make the comparison pass vacuously.
    fn check_sparse_and_mutations(
        &mut self,
        authored_end: i32,
        mut mutate: impl FnMut(&mut NativeEngine, usize),
    ) {
        self.eng
            .rna_set_i32("scene.frame_end", authored_end)
            .unwrap();
        self.eng.scene_set_frame(1).unwrap();
        self.eng.depsgraph_update().unwrap();
        let before = self.render(1);
        let (initial, report) = self.delivery();
        assert_eq!(report.rendered, 3);
        let blob = ba_data_abi::frames::Store::new(&self.store)
            .blob(&initial.frames[0])
            .unwrap();
        fs::remove_file(blob).unwrap();
        let repaired = self.render(1);
        let (repair, report) = self.delivery();
        let stepped = self.render(2);
        let (_, hits) = self.delivery();
        self.fresh();
        let cold = self.render(2);
        assert_eq!(repaired, before, "a sparse repair changed frame_end");
        assert_eq!(stepped, cold, "frame_step returned stale pixels");
        assert_eq!(report.runs, [[1, 1, 1]]);
        assert_eq!((report.rendered, report.hit_verified), (1, 2));
        assert_eq!(repair.frames[0].key, initial.frames[0].key);
        assert_eq!((hits.rendered, hits.hit_verified), (0, 2));
        assert_eq!((&stepped[0], &stepped[1]), (&before[0], &before[2]));

        let mut previous = cold;
        for (idx, (path, value)) in [
            ("scene.frame_step", 2),
            ("scene.frame_end", authored_end + 1),
        ]
        .into_iter()
        .enumerate()
        {
            self.eng.rna_set_i32(path, value).unwrap();
            mutate(self.eng, idx);
            self.eng.depsgraph_update().unwrap();
            let changed = self.render(2);
            assert_eq!(self.delivery().1.rendered, 2, "stale proof after {path}");
            self.fresh();
            let fresh = self.render(2);
            assert_ne!(fresh[0], previous[0], "{path} must change the raster");
            assert_eq!(changed, fresh, "{path} returned stale pixels");
            previous = fresh;
        }
    }
}

/// A build is process-local. Exercise the actual handler once on each
/// side of installing an identity, keeping the scene inputs identical.
pub fn build_change(eng: &mut NativeEngine) {
    let mut p = Probe::unstamped(eng);
    p.fresh();
    assert!(ba_commands::BUILD.get().is_none());
    let pixels = p.render(1);
    assert!(
        !p.root.path().join("plates/frames.json").exists(),
        "unstamped build published proof"
    );
    assert!(!p.store.exists(), "unstamped build touched the cache");
    ba_commands::BUILD
        .set(("test", "next", "2026-12-14"))
        .unwrap();
    assert_eq!(p.render(1), pixels);
    assert_eq!(p.delivery().1.rendered, 3);
    assert_eq!(p.render(1), pixels);
    assert_eq!(p.delivery().1.hit_verified, 3);
}

pub fn constraint(eng: &mut NativeEngine, distance: f64) {
    let mut p = Probe::new(eng);
    p.fresh();
    let target = p.eng.create_object("Empty", None).unwrap();
    for (f, x) in [(1., 0.), (2., distance as f32)] {
        p.eng
            .rna_set_f32_array(r#"objects["Empty"].location"#, &[x, 0., 0.])
            .unwrap();
        p.eng
            .keyframe_insert(target, "location", 0, Some(f))
            .unwrap();
    }
    let cube = p.eng.find(Kind::Object, "Cube").unwrap();
    let c = p
        .eng
        .create_constraint(cube, "COPY_LOCATION", "Copy Location")
        .unwrap();
    p.eng.set_ptr(c, "target", Some(target)).unwrap();
    p.eng.set_f64(c, "influence", 0.0).unwrap();
    p.eng.scene_set_frame(1).unwrap();
    p.eng.depsgraph_update().unwrap();
    let before = p.render(1);
    let c = p.eng.constraints(cube).unwrap()[0];
    p.eng.set_f64(c, "influence", 1.0).unwrap();
    p.eng.depsgraph_update().unwrap();
    let warm = p.render(1);
    p.fresh();
    let cold = p.render(1);
    assert_ne!(before[1], cold[1], "constraint must affect frame 2");
    assert_eq!(
        warm, cold,
        "constraint axis mapping was hidden from the scene key"
    );
}

pub fn driver(eng: &mut NativeEngine, scale: f64) {
    let mut p = Probe::new(eng);
    p.fresh();
    let scene = p.eng.active_scene().unwrap();
    p.eng.idprop_set(scene, "range_end", json!(3)).unwrap();
    p.eng.idprop_set(scene, "range_step", json!(1)).unwrap();
    let cube = p.eng.find(Kind::Object, "Cube").unwrap();
    let curve = p.eng.driver_add(cube, "location", 0).unwrap()[0];
    for (name, path) in [("x", r#"["range_end"]"#), ("y", r#"["range_step"]"#)] {
        let v = p.eng.driver_variable_add(curve, name).unwrap();
        p.eng
            .driver_set_variable_type_name(v, "SINGLE_PROP")
            .unwrap();
        p.eng
            .driver_set_target(v, 0, Some(scene), path)
            .unwrap();
    }
    p.eng
        .driver_set_expression(curve, &format!("0.2 * {scale} * (x-y) + 0.35 * (frame - 2)"))
        .unwrap();
    p.check_sparse_and_mutations(3, |eng, idx| {
        let scene = eng.active_scene().unwrap();
        if idx == 0 {
            eng.idprop_set(scene, "range_step", json!(2)).unwrap();
        } else {
            eng.idprop_set(scene, "range_end", json!(4)).unwrap();
        }
    });
}

/// A driver-free Cycles material whose shader tree and mesh attributes both
/// contribute to the evaluated raster and take identity.
pub fn attribute(eng: &mut NativeEngine, authored_end: i32) {
    let mut p = Probe::new(eng);
    p.fresh();
    let cube = p.eng.find(Kind::Object, "Cube").unwrap();
    for (f, x) in [(1.0, -0.45_f32), (3.0, 0.45_f32)] {
        p.eng
            .rna_set_f32_array(r#"objects["Cube"].location"#, &[x, 0.0, 0.0])
            .unwrap();
        p.eng
            .keyframe_insert(cube, "location", 0, Some(f))
            .unwrap();
    }
    let mat = p.eng.create(Kind::Material, "Range").unwrap();
    let tree = p.eng.ensure_node_tree(mat, "Shader Nodetree").unwrap();
    let emission = p
        .eng
        .create_node(tree, "ShaderNodeEmission", "Emission")
        .unwrap();
    let emit_color = p
        .eng
        .create_input_socket(emission, "NodeSocketColor", "Color", "Color")
        .unwrap();
    let emit_strength = p
        .eng
        .create_input_socket(emission, "NodeSocketFloat", "Strength", "Strength")
        .unwrap();
    let emit_out = p
        .eng
        .create_output_socket(emission, "NodeSocketShader", "Emission", "Emission")
        .unwrap();
    let output = p
        .eng
        .create_node(tree, "ShaderNodeOutputMaterial", "Material Output")
        .unwrap();
    let out_surface = p
        .eng
        .create_input_socket(output, "NodeSocketShader", "Surface", "Surface")
        .unwrap();
    p.eng
        .create_link(tree, emission, emit_out, output, out_surface)
        .unwrap();
    p.eng.append_material(cube, mat).unwrap();
    let set_state =
        |eng: &mut NativeEngine, strength: f32, color: [f32; 4]| {
            eng.set_socket_float(emit_strength, strength).unwrap();
            eng.set_socket_color(emit_color, color).unwrap();
            let cube = eng.find(Kind::Object, "Cube").unwrap();
            let mut colors = Vec::with_capacity(32);
            for _ in 0..8 {
                colors.extend_from_slice(&color);
            }
            eng.mesh_attribute_set(
                cube,
                "Color",
                MeshAttributeDomain::Point,
                MeshAttributeType::FloatColor,
                MeshAttributeValues::Floats(&colors),
            )
            .unwrap();
        };
    set_state(p.eng, 1.0, [0.9, 0.15, 0.1, 1.0]);
    p.check_sparse_and_mutations(authored_end, |eng, idx| {
        if idx == 0 {
            set_state(eng, 1.0, [0.1, 0.9, 0.2, 1.0]);
        } else {
            set_state(eng, 2.5, [0.15, 0.2, 0.95, 1.0]);
        }
    });
}

fn write_half_png(path: &std::path::Path, right_lit: bool) {
    let img = image::RgbaImage::from_fn(16, 16, |px, _| {
        let lit = if right_lit { px >= 8 } else { px < 8 };
        if lit {
            image::Rgba([250, 220, 40, 255])
        } else {
            image::Rgba([10, 20, 220, 255])
        }
    });
    img.save(path).unwrap();
}

pub fn geometry(eng: &mut NativeEngine, x: f64) {
    let mut p = Probe::new(eng);
    p.fresh();
    let tex_file = p.root.path().join("external_half.png");
    let blend = p.root.path().join("source.blend");
    write_half_png(&tex_file, (-x) > 0.0);
    let cube = p.eng.find(Kind::Object, "Cube").unwrap();
    let mut uvs = Vec::with_capacity(48);
    for _ in 0..6 {
        uvs.extend_from_slice(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
    }
    p.eng
        .mesh_attribute_set(
            cube,
            "UVMap",
            MeshAttributeDomain::Corner,
            MeshAttributeType::Float2,
            MeshAttributeValues::Floats(&uvs),
        )
        .unwrap();
    let img = p.eng.create(Kind::Image, "ExternalTex").unwrap();
    p.eng
        .set_image_filepath(img, "//external_half.png")
        .unwrap();
    let mat = p.eng.create(Kind::Material, "ExtMat").unwrap();
    let tree = p.eng.ensure_node_tree(mat, "Shader Nodetree").unwrap();
    let tex = p
        .eng
        .create_node(tree, "ShaderNodeTexImage", "Image Texture")
        .unwrap();
    p.eng.set_ptr(tex, "image", Some(img)).unwrap();
    let tex_color = p
        .eng
        .create_output_socket(tex, "NodeSocketColor", "Color", "Color")
        .unwrap();
    let emission = p
        .eng
        .create_node(tree, "ShaderNodeEmission", "Emission")
        .unwrap();
    let emit_color = p
        .eng
        .create_input_socket(emission, "NodeSocketColor", "Color", "Color")
        .unwrap();
    let emit_strength = p
        .eng
        .create_input_socket(emission, "NodeSocketFloat", "Strength", "Strength")
        .unwrap();
    p.eng.set_socket_float(emit_strength, 1.5).unwrap();
    let emit_out = p
        .eng
        .create_output_socket(emission, "NodeSocketShader", "Emission", "Emission")
        .unwrap();
    let output = p
        .eng
        .create_node(tree, "ShaderNodeOutputMaterial", "Material Output")
        .unwrap();
    let out_surface = p
        .eng
        .create_input_socket(output, "NodeSocketShader", "Surface", "Surface")
        .unwrap();
    p.eng
        .create_link(tree, tex, tex_color, emission, emit_color)
        .unwrap();
    p.eng
        .create_link(tree, emission, emit_out, output, out_surface)
        .unwrap();
    p.eng.append_material(cube, mat).unwrap();
    p.eng.depsgraph_update().unwrap();
    p.eng.file_save_exact(&blend).unwrap();
    let reopen = |p: &mut Probe<'_>| {
        p.eng.file_open(&blend).unwrap();
        p.state.inputs.rebase(p.eng).unwrap();
        p.render(1)
    };
    let before = reopen(&mut p);
    write_half_png(&tex_file, x > 0.0);
    let warm = reopen(&mut p);
    p.fresh();
    let cold = reopen(&mut p);
    assert_ne!(before[0], cold[0], "the external input moved to the opposite half");
    assert_eq!(
        warm, cold,
        "external input by path was treated as sealed"
    );
}