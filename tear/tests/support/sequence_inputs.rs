//! Native CPU oracle shared with Tear. Compare the actual raster produced
//! after a mutation to an empty-store render, not just the cache statistics.
#![allow(dead_code)]

use ba_commands::{HandlerRegistry, NativeEngine, SessionState};
use ba_core::dom::Kind;
use ba_core::engine_abi::{BaConfig, GpuMode};
use ba_commands::spec_abi::SpecRegistry;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

/// Keep BAKU_FRAME_STORE local to a fresh test process. Tests in that process
/// reuse a single CPU engine, never initialize graphics or race on set_var.
pub fn isolated(run: impl FnOnce(&mut NativeEngine)) {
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
        let store = PathBuf::from(std::env::var_os("BAKU_FRAME_STORE").unwrap());
        let root = tempfile::tempdir_in(store.parent().unwrap()).unwrap();
        let mut p = Self {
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
        };
        p.js(
            r#"
            await bpy.ops.mesh.primitive_cube_add({});
            const cam = D.objects.new('Camera', D.cameras.new('Camera'));
            cam.location = [0, 0, 6];
            C.scene.collection.objects.link(cam);
            C.scene.camera = cam;
            C.scene.render.engine = 'CYCLES';
            C.scene.cycles.use_denoising = false;
            C.scene.render.film_transparent = true;
            C.scene.render.image_settings.color_mode = 'RGBA';
        "#,
            json!({}),
        );
        p.eng.depsgraph_update().unwrap();
        p
    }

    fn js(&mut self, code: &str, params: Value) -> Value {
        self.handlers
            .dispatch(
                "script.run",
                &json!({"code": code, "params": params}),
                self.eng,
                &mut self.state,
                &mut self.cfg,
                &self.specs,
            )
            .unwrap()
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
    fn check_range(&mut self, authored_end: i32) {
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

        // A request stride selects pictures. Changing the *authored* step
        // or end must still affect this scene, invalidate it and agree with
        // an empty store. Keep the request identical throughout.
        let mut previous = cold;
        for (path, value) in [
            ("scene.frame_step", 2),
            ("scene.frame_end", authored_end + 1),
        ] {
            self.eng.rna_set_i32(path, value).unwrap();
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
    p.js(
        r#"
        const empty = D.objects.new('Empty', null);
        C.scene.collection.objects.link(empty);
        for (const [f, x] of [[1, 0], [2, 1]]) {
            empty.location = [x, 0, 0];
            empty.keyframe_insert('location', {index: 0, frame: f});
        }
        const c = D.objects.get('Cube').constraints.new('TRANSFORM');
        c.target = empty;
        c.from_max_x = 1.0;
        c.from_max_y = 1.0;
        c.to_max_y = params.distance;
        c.map_to_y_from = 'Y';
    "#,
        json!({"distance": distance}),
    );
    p.eng.scene_set_frame(1).unwrap();
    let before = p.render(1);
    p.js(
        "D.objects.get('Cube').constraints[0].map_to_y_from = 'X';",
        json!({}),
    );
    p.eng.depsgraph_update().unwrap();
    let warm = p.render(1);
    p.fresh();
    let cold = p.render(1);
    assert_ne!(before[1], cold[1], "constraint must affect frame 2");
    assert_eq!(
        warm, cold,
        "binary transform mapping was hidden from the scene key"
    );
}

pub fn driver(eng: &mut NativeEngine, scale: f64) {
    let mut p = Probe::new(eng);
    p.fresh();
    let cube = p.eng.find(Kind::Object, "Cube").unwrap();
    let scene = p.eng.active_scene().unwrap();
    let curve = p.eng.driver_add(cube, "location", 0).unwrap()[0];
    for (name, path) in [("x", "frame_end"), ("y", "frame_step")] {
        let var = p.eng.driver_variable_add(curve, name).unwrap();
        p.eng
            .driver_set_variable_type_name(var, "SINGLE_PROP")
            .unwrap();
        p.eng.driver_set_target(var, 0, Some(scene), path).unwrap();
    }
    p.eng
        .driver_set_expression(curve, &format!("{scale} * (x-y) + 0.0001 * frame"))
        .unwrap();
    p.check_range(3);
}

fn ply(path: &Path, x: f64) {
    let mut body = String::from(
        "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n",
    );
    for (dx, y) in [(-0.75, -1), (0.75, -1), (0.75, 1), (-0.75, 1)] {
        body.push_str(&format!("{} {y} 0\n", x + dx));
    }
    body.push_str("4 0 1 2 3\n");
    fs::write(path, body).unwrap();
}

/// A driver-free Cycles material reads the evaluated scene's RNA through
/// two View Layer attributes. The first controls strength, the second color.
pub fn attribute(eng: &mut NativeEngine, authored_end: i32) {
    let mut p = Probe::new(eng);
    p.fresh();
    p.js(
        r#"
        const mat = D.materials.new('Range');
        mat.use_nodes = true;
        const nt = mat.node_tree;
        for (const n of nt.nodes.values()) nt.nodes.remove(n);
        const mkAttr = (name) => {
            const node = nt.nodes.new('ShaderNodeAttribute');
            node.attribute_type = 'VIEW_LAYER';
            node.attribute_name = name;
            return node;
        };
        const end = mkAttr('frame_end');
        const step = mkAttr('frame_step');
        const emission = nt.nodes.new('ShaderNodeEmission');
        const output = nt.nodes.new('ShaderNodeOutputMaterial');
        nt.links.new(end.outputs.get('Fac'), emission.inputs.get('Strength'));
        nt.links.new(step.outputs.get('Color'), emission.inputs.get('Color'));
        nt.links.new(emission.outputs.get('Emission'), output.inputs.get('Surface'));
        const me = D.objects.get('Cube').data;
        for (const m of me.materials.values()) me.materials.unlink(m);
        me.materials.append(mat);
    "#,
        json!({}),
    );
    p.check_range(authored_end);
}

pub fn geometry(eng: &mut NativeEngine, x: f64) {
    let mut p = Probe::new(eng);
    p.fresh();
    let file = p.root.path().join("quad.ply");
    let blend = p.root.path().join("source.blend");
    ply(&file, -x);
    p.js(
        r#"
        const tree = D.node_groups.new('Import', 'GeometryNodeTree');
        tree.interface.new_socket({name: 'Geometry', in_out: 'OUTPUT', socket_type: 'NodeSocketGeometry'});
        const input = tree.nodes.new('GeometryNodeImportPLY');
        const output = tree.nodes.new('NodeGroupOutput');
        input.inputs[0].default_value = params.file;
        tree.links.new(input.outputs[0], output.inputs[0]);
        const modifier = D.objects.get('Cube').modifiers.new('Read', 'NODES');
        modifier.node_group = tree;
    "#,
        json!({"file": file.to_str().unwrap()}),
    );
    p.eng.depsgraph_update().unwrap();
    p.eng.file_save_exact(&blend).unwrap();
    let reopen = |p: &mut Probe<'_>| {
        p.eng.file_open(&blend).unwrap();
        p.state.inputs.rebase(p.eng).unwrap();
        p.render(1)
    };
    let before = reopen(&mut p);
    ply(&file, x);
    fs::File::options()
        .write(true)
        .open(&file)
        .unwrap()
        .set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(3))
        .unwrap();
    let warm = reopen(&mut p);
    p.fresh();
    let cold = reopen(&mut p);
    assert_ne!(before[0], cold[0], "the PLY moved to the opposite half");
    assert_eq!(
        warm, cold,
        "geometry imported by path was treated as sealed"
    );
}