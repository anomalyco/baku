//! Deterministic caching and performance regression gates for evaluation
//! snapshots, scene-only edits, animated inputs and persistent render workers.

use ba_commands::{HandlerRegistry, SessionState};
use ba_core::cycles_live::LiveConfig;
use ba_core::dom::{Kind, NativeEngine, ResetSpec};
use ba_core::engine_abi::{BaConfig, GpuMode};
use ba_data_abi::scene_graph::shader::Value as ShaderValue;
use ba_data_abi::scene_graph::{Entity, MaterialGraph, Mesh, Scene, Slab, Snapshot, Validated};
use ba_commands::spec_abi::SpecRegistry;
use image::ImageEncoder;
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

fn factory_engine() -> NativeEngine {
    let bytes = ResetSpec {
        factory: true,
        ..Default::default()
    }
    .encode()
    .unwrap();
    NativeEngine::from_bytes(&bytes).unwrap()
}

fn run_script(engine: &mut NativeEngine, code: &str) -> Value {
    let handlers = HandlerRegistry::new();
    let mut state = SessionState::new("pbt-eval-perf");
    let specs = SpecRegistry::load_all();
    let mut config = BaConfig {
        gpu: GpuMode::Off,
        cycles_device: "CPU".into(),
        ..Default::default()
    };
    handlers
        .dispatch(
            "script.run",
            &json!({ "code": code }),
            engine,
            &mut state,
            &mut config,
            &specs,
        )
        .unwrap()
}

fn material_graph(snapshot: &Snapshot) -> MaterialGraph {
    let mut ids = ba_core::scene::ids(snapshot, snapshot.root_record().materials);
    let id = ids.next().expect("snapshot material");
    assert!(
        ids.next().is_none(),
        "expected exactly one lowered material"
    );
    snapshot.material(id).expect("material graph")
}

fn emission_strength(graph: &MaterialGraph) -> f32 {
    let root = graph.nodes.get(&1).expect("material graph root");
    assert_eq!(root.ty, "principled_bsdf");
    match root.params.get("emission_strength") {
        Some(ShaderValue::F32(value)) => *value,
        other => panic!("missing emission strength: {other:?}"),
    }
}

fn asset_ids(snapshot: &Snapshot) -> Vec<ba_data_abi::scene_graph::Id> {
    let mut ids: Vec<_> = ba_core::scene::ids(snapshot, snapshot.root_record().assets).collect();
    ids.sort_unstable();
    ids
}

fn write_png(path: &Path, rgba: [u8; 4]) {
    let pixels = rgba.repeat(16);
    let file = std::fs::File::create(path).unwrap();
    let mut writer = std::io::BufWriter::new(file);
    image::codecs::png::PngEncoder::new(&mut writer)
        .write_image(&pixels, 4, 4, image::ExtendedColorType::Rgba8)
        .unwrap();
    writer.flush().unwrap();
}

fn assert_no_eval_temps(dir: &Path, document: &str) {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert!(
        names.iter().all(|name| !name.contains(".ba-eval-")),
        "evaluation temp file left behind in {}: {names:?}",
        dir.display()
    );
    assert_eq!(
        names,
        vec![document.to_owned()],
        "unexpected files beside the document in {}",
        dir.display()
    );
}

#[test]
fn snapshot_with_revision_is_o1_and_shares_slabs() {
    let side = 99u32;
    let width = side + 1;
    let mut mesh = Mesh::default();
    mesh.positions.reserve((width * width) as usize);
    mesh.indices.reserve((side * side * 2) as usize);
    for y in 0..width {
        for x in 0..width {
            mesh.positions.push([x as f32, y as f32, 0.]);
            if x < side && y < side {
                let i = y * width + x;
                mesh.indices.push([i, i + 1, i + width]);
                mesh.indices.push([i + width, i + 1, i + width + 1]);
            }
        }
    }
    assert_eq!(mesh.positions.len(), 10_000);
    let triangles = mesh.indices.len();
    mesh.tri_material.resize(triangles, 0);
    mesh.tri_flags.resize(triangles, 1);
    let material = [1u8; 16];
    mesh.slots = vec![material];

    let geometry = [2u8; 16];
    let mut scene = Scene::default();
    scene
        .materials
        .insert(material, MaterialGraph::principled([0.2, 0.4, 0.6]));
    scene.meshes.insert(geometry, mesh);
    let mut entity = Entity::new(geometry);
    entity.geometry = geometry;
    scene.entities.insert(entity.id, entity);

    let original = scene.build().expect("build 10,000-vertex snapshot");
    let started = Instant::now();
    let retagged = original.with_revision(1_000_000).expect("retag snapshot");
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_millis(50),
        "with_revision took {elapsed:?}; it must be O(1), not O(revision)"
    );
    assert_eq!(retagged.revision(), 1_000_000);
    assert_ne!(retagged.descriptor(), original.descriptor());

    let mut large = 0usize;
    for (before, after) in original.slabs().zip(retagged.slabs()) {
        assert_eq!(before.entry, after.entry);
        if before.bytes().len() >= 4096 {
            large += 1;
            assert!(
                std::ptr::eq(before.bytes().as_ptr(), after.bytes().as_ptr()),
                "large slab bytes were copied instead of shared"
            );
        }
    }
    assert!(large >= 4, "expected large geometry slabs, found {large}");

    let descriptor = retagged.descriptor();
    let validated = Validated::new(&descriptor, retagged.slabs().map(Slab::bytes))
        .expect("retagged descriptor validates");
    assert_eq!(validated.revision(), 1_000_000);
}

#[test]
fn eval_cache_hits_on_scene_settings_and_static_frame_seek() {
    let mut engine = factory_engine();
    let scene = engine.active_scene().unwrap();
    // A fresh factory file has no custom-property container yet. Creating the
    // container is a structural property-tree edit, not a render setting, so
    // seed it before recording the baseline for the five measured edits.
    engine
        .set_json(scene, "cycles.max_bounces", json!(12))
        .unwrap();
    let cube_id = engine.object_entity_id("Cube").expect("Cube entity");
    let (h0, m0) = engine.eval_cache_stats();

    let edits: [(&str, Value); 5] = [
        ("cycles.max_bounces", json!(4)),
        ("cycles.denoising_use_gpu", json!(true)),
        ("render.dither_intensity", json!(0.25)),
        ("view_settings.exposure", json!(0.75)),
        ("render.resolution_x", json!(1024)),
    ];
    for (path, value) in edits {
        engine
            .set_json(scene, path, value)
            .unwrap_or_else(|error| panic!("{path}: {error}"));
        assert_eq!(
            engine.object_entity_id("Cube"),
            Some(cube_id),
            "object entity id changed on {path}"
        );
    }
    for frame in 2..=6 {
        engine.frame_set(frame).unwrap();
        assert_eq!(
            engine.object_entity_id("Cube"),
            Some(cube_id),
            "object entity id changed at frame {frame}"
        );
    }

    let (hits, misses) = engine.eval_cache_stats();
    assert!(
        hits >= h0 + 10,
        "expected at least 10 cache hits: h0={h0} hits={hits} m0={m0} misses={misses}"
    );
    assert_eq!(
        misses, m0,
        "scene-only settings and static frame seeks must not lower again"
    );
    assert_eq!(engine.frame(), 6);
    assert_eq!(engine.snapshot().render_settings().width, 1024);
}

#[test]
fn eval_cache_invalidates_on_animated_transform_and_material_and_depsgraph_update() {
    // Animated transform keeps the authored entity identity while the
    // evaluated transform follows the action.
    let mut engine = factory_engine();
    let cube = engine.find(Kind::Object, "Cube").unwrap();
    let cube_id = engine.object_entity_id("Cube").expect("Cube entity");
    let initial = engine
        .snapshot()
        .entity(cube_id)
        .expect("initial Cube entity")
        .transform;
    engine
        .keyframes_insert(
            cube,
            "location",
            &[(1.0, vec![0., 0., 0.]), (10.0, vec![4., 2., -1.])],
        )
        .unwrap();
    engine.frame_set(10).unwrap();
    let moved = engine
        .snapshot()
        .entity(cube_id)
        .expect("animated Cube entity")
        .transform;
    assert_ne!(moved, initial, "animated location did not update transform");
    assert!((moved[3] - 4.).abs() < 1e-5, "x={}", moved[3]);
    assert!((moved[7] - 2.).abs() < 1e-5, "y={}", moved[7]);
    assert!((moved[11] + 1.).abs() < 1e-5, "z={}", moved[11]);
    assert_eq!(engine.object_entity_id("Cube"), Some(cube_id));

    // A zero-determinant animated scale must collapse visibility even with a
    // warm eval cache.
    engine
        .keyframes_insert(
            cube,
            "scale",
            &[(1.0, vec![1., 1., 1.]), (5.0, vec![0., 0., 0.])],
        )
        .unwrap();
    engine.frame_set(1).unwrap();
    let visible = engine
        .snapshot()
        .entity(cube_id)
        .expect("Cube entity at frame 1")
        .visibility;
    assert_ne!(visible, 0, "frame 1 scale must not be collapsed");
    engine.frame_set(5).unwrap();
    let collapsed = engine
        .snapshot()
        .entity(cube_id)
        .expect("Cube entity at frame 5")
        .visibility;
    assert_eq!(
        collapsed, 0,
        "zero-determinant scale was masked by the eval cache"
    );
    assert_eq!(engine.object_entity_id("Cube"), Some(cube_id));

    // A material graph keyed through script.run must change its lowered root
    // when the frame seeks across keys.
    let mut material_engine = factory_engine();
    let material_cube_id = material_engine
        .object_entity_id("Cube")
        .expect("Cube entity");
    run_script(
        &mut material_engine,
        r#"
const mat = D.materials.new('AnimMat');
mat.use_nodes = true;
const bsdf = mat.node_tree.nodes.get('Principled BSDF');
const strength = bsdf.inputs.get('Emission Strength');
strength.default_value = 0.25;
strength.keyframe_insert('default_value', {frame: 1});
strength.default_value = 4.0;
strength.keyframe_insert('default_value', {frame: 10});
D.objects.get('Cube').data.materials.append(mat);
return strength.default_value;
"#,
    );
    material_engine.frame_set(1).unwrap();
    let graph1 = material_graph(&material_engine.snapshot());
    let emission1 = emission_strength(&graph1);
    material_engine.frame_set(10).unwrap();
    let graph2 = material_graph(&material_engine.snapshot());
    let emission2 = emission_strength(&graph2);
    assert!(
        (emission1 - 0.25).abs() < 1e-5,
        "frame 1 emission strength was {emission1}"
    );
    assert!(
        (emission2 - 4.0).abs() < 1e-5,
        "frame 10 emission strength was {emission2}"
    );
    assert_ne!(
        graph1.nodes[&1].params, graph2.nodes[&1].params,
        "animated material left the lowered graph root stale"
    );
    assert_eq!(
        material_engine.object_entity_id("Cube"),
        Some(material_cube_id)
    );

    // Rewriting an external PNG must be seen by depsgraph_update(): the
    // snapshot asset hash changes and reevaluated() counts a fresh lowering.
    let dir = tempfile::tempdir().unwrap();
    let blend_path = dir.path().join("texture_doc.blend");
    let png_path = dir.path().join("tex.png");
    write_png(&png_path, [255, 0, 0, 255]);
    let mut texture_engine = factory_engine();
    texture_engine.save(&blend_path).unwrap();
    run_script(
        &mut texture_engine,
        r#"
const img = D.images.new('ExternalTex', 4, 4);
const mat = D.materials.new('TexMat');
mat.use_nodes = true;
const nt = mat.node_tree;
const tex = nt.nodes.new('ShaderNodeTexImage');
tex.image = img;
const bsdf = nt.nodes.get('Principled BSDF');
nt.links.new(tex.outputs.get('Color'), bsdf.inputs.get('Base Color'));
D.objects.get('Cube').data.materials.append(mat);
return img.name;
"#,
    );
    let image = texture_engine.find(Kind::Image, "ExternalTex").unwrap();
    texture_engine
        .set_image_filepath(image, "//tex.png")
        .unwrap();
    // Force a fresh lower so the baseline asset is the red PNG read from disk,
    // not the generated placeholder image from the script edit.
    texture_engine.depsgraph_update().unwrap();
    let before = texture_engine.snapshot();
    let before_assets = asset_ids(&before);
    let before_root = before.root();
    assert!(
        !before_assets.is_empty(),
        "external texture asset was not interned"
    );
    let misses_before = texture_engine.eval_cache_stats().1;
    write_png(&png_path, [0, 255, 0, 255]);
    texture_engine.depsgraph_update().unwrap();
    let after = texture_engine.snapshot();
    let after_assets = asset_ids(&after);
    assert_ne!(
        before_assets, after_assets,
        "external PNG change did not update the snapshot asset hash"
    );
    assert_ne!(
        before_root,
        after.root(),
        "asset change must publish a new snapshot root"
    );
    assert!(
        texture_engine.eval_cache_stats().1 > misses_before,
        "reevaluated() must clear EvalCache"
    );
}

#[test]
fn persistent_worker_warm_render_faster_than_cold_and_same_pid() {
    let Some(bin) = std::env::var_os("BA_CYCLES_WORKER") else {
        return;
    };
    let mut engine = factory_engine();
    let cube = engine.find(Kind::Object, "Cube").unwrap();
    engine
        .keyframes_insert(
            cube,
            "location",
            &[(1.0, vec![0., 0., 0.]), (4.0, vec![3., 0., 0.])],
        )
        .unwrap();
    let checkpoint = engine.checkpoint();
    let config = LiveConfig::new(std::path::PathBuf::from(bin), 64, 64, vec![1]).with_device("CPU");
    let timeout = Duration::from_secs(120);
    let render_once = |engine: &mut NativeEngine| {
        let started = Instant::now();
        engine
            .render_cycles_output(config.clone(), timeout, |_| {})
            .expect("cycles render");
        started.elapsed()
    };

    engine.frame_set(1).unwrap();
    let cold = render_once(&mut engine);
    let pid = engine
        .renderer_pid()
        .expect("persistent worker pid after cold render");
    assert_ne!(pid, 0);
    assert!(engine.renderer_running());

    let mut warm = Vec::with_capacity(4);
    for frame in 1..=4 {
        engine.frame_set(frame).unwrap();
        warm.push(render_once(&mut engine));
        assert_eq!(
            engine.renderer_pid(),
            Some(pid),
            "worker pid changed on warm frame {frame}"
        );
    }
    warm.sort();
    let median = (warm[1] + warm[2]) / 2;
    assert!(
        median < cold,
        "warm render median {median:?} was not faster than cold {cold:?} (warm {warm:?})"
    );

    engine.restore(&checkpoint).unwrap();
    assert!(engine.renderer_running(), "worker stopped after restore");
    assert_eq!(
        engine.renderer_pid(),
        Some(pid),
        "restore replaced the persistent worker"
    );
    assert_eq!(engine.frame(), 1);
}

#[test]
fn no_temp_blend_files_left_beside_document() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("document.blend");
    let mut seed = factory_engine();
    seed.save(&path).unwrap();
    let mut engine = NativeEngine::open(&path).unwrap();
    assert_no_eval_temps(dir.path(), "document.blend");
    let scene = engine.active_scene().unwrap();

    for i in 0..20 {
        engine.frame_set(2 + i % 10).unwrap();
        assert_no_eval_temps(dir.path(), "document.blend");
        engine
            .set_json(scene, "cycles.max_bounces", json!(1 + i % 6))
            .unwrap();
        assert_no_eval_temps(dir.path(), "document.blend");
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        engine
            .set_vec(cube, "location", &[i as f32, i as f32 * 0.5, -1.])
            .unwrap();
        assert_no_eval_temps(dir.path(), "document.blend");
    }
}
