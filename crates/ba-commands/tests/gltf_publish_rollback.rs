//! A glTF publication that fails part way, wherever it fails (each rename of a new file into
//! place, injected through the test-hooks feature, as a sidecar held open on Windows fails), puts
//! the previous export back byte for byte and leaves no staging directory; the next export
//! without the failure replaces it.


use ba_commands::handlers::asset_gltf::fail_publish_rename_at;
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, ErrorCode};
use ba_spec::SpecRegistry;
use blender_sys::shared_engine;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// A cube sampling two images, so a .gltf export writes four files: AImg.png, BImg.png,
/// scene.bin and scene.gltf.
const SCENE: &str = r#"
const s = C.scene;
for (const o of Array.from(D.objects)) D.objects.remove(o);
const me = D.meshes.new('M');
me.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [],
  [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);
me.uv_layers.new();
const mat = D.materials.new('Mat'); mat.use_nodes = true;
const nt = mat.node_tree, bsdf = nt.nodes.get('Principled BSDF');
for (const [name, input] of [['AImg', 'Base Color'], ['BImg', 'Roughness']]) {
  const img = D.images.new(name, 16, 16);
  img.pixels.foreach_set(new Float32Array(16 * 16 * 4).map((_, i) => (i * 37 % 255) / 255));
  const t = nt.nodes.new('ShaderNodeTexImage'); t.image = img;
  nt.links.new(t.outputs['Color'], bsdf.inputs[input]);
}
me.materials.append(mat);
s.collection.objects.link(D.objects.new('Cube', me));
return 0;
"#;

fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| {
            let path = e.unwrap().path();
            let bytes = std::fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect()
}

#[test]
fn a_publication_that_fails_part_way_puts_the_previous_export_back() {
    let dir = std::env::temp_dir().join(format!("ba_publish_rollback_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let at = dir.clone();
    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-publish-rollback");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            ..BaConfig::default()
        };
        let mut call = |cmd: &str, params: Value| {
            handlers.dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
        };
        call("session.reset", json!({})).unwrap();
        call("script.run", json!({"code": SCENE})).unwrap();
        let path = at.join("scene.gltf");
        call("asset.export", json!({"path": path})).unwrap();
        let before = snapshot(&at);
        let names: Vec<_> = before.keys().filter_map(|p| p.file_name()).collect();
        assert_eq!(names, ["AImg.png", "BImg.png", "scene.bin", "scene.gltf"]);
        // The next export differs in every file: moved geometry, smaller images.
        call(
            "script.run",
            json!({"code": "D.meshes.get('M').vertices[0].co = [-2, -1, -1]; return 0;"}),
        )
        .unwrap();
        let next = json!({"path": path, "max_texture_edge": 8});
        for index in 0..4 {
            fail_publish_rename_at(index);
            let error = call("asset.export", next.clone()).unwrap_err();
            assert_eq!(error.code, ErrorCode::BlenderError, "{error:?}");
            assert!(
                error.message.contains("(injected)")
                    && error.message.contains("previous export is unchanged"),
                "rename {index}: {error:?}"
            );
            assert!(
                snapshot(&at) == before,
                "rename {index} failing changed the previous export"
            );
        }
        // Without the failure every file is replaced.
        call("asset.export", next).unwrap();
        let after = snapshot(&at);
        assert_eq!(
            after.keys().collect::<Vec<_>>(),
            before.keys().collect::<Vec<_>>()
        );
        for (file, bytes) in &after {
            assert_ne!(bytes, &before[file], "{} did not change", file.display());
        }
    });
    let _ = std::fs::remove_dir_all(&dir);
}

/// The steps a publication went through, each with what the observer saw.
fn observe<T: 'static>(
    seen: &std::rc::Rc<std::cell::RefCell<Vec<(String, T)>>>,
    look: impl Fn(&Path) -> T + 'static,
) -> ba_commands::handlers::asset_gltf::PublishObserver {
    let seen = seen.clone();
    Box::new(move |step, staging| seen.borrow_mut().push((step.to_string(), look(staging))))
}

#[test]
fn a_glb_replaces_its_destination_in_one_rename() {
    use ba_commands::handlers::asset_gltf::observe_publish_steps;
    let dir = std::env::temp_dir().join(format!("ba_publish_glb_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let at = dir.clone();
    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-publish-glb");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            ..BaConfig::default()
        };
        let mut call = |cmd: &str, params: Value| {
            handlers.dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
        };
        call("session.reset", json!({})).unwrap();
        call("script.run", json!({"code": SCENE})).unwrap();
        let path = at.join("scene.glb");
        call("asset.export", json!({"path": path})).unwrap();
        let previous = std::fs::read(&path).unwrap();
        // At every step the destination is a whole file: the previous one, then the new one.
        let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let dest = path.clone();
        observe_publish_steps(Some(observe(&seen, move |_| std::fs::read(&dest).ok())));
        call(
            "script.run",
            json!({"code": "D.meshes.get('M').vertices[0].co = [-2, -1, -1]; return 0;"}),
        )
        .unwrap();
        call("asset.export", json!({"path": path})).unwrap();
        observe_publish_steps(None);
        let now = std::fs::read(&path).unwrap();
        assert_ne!(now, previous);
        let steps: Vec<(String, Option<Vec<u8>>)> = seen.borrow().clone();
        let names: Vec<&str> = steps.iter().map(|(s, _)| s.as_str()).collect();
        assert_eq!(names, ["checked", "renaming", "published"]);
        for (step, bytes) in &steps {
            let expected = if step == "published" { &now } else { &previous };
            assert!(
                bytes.as_ref() == Some(expected),
                "at {step} the destination was not whole"
            );
        }
        // A failed rename leaves the previous file.
        fail_publish_rename_at(0);
        call(
            "script.run",
            json!({"code": "D.meshes.get('M').vertices[0].co = [-3, -1, -1]; return 0;"}),
        )
        .unwrap();
        let error = call("asset.export", json!({"path": path})).unwrap_err();
        assert!(
            error.message.contains("previous file is unchanged"),
            "{error:?}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), now);
        assert_eq!(std::fs::read_dir(&at).unwrap().count(), 1);
    });
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_multi_file_publication_sets_the_previous_files_aside_under_their_names() {
    use ba_commands::handlers::asset_gltf::observe_publish_steps;
    let dir = std::env::temp_dir().join(format!("ba_publish_names_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let at = dir.clone();
    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-publish-names");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            ..BaConfig::default()
        };
        let mut call = |cmd: &str, params: Value| {
            handlers.dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
        };
        call("session.reset", json!({})).unwrap();
        call("script.run", json!({"code": SCENE})).unwrap();
        let path = at.join("scene.gltf");
        call("asset.export", json!({"path": path})).unwrap();
        let previous = snapshot(&at);
        // At "set aside", .ba-previous/ holds the previous files under their own names and bytes,
        // in a staging directory named after the export.
        let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        observe_publish_steps(Some(observe(&seen, |staging| {
            let name = staging.file_name().unwrap().to_string_lossy().into_owned();
            let aside = staging.join(".ba-previous");
            let files = aside.is_dir().then(|| snapshot(&aside));
            (name, files)
        })));
        call("asset.export", json!({"path": path, "max_texture_edge": 8})).unwrap();
        observe_publish_steps(None);
        let steps = seen.borrow();
        let names: Vec<&str> = steps.iter().map(|(s, _)| s.as_str()).collect();
        assert_eq!(names, ["checked", "set aside", "published"]);
        let (staging, aside) = &steps[1].1;
        let hex = staging
            .strip_prefix(".ba-export-scene-")
            .unwrap_or_else(|| panic!("{staging}"));
        assert!(
            hex.len() == 16 && hex.chars().all(|c| c.is_ascii_hexdigit()),
            "{staging}"
        );
        let aside = aside.as_ref().expect(".ba-previous");
        let by_name: BTreeMap<String, &Vec<u8>> = aside
            .iter()
            .map(|(p, b)| (p.file_name().unwrap().to_string_lossy().into_owned(), b))
            .collect();
        let expected: BTreeMap<String, &Vec<u8>> = previous
            .iter()
            .map(|(p, b)| (p.file_name().unwrap().to_string_lossy().into_owned(), b))
            .collect();
        assert_eq!(by_name, expected);
    });
    let _ = std::fs::remove_dir_all(&dir);
}
