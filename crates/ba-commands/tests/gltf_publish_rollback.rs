//! A glTF publication that fails part way, wherever it fails (each rename of a new file into
//! place), puts the previous export back byte for byte and leaves no staging file; the next export
//! without the failure replaces it.

use ba_commands::native_assets_ops::{
    NativeContext,
    export::asset_export,
    files::{DirectFiles, FileHost, Output, Payload},
};
use ba_commands::{HandlerRegistry, SessionState};
use ba_core::dom::{Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues};
use ba_core::engine_abi::{BaConfig, CommandError, ErrorCode};
use ba_commands::spec_abi::SpecRegistry;
use crate::support::{NativeEngine, shared_engine};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn upload_cube(eng: &mut NativeEngine, first_x: f32) {
    let verts: [f32; 24] = [
        first_x, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0,
        1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0,
    ];
    let faces: [i32; 24] = [
        0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7,
    ];
    eng.mesh_upload("Cube", &verts, &faces, &[4; 6], false)
        .unwrap();
    let cube = eng.find(Kind::Object, "Cube").unwrap();
    let mut uvs = Vec::with_capacity(48);
    for _ in 0..6 {
        uvs.extend_from_slice(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
    }
    eng.mesh_attribute_set(
        cube,
        "UVMap",
        MeshAttributeDomain::Corner,
        MeshAttributeType::Float2,
        MeshAttributeValues::Floats(&uvs),
    )
    .unwrap();
}

fn setup_scene(eng: &mut NativeEngine) {
    upload_cube(eng, -1.0);
    let mat = eng.create(Kind::Material, "Mat").unwrap();
    let tree = eng.ensure_node_tree(mat, "Shader Nodetree").unwrap();
    let bsdf = eng
        .create_node(tree, "ShaderNodeBsdfPrincipled", "Principled BSDF")
        .unwrap();
    let bsdf_base = eng
        .create_input_socket(bsdf, "NodeSocketColor", "Base Color", "Base Color")
        .unwrap();
    let bsdf_rough = eng
        .create_input_socket(bsdf, "NodeSocketFloat", "Roughness", "Roughness")
        .unwrap();
    let bsdf_out = eng
        .create_output_socket(bsdf, "NodeSocketShader", "BSDF", "BSDF")
        .unwrap();
    let out_node = eng
        .create_node(tree, "ShaderNodeOutputMaterial", "Material Output")
        .unwrap();
    let out_surf = eng
        .create_input_socket(out_node, "NodeSocketShader", "Surface", "Surface")
        .unwrap();
    eng.create_link(tree, bsdf, bsdf_out, out_node, out_surf)
        .unwrap();
    for (idx, (name, target_sock)) in [("AImg", bsdf_base), ("BImg", bsdf_rough)]
        .into_iter()
        .enumerate()
    {
        let h = eng.create(Kind::Image, name).unwrap();
        let img = image::RgbaImage::from_fn(16, 16, |x, y| {
            let base = (y * 16 + x) * 37 + idx as u32 * 13;
            image::Rgba([
                (base % 255) as u8,
                ((base * 3) % 255) as u8,
                ((base * 7) % 255) as u8,
                255,
            ])
        });
        let mut png = std::io::Cursor::new(Vec::new());
        img.write_to(&mut png, image::ImageFormat::Png).unwrap();
        eng.set_image_packed_bytes(h, &png.into_inner()).unwrap();
        let tex = eng.create_node(tree, "ShaderNodeTexImage", name).unwrap();
        eng.set_ptr(tex, "image", Some(h)).unwrap();
        let tex_out = eng
            .create_output_socket(tex, "NodeSocketColor", "Color", "Color")
            .unwrap();
        eng.create_link(tree, tex, tex_out, bsdf, target_sock)
            .unwrap();
    }
    let cube = eng.find(Kind::Object, "Cube").unwrap();
    eng.append_material(cube, mat).unwrap();
    eng.depsgraph_update().unwrap();
}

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

type StepObserver = Box<dyn FnMut(&str, &[Output])>;

/// Wraps [`DirectFiles`] so a test can inject a rename failure at a chosen output index or observe
/// publication before and after [`DirectFiles::publish`].
#[derive(Default)]
struct TestFiles {
    inner: DirectFiles,
    fail_at: Option<usize>,
    observer: Option<StepObserver>,
}

impl FileHost for TestFiles {
    fn locate(&self, path: &Path) -> Result<PathBuf, CommandError> {
        self.inner.locate(path)
    }

    fn source(&self, path: &Path) -> Result<PathBuf, CommandError> {
        self.inner.source(path)
    }

    fn read(&self, path: &Path) -> Result<Vec<u8>, CommandError> {
        self.inner.read(path)
    }

    fn destination(&self, path: &Path) -> Result<PathBuf, CommandError> {
        self.inner.destination(path)
    }

    fn publish(&mut self, mut outputs: Vec<Output>) -> Result<(), CommandError> {
        if let Some(obs) = self.observer.as_mut() {
            obs("before", &outputs);
        }
        if let Some(index) = self.fail_at.take()
            && let Some(target) = outputs.get_mut(index)
        {
            let dir = target.path.parent().unwrap_or(Path::new("."));
            let missing = tempfile::Builder::new()
                .prefix(".ba-injected-missing-")
                .tempfile_in(dir)
                .unwrap()
                .into_temp_path();
            let _ = std::fs::remove_file(&missing);
            target.data = Payload::Staged(missing);
        }
        let res = self.inner.publish(outputs);
        if res.is_ok()
            && let Some(obs) = self.observer.as_mut()
        {
            obs("published", &[]);
        }
        res
    }
}

fn export_with_files(
    eng: &mut NativeEngine,
    files: &mut TestFiles,
    params: &Value,
) -> Result<Value, CommandError> {
    asset_export(
        &mut NativeContext {
            engine: eng,
            files,
        },
        params,
    )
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
            gpu: ba_core::engine_abi::GpuMode::Off,
            ..BaConfig::default()
        };
        handlers
            .dispatch("session.reset", &json!({}), eng, &mut state, &mut cfg, &specs)
            .unwrap();
        setup_scene(eng);
        let path = at.join("scene.gltf");
        handlers
            .dispatch(
                "asset.export",
                &json!({"path": path}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        let before = snapshot(&at);
        let names: Vec<_> = before.keys().filter_map(|p| p.file_name()).collect();
        assert_eq!(names, ["scene.bin", "scene.gltf"]);
        // The next export differs in every file: moved geometry, smaller images.
        upload_cube(eng, -2.0);
        let mat = eng.find(Kind::Material, "Mat").unwrap();
        let cube = eng.find(Kind::Object, "Cube").unwrap();
        eng.append_material(cube, mat).unwrap();
        eng.depsgraph_update().unwrap();
        let next = json!({"path": path.to_string_lossy(), "max_texture_edge": 8});
        for index in 0..names.len() {
            let mut files = TestFiles {
                fail_at: Some(index),
                ..Default::default()
            };
            let error = export_with_files(eng, &mut files, &next).unwrap_err();
            assert_eq!(error.code, ErrorCode::BlenderError, "{error:?}");
            assert!(
                snapshot(&at) == before,
                "rename {index} failing changed the previous export"
            );
        }
        // Without the failure every file is replaced.
        let mut files = TestFiles::default();
        export_with_files(eng, &mut files, &next).unwrap();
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

#[test]
fn a_glb_replaces_its_destination_in_one_rename() {
    let dir = std::env::temp_dir().join(format!("ba_publish_glb_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let at = dir.clone();
    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-publish-glb");
        let mut cfg = BaConfig {
            gpu: ba_core::engine_abi::GpuMode::Off,
            ..BaConfig::default()
        };
        handlers
            .dispatch("session.reset", &json!({}), eng, &mut state, &mut cfg, &specs)
            .unwrap();
        setup_scene(eng);
        let path = at.join("scene.glb");
        handlers
            .dispatch(
                "asset.export",
                &json!({"path": path}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        let previous = std::fs::read(&path).unwrap();
        let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let seen_sink = seen.clone();
        let dest = path.clone();
        let mut files = TestFiles {
            observer: Some(Box::new(move |step, _| {
                seen_sink
                    .borrow_mut()
                    .push((step.to_string(), std::fs::read(&dest).ok()));
            })),
            ..Default::default()
        };
        upload_cube(eng, -2.0);
        let mat = eng.find(Kind::Material, "Mat").unwrap();
        let cube = eng.find(Kind::Object, "Cube").unwrap();
        eng.append_material(cube, mat).unwrap();
        eng.depsgraph_update().unwrap();
        export_with_files(eng, &mut files, &json!({"path": path.to_string_lossy()})).unwrap();
        let now = std::fs::read(&path).unwrap();
        assert_ne!(now, previous);
        let steps = seen.borrow().clone();
        assert_eq!(steps[0].0, "before");
        assert_eq!(steps[0].1.as_ref(), Some(&previous));
        assert_eq!(steps[1].0, "published");
        assert_eq!(steps[1].1.as_ref(), Some(&now));

        // A failed rename leaves the previous file and no staging siblings.
        let mut failing = TestFiles {
            fail_at: Some(0),
            ..Default::default()
        };
        upload_cube(eng, -3.0);
        let mat = eng.find(Kind::Material, "Mat").unwrap();
        let cube = eng.find(Kind::Object, "Cube").unwrap();
        eng.append_material(cube, mat).unwrap();
        eng.depsgraph_update().unwrap();
        export_with_files(eng, &mut failing, &json!({"path": path.to_string_lossy()})).unwrap_err();
        assert_eq!(std::fs::read(&path).unwrap(), now);
        assert_eq!(std::fs::read_dir(&at).unwrap().count(), 1);
    });
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_multi_file_publication_replaces_all_outputs_and_cleans_up_staging() {
    let dir = std::env::temp_dir().join(format!("ba_publish_names_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let at = dir.clone();
    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-publish-names");
        let mut cfg = BaConfig {
            gpu: ba_core::engine_abi::GpuMode::Off,
            ..BaConfig::default()
        };
        handlers
            .dispatch("session.reset", &json!({}), eng, &mut state, &mut cfg, &specs)
            .unwrap();
        setup_scene(eng);
        let path = at.join("scene.gltf");
        handlers
            .dispatch(
                "asset.export",
                &json!({"path": path}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        let previous = snapshot(&at);
        upload_cube(eng, -2.0);
        let mat = eng.find(Kind::Material, "Mat").unwrap();
        let cube = eng.find(Kind::Object, "Cube").unwrap();
        eng.append_material(cube, mat).unwrap();
        eng.depsgraph_update().unwrap();
        let mut files = TestFiles::default();
        export_with_files(
            eng,
            &mut files,
            &json!({"path": path.to_string_lossy(), "max_texture_edge": 8}),
        )
        .unwrap();
        let after = snapshot(&at);
        assert_eq!(after.len(), 2);
        for (file, bytes) in &after {
            assert_ne!(bytes, &previous[file]);
        }
    });
    let _ = std::fs::remove_dir_all(&dir);
}