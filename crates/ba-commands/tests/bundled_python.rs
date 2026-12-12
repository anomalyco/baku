//! The lib ships no CPython at all: no interpreter directory, no libpython, and no Python C API
//! symbol in libbaku or in the OpenUSD it loads. Nothing in Baku runs Python, so the exporters
//! that Blender writes in Python are native here (asset.export's glTF and FBX crates), and this
//! test proves they work with zero CPython present. GPU-free.
#![cfg(all(unix, feature = "script"))]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::json;
use std::path::{Path, PathBuf};

/// The lib tree the loaded library sits in.
fn lib_dir() -> PathBuf {
    blender_sys::loaded_lib_path()
        .parent()
        .expect("lib dir")
        .to_path_buf()
}

/// Every file under `dir` whose name matches `wanted`.
fn files_named(dir: &Path, wanted: impl Fn(&str) -> bool) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut todo = vec![dir.to_path_buf()];
    while let Some(path) = todo.pop() {
        for entry in std::fs::read_dir(&path).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                todo.push(path);
            } else if path
                .file_name()
                .is_some_and(|name| wanted(&name.to_string_lossy()))
            {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

#[test]
fn the_lib_ships_no_cpython_and_the_exporters_are_native() {
    let lib_dir = lib_dir();

    // No bundled interpreter, at any of the paths Blender's own install would use.
    let python = lib_dir.join("5.3/python");
    assert!(
        !python.exists(),
        "{} exists: the lib must carry no CPython",
        python.display()
    );

    // No libpython anywhere in the tree, static or shared.
    let libpythons: Vec<_> = files_named(&lib_dir, |name| {
        name.starts_with("libpython") || name.starts_with("python3")
    });
    assert_eq!(
        libpythons,
        Vec::<PathBuf>::new(),
        "libpython in {}",
        lib_dir.display()
    );

    // No Python sources either: not one .py file is installed (the Cycles kernels are .cubin/.ptx).
    let python_sources = files_named(&lib_dir, |name| name.ends_with(".py"));
    assert_eq!(
        python_sources,
        Vec::<PathBuf>::new(),
        "Python sources in {}",
        lib_dir.display()
    );

    // The library and the OpenUSD it loads import and export no Python C API symbol, and do not
    // link a libpython. Each check first proves the file carries symbol names at all.
    let usd = files_named(&lib_dir, |name| name.starts_with("libusd_ms."));
    assert_eq!(usd.len(), 1, "libusd_ms under {}", lib_dir.display());
    let lib = blender_sys::loaded_lib_path();
    for (path, known) in [(lib.clone(), "ba_init"), (usd[0].clone(), "UsdStage")] {
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert!(
            contains(&bytes, known.as_bytes()),
            "{} carries no symbol names to check",
            path.display()
        );
        for needle in ["Py_Initialize", "PyRun_", "PyEval_", "libpython"] {
            assert!(
                !contains(&bytes, needle.as_bytes()),
                "{} carries {needle}",
                path.display()
            );
        }
    }

    // Blender's Python exporters are native crates here: a triangle exports as GLB and FBX with
    // no interpreter to run them.
    let eng = BlenderEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("test-bundled-python");
    let mut cfg = BaConfig::default();
    let root = std::env::temp_dir().join(format!("ba-bundled-python-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let params = json!({"code": "await ba.session.reset({});
const me = D.meshes.new('M');
me.from_pydata([[0,0,0],[1,0,0],[0,1,0]], [], [[0,1,2]]);
C.scene.collection.objects.link(D.objects.new('Tri', me));
await ba.asset.export({path: params.dir + '/tri.glb', objects: ['Tri']});
await ba.asset.export({path: params.dir + '/tri.fbx', objects: ['Tri']});
return null;",
        "params": {"dir": root}});
    handlers
        .dispatch("script.run", &params, &eng, &mut state, &mut cfg, &specs)
        .unwrap_or_else(|e| panic!("{e:?}"));
    let glb: Vec<u8> = std::fs::read(root.join("tri.glb")).unwrap();
    let fbx: Vec<u8> = std::fs::read(root.join("tri.fbx")).unwrap();
    let _ = std::fs::remove_dir_all(&root);
    assert_eq!(&glb[..4], b"glTF", "GLB magic");
    assert!(fbx.starts_with(b"Kaydara FBX Binary"), "FBX header");
}
