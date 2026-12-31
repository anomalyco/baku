//! Hair curves and extension actors on an engine-backed scene.

use ba_core::dom::{Kind, NativeEngine};
use ba_data_abi::ext::eval_v3::decode_eval;
use ba_data_abi::ext::native_v2::{host_target_triple, target_lib_filenames};
use ba_ffi::*;
use std::ffi::{CString, c_char};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

fn blood_version(path: &Path) -> (u32, u32, u32) {
    let out = Command::new(path)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("failed to run {} --version: {e}", path.display()));
    assert!(
        out.status.success(),
        "{} --version failed: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("blood "))
        .unwrap_or_else(|| panic!("unexpected blood --version output: {text:?}"));
    let token = line
        .trim_start_matches("blood")
        .split_whitespace()
        .next()
        .expect("missing version token");
    let mut parts = token.split('.');
    let major = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .expect("major version");
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .expect("minor version");
    let patch = parts
        .next()
        .map(|s| s.split(|c: char| !c.is_ascii_digit()).next().unwrap_or(""))
        .and_then(|s| s.parse::<u32>().ok())
        .expect("patch version");
    (major, minor, patch)
}

fn find_blood() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("BLOOD_BIN").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(explicit);
        assert!(
            path.is_file(),
            "BLOOD_BIN points to a missing file: {}",
            path.display()
        );
        let version = blood_version(&path);
        assert!(
            version >= (0, 0, 26),
            "BLOOD_BIN {} is blood {}.{}.{}, require >= 0.0.26",
            path.display(),
            version.0,
            version.1,
            version.2
        );
        return Some(path);
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(if cfg!(windows) { "blood.exe" } else { "blood" });
        if candidate.is_file() && blood_version(&candidate) >= (0, 0, 26) {
            return Some(candidate);
        }
    }
    None
}

fn copy_dir(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let target = dst.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn ok(status: BaStatus) {
    assert_eq!(status, BaStatus::Ok, "{}", last_error_string());
}

fn c(text: &str) -> CString {
    CString::new(text).unwrap()
}

fn build(out: &Path, package: &str, library: &str, blood: &Path) -> PathBuf {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    let source = repo.join("blood/ba-ext/testdata").join(package);
    let dir = out.join(library);
    copy_dir(&source, &dir);
    let target = host_target_triple();
    let filename = target_lib_filenames(library, &target)
        .into_iter()
        .next()
        .expect("host target library filename");
    let out_lib = dir.join("lib").join(&target).join(filename);
    std::fs::create_dir_all(out_lib.parent().unwrap()).unwrap();
    let output = Command::new(blood)
        .args([
            "--no-color",
            "build",
            package,
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&out_lib)
        .current_dir(&dir)
        .env("BLOOD_TOOLCHAIN", "local")
        .output()
        .expect("spawn blood build");
    assert!(
        output.status.success(),
        "blood build failed for {package}:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        out_lib.is_file(),
        "blood build did not produce {}",
        out_lib.display()
    );
    dir
}

/// Load both test extensions once: the registry is process-wide.
fn extensions() -> &'static Path {
    static DIR: OnceLock<tempfile::TempDir> = OnceLock::new();
    DIR.get_or_init(|| {
        let blood = find_blood().expect("blood >= 0.0.26 not found via BLOOD_BIN or PATH");
        let dir = tempfile::tempdir().unwrap();
        for (package, library) in [
            ("actor_ext", "baku_test_actor"),
            ("test_ext", "baku_test_ext"),
            ("sim_ext", "baku_test_sim"),
            ("links_ext", "baku_test_links"),
        ] {
            let pkg_dir = build(dir.path(), package, library, &blood);
            let package = c(pkg_dir.to_str().unwrap());
            let mut id = [0u8; 64];
            let mut len = 0;
            ok(unsafe { ba_ext_load(package.as_ptr(), id.as_mut_ptr(), id.len(), &mut len) });
        }
        dir
    })
    .path()
}

fn on<T>(engine: &mut NativeEngine, f: impl FnOnce(u64) -> T) -> T {
    with_engine_scene(engine, f).0
}

const EVAL: *const c_char = c"baku.test_actor.eval".as_ptr();

fn state(strands: u32) -> Vec<u8> {
    let mut out = Vec::new();
    for v in [0x314C_4146u32, strands, 5, 0.3f32.to_bits()] {
        out.extend(v.to_le_bytes());
    }
    out
}

fn bind(engine: &mut NativeEngine, name: &str, strands: u32) {
    extensions();
    let (name, state) = (c(name), state(strands));
    on(engine, |s| {
        ok(unsafe {
            ba_actor_bind(
                s,
                name.as_ptr(),
                EVAL,
                state.as_ptr(),
                state.len(),
                std::ptr::null_mut(),
            )
        });
    });
}

fn vertices(engine: &NativeEngine, object: &str) -> Vec<[f32; 3]> {
    let object = engine.find(Kind::Object, object).unwrap();
    let mesh = engine.ptr(object, "data").unwrap().unwrap();
    engine.mesh_geometry(mesh).unwrap().positions
}

fn strand_points(engine: &NativeEngine, object: &str) -> Vec<f32> {
    let object = engine.find(Kind::Object, object).unwrap();
    let curves = engine.ptr(object, "data").unwrap().unwrap();
    engine.curves_attribute_get_floats(curves, "position", 3).unwrap()
}

fn widest(points: &[[f32; 3]]) -> f32 {
    points.iter().map(|p| p[0]).fold(f32::MIN, f32::max)
}

fn key(engine: &mut NativeEngine, name: &std::ffi::CStr, kind: u32, frames: &[f32], values: &[[f32; 4]], ids: &[u32], ipo: u32) {
    on(engine, |s| {
        ok(unsafe {
            ba_actor_channel_keys(
                s,
                c"Leaner".as_ptr(),
                name.as_ptr(),
                kind,
                frames.as_ptr(),
                values.as_flattened().as_ptr(),
                if ids.is_empty() { std::ptr::null() } else { ids.as_ptr() },
                frames.len(),
                ipo,
            )
        });
    });
}

fn channel(engine: &mut NativeEngine, name: &std::ffi::CStr, frame: f32) -> BaChannelValue {
    let mut out = BaChannelValue::default();
    on(engine, |s| {
        ok(unsafe { ba_actor_channel_get(s, c"Leaner".as_ptr(), name.as_ptr(), frame, &mut out) });
    });
    out
}

fn assets(engine: &NativeEngine, magic: &[u8]) -> Vec<Vec<u8>> {
    let scene = ba_core::scene::rebuild(&engine.snapshot()).unwrap();
    scene
        .assets
        .0
        .values()
        .filter(|bytes| bytes.starts_with(magic))
        .map(|bytes| bytes.as_slice().to_vec())
        .collect()
}

fn hair(scene: u64) -> (u32, u32) {
    let (mut mat, mut node, mut attribute, mut id) = (0, 0, 0, 0);
    let pbr = BaPbr {
        base_color: [0.3, 0.2, 0.1],
        roughness: 0.4,
        ior: 1.5,
        ..Default::default()
    };
    let xyz: Vec<f32> = (0..3)
        .flat_map(|s| (0..4).flat_map(move |k| [s as f32 * 0.1, 0.0, k as f32 * 0.1]))
        .collect();
    let radius: Vec<f32> = (0..12).map(|i| 0.01 * (1.0 - (i % 4) as f32 / 4.0)).collect();
    let uv = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6];
    let shade = [0.0f32, 0.5, 1.0];
    unsafe {
        ok(ba_scene_pbr(scene, c"Hair".as_ptr(), &pbr, &mut mat));
        ok(ba_shader_node_add(scene, mat, c"principled_hair".as_ptr(), &mut node));
        ok(ba_shader_node_add(scene, mat, c"attribute".as_ptr(), &mut attribute));
        ok(ba_shader_set_str(scene, mat, attribute, c"attribute".as_ptr(), c"shade".as_ptr()));
        ok(ba_shader_link(scene, mat, attribute, c"fac".as_ptr(), node, c"melanin".as_ptr()));
        ok(ba_shader_link(scene, mat, node, c"BSDF".as_ptr(), 0, c"surface".as_ptr()));
        ok(ba_scene_curves_uv(
            scene,
            c"Patch".as_ptr(),
            mat,
            xyz.as_ptr(),
            radius.as_ptr(),
            12,
            [0u32, 4, 8, 12].as_ptr(),
            3,
            uv.as_ptr(),
            &mut id,
        ));
        ok(ba_curves_set_attribute(scene, id, c"shade".as_ptr(), 1, 1, shade.as_ptr(), 3));
    }
    (id, mat)
}

#[test]
fn curves_are_data_blocks_that_update_in_place_and_reload() {
    let mut engine = NativeEngine::new().unwrap();
    let id = on(&mut engine, |s| {
        let (id, _) = hair(s);
        let mut kind = 0;
        ok(unsafe { ba_object_kind(s, id, &mut kind) });
        assert_eq!(kind, BA_OBJ_CURVES);
        id
    });
    let object = engine.find(Kind::Object, "Patch").unwrap();
    let curves = engine.ptr(object, "data").unwrap().unwrap();
    assert_eq!(engine.kind(curves).unwrap(), Kind::Curves);
    let radii = engine.curves_attribute_get_floats(curves, "radius", 1).unwrap();
    assert!(radii[0] > radii[3]);
    assert_eq!(assets(&engine, b"BAHAIR01").len(), 1);
    let table = assets(&engine, b"BAHAIR03");
    assert_eq!(table.len(), 1);
    assert!(table[0].windows(5).any(|w| w == b"shade"));

    let size = engine.exact_save().len();
    on(&mut engine, |_| ());
    let moved = [0.25f32; 36];
    let ((), _) = with_engine_scene(&mut engine, |s| {
        let mut found = 0;
        ok(unsafe { ba_scene_find_object(s, c"Patch".as_ptr(), &mut found) });
        ok(unsafe { ba_curves_update(s, found, moved.as_ptr(), std::ptr::null(), 12) });
        assert_eq!(
            unsafe { ba_curves_update(s, found, moved.as_ptr(), std::ptr::null(), 11) },
            BaStatus::InvalidArgument
        );
    });
    let _ = id;
    assert_eq!(engine.exact_save().len(), size);
    assert_eq!(strand_points(&engine, "Patch"), moved);
    // Static values keep their bytes while the strands move.
    assert_eq!(assets(&engine, b"BAHAIR03"), table);

    let reopened = NativeEngine::from_bytes(engine.exact_save()).unwrap();
    assert_eq!(strand_points(&reopened, "Patch"), moved);
    let object = reopened.find(Kind::Object, "Patch").unwrap();
    let curves = reopened.ptr(object, "data").unwrap().unwrap();
    assert_eq!(
        reopened
            .curves_attribute_get_floats(curves, "surface_uv_coordinate", 2)
            .unwrap(),
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    );
    assert_eq!(reopened.material_slots(curves).unwrap().len(), 1);
}

#[test]
fn document_scene_saves_strands_as_curves() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("strands.blend");
    let file = c(path.to_str().unwrap());
    let mut s = 0;
    ok(unsafe { ba_scene_new(&mut s) });
    hair(s);
    ok(unsafe { ba_scene_save_blend(s, file.as_ptr()) });
    ok(unsafe { ba_scene_free(s) });
    let engine = NativeEngine::open(&path).unwrap();
    assert_eq!(strand_points(&engine, "Patch").len(), 36);
    let object = engine.find(Kind::Object, "Patch").unwrap();
    let curves = engine.ptr(object, "data").unwrap().unwrap();
    assert_eq!(engine.kind(curves).unwrap(), Kind::Curves);
    assert_eq!(
        engine.curves_attribute_get_floats(curves, "shade", 1).unwrap(),
        [0.0, 0.5, 1.0]
    );
}

#[test]
fn an_actor_follows_the_frame_its_state_and_undo() {
    let mut engine = NativeEngine::new().unwrap();
    bind(&mut engine, "Leaner", 40);
    let names = ["TestActor.Top", "TestActor.Base", "TestActor.Strands"];
    for name in names {
        engine.find(Kind::Material, name).unwrap();
    }
    let rest = vertices(&engine, "Leaner.Body");
    let object = engine.find(Kind::Object, "Leaner.Body").unwrap();
    let mesh = engine.ptr(object, "data").unwrap().unwrap();
    assert_eq!(engine.material_slots(mesh).unwrap().len(), 2);
    let attributes: Vec<_> = engine
        .mesh_attributes(mesh)
        .unwrap()
        .into_iter()
        .map(|a| a.name)
        .collect();
    assert!(attributes.iter().any(|n| n == "UVMap") && attributes.iter().any(|n| n == "height"));

    key(&mut engine, c"sway", 0, &[0., 10.], &[[0.; 4], [1., 0., 0., 0.]], &[], 0);
    assert_eq!(channel(&mut engine, c"sway", 5.).v[0], 0.5);
    engine.frame_set(0).unwrap();
    engine.flush_deferred().unwrap();
    assert_eq!(vertices(&engine, "Leaner.Body"), rest);
    let strands = strand_points(&engine, "Leaner.Strands");
    let size = engine.exact_save().len();

    let start = engine.checkpoint();
    let revision = engine.authored_rev();
    engine.frame_set(10).unwrap();
    let leaning = vertices(&engine, "Leaner.Body");
    assert!(widest(&leaning) > widest(&rest) + 0.2);
    assert_ne!(strand_points(&engine, "Leaner.Strands"), strands);
    // Only buffers changed: same file layout, same author revision.
    assert_eq!(engine.exact_save().len(), size);
    assert_eq!(engine.authored_rev(), revision);
    engine.frame_set_subframe(4, 0.5).unwrap();
    let between = widest(&vertices(&engine, "Leaner.Body"));
    assert!(between > widest(&rest) && between < widest(&leaning));
    engine.restore(&start).unwrap();
    assert_eq!(vertices(&engine, "Leaner.Body"), rest);

    // A different strand count is a new topology for that part only.
    let next = state(25);
    on(&mut engine, |s| {
        ok(unsafe {
            ba_ext_state_set(
                s,
                c"Leaner".as_ptr(),
                c"baku.test_actor.v1".as_ptr(),
                next.as_ptr(),
                next.len(),
            )
        });
        ok(unsafe { ba_actor_update(s, c"Leaner".as_ptr()) });
        let mut n = 0;
        let mut ids = [0u32; 8];
        ok(unsafe { ba_actor_parts(s, c"Leaner".as_ptr(), ids.as_mut_ptr(), 8, &mut n) });
        assert_eq!(n, 2);
    });
    assert_eq!(strand_points(&engine, "Leaner.Strands").len(), 25 * 5 * 3);

    // Another process opens the file and scrubs it.
    let mut reopened = NativeEngine::from_bytes(engine.exact_save()).unwrap();
    reopened.frame_set(10).unwrap();
    assert_eq!(vertices(&reopened, "Leaner.Body"), leaning);

    on(&mut engine, |s| ok(unsafe { ba_actor_unbind(s, c"Leaner".as_ptr(), 0) }));
    assert!(engine.find(Kind::Object, "Leaner.Body").is_err());
    assert!(engine.find(Kind::Object, "Leaner.Strands").is_err());
    engine.find(Kind::Object, "Leaner").unwrap();
}

#[test]
fn channels_key_every_kind_and_step_or_blend() {
    let mut engine = NativeEngine::new().unwrap();
    bind(&mut engine, "Leaner", 10);
    let half = std::f32::consts::FRAC_1_SQRT_2;
    // The second key is the same turn with its sign flipped.
    key(
        &mut engine,
        c"turn",
        2,
        &[0., 10.],
        &[[0., 0., 0., 1.], [0., 0., -half, -half]],
        &[],
        0,
    );
    let q = channel(&mut engine, c"turn", 5.).v;
    assert!((q[2] - 0.3826834).abs() < 1e-3 && (q[3] - 0.9238795).abs() < 1e-3, "{q:?}");

    key(&mut engine, c"mode", 3, &[1., 6.], &[[0.; 4]; 2], &[4, 9], 0);
    assert_eq!(channel(&mut engine, c"mode", 5.9).id, 4);
    assert_eq!(channel(&mut engine, c"mode", 6.).id, 9);

    key(
        &mut engine,
        c"wave",
        4,
        &[0., 24.],
        &[[0.25, 1., 0., 0.], [0., 2., 0.5, 0.]],
        &[1, 2],
        0,
    );
    let clip = channel(&mut engine, c"wave", 30.);
    assert_eq!((clip.id, clip.previous_id), (2, 1));
    assert!((clip.v[0] - 0.5).abs() < 1e-5 && (clip.v[1] - 1.5).abs() < 1e-5);
    assert!((clip.v[2] - 0.5).abs() < 1e-5);
    assert_eq!(channel(&mut engine, c"wave", 36.).previous_id, u32::MAX);

    // Unknown channels on an actor with declared channels fail loudly and list valid names.
    on(&mut engine, |s| unsafe {
        let frames = [0.0f32];
        let vals = [1.0f32, 0.0, 0.0, 0.0];
        assert_eq!(
            ba_actor_channel_keys(
                s,
                c"Leaner".as_ptr(),
                c"look_at_x".as_ptr(),
                0,
                frames.as_ptr(),
                vals.as_ptr(),
                std::ptr::null(),
                1,
                1,
            ),
            BaStatus::InvalidArgument
        );
        let err = last_error_string();
        assert!(err.contains("look_at_x"), "error should name bad channel: {err}");
        for valid in ["sway", "turn", "wave", "mode"] {
            assert!(err.contains(valid), "error should list valid channel '{valid}': {err}");
        }
        assert_eq!(
            ba_actor_channel_set(s, c"Leaner".as_ptr(), c"extra".as_ptr(), 0, [0f32; 4].as_ptr(), 0),
            BaStatus::InvalidArgument
        );
        // Wrong kind on a declared channel fails loudly with expected/actual kind.
        assert_eq!(
            ba_actor_channel_set(s, c"Leaner".as_ptr(), c"sway".as_ptr(), 1, [0f32; 4].as_ptr(), 0),
            BaStatus::InvalidArgument
        );
        let kind_err = last_error_string();
        assert!(kind_err.contains("float") && kind_err.contains("vec3"), "got: {kind_err}");
        ok(ba_actor_channel_set(s, c"Leaner".as_ptr(), c"sway".as_ptr(), 0, [0.7f32, 0., 0., 0.].as_ptr(), 0));
        ok(ba_actor_channel_clear(s, c"Leaner".as_ptr(), c"turn".as_ptr()));
    });
    assert_eq!(channel(&mut engine, c"sway", 99.).v[0], 0.7);
    assert_eq!(channel(&mut engine, c"turn", 5.).v, [0., 0., 0., 1.]);
}

#[test]
fn an_open_shutter_samples_meshes_and_strands() {
    let mut engine = NativeEngine::new().unwrap();
    bind(&mut engine, "Leaner", 12);
    key(&mut engine, c"sway", 0, &[0., 4.], &[[0.; 4], [2., 0., 0., 0.]], &[], 0);
    let camera = BaCamera {
        eye: [0., -6., 1.],
        target: [0.; 3],
        lens_mm: 50.,
        focus_m: 0.,
        fstop: 0.,
        shutter: 0.5,
        shutter_open: 0.,
        shutter_close: 0.,
        continuous: 0,
    };
    on(&mut engine, |s| ok(unsafe { ba_scene_shot(s, 0, c"Shot".as_ptr(), &camera) }));
    engine.frame_set(2).unwrap();
    engine.flush_deferred().unwrap();
    let motion = assets(&engine, b"BAMOT001");
    assert_eq!(motion.len(), 1);
    for name in [&b"Leaner.Body"[..], b"Leaner.Strands"] {
        assert!(motion[0].windows(name.len()).any(|w| w == name));
    }
}

#[test]
fn libraries_list_and_apply() {
    let mut engine = NativeEngine::new().unwrap();
    bind(&mut engine, "Leaner", 10);
    let library = c"baku.test_actor.poses";
    let mut bytes = vec![0u8; 4096];
    let mut len = 0;
    ok(unsafe { ba_ext_library(library.as_ptr(), bytes.as_mut_ptr(), bytes.len(), &mut len) });
    let items = ba_data_abi::ext::eval_v3::decode_library(&bytes[..len]).unwrap();
    assert_eq!(items.len(), 3);
    assert_eq!((items[1].id.as_str(), items[1].category.as_str()), ("lean", "Still"));
    assert_eq!(items[0].thumb.len(), 4);
    let points = strand_points(&engine, "Leaner.Strands");
    on(&mut engine, |s| unsafe {
        let actor = c"Leaner".as_ptr();
        ok(ba_actor_apply(s, actor, library.as_ptr(), c"rest".as_ptr(), 0., 1));
        ok(ba_actor_apply(s, actor, library.as_ptr(), c"lean".as_ptr(), 8., 1));
        ok(ba_actor_apply(s, actor, library.as_ptr(), c"long".as_ptr(), 0., 0));
        assert_eq!(
            ba_actor_apply(s, actor, library.as_ptr(), c"absent".as_ptr(), 0., 0),
            BaStatus::Engine
        );
    });
    assert!((channel(&mut engine, c"sway", 4.).v[0] - 0.4).abs() < 1e-5);
    engine.flush_deferred().unwrap();
    assert_ne!(strand_points(&engine, "Leaner.Strands"), points);
}

#[test]
fn complete_output_reuses_nothing_and_the_package_root_is_known() {
    let dir = extensions();
    let mut engine = NativeEngine::new().unwrap();
    bind(&mut engine, "Leaner", 10);
    let mut bytes = vec![0u8; 1 << 20];
    let mut len = 0;
    on(&mut engine, |s| {
        ok(unsafe {
            ba_actor_eval(s, c"Leaner".as_ptr(), 3., bytes.as_mut_ptr(), bytes.len(), &mut len)
        });
    });
    let output = decode_eval(&bytes[..len]).unwrap();
    assert!(output.metrics.contains(&("topology_sent".into(), 2.)));
    assert_eq!(output.bones.len(), 1);
    assert!(output.meshes[0].collider && output.curves[0].sim.is_some());
    let mut root = vec![0u8; 4096];
    ok(unsafe { ba_ext_root(c"baku.test_actor".as_ptr(), root.as_mut_ptr(), root.len(), &mut len) });
    let expected = std::fs::canonicalize(dir.join("baku_test_actor")).unwrap();
    assert_eq!(&root[..len], expected.to_str().unwrap().as_bytes());
    let mut told = vec![0u8; 4096];
    ok(unsafe {
        ba_ext_call(
            0,
            c"baku.test_actor.root".as_ptr(),
            std::ptr::null(),
            0,
            told.as_mut_ptr(),
            told.len(),
            &mut len,
        )
    });
    assert_eq!(&told[..len], expected.to_str().unwrap().as_bytes());
}

#[test]
fn a_version_2_evaluator_binds_and_a_failed_bind_leaves_nothing() {
    extensions();
    let mut engine = NativeEngine::new().unwrap();
    on(&mut engine, |s| unsafe {
        ok(ba_actor_bind(
            s,
            c"Box".as_ptr(),
            c"baku.test_ext.eval".as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
        ));
        let bad = [0u8; 16];
        assert_ne!(
            ba_actor_bind(s, c"Broken".as_ptr(), EVAL, bad.as_ptr(), 16, std::ptr::null_mut()),
            BaStatus::Ok
        );
        assert_ne!(
            ba_actor_bind(s, c"Broken".as_ptr(), c"absent.eval".as_ptr(), std::ptr::null(), 0, std::ptr::null_mut()),
            BaStatus::Ok
        );
    });
    assert!(engine.find(Kind::Object, "Broken").is_err());
    let before = vertices(&engine, "Box.TestBox");
    engine.frame_set(50).unwrap();
    let after = vertices(&engine, "Box.TestBox");
    assert!(after[4][2] > before[4][2] + 0.3);
}

const SIM: *const c_char = c"baku.test_sim.eval".as_ptr();

fn swing(engine: &mut NativeEngine) {
    extensions();
    on(engine, |s| unsafe {
        let actor = c"Swinger".as_ptr();
        ok(ba_actor_bind(s, actor, SIM, std::ptr::null(), 0, std::ptr::null_mut()));
        let (frames, values) = ([1f32, 9., 17.], [[0f32; 4], [0.9, 0., 0., 0.], [0.; 4]]);
        ok(ba_actor_channel_keys(
            s,
            actor,
            c"shift".as_ptr(),
            0,
            frames.as_ptr(),
            values.as_flattened().as_ptr(),
            std::ptr::null(),
            3,
            1,
        ));
    });
}

fn bake(engine: &mut NativeEngine, first: i32, last: i32, path: Option<&Path>) -> BaStatus {
    let options = BaActorBake {
        struct_size: size_of::<BaActorBake>() as u32,
        first,
        last,
        settle: 12,
        guides: 500,
        wind: [0.; 3],
    };
    let path = path.map(|p| c(p.to_str().unwrap()));
    let path = path.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
    on(engine, |s| unsafe { ba_actor_bake(s, c"Swinger".as_ptr(), &options, path) })
}

fn bake_info(engine: &mut NativeEngine) -> BaActorBakeInfo {
    let mut out = BaActorBakeInfo::default();
    on(engine, |s| ok(unsafe { ba_actor_bake_info(s, c"Swinger".as_ptr(), &mut out) }));
    out
}

#[test]
fn a_refused_bake_leaves_the_actor_alone() {
    let mut engine = NativeEngine::new().unwrap();
    swing(&mut engine);
    assert_eq!(bake_info(&mut engine), BaActorBakeInfo::default());
    assert_ne!(bake(&mut engine, 5, 4, None), BaStatus::Ok);
    bind(&mut engine, "Leaner", 4);
    engine.frame_set(9).unwrap();
    assert!(widest(&vertices(&engine, "Swinger.Ball")) > 1.8);
}

#[test]
#[ignore = "requires GPU"]
fn baked_motion_plays_in_any_order_and_saves() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("take.bsc");
    let mut engine = NativeEngine::new().unwrap();
    swing(&mut engine);
    engine.frame_set(9).unwrap();
    let still = vertices(&engine, "Swinger.Sheet");
    let still_strands = strand_points(&engine, "Swinger.Fibres");
    engine.frame_set(3).unwrap();
    ok(bake(&mut engine, 1, 24, Some(&path)));
    assert_eq!(engine.frame(), 3);
    let info = bake_info(&mut engine);
    assert_eq!((info.baked, info.current, info.first, info.last, info.parts), (1, 1, 1, 24, 2));
    assert_eq!(info.bytes, std::fs::metadata(&path).unwrap().len());

    let third = vertices(&engine, "Swinger.Sheet");
    engine.frame_set(9).unwrap();
    let moved = vertices(&engine, "Swinger.Sheet");
    let gap = |a: &[[f32; 3]], b: &[[f32; 3]]| {
        a.iter()
            .zip(b)
            .map(|(p, q)| (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f32>().sqrt())
            .fold(0., f32::max)
    };
    // The hem lags while the pinned ring follows.
    assert!(gap(&moved, &still) > 0.05, "{}", gap(&moved, &still));
    assert!(gap(&moved[..96], &still[..96]) < 1e-4);
    // Nothing sinks into the sphere, whose centre is at 0.9 here.
    let depth = |p: &[f32]| 1. - ((p[0] - 0.9).powi(2) + p[1] * p[1] + p[2] * p[2]).sqrt();
    let deepest = moved.iter().map(|p| depth(p)).fold(f32::MIN, f32::max);
    assert!(deepest < 0.01, "{deepest}");
    let strands = strand_points(&engine, "Swinger.Fibres");
    let mut swung = 0f32;
    let split = |s: &[f32]| s.as_chunks::<42>().0.to_vec();
    for (now, then) in split(&strands).iter().zip(&split(&still_strands)) {
        let step = |s: &[f32], k: usize| {
            (0..3).map(|i| (s[k * 3 + 3 + i] - s[k * 3 + i]).powi(2)).sum::<f32>().sqrt()
        };
        for k in 0..13 {
            assert!((step(now, k) - step(then, k)).abs() < 1e-4);
        }
        swung = swung.max((now[39] - then[39]).abs());
    }
    assert!(swung > 0.05, "{swung}");

    let bytes = engine.exact_save();
    let mut again = NativeEngine::from_bytes(bytes).unwrap();
    again.frame_set(20).unwrap();
    again.frame_set(3).unwrap();
    assert_eq!(vertices(&again, "Swinger.Sheet"), third);

    // Between frames the motion blends, and an edit is reported.
    engine.frame_set_subframe(9, 0.5).unwrap();
    let between = vertices(&engine, "Swinger.Sheet");
    assert!(gap(&between, &moved) > 0. && gap(&between, &moved) < 0.3);
    on(&mut engine, |s| unsafe {
        let v = [0.5f32, 0., 0., 0.];
        ok(ba_actor_channel_set(s, c"Swinger".as_ptr(), c"shift".as_ptr(), 0, v.as_ptr(), 0));
    });
    assert_eq!(bake_info(&mut engine).current, 0);
    on(&mut engine, |s| ok(unsafe { ba_actor_bake_clear(s, c"Swinger".as_ptr()) }));
    assert_eq!(bake_info(&mut engine).baked, 0);
}

/// A ribbon over this many points was refused by the round tube's size limit.
#[test]
fn millions_of_strand_points_reach_the_scene() {
    let (points, keys) = (6_720_000usize, 14usize);
    let positions: Vec<f32> = (0..points)
        .flat_map(|i| [(i / keys) as f32 * 1e-5, 0., (i % keys) as f32 * 0.01])
        .collect();
    let radii = vec![0.001f32; points];
    let offsets: Vec<u32> = (0..=points / keys).map(|i| (i * keys) as u32).collect();
    let mut engine = NativeEngine::new().unwrap();
    on(&mut engine, |s| unsafe {
        let mut id = 0;
        ok(ba_scene_curves(
            s,
            c"Many".as_ptr(),
            hair(s).0,
            positions.as_ptr(),
            radii.as_ptr(),
            points,
            offsets.as_ptr(),
            points / keys,
            &mut id,
        ));
    });
    engine.flush_deferred().unwrap();
    let records = assets(&engine, b"BAHAIR01");
    let count = |r: &Vec<u8>| u32::from_le_bytes(r[72..76].try_into().unwrap()) as usize;
    assert!(records.iter().any(|record| count(record) == points));
}

/// Blocks added since the file was laid out are listed where it saves them.
#[test]
fn an_edited_document_is_the_file_it_saves() {
    let mut engine = NativeEngine::new().unwrap();
    on(&mut engine, hair);
    let file = engine.document();
    let parsed = ba_data_abi::blend::Blend::parse(file.as_bytes()).unwrap();
    assert_eq!(file.blocks(), parsed.blocks());
    assert_eq!(file.as_bytes(), engine.exact_save());
}

/// An operation that counts how often it ran, in a reply longer than the first buffer.
#[test]
fn an_operation_runs_once_however_small_the_first_buffer() {
    extensions();
    const COUNT: &std::ffi::CStr = c"baku.test_actor.count";
    let mut out = vec![0u8; 8192];
    let mut call = |scene: u64, request: &[u8], room: usize| {
        let mut len = usize::MAX;
        let status = unsafe {
            ba_ext_call(
                scene,
                COUNT.as_ptr(),
                request.as_ptr(),
                request.len(),
                out.as_mut_ptr(),
                room,
                &mut len,
            )
        };
        (status, len, u32::from_le_bytes(out[..4].try_into().unwrap()))
    };
    let mut engine = NativeEngine::new().unwrap();
    on(&mut engine, |scene| {
        let first = call(scene, b"a", 8192).2;
        // Too small twice over, then large enough: one run, one reply.
        for room in [0, 100] {
            let (status, len, _) = call(scene, b"a", room);
            assert_eq!((status, len), (BaStatus::BufferTooSmall, 5000));
        }
        assert_eq!(call(scene, b"a", 5000), (BaStatus::Ok, 5000, first + 1));
        // The reply is gone once it is delivered: the same call is a new one.
        assert_eq!(call(scene, b"a", 5000), (BaStatus::Ok, 5000, first + 2));
        // Another request never gets it.
        assert_eq!(call(scene, b"a", 10).0, BaStatus::BufferTooSmall);
        assert_eq!(call(scene, b"b", 5000), (BaStatus::Ok, 5000, first + 4));
        assert_eq!(call(scene, b"a", 5000), (BaStatus::Ok, 5000, first + 5));
        // Without a place for the length nothing runs.
        let status = unsafe {
            ba_ext_call(
                scene,
                COUNT.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(status, BaStatus::InvalidArgument);
        assert_eq!(call(scene, b"a", 5000).2, first + 6);
    });
}

fn set_strands(engine: &mut NativeEngine, name: &str, strands: u32) {
    let (name, state) = (c(name), state(strands));
    on(engine, |s| {
        let slot = c"baku.test_actor.v1".as_ptr();
        ok(unsafe { ba_ext_state_set(s, name.as_ptr(), slot, state.as_ptr(), state.len()) });
        ok(unsafe { ba_actor_update(s, std::ptr::null()) });
    });
}

/// Copies an object the way an outliner does: with its children or without, and with data
/// of its own or that of the first.
fn copy(engine: &mut NativeEngine, name: &str, children: bool, linked: bool) {
    let source = engine.find(Kind::Object, name).unwrap();
    let scene = engine.active_scene().unwrap();
    let master = engine.ptr(scene, "master_collection").unwrap().unwrap();
    let actor = engine.copy_id(source).unwrap();
    engine.link_object(master, actor).unwrap();
    for part in engine.items(Kind::Object) {
        if !children || engine.ptr(part, "parent").unwrap() != Some(source) {
            continue;
        }
        let twin = engine.copy_id(part).unwrap();
        engine.link_object(master, twin).unwrap();
        engine.set_ptr(twin, "parent", Some(actor)).unwrap();
        if !linked {
            let data = engine.ptr(part, "data").unwrap().unwrap();
            let data = engine.copy_id(data).unwrap();
            engine.set_ptr(twin, "data", Some(data)).unwrap();
        }
    }
}

fn delete(engine: &mut NativeEngine, name: &str) {
    let object = engine.find(Kind::Object, name).unwrap();
    for part in engine.items(Kind::Object) {
        if engine.ptr(part, "parent").unwrap() == Some(object) {
            engine.remove_object_unlinking(part).unwrap();
        }
    }
    engine.remove_object_unlinking(object).unwrap();
}

fn append(engine: &mut NativeEngine, with_parts: bool) {
    let mut other = NativeEngine::new().unwrap();
    bind(&mut other, "Leaner", 12);
    let bytes = other.exact_save();
    let source = ba_data_abi::blend::Blend::parse(bytes).unwrap();
    let roots: Vec<u64> = source
        .ids("OB")
        .filter(|object| with_parts || object.id_name() == "Leaner")
        .map(|object| object.old())
        .collect();
    let scene = engine.active_scene().unwrap();
    let master = engine.ptr(scene, "master_collection").unwrap().unwrap();
    let mode = ba_data_abi::blend::linker::Mode::Append;
    for object in engine.load_ids(&source, "other.blend", &roots, mode).unwrap() {
        engine.link_object(master, object).unwrap();
    }
}

fn unmark(engine: &mut NativeEngine) {
    for object in engine.items(Kind::Object) {
        if engine.idprop_keys(object).unwrap().iter().any(|key| key == "ba_actor_part") {
            engine.idprop_remove(object, "ba_actor_part").unwrap();
        }
    }
}

/// Every actor has one body and its own number of strands under itself, and `others` parts
/// more are in the scene.
fn wear(engine: &mut NativeEngine, what: &str, actors: &[(&str, u32)], others: usize) {
    let mut held = Vec::new();
    on(engine, |s| {
        for &(name, _) in actors {
            let actor = c(name);
            for part in [c"Body", c"Strands"] {
                let (mut id, mut text, mut len) = (0, [0u8; 256], 0);
                ok(unsafe { ba_actor_part(s, actor.as_ptr(), part.as_ptr(), &mut id) });
                ok(unsafe { ba_object_name(s, id, text.as_mut_ptr(), text.len(), &mut len) });
                held.push(String::from_utf8(text[..len].to_vec()).unwrap());
            }
        }
    });
    let mut seen = std::collections::HashSet::new();
    for object in &held {
        assert!(seen.insert(object), "{what}: two actors have '{object}'");
    }
    for (&(name, strands), parts) in actors.iter().zip(held.chunks(2)) {
        let count = strand_points(engine, &parts[1]).len() as u32 / 15;
        assert_eq!(count, strands, "{what}: strands of '{name}'");
    }
    let parts = (engine.items(Kind::Object).into_iter())
        .filter(|&object| engine.ptr(object, "data").unwrap().is_some())
        .count();
    assert_eq!(parts, seen.len() + others, "{what}: parts in the scene");
}

/// A part belongs to its actor, whatever the two are called and wherever they came from.
#[test]
fn copied_renamed_and_appended_actors_keep_to_their_own_parts() {
    type Edit = fn(&mut NativeEngine);
    type Case = (&'static str, Edit, &'static str, &'static [(&'static str, u32)], usize);
    let cases: [Case; 14] = [
        ("copied with parts", |e| copy(e, "Leaner", true, false), "Leaner.001",
            &[("Leaner", 40), ("Leaner.001", 25), ("Next", 30)], 0),
        ("copied without parts", |e| copy(e, "Leaner", false, false), "Leaner.001",
            &[("Leaner", 40), ("Leaner.001", 25), ("Next", 30)], 0),
        ("linked copy", |e| copy(e, "Leaner", true, true), "Leaner.001",
            &[("Leaner", 40), ("Leaner.001", 25), ("Next", 30)], 0),
        ("linked copy, the first one changed", |e| copy(e, "Leaner", true, true), "Leaner",
            &[("Leaner", 25), ("Leaner.001", 40), ("Next", 30)], 0),
        ("copied, from before there were marks", |e| { unmark(e); copy(e, "Leaner", true, false) },
            "Leaner.001", &[("Leaner", 40), ("Leaner.001", 25), ("Next", 30)], 0),
        ("renamed", |e| {
            let object = e.find(Kind::Object, "Leaner").unwrap();
            e.set_json(object, "name", "Eva".into()).unwrap();
        }, "Eva", &[("Eva", 25), ("Next", 30)], 0),
        ("its parts renamed", |e| {
            for name in ["Leaner.Body", "Leaner.Strands"] {
                let object = e.find(Kind::Object, name).unwrap();
                e.set_json(object, "name", format!("My {name}").into()).unwrap();
            }
        }, "Leaner", &[("Leaner", 25), ("Next", 30)], 0),
        ("copied, the first one deleted", |e| { copy(e, "Leaner", true, false); delete(e, "Leaner") },
            "Leaner.001", &[("Leaner.001", 25), ("Next", 30)], 0),
        ("copied, the copy deleted", |e| { copy(e, "Leaner", true, false); delete(e, "Leaner.001") },
            "Leaner", &[("Leaner", 25), ("Next", 30)], 0),
        ("copied without parts, the first one deleted",
            |e| { copy(e, "Leaner", false, false); delete(e, "Leaner") },
            "Leaner.001", &[("Leaner.001", 25), ("Next", 30)], 0),
        ("appended, the name was taken", |e| append(e, true), "Leaner.001",
            &[("Leaner", 40), ("Leaner.001", 25), ("Next", 30)], 0),
        ("appended without parts", |e| append(e, false), "Leaner.001",
            &[("Leaner", 40), ("Leaner.001", 25), ("Next", 30)], 0),
        ("a part on another parent", |e| {
            let hook = e.create_object("Hook", None).unwrap();
            let strands = e.find(Kind::Object, "Leaner.Strands").unwrap();
            e.set_ptr(strands, "parent", Some(hook)).unwrap();
            copy(e, "Leaner", false, false);
        }, "Leaner", &[("Leaner", 25), ("Leaner.001", 40), ("Next", 30)], 0),
        ("one part copied for something else", |e| {
            let body = e.find(Kind::Object, "Leaner.Body").unwrap();
            let twin = e.copy_id(body).unwrap();
            assert_eq!(e.ptr(twin, "parent").unwrap(), e.ptr(body, "parent").unwrap());
        }, "Leaner", &[("Leaner", 25), ("Next", 30)], 1),
    ];
    let mut base = NativeEngine::new().unwrap();
    bind(&mut base, "Leaner", 40);
    bind(&mut base, "Next", 30);
    wear(&mut base, "at first", &[("Leaner", 40), ("Next", 30)], 0);
    let base = base.exact_save();
    let check = |(what, edit, changed, actors, others): Case| {
        let mut engine = NativeEngine::from_bytes(base).unwrap();
        edit(&mut engine);
        let mut engine = NativeEngine::from_bytes(engine.exact_save()).unwrap();
        on(&mut engine, |s| ok(unsafe { ba_actor_update(s, std::ptr::null()) }));
        let before = engine.checkpoint();
        let saved = engine.exact_save().to_vec();
        set_strands(&mut engine, changed, 25);
        wear(&mut engine, what, actors, others);
        engine.frame_set(3).unwrap();
        let mut opened = NativeEngine::from_bytes(engine.exact_save()).unwrap();
        opened.frame_set(5).unwrap();
        wear(&mut opened, &format!("{what}, saved"), actors, others);
        engine.restore(&before).unwrap();
        assert_eq!(engine.exact_save(), saved, "{what}, undone");
        set_strands(&mut engine, changed, 25);
        wear(&mut engine, &format!("{what}, undone and done"), actors, others);
    };
    std::thread::scope(|scope| {
        for case in cases {
            scope.spawn(move || check(case));
        }
    });
}

/// An actor whose materials are gone, as when it was brought over without its parts, gets
/// them back from its setup at the next look at it, whoever asks.
#[test]
fn an_actor_without_its_materials_gets_them_again() {
    extensions();
    let mut engine = NativeEngine::new().unwrap();
    engine.create_object("Other", None).unwrap();
    append(&mut engine, false);
    assert_eq!(engine.items(Kind::Material).len(), 0);
    // This looks at the actor from within a call on the scene.
    on(&mut engine, |s| ok(unsafe { ba_actor_update(s, std::ptr::null()) }));
    wear(&mut engine, "brought over", &[("Leaner", 12)], 0);
    let body = engine.find(Kind::Object, "Leaner.Body").unwrap();
    let slots = engine.material_slots(body).unwrap();
    let names = slots.into_iter().map(|slot| engine.value(slot.unwrap()).unwrap().id_name().to_owned());
    assert_eq!(names.collect::<Vec<_>>(), ["TestActor.Top", "TestActor.Base"]);
}

#[test]
fn links_bake_runs_without_gpu_plays_out_of_order_and_saves() {
    extensions();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("links.bsc");
    let mut engine = NativeEngine::new().unwrap();
    on(&mut engine, |s| unsafe {
        ok(ba_actor_bind(
            s,
            c"Rig".as_ptr(),
            c"baku.test_links.eval".as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
        ));
    });
    let bead_rest = vertices(&engine, "Rig.Bead");
    let edge_len = |v: &[[f32; 3]], a: usize, b: usize| -> f32 {
        (0..3).map(|i| (v[a][i] - v[b][i]).powi(2)).sum::<f32>().sqrt()
    };
    let rest_edges = [
        edge_len(&bead_rest, 0, 1),
        edge_len(&bead_rest, 1, 2),
        edge_len(&bead_rest, 2, 0),
    ];

    let options = BaActorBake {
        struct_size: size_of::<BaActorBake>() as u32,
        first: 1,
        last: 12,
        settle: 0,
        guides: 0,
        wind: [0.; 3],
    };
    let p_c = c(path.to_str().unwrap());
    engine.frame_set(2).unwrap();
    on(&mut engine, |s| unsafe {
        ok(ba_actor_bake(s, c"Rig".as_ptr(), &options, p_c.as_ptr()));
    });
    assert_eq!(engine.frame(), 2);

    let mut info = BaActorBakeInfo::default();
    on(&mut engine, |s| {
        ok(unsafe { ba_actor_bake_info(s, c"Rig".as_ptr(), &mut info) })
    });
    assert_eq!((info.baked, info.current, info.first, info.last, info.parts), (1, 1, 1, 12, 2));

    // Jump to frame 10: free end must have dropped and stayed above the floor at z = -0.10.
    engine.frame_set(10).unwrap();
    let c10 = strand_points(&engine, "Rig.Chain");
    let b10 = vertices(&engine, "Rig.Bead");
    assert!(c10[2].abs() < 1e-3, "pinned root moved: z={}", c10[2]);
    let tip_z = c10[10 * 3 + 2];
    assert!(tip_z < -0.05, "free tip did not drop: z={tip_z}");
    for i in 0..11 {
        let z = c10[i * 3 + 2];
        assert!(z >= -0.101, "node {i} penetrated floor: z={z}");
    }
    // BND1: all 3 vertices share link_s = 0.20, so the triangle moves strictly rigidly!
    for (k, (a, b)) in [(0, 1), (1, 2), (2, 0)].into_iter().enumerate() {
        let got = edge_len(&b10, a, b);
        assert!(
            (got - rest_edges[k]).abs() < 1e-5,
            "BND1 link edge {k} deformed: {got} vs {}",
            rest_edges[k]
        );
    }

    // Subframe interpolation also stays strictly rigid.
    engine.frame_set_subframe(5, 0.5).unwrap();
    let b_sub = vertices(&engine, "Rig.Bead");
    for (k, (a, b)) in [(0, 1), (1, 2), (2, 0)].into_iter().enumerate() {
        let got = edge_len(&b_sub, a, b);
        assert!((got - rest_edges[k]).abs() < 1e-5, "subframe BND1 edge {k} deformed");
    }

    // Out-of-order playback matches after save & reopen.
    engine.frame_set(4).unwrap();
    let c4 = strand_points(&engine, "Rig.Chain");
    let bytes = engine.exact_save();
    let mut reopened = NativeEngine::from_bytes(bytes).unwrap();
    reopened.frame_set(12).unwrap();
    reopened.frame_set(4).unwrap();
    assert_eq!(strand_points(&reopened, "Rig.Chain"), c4);
    reopened.frame_set(10).unwrap();
    assert_eq!(strand_points(&reopened, "Rig.Chain"), c10);
    assert_eq!(vertices(&reopened, "Rig.Bead"), b10);
}

#[test]
fn hair_ex_works_in_engine_scene_with_mesh_collider() {
    let mut engine = NativeEngine::new().unwrap();
    // Create a large flat floor at z = -0.10 (whose bounding sphere would be huge if collapsed!).
    let floor_v: [f32; 12] = [
        -2.0, -2.0, -0.10,
         2.0, -2.0, -0.10,
         2.0,  2.0, -0.10,
        -2.0,  2.0, -0.10,
    ];
    let floor_i: [u32; 6] = [0, 1, 2, 0, 2, 3];
    // Horizontal strand at z = 0.0, from x = 0.0 to x = 0.25 (6 points).
    let mut xyz = Vec::new();
    let mut rad = Vec::new();
    for i in 0..6 {
        xyz.extend_from_slice(&[0.05 * i as f32, 0.0, 0.0]);
        rad.push(0.0005);
    }
    let offsets = [0u32, 6];
    let cfg = BaHair {
        frames: 10,
        fps: 24.0,
        substeps: 8,
        iterations: 2,
        diameter: 0.0001,
        young: 4.0e9,
        density: 1300.0,
        poisson: 0.35,
        gravity: [0.0, 0.0, -9.81],
        wind: [0.0; 3],
        tip_force: [0.0; 3],
        end_torque: 0.0,
        viscosity: 0.05,
        air_density: 1.2,
        cross_drag: 0.5,
        axial_drag: 0.1,
        exposure: 1.0,
        friction: 0.3,
        kinetic: 0.2,
        margin: 0.002,
        elastic: 0,
        coupling: 0.0,
        pressure: 0.0,
        pitch: 0.01,
    };
    engine.create(Kind::Material, "HairMat").unwrap();
    engine.frame_set(9).unwrap();
    on(&mut engine, |s| unsafe {
        let mat = 0u32;
        let mut floor_id = 0u32;
        ok(ba_scene_add_mesh(
            s,
            c"Floor".as_ptr(),
            floor_v.as_ptr(),
            4,
            floor_i.as_ptr(),
            2,
            &mut floor_id,
        ));
        let mut hair_id = 0u32;
        ok(ba_scene_curves(
            s,
            c"Strand".as_ptr(),
            mat,
            xyz.as_ptr(),
            rad.as_ptr(),
            6,
            offsets.as_ptr(),
            1,
            &mut hair_id,
        ));
        ok(ba_scene_hair_ex(
            s,
            hair_id,
            &cfg,
            std::ptr::null(),
            0,
            &floor_id,
            1,
        ));
    });
    let pts = strand_points(&engine, "Strand");
    assert_eq!(pts.len(), 18);
    // Root stays pinned at z = 0; tip dropped onto the flat floor (not blown out by a 2.8m sphere!).
    assert!(pts[2].abs() < 1e-3, "root moved: {}", pts[2]);
    let tip_z = pts[5 * 3 + 2];
    assert!((-0.101..-0.05).contains(&tip_z), "unexpected tip z={tip_z}");
}

#[test]
fn links_c_abi_roundtrip_and_struct_size_guard() {
    let api = unsafe { &*ba_host_api() };
    let nodes: [f32; 9] = [0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.2, 0.0, 0.0];
    let rod = BaLinksRod {
        first: 0,
        count: 3,
        kg_m: 0.01,
        stretch_n: 5000.0,
        radius: 0.001,
        ..Default::default()
    };
    let pin = BaLinksJoint {
        kind: BA_JOINT_POINT,
        a_kind: BA_LINK_WORLD,
        a: u32::MAX,
        b_kind: BA_LINK_NODE,
        b: 0,
        ..Default::default()
    };
    let mut h: BaLinks = 0;
    unsafe {
        ok((api.links_new)(
            nodes.as_ptr(), 3,
            &rod, 1,
            std::ptr::null(), 0,
            std::ptr::null(), 0,
            &pin, 1,
            std::ptr::null(), 0,
            std::ptr::null(), 0,
            std::ptr::null(), 0,
            &mut h,
        ));
        let bad_step = BaLinksStep {
            struct_size: 8,
            ..Default::default()
        };
        assert_eq!(
            (api.links_step)(h, &bad_step, std::ptr::null(), 0, std::ptr::null(), 0, std::ptr::null_mut()),
            BaStatus::InvalidArgument
        );
        let step = BaLinksStep::default();
        let mut stats = BaLinksStats {
            struct_size: size_of::<BaLinksStats>() as u32,
            ..Default::default()
        };
        ok((api.links_step)(h, &step, std::ptr::null(), 0, std::ptr::null(), 0, &mut stats));
        assert!(stats.solves > 0);
        let mut out = [0.0f32; 9];
        ok((api.links_read)(h, out.as_mut_ptr(), 3, std::ptr::null_mut(), 0, std::ptr::null_mut(), 0));
        assert!(out[8] < -0.001, "free end should fall under gravity: {}", out[8]);
        ok((api.links_pose)(h, nodes.as_ptr(), 3, std::ptr::null(), 0));
        ok((api.links_read)(h, out.as_mut_ptr(), 3, std::ptr::null_mut(), 0, std::ptr::null_mut(), 0));
        assert_eq!(out, nodes);
        ok((api.links_free)(h));
        assert_eq!((api.links_free)(h), BaStatus::InvalidHandle);
    }
}

#[test]
fn hair_groom_settle_and_fur_children_c_abi() {
    let mut engine = NativeEngine::new().unwrap();
    engine.create(Kind::Material, "FurMat").unwrap();
    let skin_v: [f32; 12] = [
        -0.1, -0.1, 0.0, 0.1, -0.1, 0.0, 0.1, 0.1, 0.0, -0.1, 0.1, 0.0,
    ];
    let skin_i: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let floor_v: [f32; 12] = [
        -0.5, -0.5, -0.05, 0.5, -0.5, -0.05, 0.5, 0.5, -0.05, -0.5, 0.5, -0.05,
    ];
    // Two variable-length guide strands: 5 points and 7 points.
    let mut xyz = Vec::new();
    let mut rad = Vec::new();
    for i in 0..5 {
        xyz.extend_from_slice(&[-0.03 + i as f32 * 0.025, 0.0, 0.0]);
        rad.push(50e-6);
    }
    for i in 0..7 {
        xyz.extend_from_slice(&[0.03 + i as f32 * 0.02, 0.02, 0.0]);
        rad.push(40e-6);
    }
    let offsets = [0u32, 5, 12];
    let mut stats = BaHairSettleStats::default();
    on(&mut engine, |s| unsafe {
        let mut skin_id = 0u32;
        ok(ba_scene_add_mesh(
            s,
            c"Skin".as_ptr(),
            skin_v.as_ptr(),
            4,
            skin_i.as_ptr(),
            2,
            &mut skin_id,
        ));
        let mut floor_id = 0u32;
        ok(ba_scene_add_mesh(
            s,
            c"Floor".as_ptr(),
            floor_v.as_ptr(),
            4,
            skin_i.as_ptr(),
            2,
            &mut floor_id,
        ));
        let mut guides_id = 0u32;
        ok(ba_scene_curves(
            s,
            c"Guides".as_ptr(),
            0,
            xyz.as_ptr(),
            rad.as_ptr(),
            12,
            offsets.as_ptr(),
            2,
            &mut guides_id,
        ));

        // struct_size guard rejects mismatched size.
        let bad = BaHairGroom {
            struct_size: 4,
            ..Default::default()
        };
        assert_eq!(
            ba_scene_hair_settle(
                s,
                guides_id,
                &bad,
                u32::MAX,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &mut stats,
            ),
            BaStatus::InvalidArgument
        );

        let cfg = BaHairGroom {
            fps: 30.0,
            substeps: 4,
            iterations: 8,
            bend_compliance: 0.05,
            root_stiffness: 0.0,
            air_density: 0.0,
            settle_steps: 180,
            settle_tol: 3e-4,
            ..Default::default()
        };
        ok(ba_scene_hair_settle(
            s,
            guides_id,
            &cfg,
            skin_id,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            &floor_id,
            1,
            &mut stats,
        ));
        assert!(stats.peak_strain < 1e-3, "strain={}", stats.peak_strain);
        assert!(stats.max_penetration < 5e-4, "pen={}", stats.max_penetration);

        // Dynamics with deforming-mesh root binding.
        let dyn_cfg = BaHairGroom {
            frames: 4,
            ..cfg
        };
        ok(ba_scene_hair_groom(
            s,
            guides_id,
            &dyn_cfg,
            skin_id,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            &floor_id,
            1,
        ));

        // Multi-layer fur child generation (undercoat + guard).
        let layers = [
            BaFurLayer {
                kind: 0,
                count: 80,
                segments: 5,
                max_guides: 2,
                length_scale: 0.55,
                length_jitter: 0.15,
                root_radius: 18e-6,
                tip_radius: 3e-6,
                taper_power: 1.2,
                clump: 0.25,
                clump_power: 1.4,
                curl_amplitude: 0.0,
                curl_frequency: 0.0,
                kink_amplitude: 0.001,
                kink_frequency: 4.0,
                frizz: 0.0005,
                seed: 11,
            },
            BaFurLayer {
                kind: 1,
                count: 40,
                segments: 7,
                max_guides: 2,
                length_scale: 1.0,
                length_jitter: 0.1,
                root_radius: 55e-6,
                tip_radius: 4e-6,
                taper_power: 1.8,
                clump: 0.4,
                clump_power: 1.5,
                curl_amplitude: 0.0,
                curl_frequency: 0.0,
                kink_amplitude: 0.0,
                kink_frequency: 0.0,
                frizz: 0.0003,
                seed: 22,
            },
        ];
        let mut fur_id = 0u32;
        ok(ba_scene_fur_children(
            s,
            guides_id,
            skin_id,
            0,
            c"FurCoat".as_ptr(),
            layers.as_ptr(),
            layers.len(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            &mut fur_id,
        ));
        assert_ne!(fur_id, guides_id);
    });
    let fur_pts = strand_points(&engine, "FurCoat");
    // 80 * 6 + 40 * 8 = 480 + 320 = 800 points * 3 floats = 2400.
    assert_eq!(fur_pts.len(), 800 * 3);
    assert!(fur_pts.iter().all(|v| v.is_finite()));
}

#[test]
fn hair_raw_c_abi_scene_free_and_warm_start() {
    // Zero BaScene handle and zero NativeEngine: invoke strictly through BaHostApi
    // (exactly how a native v2 extension calls inside eval()).
    let api = unsafe { &*ba_host_api() };
    let segs = 12usize;
    let np = segs + 1;
    let mut rest = Vec::with_capacity(np * 3);
    let mut radii = Vec::with_capacity(np);
    for i in 0..np {
        rest.extend_from_slice(&[0.06 * i as f32 / segs as f32, 0.0, 0.0]);
        radii.push(35e-6);
    }
    let offsets = [0u32, np as u32];
    let floor_v: [f32; 12] = [
        -0.2, -0.2, -0.05, 0.2, -0.2, -0.05, 0.2, 0.2, -0.05, -0.2, 0.2, -0.05,
    ];
    let floor_i: [u32; 6] = [0, 1, 2, 0, 2, 3];

    let cfg = BaHairGroom {
        fps: 30.0,
        substeps: 4,
        iterations: 4,
        young_modulus: 3.0e9,
        poisson: 0.35,
        root_stiffness: 1.0,
        stiffness_taper: 1.0,
        settle_steps: 200,
        settle_tol: 1e-5,
        ..Default::default()
    };

    // 1. Cold-start scene-free settle on CPU (via BA_HAIR_RAW_FORCE_CPU) and default (GPU if present).
    let mut cold_out = vec![0.0f32; np * 3];
    let mut cold_stats = BaHairSettleStats::default();
    let cold_in = BaHairRawInput {
        flags: BA_HAIR_RAW_FORCE_CPU,
        offsets: offsets.as_ptr(),
        strand_count: 1,
        rest_positions: rest.as_ptr(),
        radii: radii.as_ptr(),
        point_count: np,
        collider_verts: floor_v.as_ptr(),
        collider_vert_count: 4,
        collider_tris: floor_i.as_ptr(),
        collider_tri_count: 2,
        ..Default::default()
    };
    ok(unsafe { (api.hair_settle_raw)(&cfg, &cold_in, cold_out.as_mut_ptr(), &mut cold_stats) });
    assert_eq!(cold_stats.converged, 1);
    let cold_drop_mm = -cold_out[(np - 1) * 3 + 2] * 1000.0;
    assert!(
        (19.5..=21.5).contains(&cold_drop_mm),
        "raw 6 cm cantilever drop = {cold_drop_mm:.3} mm"
    );

    // 2. Warm-start from `cold_out` via `initial_positions`: converges in the minimum 8 steps!
    let mut warm_out = vec![0.0f32; np * 3];
    let mut warm_stats = BaHairSettleStats::default();
    let warm_in = BaHairRawInput {
        initial_positions: cold_out.as_ptr(),
        ..cold_in
    };
    ok(unsafe { (api.hair_settle_raw)(&cfg, &warm_in, warm_out.as_mut_ptr(), &mut warm_stats) });
    assert_eq!(warm_stats.converged, 1);
    assert!(
        warm_stats.steps < cold_stats.steps,
        "warm-start should converge faster: warm={} vs cold={}",
        warm_stats.steps,
        cold_stats.steps
    );
    assert_eq!(warm_stats.steps, 8);

    // 3. Default (GPU-when-available) raw settle matches CPU.
    let mut auto_out = vec![0.0f32; np * 3];
    let mut auto_stats = BaHairSettleStats::default();
    let auto_in = BaHairRawInput {
        flags: 0,
        ..cold_in
    };
    ok(unsafe { ba_hair_settle_raw(&cfg, &auto_in, auto_out.as_mut_ptr(), &mut auto_stats) });
    assert_eq!(auto_stats.converged, 1);
    let auto_drop_mm = -auto_out[(np - 1) * 3 + 2] * 1000.0;
    assert!((auto_drop_mm - cold_drop_mm).abs() < 0.2);

    // 4. Scene-free dynamic step_raw with initial_positions + out_velocities.
    let mut step_p = vec![0.0f32; np * 3];
    let mut step_v = vec![0.0f32; np * 3];
    let mut step_stats = BaHairSettleStats::default();
    let step_cfg = BaHairGroom {
        frames: 2,
        ..cfg
    };
    ok(unsafe {
        (api.hair_step_raw)(
            &step_cfg,
            &cold_in,
            step_p.as_mut_ptr(),
            step_v.as_mut_ptr(),
            &mut step_stats,
        )
    });
    assert!(step_v[(np - 1) * 3 + 2] < -0.01, "tip should accelerate downward");

    // 5. Scene-free fur_children_raw + free.
    let skin_v: [f32; 12] = [
        -0.05, -0.05, 0.0, 0.05, -0.05, 0.0, 0.05, 0.05, 0.0, -0.05, 0.05, 0.0,
    ];
    let fur_in = BaHairRawInput {
        flags: BA_HAIR_RAW_FORCE_CPU,
        offsets: offsets.as_ptr(),
        strand_count: 1,
        rest_positions: rest.as_ptr(),
        initial_positions: cold_out.as_ptr(),
        radii: radii.as_ptr(),
        point_count: np,
        skin_verts: skin_v.as_ptr(),
        skin_vert_count: 4,
        skin_tris: floor_i.as_ptr(),
        skin_tri_count: 2,
        ..Default::default()
    };
    let layer = BaFurLayer {
        kind: 1,
        count: 24,
        segments: 6,
        max_guides: 1,
        length_scale: 1.0,
        length_jitter: 0.0,
        root_radius: 40e-6,
        tip_radius: 10e-6,
        taper_power: 1.5,
        clump: 0.2,
        clump_power: 1.5,
        curl_amplitude: 0.0,
        curl_frequency: 0.0,
        kink_amplitude: 0.0,
        kink_frequency: 0.0,
        frizz: 0.0,
        seed: 7,
    };
    let mut children = BaFurChildrenRaw::default();
    ok(unsafe {
        (api.fur_children_raw)(
            &fur_in,
            std::ptr::null(),
            &layer,
            1,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            &mut children,
        )
    });
    assert_eq!(children.strand_count, 24);
    assert_eq!(children.point_count, 24 * 7);
    ok(unsafe { (api.fur_children_raw_free)(&mut children) });
    assert!(children.points.is_null() && children.strand_count == 0);

    // 6. Legacy v1 & v2 BaHairGroom and v1 BaHairRawInput struct_size prefixes stay accepted.
    let mut v1_cfg = cfg;
    v1_cfg.struct_size = std::mem::offset_of!(BaHairGroom, young_modulus) as u32;
    let mut v1_out = vec![0.0f32; np * 3];
    ok(unsafe { (api.hair_settle_raw)(&v1_cfg, &cold_in, v1_out.as_mut_ptr(), std::ptr::null_mut()) });

    let mut v2_cfg = cfg;
    v2_cfg.struct_size = std::mem::offset_of!(BaHairGroom, styled_gravity) as u32;
    let mut v1_in = cold_in;
    v1_in.struct_size = std::mem::offset_of!(BaHairRawInput, rest_darboux) as u32;
    ok(unsafe { (api.hair_settle_raw)(&v2_cfg, &v1_in, v1_out.as_mut_ptr(), std::ptr::null_mut()) });

    // 7. BA_HAIR_RAW_REST_ONLY + out_rest_darboux + initial/out_orientations round-trip.
    let ne = np - 1;
    let mut darboux = vec![0.0f32; ne * 3];
    let rest_in = BaHairRawInput {
        flags: BA_HAIR_RAW_FORCE_CPU | BA_HAIR_RAW_REST_ONLY,
        out_rest_darboux: darboux.as_mut_ptr(),
        ..cold_in
    };
    ok(unsafe {
        (api.hair_settle_raw)(&cfg, &rest_in, std::ptr::null_mut(), std::ptr::null_mut())
    });
    assert!(darboux.iter().all(|v| v.is_finite()));
    assert!(darboux.iter().any(|&v| v.abs() > 1e-4));

    let mut q_out = vec![0.0f32; ne * 4];
    let mut p_a = vec![0.0f32; np * 3];
    let mut v_a = vec![0.0f32; np * 3];
    let step1_cfg = BaHairGroom { frames: 1, ..step_cfg };
    let step1_in = BaHairRawInput {
        out_orientations: q_out.as_mut_ptr(),
        ..cold_in
    };
    ok(unsafe {
        (api.hair_step_raw)(&step1_cfg, &step1_in, p_a.as_mut_ptr(), v_a.as_mut_ptr(), std::ptr::null_mut())
    });
    let mut p_b = vec![0.0f32; np * 3];
    let mut v_b = vec![0.0f32; np * 3];
    let mut q_b = vec![0.0f32; ne * 4];
    let step2_in = BaHairRawInput {
        initial_positions: p_a.as_ptr(),
        initial_velocities: v_a.as_ptr(),
        initial_orientations: q_out.as_ptr(),
        out_orientations: q_b.as_mut_ptr(),
        ..cold_in
    };
    ok(unsafe {
        (api.hair_step_raw)(&step1_cfg, &step2_in, p_b.as_mut_ptr(), v_b.as_mut_ptr(), std::ptr::null_mut())
    });
    let mut p_cont = vec![0.0f32; np * 3];
    let step2_cfg = BaHairGroom { frames: 2, ..step_cfg };
    ok(unsafe {
        (api.hair_step_raw)(&step2_cfg, &cold_in, p_cont.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut())
    });
    let max_diff = p_b
        .iter()
        .zip(&p_cont)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-6, "frame-by-frame raw step drift {max_diff:.3e} m");
}

/// A2: a linked actor with override evaluates cleanly across multiple frames, two links
/// of the same master play different channels independently, the library file stays
/// untouched, and without `make_override` evaluating another frame still errors loudly.
#[test]
fn linked_actor_with_override_evaluates_independently_and_preserves_library() {
    let dir = tempfile::tempdir().unwrap();
    let master_path = dir.path().join("ada_master.blend");
    let master_c = c(master_path.to_str().unwrap());

    // Build and save master.blend with actor "Ada" at frame 1.
    {
        let mut master = NativeEngine::new().unwrap();
        bind(&mut master, "Ada", 12);
        master.save(&master_path).unwrap();
    }
    let master_bytes_before = std::fs::read(&master_path).unwrap();

    // Without make_override: frame 1 matches the saved file, advancing fails loudly.
    {
        let mut shot = NativeEngine::new().unwrap();
        on(&mut shot, |s| unsafe {
            let mut ids = [0u32; 16];
            let mut count = 0usize;
            ok(ba_scene_link_asset(
                s,
                master_c.as_ptr(),
                c"Ada".as_ptr(),
                0,
                ids.as_mut_ptr(),
                ids.len(),
                &mut count,
            ));
            assert!(count >= 1);
        });
        let err = shot.frame_set(2).unwrap_err();
        assert!(
            err.message.contains("linked datablock"),
            "expected linked datablock error without override, got: {}",
            err.message
        );
    }

    // With make_override: link the same master twice, drive different channels, step 3 frames.
    let mut shot = NativeEngine::new().unwrap();
    let (ada1_name, ada2_name) = on(&mut shot, |s| unsafe {
        let mut ids1 = [0u32; 16];
        let mut count1 = 0usize;
        ok(ba_scene_link_asset(
            s,
            master_c.as_ptr(),
            c"Ada".as_ptr(),
            1,
            ids1.as_mut_ptr(),
            ids1.len(),
            &mut count1,
        ));
        assert!(count1 >= 1);
        let mut ids2 = [0u32; 16];
        let mut count2 = 0usize;
        ok(ba_scene_link_asset(
            s,
            master_c.as_ptr(),
            c"Ada".as_ptr(),
            1,
            ids2.as_mut_ptr(),
            ids2.len(),
            &mut count2,
        ));
        assert!(count2 >= 1);
        let mut buf1 = [0u8; 64];
        let mut len1 = 0usize;
        ok(ba_object_name(s, ids1[0], buf1.as_mut_ptr(), buf1.len(), &mut len1));
        let mut buf2 = [0u8; 64];
        let mut len2 = 0usize;
        ok(ba_object_name(s, ids2[0], buf2.as_mut_ptr(), buf2.len(), &mut len2));
        (
            String::from_utf8(buf1[..len1].to_vec()).unwrap(),
            String::from_utf8(buf2[..len2].to_vec()).unwrap(),
        )
    });
    assert_ne!(ada1_name, ada2_name);
    let ada1_c = c(&ada1_name);
    let ada2_c = c(&ada2_name);

    // Key opposing sway ramps on the two linked override instances.
    on(&mut shot, |s| unsafe {
        let frames = [1.0f32, 3.0];
        let pos = [0.2f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let neg = [-0.2f32, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0];
        ok(ba_actor_channel_keys(
            s,
            ada1_c.as_ptr(),
            c"sway".as_ptr(),
            0,
            frames.as_ptr(),
            pos.as_ptr(),
            std::ptr::null(),
            2,
            0,
        ));
        ok(ba_actor_channel_keys(
            s,
            ada2_c.as_ptr(),
            c"sway".as_ptr(),
            0,
            frames.as_ptr(),
            neg.as_ptr(),
            std::ptr::null(),
            2,
            0,
        ));
    });

    let part_name = |engine: &mut NativeEngine, actor: &CString| -> String {
        on(engine, |s| unsafe {
            let mut id = 0u32;
            ok(ba_actor_part(s, actor.as_ptr(), c"Body".as_ptr(), &mut id));
            let mut buf = [0u8; 64];
            let mut len = 0usize;
            ok(ba_object_name(s, id, buf.as_mut_ptr(), buf.len(), &mut len));
            String::from_utf8(buf[..len].to_vec()).unwrap()
        })
    };
    let body1 = part_name(&mut shot, &ada1_c);
    let body2 = part_name(&mut shot, &ada2_c);
    assert_ne!(body1, body2);

    let mut prev1 = f32::NEG_INFINITY;
    let mut prev2 = f32::INFINITY;
    for frame in 1..=3 {
        shot.frame_set(frame).unwrap();
        let w1 = widest(&vertices(&shot, &body1));
        let w2 = widest(&vertices(&shot, &body2));
        assert!(w1 > prev1, "frame {frame}: ada1 did not advance ({w1} <= {prev1})");
        assert!(w2 < prev2, "frame {frame}: ada2 did not advance in opposite direction ({w2} >= {prev2})");
        assert!((w1 - w2).abs() > 0.1, "frame {frame}: instances collapsed ({w1} vs {w2})");
        prev1 = w1;
        prev2 = w2;
    }

    // Library file on disk is completely untouched.
    assert_eq!(std::fs::read(&master_path).unwrap(), master_bytes_before);
}

/// A3 & A4: deleting a part keeps it deleted across frames and reopen; hiding, showing,
/// and deleting an actor takes its parts along (preserving user-hidden parts), and undo
/// by snapshot restores all of it.
#[test]
fn actor_hide_show_delete_and_part_delete_with_snapshot_undo() {
    let mut engine = NativeEngine::new().unwrap();
    bind(&mut engine, "Ada", 12);

    let hidden_of = |engine: &mut NativeEngine, name: &str| -> bool {
        let name_c = c(name);
        on(engine, |s| unsafe {
            let mut id = 0u32;
            ok(ba_scene_find_object(s, name_c.as_ptr(), &mut id));
            let mut h = 0u32;
            ok(ba_object_is_hidden(s, id, &mut h));
            h != 0
        })
    };

    // Hide Strands by hand before hiding the actor.
    on(&mut engine, |s| unsafe {
        let mut strands_id = 0u32;
        ok(ba_actor_part(s, c"Ada".as_ptr(), c"Strands".as_ptr(), &mut strands_id));
        ok(ba_object_set_hidden(s, strands_id, 1));
    });
    assert!(!hidden_of(&mut engine, "Ada"));
    assert!(!hidden_of(&mut engine, "Ada.Body"));
    assert!(hidden_of(&mut engine, "Ada.Strands"));

    let before = engine.checkpoint();
    let saved = engine.exact_save().to_vec();

    // Hide the actor: Body becomes hidden too; Strands stays hidden.
    on(&mut engine, |s| unsafe {
        let mut ada_id = 0u32;
        ok(ba_scene_find_object(s, c"Ada".as_ptr(), &mut ada_id));
        ok(ba_object_set_hidden(s, ada_id, 1));
    });
    assert!(hidden_of(&mut engine, "Ada"));
    assert!(hidden_of(&mut engine, "Ada.Body"));
    assert!(hidden_of(&mut engine, "Ada.Strands"));

    // Advancing a frame while hidden keeps parts hidden.
    engine.frame_set(2).unwrap();
    assert!(hidden_of(&mut engine, "Ada"));
    assert!(hidden_of(&mut engine, "Ada.Body"));
    assert!(hidden_of(&mut engine, "Ada.Strands"));

    // Show the actor: Body comes back, Strands (hidden by hand before) stays hidden!
    on(&mut engine, |s| unsafe {
        let mut ada_id = 0u32;
        ok(ba_scene_find_object(s, c"Ada".as_ptr(), &mut ada_id));
        ok(ba_object_set_hidden(s, ada_id, 0));
    });
    assert!(!hidden_of(&mut engine, "Ada"));
    assert!(!hidden_of(&mut engine, "Ada.Body"));
    assert!(hidden_of(&mut engine, "Ada.Strands"));

    // Delete the actor: actor and all its parts are removed.
    on(&mut engine, |s| unsafe {
        let mut ada_id = 0u32;
        ok(ba_scene_find_object(s, c"Ada".as_ptr(), &mut ada_id));
        ok(ba_object_delete(s, ada_id));
    });
    assert!(engine.find(Kind::Object, "Ada").is_err());
    assert!(engine.find(Kind::Object, "Ada.Body").is_err());
    assert!(engine.find(Kind::Object, "Ada.Strands").is_err());

    // Undo by snapshot brings all of it back exactly.
    engine.restore(&before).unwrap();
    assert_eq!(engine.exact_save(), saved);
    assert!(!hidden_of(&mut engine, "Ada"));
    assert!(!hidden_of(&mut engine, "Ada.Body"));
    assert!(hidden_of(&mut engine, "Ada.Strands"));

    // A3 via FFI: deleting a part keeps it gone for 10 frames and after save & reopen.
    on(&mut engine, |s| {
        let mut sid = 0u32;
        ok(unsafe { ba_actor_part(s, c"Ada".as_ptr(), c"Strands".as_ptr(), &mut sid) });
        ok(ba_object_delete(s, sid));
    });
    for frame in 1..=10 {
        engine.frame_set(frame).unwrap();
        assert!(engine.find(Kind::Object, "Ada.Strands").is_err(), "frame {frame}");
        assert!(engine.find(Kind::Object, "Ada.Body").is_ok(), "frame {frame}");
    }
    let mut reopened = NativeEngine::from_bytes(engine.exact_save()).unwrap();
    reopened.frame_set(12).unwrap();
    assert!(reopened.find(Kind::Object, "Ada.Strands").is_err());
    assert!(reopened.find(Kind::Object, "Ada.Body").is_ok());
}

#[test]
fn deforming_actor_snow_and_liquid_skip_unrelated_actors_reuse_cache_and_snow_look_missing_attr() {
    use ba_core::dom::frame_data::BINDING_KEY;
    use std::time::Instant;

    extensions();
    let mut engine = NativeEngine::new().unwrap();
    let mut overlay = EngineOverlay::default();
    let mut actor_id = 0u32;
    let mut floor_id = 0u32;
    let mut snow_mat = 0u32;

    // Bind a real extension actor, add a Subsurf modifier to its mesh part,
    // and add an UNRELATED object carrying a broken actor binding. Any call to
    // global `refresh_frame_data()` or `frame_set()` during collider sampling
    // would immediately fail on the broken unrelated actor!
    with_engine_scene_overlay(&mut engine, &mut overlay, |s| unsafe {
        let st = state(6);
        ok(ba_actor_bind(
            s,
            c"Runner".as_ptr(),
            EVAL,
            st.as_ptr(),
            st.len(),
            &mut actor_id,
        ));
        let floor_v: [f32; 12] = [
            -1.0, -1.0, -0.1, 1.0, -1.0, -0.1, 1.0, 1.0, -0.1, -1.0, 1.0, -0.1,
        ];
        let floor_i: [u32; 6] = [0, 1, 2, 0, 2, 3];
        ok(ba_scene_add_mesh(
            s,
            c"Floor".as_ptr(),
            floor_v.as_ptr(),
            4,
            floor_i.as_ptr(),
            2,
            &mut floor_id,
        ));
        // Verify snow_look_ex's Attribute `.vec("missing", ...)` and `.float("missing_alpha", ...)`
        // succeed on engine scenes (regression test for "Attribute has no input 'missing'").
        let m = BaMaterial {
            rgb: [0.95, 0.97, 1.0],
            metallic: 0.0,
            roughness: 0.6,
            emission: [0.0; 3],
            strength: 0.0,
            transmission: 0.0,
            bump: 0.0,
            noise_scale: 0.0,
        };
        ok(ba_scene_material(s, c"CustomSnowLook".as_ptr(), &m, &mut snow_mat));
        let mut attr_node = 0u32;
        ok(ba_shader_node_add(s, snow_mat, c"attribute".as_ptr(), &mut attr_node));
        ok(ba_shader_set_str(s, snow_mat, attr_node, c"attribute".as_ptr(), c"snow_wet".as_ptr()));
        let zero = [0.0f32, 0.0, 0.0];
        ok(ba_shader_set_vec(s, snow_mat, attr_node, c"missing".as_ptr(), zero.as_ptr()));
        ok(ba_shader_set_float(s, snow_mat, attr_node, c"missing_alpha".as_ptr(), 0.0));
    });

    // Attach a SUBSURF modifier to Runner.Body (like real humanoid parts) and
    // plant an unrelated broken actor binding to prove zero global refresh_frame_data().
    let body = engine.find(Kind::Object, "Runner.Body").unwrap();
    engine.create_modifier(body, "SUBSURF", "Subdivision").unwrap();
    let broken = engine.create_object("BrokenUnrelatedActor", None).unwrap();
    // Minimal valid BACT v2 binding naming a nonexistent evaluator.
    let mut bad_binding = Vec::new();
    bad_binding.extend(0x5443_4142u32.to_le_bytes());
    bad_binding.extend(2u32.to_le_bytes());
    bad_binding.extend(0u64.to_le_bytes());
    let eval_name = b"nonexistent.unrelated.eval";
    bad_binding.extend((eval_name.len() as u32).to_le_bytes());
    bad_binding.extend(eval_name);
    bad_binding.extend(0u32.to_le_bytes()); // slot_id
    bad_binding.extend(0u32.to_le_bytes()); // channels
    bad_binding.extend(0u32.to_le_bytes()); // parts
    bad_binding.extend(0u32.to_le_bytes()); // no bake
    engine.idprop_set_bytes(broken, BINDING_KEY, &bad_binding).unwrap();

    // Sample the same actor across 60 frames in BOTH s.snow() and s.liquid().
    let saved_frame = engine.frame();
    let last_frame = 60u32;
    let mut snow_ms = 0.0;
    let mut liq_ms = 0.0;
    with_engine_scene_overlay(&mut engine, &mut overlay, |s| unsafe {
        ok(ba_scene_find_object(s, c"Runner".as_ptr(), &mut actor_id));
        ok(ba_scene_find_object(s, c"Floor".as_ptr(), &mut floor_id));
        let cfg = BaSnowConfig {
            cell: 0.05,
            fps: 24.0,
            min: [-1.0, -1.0, -0.2],
            max: [1.0, 1.0, 1.2],
            last_frame,
            ..Default::default()
        };
        let mat = BaSnowMaterial::default();
        let solids = [
            BaSnowSolid {
                id: floor_id,
                kind: BA_SNOW_SOLID_MESH,
                ..Default::default()
            },
            BaSnowSolid {
                id: actor_id,
                kind: BA_SNOW_SOLID_ACTOR,
                ..Default::default()
            },
        ];
        let snow_look = BaSnowLook::default();
        let mut snow_idx = 0u32;
        let t0 = Instant::now();
        ok(ba_scene_snow(
            s,
            &cfg,
            &mat,
            1,
            solids.as_ptr(),
            solids.len(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            &snow_look,
            std::ptr::null(),
            &mut snow_idx,
        ));
        snow_ms = t0.elapsed().as_secs_f64() * 1e3;

        let dom = BaLiquidDomain {
            min: [-0.8, -0.8, -0.1],
            max: [0.8, 0.8, 1.0],
            grid: [24, 24, 24],
            fps: 24.0,
            ..Default::default()
        };
        let emitter = BaEmitter {
            kind: BA_EMITTER_SPHERE,
            start_frame: 0,
            end_frame: 2,
            p0: [0.0, 0.0, 0.8],
            r0: 0.04,
            ..Default::default()
        };
        let obstacle = BaObstacle {
            scene: s,
            id: actor_id,
            sticky: BA_OBSTACLE_ACTOR,
            center: [last_frame as f32, 0.0, 0.0],
            half_extents: [0.0; 3],
            adhesion: -1.0,
            friction: -1.0,
        };
        let look = BaLiquidLook::default();
        let t1 = Instant::now();
        ok(ba_scene_liquid(
            s,
            c"blood".as_ptr(),
            u32::MAX,
            &dom,
            &look,
            &emitter,
            1,
            &obstacle,
            1,
        ));
        liq_ms = t1.elapsed().as_secs_f64() * 1e3;
    });

    eprintln!("BENCH ffi_actor_60f: s.snow={snow_ms:.2}ms, s.liquid(cached)={liq_ms:.2}ms");
    assert_eq!(engine.frame(), saved_frame, "sampling must not mutate the scene frame");
    assert!(
        liq_ms < snow_ms.max(20.0) * 1.5,
        "s.liquid should reuse cached actor sample: snow={snow_ms:.2}ms liq={liq_ms:.2}ms"
    );
}