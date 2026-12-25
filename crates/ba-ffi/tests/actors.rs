//! Hair curves and extension actors on an engine-backed scene.

use ba_core::dom::{Kind, NativeEngine};
use ba_ext::eval_v3::decode_eval;
use ba_ffi::*;
use std::ffi::{CString, c_char};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

fn ok(status: BaStatus) {
    assert_eq!(status, BaStatus::Ok, "{}", last_error_string());
}

fn c(text: &str) -> CString {
    CString::new(text).unwrap()
}

fn build(out: &Path, name: &str, source: &str) -> PathBuf {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let source = crates.join("ba-ext/testdata").join(source);
    let dir = out.join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(
        source.parent().unwrap().join("extension.toml"),
        dir.join("extension.toml"),
    )
    .unwrap();
    let library = dir.join(format!(
        "{}{name}.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    ));
    let status = Command::new("cc")
        .args(["-std=c11", "-shared", "-fPIC", "-O1", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(crates.join("ba-ext/include"))
        .arg("-I")
        .arg(crates.join("ba-ffi/include"))
        .arg(&source)
        .arg("-o")
        .arg(&library)
        .arg("-lm")
        .status()
        .unwrap();
    assert!(status.success());
    dir
}

/// Load both test extensions once: the registry is process-wide.
fn extensions() -> &'static Path {
    static DIR: OnceLock<tempfile::TempDir> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        for (name, source) in [
            ("baku_test_actor", "actor_ext/actor_ext.c"),
            ("baku_test_ext", "test_ext/test_ext.c"),
            ("baku_test_sim", "sim_ext/sim_ext.c"),
        ] {
            let package = c(build(dir.path(), name, source).to_str().unwrap());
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

    // An undeclared channel is kept and reported too.
    key(&mut engine, c"extra", 1, &[0., 4.], &[[0.; 4], [4., 8., 12., 0.]], &[], 2);
    assert_eq!(channel(&mut engine, c"extra", 3.).v[..3], [0.; 3]);
    on(&mut engine, |s| unsafe {
        assert_eq!(
            ba_actor_channel_set(s, c"Leaner".as_ptr(), c"extra".as_ptr(), 0, [0f32; 4].as_ptr(), 0),
            BaStatus::InvalidArgument
        );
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
    let items = ba_ext::eval_v3::decode_library(&bytes[..len]).unwrap();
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
    let parsed = ba_blend::Blend::parse(file.as_bytes()).unwrap();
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
