//! What an actor leaves behind when it changes over and over at one frame, as when somebody
//! drags a slider. Counted to the byte, so that a small leak fails as surely as a large one.

use ba_core::dom::{Kind, NativeEngine};
use ba_ffi::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::CString;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicIsize, Ordering::Relaxed};

struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);

// SAFETY: every call goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const SLOT: &str = "baku.test_actor.v1";

fn ok(status: BaStatus) {
    assert_eq!(status, BaStatus::Ok, "{}", last_error_string());
}

fn load(out: &Path) {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let source = crates.join("ba-ext/testdata/actor_ext");
    std::fs::copy(source.join("extension.toml"), out.join("extension.toml")).unwrap();
    let (prefix, suffix) = (std::env::consts::DLL_PREFIX, std::env::consts::DLL_EXTENSION);
    let status = Command::new("cc")
        .args(["-std=c11", "-shared", "-fPIC", "-O1", "-I"])
        .arg(crates.join("ba-ext/include"))
        .arg("-I")
        .arg(crates.join("ba-ffi/include"))
        .arg(source.join("actor_ext.c"))
        .arg("-o")
        .arg(out.join(format!("{prefix}baku_test_actor.{suffix}")))
        .arg("-lm")
        .status()
        .unwrap();
    assert!(status.success());
    let package = CString::new(out.to_str().unwrap()).unwrap();
    let (mut id, mut len) = ([0u8; 64], 0);
    ok(unsafe { ba_ext_load(package.as_ptr(), id.as_mut_ptr(), id.len(), &mut len) });
}

fn state(length: f32) -> Vec<u8> {
    let words = [0x314C_4146u32, 40, 5, length.to_bits()];
    words.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn shutter(engine: &mut NativeEngine, shutter: f32) {
    with_engine_scene(engine, |s| ok(ba_camera_set_shutter(s, shutter)));
    engine.flush_deferred().unwrap();
}

type Change<'a> = &'a dyn Fn(&mut NativeEngine, usize);

/// Bytes that further changes leave behind, once the scene has settled.
fn left_behind(engine: &mut NativeEngine, change: Change) -> isize {
    const COUNT: usize = 40;
    (0..COUNT).for_each(|i| change(engine, i));
    let before = LIVE.load(Relaxed);
    (COUNT..2 * COUNT).for_each(|i| change(engine, i));
    LIVE.load(Relaxed) - before
}

// The only test of this file: another one beside it would be counted, too.
#[test]
fn changes_at_one_frame_leave_nothing_behind() {
    let dir = tempfile::tempdir().unwrap();
    load(dir.path());
    let mut engine = NativeEngine::new().unwrap();
    with_engine_scene(&mut engine, |s| {
        for name in [c"Leaner", c"Other"] {
            let (eval, state) = (c"baku.test_actor.eval".as_ptr(), state(0.3));
            let out = std::ptr::null_mut();
            ok(unsafe { ba_actor_bind(s, name.as_ptr(), eval, state.as_ptr(), state.len(), out) });
        }
    });
    // Smooth surfaces take seconds without optimisation, and are not what is asked here.
    for name in ["Leaner.Body", "Other.Body"] {
        let body = engine.find(Kind::Object, name).unwrap();
        for modifier in engine.modifiers(body).unwrap() {
            for shown in ["show_viewport", "show_render"] {
                engine.set_bool(modifier, shown, false).unwrap();
            }
        }
    }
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
    with_engine_scene(&mut engine, |s| ok(unsafe { ba_scene_shot(s, 0, c"Shot".as_ptr(), &camera) }));
    let by_state = |engine: &mut NativeEngine, i: usize| {
        let state = state(0.3 + 0.001 * i as f32);
        let object = engine.find(Kind::Object, "Leaner").unwrap();
        let key = host::ext_state_idprop_key(SLOT);
        engine.idprop_set_bytes(object, &key, &state).unwrap();
        engine_state_changed(engine, "Leaner", SLOT, &state).unwrap();
    };
    let by_channel = |engine: &mut NativeEngine, i: usize| {
        let sway = [0.001 * i as f32, 0., 0., 0.];
        with_engine_scene(engine, |s| {
            let (actor, channel) = (c"Leaner".as_ptr(), c"sway".as_ptr());
            ok(unsafe { ba_actor_channel_set(s, actor, channel, 0, sway.as_ptr(), 0) });
        });
        engine.flush_deferred().unwrap();
    };
    // As a session runs an operation of an extension.
    let by_operation = |engine: &mut NativeEngine, i: usize| {
        let before = engine.checkpoint();
        let sway = [0.002 * i as f32, 0., 0., 0.];
        let edit = engine.defer_edit_no_flush(|engine| {
            with_engine_scene(engine, |s| {
                let (actor, channel) = (c"Leaner".as_ptr(), c"sway".as_ptr());
                ok(unsafe { ba_actor_channel_set(s, actor, channel, 0, sway.as_ptr(), 0) });
            });
            Ok(())
        });
        edit.unwrap();
        engine.flush_deferred().unwrap();
        drop(before);
    };
    let by_shutter = |engine: &mut NativeEngine, i: usize| shutter(engine, 0.5 + 0.001 * i as f32);
    for blurred in [false, true] {
        shutter(&mut engine, if blurred { 0.5 } else { 0. });
        let changes: [(&str, Change); 3] = [
            ("state", &by_state),
            ("channel", &by_channel),
            ("channel in an operation", &by_operation),
        ];
        for (what, change) in changes {
            let left = left_behind(&mut engine, change);
            assert_eq!(left, 0, "bytes left by 40 changes of the {what}, motion blur: {blurred}");
        }
    }
    assert_eq!(left_behind(&mut engine, &by_shutter), 0, "bytes left by 40 shutters");
    engine.find(Kind::Object, "Leaner.Body").unwrap();
}