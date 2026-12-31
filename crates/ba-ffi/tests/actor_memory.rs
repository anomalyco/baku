//! What an actor leaves behind when it changes over and over at one frame, as when somebody
//! drags a slider. Counted to the byte, so that a small leak fails as surely as a large one.

use ba_core::dom::{Kind, NativeEngine};
use ba_data_abi::ext::native_v2::{host_target_triple, target_lib_filenames};
use ba_ffi::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicIsize, Ordering::Relaxed};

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

fn load(out: &Path, blood: &Path) {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    let source = repo.join("blood/ba-ext/testdata/actor_ext");
    copy_dir(&source, out);
    let target = host_target_triple();
    let filename = target_lib_filenames("baku_test_actor", &target)
        .into_iter()
        .next()
        .expect("host target library filename");
    let out_lib = out.join("lib").join(&target).join(filename);
    std::fs::create_dir_all(out_lib.parent().unwrap()).unwrap();
    let output = Command::new(blood)
        .args([
            "--no-color",
            "build",
            "actor_ext",
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&out_lib)
        .current_dir(out)
        .env("BLOOD_TOOLCHAIN", "local")
        .output()
        .expect("spawn blood build");
    assert!(
        output.status.success(),
        "blood build failed for actor_ext:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        out_lib.is_file(),
        "blood build did not produce {}",
        out_lib.display()
    );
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
    let Some(blood) = find_blood() else {
        eprintln!("skipping pure-Blood actor memory test: blood >= 0.0.26 not found via BLOOD_BIN or PATH");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    load(dir.path(), &blood);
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