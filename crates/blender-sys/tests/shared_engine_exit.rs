//! A process using the shared engine exits cleanly and leaves no Blender session temp dir.
//! Blender's teardown never runs from an exit handler: there it freed static data exit() had
//! already destroyed (Cycles' device lists, created after the handler was registered), which
//! aborted on macOS.
//!
//! The test re-executes this binary as the child that uses the engine.

use std::path::PathBuf;

const CHILD: &str = "BA_SHARED_ENGINE_EXIT_CHILD";

/// The child half: runs only when the parent sets CHILD to the file to record the temp dir in.
#[test]
fn child_uses_the_shared_engine() {
    let Some(record) = std::env::var_os(CHILD) else {
        return;
    };
    let tempdir = blender_sys::shared_engine(false, |eng| {
        // Enumerating Cycles devices creates statics after the exit handler was registered.
        eng.cycles_set_device("CPU").expect("Cycles CPU device");
        eng.tempdir_session().expect("session temp dir")
    });
    assert!(tempdir.is_dir(), "{} is not a directory", tempdir.display());
    std::fs::write(record, tempdir.to_string_lossy().as_bytes()).unwrap();
}

#[test]
fn a_shared_engine_process_exits_cleanly_and_removes_its_temp_dir() {
    let record = std::env::temp_dir().join(format!("ba-shared-engine-exit-{}", std::process::id()));
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "child_uses_the_shared_engine",
            "--test-threads=1",
        ])
        .env(CHILD, &record)
        .status()
        .unwrap();
    assert!(status.success(), "the child process ended with {status}");
    let tempdir =
        PathBuf::from(std::fs::read_to_string(&record).expect("the child recorded its temp dir"));
    let _ = std::fs::remove_file(&record);
    assert!(
        !tempdir.exists(),
        "the session temp dir {} is left behind",
        tempdir.display()
    );
}
