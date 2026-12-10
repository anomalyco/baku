//! The console capture test lives in its own test binary on purpose: capturing redirects
//! the process-wide fds 1 and 2 to a scratch file, and in the lib's unit-test binary other tests
//! (and libtest's own progress lines) keep writing to fd 1, interleaving with and
//! overwriting the captured C stdio output. With no other test in this binary nothing
//! else touches those fds, and the test asserts the real capture behaviour.
//!
//! Keep this file to that single test.

use ba_commands::handlers::render_console::run_captured;
use serde_json::json;

#[test]
fn capture_reads_c_stdio_and_restores_the_console() {
    // Inject the failure the way EEVEE does (buffered C printf) plus a CLOG-style
    // stderr line, and check both reach the report while the fds come back.
    let before = unsafe { libc::dup(1) };
    assert!(before >= 0);
    let result = run_captured(|| {
        unsafe {
            libc::printf(
                c"Error: Could not allocate shadow atlas. Most likely out of GPU memory.\n"
                    .as_ptr(),
            );
        }
        let line = b"Error: Shadow buffer full, may result in missing shadows\n";
        unsafe {
            libc::write(2, line.as_ptr().cast(), line.len());
        }
        Ok(json!({"path": "/tmp/x.png", "warnings": []}))
    });
    let err = result.unwrap_err();
    let details = err.details.unwrap();
    assert_eq!(details["gpu_messages"].as_array().unwrap().len(), 1);
    assert_eq!(details["degraded_messages"].as_array().unwrap().len(), 1);
    // fd 1 points at the original target again.
    let same = unsafe {
        let mut a: libc::stat = std::mem::zeroed();
        let mut b: libc::stat = std::mem::zeroed();
        libc::fstat(1, &mut a);
        libc::fstat(before, &mut b);
        libc::close(before);
        a.st_dev == b.st_dev && a.st_ino == b.st_ino
    };
    assert!(same);
    // The capture file is gone from the scratch dir.
    let prefix = format!("render-console-{}-", std::process::id());
    let left: Vec<_> = std::fs::read_dir(ba_protocol::scratch_dir())
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with(&prefix))
        .collect();
    assert!(left.is_empty(), "capture files left behind: {left:?}");
}
