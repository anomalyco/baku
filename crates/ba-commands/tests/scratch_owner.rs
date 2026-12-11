//! A session's scratch dir belongs to the live process that owns it, whatever kind of process
//! that is: another process's sweep of the same session's scratch (a session of the same name
//! ending there, or `ba session stop` of a session no daemon runs) never removes it.

use ba_commands::SessionState;
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};

const OWNER_ENV: &str = "BA_TEST_SCRATCH_OWNER";

#[test]
fn a_live_owners_scratch_dir_survives_another_processs_sweep() {
    if let Ok(session) = std::env::var(OWNER_ENV) {
        // The owner: an in-process session that holds no session life lock, alive until stdin closes.
        let state = SessionState::new(session);
        println!("OWNER {}", state.shm_dir.display());
        let _ = std::io::stdin().read_line(&mut String::new());
        return;
    }
    let session = format!("teartest-scratch-owner-{}", std::process::id());
    let mut owner = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_live_owners_scratch_dir_survives_another_processs_sweep",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(OWNER_ENV, &session)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn owner");
    let mut out = BufReader::new(owner.stdout.take().unwrap()).lines();
    let owned = out
        .by_ref()
        .map_while(Result::ok)
        .find_map(|line| Some(std::path::PathBuf::from(line.split_once("OWNER ")?.1)))
        .expect("owner's dir");
    assert!(owned.is_dir());

    // A session of the same name ends in this process: it sweeps its gone predecessors' dirs.
    drop(SessionState::new(&session));
    let after_session_sweep = owned.is_dir();
    // A stop of the session (no daemon runs it) sweeps its scratch.
    let manager = ba_supervisor::SessionManager::new(
        Some(ba_protocol::platform::runtime_dir()),
        Default::default(),
    );
    let _ = manager.stop(&session);
    let after_stop_sweep = owned.is_dir();

    drop(owner.stdin.take());
    out.for_each(drop);
    let owner_ok = owner.wait().expect("owner exit").success();
    let removed_at_exit = !owned.exists();
    let _ = std::fs::remove_dir_all(&owned);
    assert!(
        after_session_sweep,
        "a same-name session's end removed a live owner's dir"
    );
    assert!(
        after_stop_sweep,
        "a session stop removed a live owner's dir"
    );
    assert!(owner_ok, "the owner failed");
    assert!(removed_at_exit, "the owner removes its dir when it ends");
}
