//! A session's scratch dir belongs to the live process that owns it, whatever kind of process
//! that is: another process's sweep of the same session's scratch (a session of the same name
//! ending there, or `ba session stop` of a session no daemon runs) never removes it.

use ba_commands::SessionState;
use std::io::{BufRead, BufReader, Lines};
use std::path::PathBuf;
use std::process::{Child, ChildStdout, Command, Stdio};

const OWNER_ENV: &str = "BA_TEST_SCRATCH_OWNER";

/// A child process (this test binary again, running `test`) that owns a dir of `session` as
/// `test` makes it, alive until its stdin closes; with the dir it printed.
fn spawn_owner(test: &str, session: &str) -> (Child, Lines<BufReader<ChildStdout>>, PathBuf) {
    let mut owner = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            &format!("scratch_owner::{test}"),
            "--nocapture",
            "--test-threads=1",
        ])
        .env(OWNER_ENV, session)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn owner");
    let mut out = BufReader::new(owner.stdout.take().unwrap()).lines();
    let owned = out
        .by_ref()
        .map_while(Result::ok)
        .find_map(|line| Some(PathBuf::from(line.split_once("OWNER ")?.1)))
        .expect("owner's dir");
    (owner, out, owned)
}

/// Close the owner's stdin and wait for it; whether it exited cleanly.
fn end_owner(mut owner: Child, out: Lines<BufReader<ChildStdout>>) -> bool {
    drop(owner.stdin.take());
    out.for_each(drop);
    owner.wait().expect("owner exit").success()
}

#[test]
fn a_live_owners_scratch_dir_survives_another_processs_sweep() {
    if let Ok(session) = std::env::var(OWNER_ENV) {
        // The owner: an in-process session that holds no session life lock.
        let state = SessionState::new(session);
        println!("OWNER {}", state.scratch_dir.display());
        let _ = std::io::stdin().read_line(&mut String::new());
        return;
    }
    let session = format!("teartest-scratch-owner-{}", std::process::id());
    let (owner, out, owned) = spawn_owner(
        "a_live_owners_scratch_dir_survives_another_processs_sweep",
        &session,
    );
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

    let owner_ok = end_owner(owner, out);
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

#[test]
fn a_live_session_daemons_scratch_dir_survives_a_same_name_sessions_end() {
    let runtime = ba_protocol::platform::runtime_dir();
    if let Ok(session) = std::env::var(OWNER_ENV) {
        // A daemon that holds the session's life lock and a scratch dir it holds no lock on (as
        // one built before scratch dirs were owned does).
        let _life =
            ba_supervisor::LifeLock::acquire(&ba_supervisor::life_lock_path(&runtime, &session))
                .expect("life lock");
        let dir = ba_commands::state::session_dir(
            &ba_protocol::platform::scratch_dir_in(&runtime),
            &session,
        );
        std::fs::create_dir_all(&dir).expect("scratch dir");
        println!("OWNER {}", dir.display());
        let _ = std::io::stdin().read_line(&mut String::new());
        return;
    }
    let session = format!("teartest-scratch-daemon-{}", std::process::id());
    let (owner, out, owned) = spawn_owner(
        "a_live_session_daemons_scratch_dir_survives_a_same_name_sessions_end",
        &session,
    );

    drop(SessionState::new(&session));
    let kept = owned.is_dir();

    let owner_ok = end_owner(owner, out);
    let _ = std::fs::remove_dir_all(&owned);
    let _ = std::fs::remove_file(ba_supervisor::life_lock_path(&runtime, &session));
    assert!(
        kept,
        "a same-name session's end removed a live daemon's dir"
    );
    assert!(owner_ok, "the owner failed");
}
