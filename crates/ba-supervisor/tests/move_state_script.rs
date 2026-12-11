//! tools/move-state.sh, the one-time move of a user's blender-agent folders to Baku's, run against
//! a home of the test's own: it moves the runtime, config and state folders and the install dirs
//! and relinks ~/.local/bin, and refuses (moving nothing, stopping nothing) while a daemon is alive,
//! a half-exited one included, while a GPU slot lock is held, when a check fails or when a
//! destination exists. A true zombie is not alive. The daemons here have a name of the test's own
//! (MOVE_STATE_DAEMON_NAME), so the machine's real ba-daemons don't count.
#![cfg(target_os = "linux")]

use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

static NEXT: AtomicU32 = AtomicU32::new(0);

struct Home {
    root: PathBuf,
    /// The process name the script looks for (at most 15 bytes, the kernel's comm).
    daemon: String,
}

impl Home {
    /// A home with a blender-agent user's folders, install dirs and ba link.
    fn new() -> Self {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let root = std::env::temp_dir().join(format!("ba-move-state-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let home = Self {
            daemon: format!("msd{}{n}", std::process::id() % 1_000_000),
            root,
        };
        for (file, text) in [
            (".blender-agent/sessions/s.json", "{}"),
            (".blender-agent/shader-cache/nvidia/x", "cache"),
            (".config/blender-agent/config.json", "{\"gpu\":\"auto\"}"),
            (".local/state/blender-agent/python-calls.jsonl", "log"),
            ("opt/blender-agent/bin/ba", "ba"),
            ("opt/blender-agent-lib/libblender_agent.so", "lib"),
            ("opt/blender-agent-lib.prev/libblender_agent.so", "old lib"),
        ] {
            let path = home.root.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        std::fs::create_dir_all(home.root.join(".local/bin")).unwrap();
        std::os::unix::fs::symlink(
            home.root.join("opt/blender-agent/bin/ba"),
            home.root.join(".local/bin/ba"),
        )
        .unwrap();
        home
    }

    fn run(&self, args: &[&str]) -> Output {
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/move-state.sh");
        Command::new("bash")
            .arg(script)
            .args(args)
            .env("HOME", &self.root)
            .env_remove("XDG_CONFIG_HOME")
            .env_remove("XDG_STATE_HOME")
            .env("MOVE_STATE_DAEMON_NAME", &self.daemon)
            .output()
            .expect("run move-state.sh")
    }

    /// Files under the home, relative, sorted (links as "link -> target").
    fn files(&self) -> Vec<String> {
        fn walk(dir: &Path, root: &Path, out: &mut Vec<String>) {
            for entry in std::fs::read_dir(dir).unwrap().flatten() {
                let path = entry.path();
                let rel = path.strip_prefix(root).unwrap().display().to_string();
                if path.is_symlink() {
                    let target = std::fs::read_link(&path).unwrap();
                    let target = target
                        .strip_prefix(root)
                        .unwrap_or(&target)
                        .display()
                        .to_string();
                    out.push(format!("{rel} -> {target}"));
                } else if path.is_dir() {
                    walk(&path, root, out);
                } else {
                    out.push(rel);
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.root, &self.root, &mut out);
        out.sort();
        out
    }

    /// A process named like the daemon (a script's process takes the script's name) that waits
    /// `secs` seconds on its own pipe and starts no child.
    fn spawn_daemon(&self, secs: &str) -> Child {
        let exe = self.bin().join(&self.daemon);
        if !exe.exists() {
            std::fs::create_dir_all(self.bin()).unwrap();
            std::fs::write(
                &exe,
                "#!/bin/bash\nexec 3<> <(:)\nread -t \"$1\" -u 3 || true\n",
            )
            .unwrap();
            std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        Command::new(exe)
            .arg(secs)
            .spawn()
            .expect("spawn fake daemon")
    }
}

impl Home {
    /// Beside the home, not in it: where the fake daemon's executable lives.
    fn bin(&self) -> PathBuf {
        self.root.with_extension("bin")
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
        let _ = std::fs::remove_dir_all(self.bin());
    }
}

fn text(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// The process's state letter (R, S, Z, ...) from /proc/<pid>/stat.
fn state(pid: u32) -> Option<String> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    Some(stat.rsplit_once(") ")?.1.split(' ').next()?.to_string())
}

fn assert_refused(home: &Home, output: &Output, why: &str, before: &[String]) {
    assert_eq!(output.status.code(), Some(1), "{}", text(output));
    assert!(
        text(output).contains("REFUSED, nothing moved"),
        "{}",
        text(output)
    );
    assert!(text(output).contains(why), "{}", text(output));
    assert_eq!(home.files(), before);
}

const MOVED: [&str; 8] = [
    ".baku/sessions/s.json",
    ".baku/shader-cache/nvidia/x",
    ".config/baku/config.json",
    ".local/bin/ba -> opt/baku/bin/ba",
    ".local/state/baku/python-calls.jsonl",
    "opt/baku-lib.prev/libblender_agent.so",
    "opt/baku-lib/libblender_agent.so",
    "opt/baku/bin/ba",
];

#[test]
fn moves_every_folder_and_install_dir_and_relinks_ba() {
    let home = Home::new();
    let output = home.run(&[]);
    assert!(output.status.success(), "{}", text(&output));
    assert_eq!(home.files(), MOVED, "{}", text(&output));
    assert_eq!(
        std::fs::read_to_string(home.root.join(".config/baku/config.json")).unwrap(),
        "{\"gpu\":\"auto\"}"
    );
    // A second run finds nothing left to move.
    let again = home.run(&[]);
    assert!(again.status.success(), "{}", text(&again));
    assert!(text(&again).contains("nothing to move"), "{}", text(&again));
}

#[test]
fn a_dry_run_moves_nothing() {
    let home = Home::new();
    let before = home.files();
    let output = home.run(&["--dry-run"]);
    assert!(output.status.success(), "{}", text(&output));
    assert!(text(&output).contains("would: mv"), "{}", text(&output));
    assert_eq!(home.files(), before);
}

#[test]
fn refuses_while_a_daemon_lives_and_stops_nothing() {
    let home = Home::new();
    let before = home.files();
    let mut daemon = home.spawn_daemon("60");
    // Running, under the daemon's name (bash has read the script).
    let deadline = Instant::now() + Duration::from_secs(10);
    while std::fs::read_to_string(format!("/proc/{}/comm", daemon.id()))
        .unwrap()
        .trim()
        != home.daemon
        || state(daemon.id()).as_deref() != Some("S")
    {
        assert!(Instant::now() < deadline, "the fake daemon never ran");
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = home.run(&[]);
    let alive = daemon.try_wait().unwrap().is_none();
    daemon.kill().unwrap();
    daemon.wait().unwrap();
    assert_refused(
        &home,
        &output,
        &format!("live {} processes: {}", home.daemon, daemon.id()),
        &before,
    );
    assert!(alive, "the script stopped the daemon");
}

#[test]
fn a_true_zombie_is_not_alive() {
    let home = Home::new();
    let mut zombie = home.spawn_daemon("0");
    let deadline = Instant::now() + Duration::from_secs(10);
    while state(zombie.id()).as_deref() != Some("Z") {
        assert!(Instant::now() < deadline, "no zombie");
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = home.run(&[]);
    zombie.wait().unwrap();
    assert!(output.status.success(), "{}", text(&output));
    assert_eq!(home.files(), MOVED);
}

#[test]
fn a_daemon_whose_leader_exited_with_threads_running_is_alive() {
    let home = Home::new();
    let before = home.files();
    // The leader names itself like the daemon, starts a thread and exits alone (SYS_exit): the
    // leader is Z while the thread runs, as after an interrupted ba-daemon.
    let exit = if cfg!(target_arch = "aarch64") {
        93
    } else {
        60
    };
    let program = format!(
        "import ctypes, threading, time\n\
         libc = ctypes.CDLL(None, use_errno=True)\n\
         libc.prctl(15, b'{}', 0, 0, 0)\n\
         threading.Thread(target=lambda: time.sleep(60), daemon=True).start()\n\
         libc.syscall({exit}, 0)\n",
        home.daemon
    );
    let mut half = Command::new("python3")
        .args(["-I", "-c", &program])
        .stdout(Stdio::null())
        .spawn()
        .expect("python3");
    let pid = half.id();
    let deadline = Instant::now() + Duration::from_secs(10);
    while state(pid).as_deref() != Some("Z") {
        assert!(Instant::now() < deadline, "the leader never exited");
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = home.run(&[]);
    let _ = half.kill();
    half.wait().unwrap();
    assert_refused(
        &home,
        &output,
        &format!("live {} processes: {pid}", home.daemon),
        &before,
    );
}

#[test]
fn refuses_while_a_gpu_slot_lock_is_held() {
    let home = Home::new();
    let lock = home.root.join(".blender-agent/gpu-slot-1.lock");
    std::fs::write(&lock, "").unwrap();
    let before = home.files();
    // Held as a daemon holds its slot: an flock on an open file.
    let holder = File::open(&lock).unwrap();
    assert_eq!(unsafe { libc::flock(holder.as_raw_fd(), libc::LOCK_EX) }, 0);
    let output = home.run(&[]);
    drop(holder);
    assert_refused(&home, &output, "GPU slot lock held", &before);
    // Once it is free, the same home moves.
    assert!(home.run(&[]).status.success());
}

#[test]
fn refuses_when_a_destination_exists_or_a_check_fails() {
    let home = Home::new();
    std::fs::create_dir_all(home.root.join(".baku")).unwrap();
    let before = home.files();
    let output = home.run(&[]);
    assert_refused(&home, &output, ".baku exists already", &before);

    std::fs::remove_dir(home.root.join(".baku")).unwrap();
    let before = home.files();
    let output = home.run(&["--check", "exit 3"]);
    assert_refused(&home, &output, "check failed: exit 3", &before);
    assert!(home.run(&["--check", "true"]).status.success());
}
