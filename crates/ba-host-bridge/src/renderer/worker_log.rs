//! Each renderer's stderr (Blender, Cycles and driver messages, and its own log lines) in a file
//! of its own beside the session's daemon log: `<logs>/<session>.renderer-<pid>.log`. A pipe,
//! not an inherited handle, so the author can bound it: past [`CAP`] the file moves to `.1`
//! and starts again, and a session keeps the files of its last [`KEPT`] renderers.
//!
//! Two threads, so the renderer never waits on a disk: the reader only drains the pipe into a
//! bounded queue, dropping (and counting) what the writer has no room for; the writer does all
//! file work, a hung filesystem or a blocked daemon log stalling only itself.
use std::{
    fs::{File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, SyncSender, TrySendError},
    },
    thread,
};

use ba_core::engine_abi::platform::OwnerOnly;

const CAP: u64 = 2 * 1024 * 1024;
const KEPT: usize = 8;
/// Reads queued for the writer, of up to [`CHUNK`] bytes each.
const QUEUE: usize = 64;
const CHUNK: usize = 8192;

/// Where a renderer's stderr goes.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Destination {
    /// Its own log file.
    File(PathBuf),
    /// The daemon log, each line prefixed `renderer <pid>:`, when its file could not be made.
    DaemonLog,
}

/// Start copying `pipe` (renderer `pid` of `session`) into its log under `dir`, and say where
/// its lines go: the file, or the daemon log when the file can't be created. Only creating the
/// file happens here, once at spawn; the threads do the rest.
pub(super) fn capture(
    pipe: impl Read + Send + 'static,
    dir: &Path,
    session: &str,
    pid: u32,
) -> Destination {
    let path = dir.join(format!("{session}.renderer-{pid}.log"));
    let (file, destination) = match std::fs::create_dir_all(dir).and_then(|()| open(&path)) {
        Ok(file) => {
            crate::actor_support::log(&format!("renderer {pid}: stderr in {}", path.display()));
            (Some(file), Destination::File(path.clone()))
        }
        Err(e) => {
            crate::actor_support::log(&format!(
                "renderer {pid}: cannot create {}: {e}; its stderr goes to this log",
                path.display()
            ));
            (None, Destination::DaemonLog)
        }
    };
    let (tx, rx) = mpsc::sync_channel(QUEUE);
    if file.is_some() {
        let header = format!(
            "=== {} renderer boot pid={pid} daemon_pid={} session={session} ===\n",
            crate::actor_support::utc_timestamp(),
            std::process::id(),
        );
        let _ = tx.try_send(header.into_bytes());
    }
    let dropped = Arc::new(AtomicU64::new(0));
    let writer = {
        let (dir, session, dropped) = (dir.to_owned(), session.to_owned(), dropped.clone());
        thread::Builder::new()
            .name("renderer-log".into())
            .spawn(move || write(rx, file, &dir, &session, &path, pid, &dropped))
    };
    if let Err(e) = writer {
        crate::actor_support::log(&format!("renderer {pid} log writer: {e}"));
    }
    // Without a writer the reader still drains the pipe, discarding it.
    let reader = thread::Builder::new()
        .name("renderer-stderr".into())
        .spawn(move || read(pipe, &tx, &dropped));
    if let Err(e) = reader {
        crate::actor_support::log(&format!("renderer {pid} stderr reader: {e}"));
    }
    destination
}

/// Drain `pipe` into `tx` until it closes. Never blocks on anything but the pipe: a read the
/// queue has no room for is dropped and its lines counted in `dropped`.
fn read(mut pipe: impl Read, tx: &SyncSender<Vec<u8>>, dropped: &AtomicU64) {
    let mut buf = [0u8; CHUNK];
    loop {
        let n = match pipe.read(&mut buf) {
            Ok(0) => return,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return,
        };
        match tx.try_send(buf[..n].to_vec()) {
            Ok(()) | Err(TrySendError::Disconnected(_)) => {}
            Err(TrySendError::Full(chunk)) => {
                let lines = chunk.iter().filter(|b| **b == b'\n').count().max(1);
                dropped.fetch_add(lines as u64, Ordering::Relaxed);
            }
        }
    }
}

fn open(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .owner_only()
        .open(path)
}

fn rotated(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".1");
    PathBuf::from(name)
}

/// Write what `rx` brings into `file` (rotating it at [`CAP`]), or without one into the daemon
/// log.
fn write(
    rx: Receiver<Vec<u8>>,
    mut file: Option<File>,
    dir: &Path,
    session: &str,
    path: &Path,
    pid: u32,
    dropped: &AtomicU64,
) {
    let logged = file.is_some();
    if logged {
        prune(dir, session, path);
    }
    let mut size = 0u64;
    let mut emit = |bytes: &[u8], file: &mut Option<File>| {
        for line in String::from_utf8_lossy(bytes).lines() {
            ba_commands::handlers::render::note_metal_kernel_compile_text(line);
        }
        if !logged {
            for line in String::from_utf8_lossy(bytes).lines() {
                crate::actor_support::log(&format!("renderer {pid}: {line}"));
            }
            return;
        }
        if size + bytes.len() as u64 > CAP {
            drop(file.take());
            *file = std::fs::rename(path, rotated(path))
                .and_then(|()| open(path))
                .ok();
            size = 0;
        }
        // A failed write loses log text, never the renderer.
        if let Some(f) = file
            && f.write_all(bytes).is_ok()
        {
            size += bytes.len() as u64;
        }
    };
    let note = |n: u64| format!("[baku] {n} stderr line(s) dropped: the log could not keep up\n");
    for chunk in rx {
        let n = dropped.swap(0, Ordering::Relaxed);
        if n > 0 {
            emit(note(n).as_bytes(), &mut file);
        }
        emit(&chunk, &mut file);
    }
    let n = dropped.swap(0, Ordering::Relaxed);
    if n > 0 {
        emit(note(n).as_bytes(), &mut file);
    }
}

/// Remove all but the newest [`KEPT`] renderer logs of `session`, never `current`.
fn prune(dir: &Path, session: &str, current: &Path) {
    let prefix = format!("{session}.renderer-");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut logs: Vec<(std::time::SystemTime, PathBuf)> = entries
        .flatten()
        .filter(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            name.strip_prefix(&prefix)
                .and_then(|rest| rest.strip_suffix(".log"))
                .is_some_and(|pid| !pid.is_empty() && pid.bytes().all(|b| b.is_ascii_digit()))
        })
        .filter_map(|entry| {
            let modified = entry.metadata().and_then(|m| m.modified()).ok()?;
            Some((modified, entry.path()))
        })
        .filter(|(_, path)| path != current)
        .collect();
    logs.sort_by_key(|(modified, _)| std::cmp::Reverse(*modified));
    for (_, path) in logs.into_iter().skip(KEPT - 1) {
        for file in [rotated(&path), path] {
            if let Err(e) = std::fs::remove_file(&file)
                && e.kind() != io::ErrorKind::NotFound
            {
                crate::actor_support::log(&format!("remove {}: {e}", file.display()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reader_drops_and_counts_what_a_stuck_writer_has_no_room_for() {
        // Nobody receives: the writer is stuck. The reader must still drain to the end.
        let (tx, rx) = mpsc::sync_channel(2);
        let dropped = AtomicU64::new(0);
        let line = "x".repeat(CHUNK - 1) + "\n";
        let text = line.repeat(10);
        read(text.as_bytes(), &tx, &dropped);
        drop(tx);
        assert_eq!(rx.iter().count(), 2);
        assert_eq!(dropped.load(Ordering::Relaxed), 8);
    }

    #[test]
    fn the_writer_notes_dropped_lines_before_what_follows() {
        let dir = std::env::temp_dir().join(format!("ba-worker-note-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("s.renderer-1.log");
        std::fs::create_dir_all(&dir).unwrap();
        let (tx, rx) = mpsc::sync_channel(4);
        let dropped = AtomicU64::new(3);
        tx.send(b"after\n".to_vec()).unwrap();
        drop(tx);
        write(
            rx,
            Some(open(&path).unwrap()),
            &dir,
            "s",
            &path,
            1,
            &dropped,
        );
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "[baku] 3 stderr line(s) dropped: the log could not keep up\nafter\n"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn capture_names_the_file_only_when_it_could_create_it() {
        let dir = std::env::temp_dir().join(format!("ba-worker-dest-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("s.renderer-7.log");
        assert_eq!(
            capture(io::empty(), &dir, "s", 7),
            Destination::File(file.clone())
        );
        assert!(file.is_file());
        // A logs "directory" that is a file: nothing can be created, the daemon log takes the
        // lines.
        let blocked = dir.join("not-a-dir");
        std::fs::write(&blocked, b"x").unwrap();
        assert_eq!(
            capture(io::empty(), &blocked, "s", 8),
            Destination::DaemonLog
        );
        assert!(!blocked.join("s.renderer-8.log").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn capture_writes_boot_separator_header() {
        let dir = std::env::temp_dir().join(format!("ba-worker-hdr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("s.renderer-99.log");
        assert_eq!(
            capture(&b"hello\n"[..], &dir, "s", 99),
            Destination::File(file.clone())
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let text = loop {
            let text = std::fs::read_to_string(&file).unwrap_or_default();
            if text.ends_with("hello\n") || std::time::Instant::now() >= deadline {
                break text;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        let first = text.lines().next().unwrap_or_default();
        assert!(first.starts_with("=== "), "{text}");
        assert!(
            first.contains(&format!(
                "renderer boot pid=99 daemon_pid={} session=s ===",
                std::process::id()
            )),
            "{text}"
        );
        assert!(text.ends_with("hello\n"), "{text}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn cancelled_error_distinguishes_session_shutdown() {
        assert_eq!(
            super::super::cancelled_error_for(false).message,
            "GPU render cancelled"
        );
        assert_eq!(
            super::super::cancelled_error_for(true).message,
            "GPU render cancelled (session.shutdown)"
        );
    }

    #[test]
    fn a_session_keeps_the_logs_of_its_last_renderers_only() {
        let dir = std::env::temp_dir().join(format!("ba-worker-log-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for pid in 1..=KEPT + 3 {
            let path = dir.join(format!("s.renderer-{pid}.log"));
            std::fs::write(&path, b"x").unwrap();
            std::fs::write(rotated(&path), b"x").unwrap();
            // mtimes can tie: make the order explicit.
            let at = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(pid as u64);
            File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(at)
                .unwrap();
        }
        std::fs::write(dir.join("s.log"), b"daemon").unwrap();
        std::fs::write(dir.join("s.renderer-x.log"), b"other").unwrap();
        std::fs::write(dir.join("t.renderer-1.log"), b"other session").unwrap();
        let current = dir.join(format!("s.renderer-{}.log", KEPT + 3));
        prune(&dir, "s", &current);
        for pid in 1..=KEPT + 3 {
            let kept = pid > 3;
            let path = dir.join(format!("s.renderer-{pid}.log"));
            assert_eq!(path.exists(), kept, "{}", path.display());
            assert_eq!(rotated(&path).exists(), kept, "{}", path.display());
        }
        for other in ["s.log", "s.renderer-x.log", "t.renderer-1.log"] {
            assert!(dir.join(other).exists(), "{other}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
