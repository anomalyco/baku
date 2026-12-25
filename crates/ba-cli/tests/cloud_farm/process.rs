//! Every process starts with its own Baku installation roots. No ambient account,
//! session, GPU selection, services, socket, join capability or provider credentials.
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    env,
    fs::{self, File},
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::OnceLock,
    thread,
    time::{Duration, Instant},
};
use tempfile::TempDir;

pub const KEY: &str = "baku-mock-key";

fn executable(name: &str) -> PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    let dir = BIN.get_or_init(|| {
        let dir = env::var_os("BAKU_CLOUD_BIN")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/debug"));
        let dir = dir
            .canonicalize()
            .expect("set BAKU_CLOUD_BIN to the build directory");
        // A separately supplied, production `ba` would ignore the HTTP override.
        // Refuse it *before* handing it even a dummy credential. Search the binary
        // once, in bounded space; this string exists only in the gated transport.
        let marker = b"BAKU_FARM_MOCK_HTTP";
        let contains_bytes = |path: &Path, needle: &[u8]| -> bool {
            let Ok(mut file) = File::open(path) else {
                return false;
            };
            let mut buf = vec![0; 1 << 20];
            let mut carry = 0;
            loop {
                let n = file.read(&mut buf[carry..]).expect("read binary");
                if n == 0 {
                    return false;
                }
                let end = carry + n;
                if buf[..end]
                    .split(|b| *b == needle[0])
                    .skip(1)
                    .any(|rest| rest.starts_with(&needle[1..]))
                {
                    return true;
                }
                carry = end.min(needle.len() - 1);
                buf.copy_within(end - carry..end, 0);
            }
        };
        let ba_path = dir.join(format!("ba{}", env::consts::EXE_SUFFIX));
        assert!(ba_path.is_file(), "missing ba");
        // For dynamic Blood builds, the Rust farm transport lives in ../lib/libba_ffi.{so,dylib}.
        let has_hook = contains_bytes(&ba_path, marker)
            || dir.parent().is_some_and(|prefix| {
                ["libba_ffi.so", "libba_ffi.dylib"].iter().any(|name| {
                    contains_bytes(&ba_path, name.as_bytes())
                        && contains_bytes(&prefix.join("lib").join(name), marker)
                })
            });
        assert!(has_hook, "build ba-cli with --features test-hooks");
        dir
    });
    dir.join(format!("{name}{}", env::consts::EXE_SUFFIX))
}

pub struct Node {
    root: TempDir,
    pub optix: bool,
}

impl Node {
    pub fn new() -> Result<Self> {
        ensure!(
            executable("ba-daemon").is_file(),
            "missing ba-daemon beside test-hooks CLI"
        );
        let tmp = ba_test_support::test_root().canonicalize()?;
        let dir = tempfile::Builder::new().prefix("bf-").tempdir_in(tmp)?;
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
            fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700))?;
            builder.mode(0o700);
            // As installed on macOS, the only link in PATH is ba itself.
            std::os::unix::fs::symlink(executable("ba"), dir.path().join("ba"))?;
        }
        for sub in ["c/baku", "r", "s", "cache", "tmp", "locks", "roaming"] {
            builder.recursive(true).create(dir.path().join(sub))?;
        }
        fs::write(
            dir.path().join("c/baku/farm-policy.json"),
            br#"{"loopback":true,"device":"CPU"}"#,
        )?;
        Ok(Self {
            root: dir,
            optix: false,
        })
    }

    pub fn use_optix(&mut self) -> Result<()> {
        fs::write(
            self.path().join("c/baku/farm-policy.json"),
            br#"{"loopback":true,"device":"OPTIX"}"#,
        )?;
        self.optix = true;
        Ok(())
    }

    pub fn path(&self) -> &Path {
        self.root.path()
    }

    pub fn command(&self, name: &str) -> Command {
        let root = self.path();
        let program = if cfg!(unix) && name == "ba" {
            root.join("ba")
        } else {
            executable(name)
        };
        let mut cmd = Command::new(program);
        cmd.env_clear()
            .current_dir(root)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for k in [
            "PATH",
            "SystemRoot",
            "WINDIR",
            "LD_LIBRARY_PATH",
            "DYLD_LIBRARY_PATH",
        ] {
            if let Some(v) = env::var_os(k) {
                cmd.env(k, v);
            }
        }
        for (key, sub) in [
            ("HOME", ""),
            ("USERPROFILE", ""),
            ("XDG_CONFIG_HOME", "c"),
            ("APPDATA", "roaming"),
            ("XDG_CACHE_HOME", "cache"),
            ("LOCALAPPDATA", "cache"),
            ("TEMP", "tmp"),
            ("TMP", "tmp"),
            ("TMPDIR", "tmp"),
            ("BAKU_STATE_DIR", "s"),
            ("BAKU_RUNTIME_DIR", "r"),
            ("BAKU_GPU_SLOT_PREFIX", "locks/gpu"),
        ] {
            cmd.env(key, root.join(sub));
        }
        cmd.env("BAKU_DAEMON_BIN", executable("ba-daemon"))
            .env("BAKU_TASKS", "false")
            .env("BAKU_GPU", "0")
            .env("BAKU_CYCLES_DEVICE", "CPU")
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("HIP_VISIBLE_DEVICES", "")
            .env("ROCR_VISIBLE_DEVICES", "");
        if self.optix {
            cmd.env("BAKU_GPU", "1")
                .env("BAKU_CYCLES_DEVICE", "OPTIX")
                .env_remove("CUDA_VISIBLE_DEVICES");
        }
        cmd
    }

    pub fn worker(&self, token: &str) -> Result<Process> {
        let mut cmd = self.command("ba");
        cmd.args(["worker", "join", "--token", "--ephemeral"])
            .env("BAKU_JOIN_TOKEN", token);
        Process::spawn(&mut cmd)
    }

    /// For the crash test we own the broker handle from birth. Use the admin
    /// activation handshake rather than discovering a PID from a shared table.
    pub fn broker(&self) -> Result<Process> {
        // The previous SIGKILL leaves an old readiness marker in this
        // private root. Only accept publication by the new process.
        let ready = self.path().join("r/farm/broker-ready.json");
        if ready.try_exists()? {
            fs::remove_file(&ready)?;
        }
        let mut cmd = self.command("ba-daemon");
        cmd.arg("--farm-home");
        #[cfg(windows)]
        cmd.arg("--supervised");
        cmd.args(["--resume", "--activate"]).stdin(Stdio::piped());
        let mut process = Process::spawn(&mut cmd)?;
        // Four fresh OS-random 128-bit values, on a throwaway independent root.
        let entropy = tempfile::tempdir_in(self.path())?;
        let mut pipe = process.0.stdin.take().context("activation pipe")?;
        for name in ["a", "b", "c", "d"] {
            pipe.write_all(&ba_supervisor::farm::grant(entropy.path(), name)?)?;
        }
        drop(pipe);
        let start = Instant::now();
        while !ready.is_file() {
            ensure!(process.0.try_wait()?.is_none(), "broker startup failed");
            ensure!(
                start.elapsed() < Duration::from_secs(30),
                "broker startup timeout"
            );
            thread::sleep(Duration::from_millis(20));
        }
        Ok(process)
    }

    pub fn rendering(&self) -> bool {
        // Only a live attempt creates this marker. On Linux the sealed .blend
        // can live outside this directory in the verified content spool.
        fs::read_dir(self.path().join("s/farm")).is_ok_and(|dirs| {
            dirs.flatten().any(|d| {
                d.file_name().to_string_lossy().starts_with("render-")
                    && d.path().join(".baku-farm-attempt").is_file()
            })
        })
    }
}

/// Never signal a PID read from a file or the process list. Keep the original
/// Child unreaped until the signal, including for a ba -> ba-daemon handoff.
pub struct Process(Child);

impl Process {
    pub fn spawn(cmd: &mut Command) -> Result<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        Ok(Self(cmd.spawn().context("start isolated child")?))
    }

    pub fn kill(&mut self) -> Result<()> {
        ensure!(
            self.0.try_wait()?.is_none(),
            "child exited before fault injection"
        );
        #[cfg(unix)]
        {
            let group = i32::try_from(self.0.id())?;
            ensure!(group > 1, "bad private process group");
            // SAFETY: this owned child is the leader of its own new process
            // group. It has not been reaped so its group ID cannot be reused.
            if unsafe { libc::killpg(group, libc::SIGKILL) } != 0 {
                return Err(std::io::Error::last_os_error().into());
            }
        }
        #[cfg(windows)]
        self.0.kill()?;
        self.wait(5, || Ok(()))?;
        Ok(())
    }

    fn wait(&mut self, seconds: u64, mut tick: impl FnMut() -> Result<()>) -> Result<ExitStatus> {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(seconds) {
            if let Some(status) = self.0.try_wait()? {
                return Ok(status);
            }
            tick()?;
            thread::sleep(Duration::from_millis(20));
        }
        bail!("child timed out after {seconds}s");
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.kill();
    }
}

/// Temporary, anonymous files prevent a full stdout pipe or an inherited pipe
/// in a long-lived daemon from holding up the test. Never echo a child payload.
pub fn run(
    cmd: &mut Command,
    success: bool,
    seconds: u64,
    tick: impl FnMut() -> Result<()>,
) -> Result<Value> {
    let cwd = cmd.get_current_dir().context("isolated directory")?;
    let mut out = tempfile::tempfile_in(cwd)?;
    let mut err = tempfile::tempfile_in(cwd)?;
    cmd.stdout(out.try_clone()?).stderr(err.try_clone()?);
    let status = Process::spawn(cmd)?.wait(seconds, tick)?;
    for file in [&mut out, &mut err] {
        file.rewind()?;
        let mut buf = Vec::new();
        file.take(4 << 20).read_to_end(&mut buf)?;
        ensure!(buf.len() < 4 << 20, "oversized child output");
        let text = String::from_utf8_lossy(&buf);
        ensure!(
            !text.contains(KEY) && !text.contains("bkt1_"),
            "secret in CLI output"
        );
    }
    ensure!(
        status.success() == success && status.code().is_some(),
        "unexpected CLI {status}"
    );
    if !success {
        // A signal, a panic, an argv parse error or a missing binary is not
        // evidence that the controller or the broker refused the operation.
        err.rewind()?;
        let mut diagnostic = String::new();
        err.take(4 << 20).read_to_string(&mut diagnostic)?;
        let rejection = diagnostic
            .lines()
            .rev()
            .find_map(|line| {
                serde_json::from_str::<Value>(line)
                    .ok()
                    .filter(|v| v["ok"] == false)
            })
            .context("no structured CLI rejection")?;
        ensure!(
            matches!(
                rejection["error"]["code"].as_str(),
                Some("VALIDATION_ERROR" | "CONNECTION_ERROR" | "INVALID_STATE")
            ),
            "unexpected CLI rejection class"
        );
        return Ok(rejection);
    }
    if out.metadata()?.len() == 0 {
        return Ok(Value::Null);
    }
    out.rewind()?;
    serde_json::from_reader(out.take(4 << 20)).context("expected CLI JSON")
}
