//! A disposable worker may run in an already isolated PID namespace with
//! nested namespaces disabled. The broker selects this path, never the peer.
use super::*;
use std::fs;
use std::io::Read;
use std::os::unix::fs::MetadataExt;

/// Default (including every persistent worker) requires bubblewrap. Only
/// the foreground --farm-worker --ephemeral entry point calls ephemeral().
#[derive(Clone, Copy, Default)]
pub struct Isolation {
    direct: bool,
}

impl Isolation {
    pub fn ephemeral(device: Device) -> Result<Self> {
        device_binds(device).context("NVIDIA GPU or driver devices unavailable")?;
        Self::select(probed()?, true, check_container)
    }

    fn select(probe: Probe, ephemeral: bool, check: impl FnOnce() -> Result<()>) -> Result<Self> {
        if probe == Probe::Bubblewrap {
            return Ok(Self::default());
        }
        ensure!(ephemeral, "bubblewrap namespaces unavailable");
        check()?;
        Ok(Self { direct: true })
    }

    pub fn direct(self) -> bool {
        self.direct
    }

    fn verify(self) -> Result<()> {
        let current = Self::select(probed()?, self.direct, check_container)?;
        ensure!(current.direct == self.direct, "isolation changed");
        Ok(())
    }

    pub fn available(self, device: Device) -> bool {
        self.verify().is_ok() && device_binds(device).is_ok()
    }

    pub fn command(
        self,
        exe: &Path,
        lib: &Path,
        scene: &Path,
        output: &Path,
        device: Device,
        linked: bool,
    ) -> Result<Command> {
        self.verify()?;
        let entry = Entry {
            program: check_program(exe)?,
            args: vec!["--render-child".into()],
            lib: Some(check_lib(lib)?),
            scene: Some(check_scene(scene)?),
        };
        let output = check_output(output)?;
        if !self.direct {
            return build(&entry, &output, device, linked);
        }
        device_binds(device)?;
        let job = private_job(&output)?;
        ensure!(scene == job.join("scene.blend"), "scene outside job");
        direct_command(&entry, &job, device)
    }

    /// Build a strictly contained warm render command with `--info-fd` moved
    /// off stdout (to fd 901) so stdout (fd 1) serves cleanly as the child's
    /// reply pipe from byte 0 in both `bwrap` and direct container modes.
    pub fn warm_command(
        self,
        exe: &Path,
        lib: &Path,
        scene: &Path,
        output: &Path,
        device: Device,
        linked: bool,
    ) -> Result<WarmCommand> {
        self.verify()?;
        let entry = Entry {
            program: check_program(exe)?,
            args: vec!["--render-child".into()],
            lib: Some(check_lib(lib)?),
            scene: Some(check_scene(scene)?),
        };
        let output = check_output(output)?;
        if !self.direct {
            return build_with_info(&entry, &output, device, linked, true);
        }
        device_binds(device)?;
        let job = private_job(&output)?;
        ensure!(scene == job.join("scene.blend"), "scene outside job");
        Ok(WarmCommand {
            command: direct_command(&entry, &job, device)?,
            info_read: None,
            info_write: None,
        })
    }
}

fn check_container() -> Result<()> {
    // Linux reserves PROC_PID_INIT_INO for the initial PID namespace.
    // An ordinary host login with a syscall filter is not a container.
    const PROC_PID_INIT_INO: u64 = 0xefff_fffc;
    let pid_ns = fs::metadata("/proc/self/ns/pid")?.ino();
    ensure!(
        pid_ns != PROC_PID_INIT_INO,
        "requires a private PID namespace"
    );
    // SAFETY: credential queries take no arguments.
    let (uid, gid) = unsafe { (libc::geteuid(), libc::getegid()) };
    credentials(uid, gid, &fs::read_to_string("/proc/self/status")?)
}

fn credentials(uid: u32, gid: u32, status: &str) -> Result<()> {
    let field = |key: &str| {
        status
            .lines()
            .find_map(|line| line.strip_prefix(key).map(str::trim))
    };
    ensure!(
        uid != 0
            && gid != 0
            && field("CapEff:") == Some("0000000000000000")
            && field("Seccomp:") == Some("2"),
        "nested namespaces denied; expected non-root container without capabilities and with seccomp"
    );
    Ok(())
}

fn private_job(output: &Path) -> Result<PathBuf> {
    let job = output.parent().context("missing private job")?;
    let meta = fs::symlink_metadata(job)?;
    ensure!(
        meta.is_dir()
            && meta.mode() & 0o077 == 0
            && job.join("out") == output
            && job.canonicalize()? == job,
        "invalid private job directory"
    );
    Ok(job.to_owned())
}

/// Inherited pipe write descriptor connecting a Landlock-restricted direct
/// render child (`PID P1`) and its worker trampoline children to the private
/// pre-Landlock Cycles worker spawner forked during single-threaded bootstrap.
const SPAWNER_CHILD_FD: RawFd = 902;

/// Immutable mode-0500 script trampoline placed in the read-only `job` root so
/// `Command::new(BA_CYCLES_WORKER)` enters `proxy_cycles_worker` without
/// executing `ba-cycles-worker` under `P1`'s `/proc/<P1>` Landlock pin.
const PROXY_WORKER_NAME: &str = "ba-cycles-worker";

const SPAWN_MAGIC: [u8; 4] = *b"BCW1";

fn write_worker_trampoline(job: &Path, program: &Path, flag: &str) -> Result<PathBuf> {
    let prog_str = path_str(program)?;
    let interp = if prog_str.bytes().any(|b| b.is_ascii_whitespace()) {
        let link = job.join("ba-daemon");
        std::os::unix::fs::symlink(program, &link)?;
        link
    } else {
        program.to_path_buf()
    };
    let interp_str = path_str(&interp)?;
    ensure!(
        !interp_str.bytes().any(|b| b.is_ascii_whitespace())
            && !flag.bytes().any(|b| b.is_ascii_whitespace()),
        "render executable path contains unsupported whitespace"
    );
    let script = format!("#!{interp_str} {flag}\n");
    ensure!(
        script.len() < 256,
        "render executable path exceeds kernel script header limit"
    );
    let trampoline = job.join(PROXY_WORKER_NAME);
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o500)
        .open(&trampoline)?;
    file.write_all(script.as_bytes())?;
    Ok(trampoline)
}

fn direct_command(entry: &Entry, job: &Path, device: Device) -> Result<Command> {
    let lib = entry.lib.as_deref().context("missing runtime")?;
    let jobs = job.join("jobs");
    for dir in std::iter::once(jobs.clone()).chain(JOB_DIRS.map(|(_, name)| jobs.join(name))) {
        fs::DirBuilder::new().mode(0o700).create(dir)?;
    }
    let output = job.join("out");
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(output.join(crate::sandbox::FRAME_FILE))?;
    let proxy_flag = if entry.args.first().and_then(|a| a.to_str()) == Some("--render-child") {
        "--render-child"
    } else {
        "--ba-test-cycles-proxy"
    };
    write_worker_trampoline(job, &entry.program, proxy_flag)?;
    let mut cmd = Command::new(&entry.program);
    cmd.args(&entry.args)
        .env_clear()
        .envs(child_env(device, lib, &jobs)?)
        .current_dir(output)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let filter = seccomp_program(true);
    let scene_bytes = fs::metadata(job.join("scene.blend"))?.len();
    let memory = direct_data_limit(scene_bytes, device, visible_cpus());
    // SAFETY: no allocation, locks or Rust runtime work after fork. Install
    // the syscall filter before exec. CLOEXEC keeps Rust's exec error pipe
    // working until exec itself, without passing it or any other fd on.
    unsafe {
        cmd.pre_exec(move || {
            apply_limits()?;
            // GPU drivers reserve large sparse VA ranges; bound data, not
            // their entire virtual address space. CPU also gets RLIMIT_AS.
            set_limit(libc::RLIMIT_DATA as i32, memory, memory)?;
            let program = libc::sock_fprog {
                len: filter.len() as u16,
                filter: filter.as_ptr().cast_mut(),
            };
            if libc::setsid() < 0
                || libc::syscall(
                    libc::SYS_close_range,
                    3u32,
                    u32::MAX,
                    libc::CLOSE_RANGE_CLOEXEC,
                ) != 0
                || libc::prctl(libc::PR_SET_SECCOMP, libc::SECCOMP_MODE_FILTER, &program) != 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    Ok(cmd)
}

/// Logical CPUs visible to the child. Cloud containers often expose the full
/// host CPU topology (e.g. 120 CPUs) under a smaller cgroup CPU quota; TBB,
/// OpenMP, glibc and CUDA size per-thread stacks and slabs from this count.
fn visible_cpus() -> u64 {
    // SAFETY: sysconf(_SC_NPROCESSORS_ONLN) takes a static constant and has no side effects.
    let online = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    if online > 0 { online as u64 } else { 1 }
}

/// Linux 4.7+ charges all private writable anonymous mappings (`mm->data_vm`)
/// against `RLIMIT_DATA`, including thread stacks, TBB slabs, glibc arenas and
/// Cycles/OptiX host staging buffers. CPU renders stay on `render_memory_limit`
/// (matching `RLIMIT_AS`); GPU renders receive bounded staging + per-CPU
/// headroom capped at a strict finite ceiling.
fn direct_data_limit(scene_bytes: u64, device: Device, cpus: u64) -> u64 {
    let base = crate::sandbox::render_memory_limit(scene_bytes);
    if device == Device::Cpu {
        return base;
    }
    const GPU_STAGING_HEADROOM: u64 = 16 << 30;
    const PER_CPU_DATA_HEADROOM: u64 = 256 << 20;
    const MAX_GPU_DATA_LIMIT: u64 = 96 << 30;
    base.saturating_add(GPU_STAGING_HEADROOM)
        .saturating_add(cpus.clamp(1, 256).saturating_mul(PER_CPU_DATA_HEADROOM))
        .min(MAX_GPU_DATA_LIMIT)
}

/// Called only during the single-threaded render bootstrap, before reading
/// even the task frame. Verify the installed broker, environment and outer
/// boundary again, then restrict filesystem access to runtime and job.
pub fn prove_container(lib: &Path) -> Result<PathBuf> {
    check_container()?;
    let exe = std::env::current_exe()?;
    // SAFETY: getppid has no arguments.
    let parent = PathBuf::from(format!("/proc/{}", unsafe { libc::getppid() }));
    let args = fs::read(parent.join("cmdline"))?;
    ensure!(
        fs::read_link(parent.join("exe"))? == exe
            && args.splitn(2, |b| *b == 0).nth(1) == Some(b"--farm-worker\0--ephemeral\0"),
        "not a disposable worker child"
    );
    let job = private_job(&std::env::current_dir()?)?;
    check_scene(&job.join("scene.blend"))?;
    let device = if std::env::var_os("CUDA_VISIBLE_DEVICES").is_some() {
        Device::Cpu
    } else {
        Device::Optix
    };
    let lib = check_lib(lib)?;
    let env = child_env(device, &lib, &job.join("jobs"))?;
    ensure!(
        std::env::vars_os().count() == env.len()
            && env
                .iter()
                .all(|(k, v)| std::env::var_os(k).as_ref() == Some(v)),
        "unexpected render environment"
    );
    // A second, local filter must already be active, even if the outer
    // container allows network access for the broker.
    // SAFETY: no pointers; close the socket if the negative check failed.
    let fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM, 0) };
    if fd >= 0 {
        unsafe { libc::close(fd) };
        bail!("missing render syscall filter");
    }
    ensure!(
        io::Error::last_os_error().raw_os_error() == Some(libc::EPERM),
        "unverified render syscall filter"
    );
    setup_direct_sandbox(&job, &exe, &lib, device).context("restricting container render files")?;
    Ok(job)
}

#[derive(Clone, Copy)]
enum LandlockRole<'a> {
    RenderParent { exe: &'a Path, trampoline: &'a Path },
    CyclesWorker,
}

fn make_pipe() -> io::Result<(File, File)> {
    let mut fds = [0i32; 2];
    // SAFETY: pipe2 initializes two fresh CLOEXEC file descriptors.
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: successful pipe2 returned two owned descriptors.
    unsafe { Ok((File::from_raw_fd(fds[0]), File::from_raw_fd(fds[1]))) }
}

extern "C" fn on_sigchld(_: libc::c_int) {}

fn install_sigchld_nocldwait() {
    // SAFETY: async-signal-safe sigaction auto-reaps finished supervisor children.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = libc::SIG_DFL;
        sa.sa_flags = libc::SA_NOCLDWAIT | libc::SA_NOCLDSTOP;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGCHLD, &sa, std::ptr::null_mut());
    }
}

fn install_sigchld_interrupt() {
    // SAFETY: no-op handler without SA_RESTART wakes poll() immediately on child exit.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_sigchld as *const () as libc::sighandler_t;
        sa.sa_flags = libc::SA_NOCLDSTOP;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGCHLD, &sa, std::ptr::null_mut());
    }
}

fn reset_sigchld_default() {
    // SAFETY: restores default SIGCHLD disposition before execing ba-cycles-worker.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = libc::SIG_DFL;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGCHLD, &sa, std::ptr::null_mut());
    }
}

/// Fork the single-threaded pre-Landlock Cycles worker spawner before locking
/// `PID P1` down to `/proc/<P1>`, so each spawned `ba-cycles-worker` (`PID P2`,
/// `P3`, ...) receives its own post-fork Landlock ruleset pinned to `/proc/<P2>`
/// while `/proc/<broker>`, `/proc/<P1>` and all other PIDs remain `EACCES`.
fn setup_direct_sandbox(job: &Path, exe: &Path, lib: &Path, device: Device) -> Result<()> {
    let trampoline = job.join(PROXY_WORKER_NAME);
    let meta = fs::symlink_metadata(&trampoline)?;
    ensure!(
        meta.file_type().is_file() && meta.mode() & 0o777 == 0o500,
        "invalid Cycles worker trampoline"
    );
    let devnull = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/null")?;
    let (req_r, req_w) = make_pipe()?;
    // SAFETY: getpid has no arguments.
    let p1_pid = unsafe { libc::getpid() };
    // SAFETY: called strictly during single-threaded bootstrap before reading tasks.
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return Err(io::Error::last_os_error().into());
    }
    if pid == 0 {
        drop(req_w);
        // SAFETY: terminate immediately if P1 dies, and detach P1's stdio pipes.
        unsafe {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 || libc::getppid() != p1_pid
            {
                libc::_exit(1);
            }
            if libc::dup2(devnull.as_raw_fd(), libc::STDIN_FILENO) < 0
                || libc::dup2(devnull.as_raw_fd(), libc::STDOUT_FILENO) < 0
            {
                libc::_exit(1);
            }
        }
        drop(devnull);
        install_sigchld_nocldwait();
        spawner_loop(req_r, job, lib, device);
        // SAFETY: spawner child never returns into the render child bootstrap.
        unsafe { libc::_exit(0) };
    }
    drop(req_r);
    drop(devnull);
    let raw_w = req_w.as_raw_fd();
    // SAFETY: expose the spawner write pipe at SPAWNER_CHILD_FD across child exec.
    unsafe {
        if raw_w != SPAWNER_CHILD_FD {
            if libc::dup2(raw_w, SPAWNER_CHILD_FD) < 0 {
                return Err(io::Error::last_os_error().into());
            }
            drop(req_w);
        } else {
            if libc::fcntl(SPAWNER_CHILD_FD, libc::F_SETFD, 0) < 0 {
                return Err(io::Error::last_os_error().into());
            }
            std::mem::forget(req_w);
        }
        std::env::set_var("BA_CYCLES_WORKER", &trampoline);
    }
    restrict_files_for_role(
        job,
        lib,
        device,
        LandlockRole::RenderParent {
            exe,
            trampoline: &trampoline,
        },
    )
}

struct SpawnRequest {
    w_pid: i32,
    reply_w_fd: i32,
    tmpdir: Option<OsString>,
    args: Vec<OsString>,
}

fn encode_spawn_request(
    w_pid: i32,
    reply_w_fd: i32,
    tmpdir: Option<&OsStr>,
    args: &[String],
) -> Result<Vec<u8>> {
    use std::os::unix::ffi::OsStrExt;
    let mut body = Vec::with_capacity(256);
    body.extend_from_slice(&SPAWN_MAGIC);
    body.extend_from_slice(&w_pid.to_le_bytes());
    body.extend_from_slice(&reply_w_fd.to_le_bytes());
    let tmp_bytes = tmpdir.map_or(&[][..], OsStr::as_bytes);
    ensure!(tmp_bytes.len() <= 1024, "oversized worker TMPDIR");
    body.extend_from_slice(&(tmp_bytes.len() as u16).to_le_bytes());
    body.extend_from_slice(tmp_bytes);
    ensure!(args.len() <= 32, "too many worker arguments");
    body.extend_from_slice(&(args.len() as u16).to_le_bytes());
    for arg in args {
        ensure!(arg.len() <= 512, "oversized worker argument");
        body.extend_from_slice(&(arg.len() as u16).to_le_bytes());
        body.extend_from_slice(arg.as_bytes());
    }
    ensure!(
        body.len() <= 2046,
        "Cycles worker spawn packet exceeds atomic pipe budget"
    );
    let mut packet = Vec::with_capacity(2 + body.len());
    packet.extend_from_slice(&(body.len() as u16).to_le_bytes());
    packet.extend_from_slice(&body);
    Ok(packet)
}

fn decode_spawn_request(body: &[u8]) -> Result<SpawnRequest> {
    use std::os::unix::ffi::OsStringExt;
    ensure!(body.len() >= 16 && body[..4] == SPAWN_MAGIC, "bad magic");
    let w_pid = i32::from_le_bytes(body[4..8].try_into()?);
    let reply_w_fd = i32::from_le_bytes(body[8..12].try_into()?);
    let mut cursor = 12usize;
    let read_u16 = |buf: &[u8], pos: &mut usize| -> Result<usize> {
        let end = pos.checked_add(2).context("truncated u16")?;
        let slice = buf.get(*pos..end).context("truncated u16")?;
        *pos = end;
        Ok(usize::from(u16::from_le_bytes([slice[0], slice[1]])))
    };
    let tmp_len = read_u16(body, &mut cursor)?;
    let tmp_end = cursor.checked_add(tmp_len).context("truncated tmpdir")?;
    let tmp_slice = body.get(cursor..tmp_end).context("truncated tmpdir")?;
    cursor = tmp_end;
    let tmpdir = (!tmp_slice.is_empty()).then(|| OsString::from_vec(tmp_slice.to_vec()));
    let argc = read_u16(body, &mut cursor)?;
    ensure!(argc <= 32, "too many worker args");
    let mut args = Vec::with_capacity(argc);
    for _ in 0..argc {
        let len = read_u16(body, &mut cursor)?;
        let end = cursor.checked_add(len).context("truncated arg")?;
        let slice = body.get(cursor..end).context("truncated arg")?;
        cursor = end;
        args.push(OsString::from_vec(slice.to_vec()));
    }
    ensure!(cursor == body.len(), "trailing bytes in spawn request");
    Ok(SpawnRequest {
        w_pid,
        reply_w_fd,
        tmpdir,
        args,
    })
}

fn read_full(file: &mut File, mut buf: &mut [u8]) -> io::Result<bool> {
    let mut any = false;
    while !buf.is_empty() {
        match file.read(buf) {
            Ok(0) => {
                return if any {
                    Err(io::ErrorKind::UnexpectedEof.into())
                } else {
                    Ok(false)
                };
            }
            Ok(n) => {
                any = true;
                buf = &mut buf[n..];
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(true)
}

fn is_fifo_fd(fd: RawFd) -> bool {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: fstat writes into a valid local stat record.
    unsafe { libc::fstat(fd, &mut st) == 0 && (st.st_mode & libc::S_IFMT) == libc::S_IFIFO }
}

fn poll_readable(fd: RawFd, timeout_ms: i32) -> bool {
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    loop {
        // SAFETY: single pollfd on a live descriptor.
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc > 0 {
            return pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0;
        }
        if rc == 0 {
            return false;
        }
        if io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
            return false;
        }
    }
}

/// Entry point invoked when `P1` spawns the immutable `job/ba-cycles-worker`
/// script trampoline (`ba-daemon --render-child <trampoline> <args...>`).
pub fn proxy_cycles_worker(proxy: &Path, args: &[String]) -> Result<()> {
    ensure!(
        proxy.is_absolute() && proxy.file_name() == Some(OsStr::new(PROXY_WORKER_NAME)),
        "unexpected Cycles worker proxy path"
    );
    ensure!(
        is_fifo_fd(SPAWNER_CHILD_FD),
        "missing Cycles worker spawner channel"
    );
    let (mut reply_r, reply_w) = make_pipe()?;
    ensure!(
        reply_w.as_raw_fd() >= 3 && reply_w.as_raw_fd() != SPAWNER_CHILD_FD,
        "invalid reply pipe descriptor"
    );
    // SAFETY: getpid has no arguments.
    let w_pid = unsafe { libc::getpid() };
    let packet = encode_spawn_request(
        w_pid,
        reply_w.as_raw_fd(),
        std::env::var_os("TMPDIR").as_deref(),
        args,
    )?;
    // SAFETY: single atomic write (<= PIPE_BUF) to the inherited spawner FIFO.
    let written = unsafe { libc::write(SPAWNER_CHILD_FD, packet.as_ptr().cast(), packet.len()) };
    // SAFETY: close the inherited write end in this proxy child.
    unsafe { libc::close(SPAWNER_CHILD_FD) };
    ensure!(
        written == packet.len() as isize,
        "failed to send Cycles worker spawn request"
    );
    ensure!(
        poll_readable(reply_r.as_raw_fd(), 5_000),
        "timed out waiting for Cycles worker spawner"
    );
    let mut ack = [0u8; 1];
    reply_r
        .read_exact(&mut ack)
        .context("Cycles worker spawner closed before acknowledgement")?;
    drop(reply_w);
    ensure!(ack[0] == 1, "Cycles worker spawner refused launch");
    let devnull = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/null")?;
    // SAFETY: release our copies of stdio pipes so P2 owns EOF notifications.
    unsafe {
        let null_fd = devnull.as_raw_fd();
        let _ = libc::dup2(null_fd, libc::STDIN_FILENO);
        let _ = libc::dup2(null_fd, libc::STDOUT_FILENO);
        let _ = libc::dup2(null_fd, libc::STDERR_FILENO);
    }
    drop(devnull);
    let mut status_bytes = [0u8; 4];
    let code = match reply_r.read_exact(&mut status_bytes) {
        Ok(()) => i32::from_le_bytes(status_bytes),
        Err(_) => 1,
    };
    // SAFETY: exit directly with the worker's exit status without flushing twice.
    unsafe { libc::_exit(code) }
}

fn spawner_loop(mut req_r: File, job: &Path, lib: &Path, device: Device) {
    // SAFETY: getpid has no arguments.
    let s_pid = unsafe { libc::getpid() };
    loop {
        let mut len_buf = [0u8; 2];
        match read_full(&mut req_r, &mut len_buf) {
            Ok(false) | Err(_) => break,
            Ok(true) => {}
        }
        let len = usize::from(u16::from_le_bytes(len_buf));
        if !(16..=2046).contains(&len) {
            break;
        }
        let mut body = vec![0u8; len];
        if !matches!(read_full(&mut req_r, &mut body), Ok(true)) {
            break;
        }
        let Ok(req) = decode_spawn_request(&body) else {
            continue;
        };
        // SAFETY: S is strictly single-threaded.
        let m_pid = unsafe { libc::fork() };
        if m_pid == 0 {
            drop(req_r);
            // SAFETY: tie supervisor M to S's lifetime.
            unsafe {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0
                    || libc::getppid() != s_pid
                {
                    libc::_exit(1);
                }
            }
            install_sigchld_interrupt();
            run_worker_supervisor(job, lib, device, req);
            // SAFETY: supervisor M exits without unwinding into S.
            unsafe { libc::_exit(0) };
        }
    }
}

fn open_proc_fd(pid: i32, fd: i32, flags: libc::c_int) -> Result<File> {
    use std::os::unix::ffi::OsStrExt;
    let path = PathBuf::from(format!("/proc/{pid}/fd/{fd}"));
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes())?;
    // SAFETY: c_path is NUL-terminated; O_CLOEXEC prevents descriptor leaks.
    let opened = unsafe { libc::open(c_path.as_ptr(), flags | libc::O_CLOEXEC) };
    if opened < 0 {
        return Err(io::Error::last_os_error())
            .with_context(|| format!("opening {}", path.display()));
    }
    if opened < 3 {
        // SAFETY: ensure descriptor >= 3 so dup2 onto 0..=2 never clobbers a sibling fd.
        let high = unsafe { libc::fcntl(opened, libc::F_DUPFD_CLOEXEC, 3) };
        let err = io::Error::last_os_error();
        unsafe { libc::close(opened) };
        if high < 0 {
            return Err(err).context("duplicating proc descriptor above stdio");
        }
        return Ok(unsafe { File::from_raw_fd(high) });
    }
    // SAFETY: successful open returned a fresh descriptor >= 3.
    Ok(unsafe { File::from_raw_fd(opened) })
}

fn run_worker_supervisor(job: &Path, lib: &Path, device: Device, req: SpawnRequest) {
    if req.w_pid <= 1 || req.reply_w_fd < 3 {
        return;
    }
    // SAFETY: process-group queries take pid values only; seccomp pins all children in one pgrp.
    if unsafe { libc::getpgid(req.w_pid) != libc::getpgrp() } {
        return;
    }
    let Ok(mut reply_tx) = open_proc_fd(req.w_pid, req.reply_w_fd, libc::O_WRONLY) else {
        return;
    };
    if !is_fifo_fd(reply_tx.as_raw_fd()) {
        return;
    }
    let launched = (|| -> Result<libc::pid_t> {
        let jobs_root = job.join("jobs");
        let tmpdir = match &req.tmpdir {
            Some(raw) if !raw.is_empty() => {
                let candidate = PathBuf::from(raw);
                ensure!(
                    candidate.is_absolute()
                        && !candidate
                            .components()
                            .any(|c| c == std::path::Component::ParentDir)
                        && candidate.starts_with(&jobs_root)
                        && fs::symlink_metadata(&candidate).is_ok_and(|m| m.file_type().is_dir()),
                    "worker TMPDIR outside private job scratch"
                );
                candidate
            }
            _ => jobs_root.join("tmp"),
        };
        let child_in = open_proc_fd(req.w_pid, 0, libc::O_RDONLY)?;
        let child_out = open_proc_fd(req.w_pid, 1, libc::O_WRONLY)?;
        let child_err = open_proc_fd(req.w_pid, 2, libc::O_WRONLY)?;
        let mut p2_env = child_env(device, lib, &jobs_root)?;
        for (key, value) in &mut p2_env {
            if *key == "TMPDIR" {
                *value = tmpdir.clone().into();
            }
        }
        p2_env.push(("TMP", tmpdir.clone().into()));
        p2_env.push(("TEMP", tmpdir.clone().into()));
        if device != Device::Cpu {
            p2_env.push(("OPTIX_CACHE_PATH", jobs_root.join("cache/optix").into()));
            p2_env.push(("CUDA_CACHE_PATH", jobs_root.join("cache/cuda").into()));
        }
        let cpu_as = if device == Device::Cpu {
            let bytes = fs::metadata(job.join("scene.blend"))?.len();
            Some(crate::sandbox::render_memory_limit(bytes))
        } else {
            None
        };
        // SAFETY: getpid has no arguments; M is strictly single-threaded.
        let m_pid = unsafe { libc::getpid() };
        let p2_pid = unsafe { libc::fork() };
        if p2_pid < 0 {
            return Err(io::Error::last_os_error().into());
        }
        if p2_pid == 0 {
            // SAFETY: tie P2 directly to M so M exiting immediately SIGKILLs P2.
            unsafe {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0
                    || libc::getppid() != m_pid
                {
                    libc::_exit(126);
                }
            }
            reset_sigchld_default();
            if let Some(limit_bytes) = cpu_as
                && set_limit(libc::RLIMIT_AS as i32, limit_bytes, limit_bytes).is_err()
            {
                unsafe { libc::_exit(126) };
            }
            // SAFETY: child_in/out/err are >= 3, so dup2 onto 0..=2 cannot alias.
            unsafe {
                if libc::dup2(child_in.as_raw_fd(), libc::STDIN_FILENO) < 0
                    || libc::dup2(child_out.as_raw_fd(), libc::STDOUT_FILENO) < 0
                    || libc::dup2(child_err.as_raw_fd(), libc::STDERR_FILENO) < 0
                {
                    libc::_exit(126);
                }
            }
            drop(child_in);
            drop(child_out);
            drop(child_err);
            // SAFETY: close every inherited descriptor above stderr before Landlock and exec.
            unsafe {
                if libc::syscall(libc::SYS_close_range, 3u32, u32::MAX, 0) != 0 {
                    libc::_exit(126);
                }
            }
            let _ = std::env::set_current_dir(&tmpdir);
            if let Err(err) = restrict_files_for_role(job, lib, device, LandlockRole::CyclesWorker)
            {
                let _ = writeln!(io::stderr(), "Cycles worker Landlock failed: {err:#}");
                unsafe { libc::_exit(126) };
            }
            let err = Command::new(lib.join("ba-cycles-worker"))
                .args(&req.args)
                .env_clear()
                .envs(p2_env)
                .exec();
            let _ = writeln!(io::stderr(), "Cycles worker exec failed: {err}");
            unsafe { libc::_exit(126) };
        }
        Ok(p2_pid)
    })();
    let p2_pid = match launched {
        Ok(pid) => pid,
        Err(err) => {
            let _ = writeln!(io::stderr(), "Cycles worker launch refused: {err:#}");
            let _ = reply_tx.write_all(&[0u8]);
            return;
        }
    };
    if reply_tx.write_all(&[1u8]).is_err() {
        return;
    }
    loop {
        let mut status: libc::c_int = 0;
        // SAFETY: waitpid polls our direct child P2 without blocking.
        let waited = unsafe { libc::waitpid(p2_pid, &mut status, libc::WNOHANG) };
        if waited == p2_pid {
            let code: i32 = if libc::WIFEXITED(status) {
                libc::WEXITSTATUS(status)
            } else if libc::WIFSIGNALED(status) {
                128 + libc::WTERMSIG(status)
            } else {
                1
            };
            let _ = reply_tx.write_all(&code.to_le_bytes());
            break;
        }
        if waited < 0 && io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
            let _ = reply_tx.write_all(&1i32.to_le_bytes());
            break;
        }
        let mut pfd = libc::pollfd {
            fd: reply_tx.as_raw_fd(),
            events: 0,
            revents: 0,
        };
        // SAFETY: poll wakes immediately on SIGCHLD (EINTR) or proxy death (POLLERR).
        let _ = unsafe { libc::poll(&mut pfd, 1, 50) };
        if pfd.revents & (libc::POLLERR | libc::POLLNVAL) != 0 {
            break;
        }
    }
}

/// Executable/shared-library files granted `EXEC | READ` for one Landlock role.
fn role_exec_paths(lib: &Path, role: LandlockRole<'_>) -> Vec<PathBuf> {
    match role {
        LandlockRole::RenderParent { exe, trampoline } => {
            let mut paths = vec![exe.to_path_buf(), trampoline.to_path_buf()];
            // Pure-Blood `ba-daemon` dynamically links `libba_ffi.so` via
            // `$ORIGIN/../lib:$ORIGIN/lib:$ORIGIN`. The worker trampoline
            // re-execs `exe` inside this Landlock domain, so `ld.so` must be
            // allowed to open and map `libba_ffi.so`.
            if let Some(ffi_so) = crate::sandbox::find_ba_ffi(exe) {
                paths.push(ffi_so);
            }
            paths
        }
        LandlockRole::CyclesWorker => vec![lib.join("ba-cycles-worker")],
    }
}

// Landlock applies independently to the render parent (`PID P1`, pinned to
// `/proc/<P1>`) and to each spawned `ba-cycles-worker` (`PID P2`, pinned to
// `/proc/<P2>` after fork). `/proc/<broker>`, other PIDs, credentials, other
// jobs, container `/dev/shm` and control paths stay closed in both.
fn restrict_files_for_role(
    job: &Path,
    lib: &Path,
    device: Device,
    role: LandlockRole<'_>,
) -> Result<()> {
    const EXEC: u64 = 1 << 0;
    const WRITE: u64 = 1 << 1;
    const READ: u64 = 1 << 2;
    const LIST: u64 = 1 << 3;
    const SCRATCH: u64 = READ | LIST | WRITE | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8);
    // ABI 1 covers rights 0..12. Cross-directory REFER is denied by
    // default. ABI 3 adds TRUNCATE (also fenced by seccomp on older hosts).
    // SAFETY: null attr, zero length and LANDLOCK_CREATE_RULESET_VERSION.
    let abi = unsafe {
        libc::syscall(
            libc::SYS_landlock_create_ruleset,
            std::ptr::null::<u8>(),
            0,
            1,
        )
    };
    ensure!(abi >= 1, "Landlock unavailable");
    let truncate = if abi >= 3 { 1u64 << 14 } else { 0 };
    let handled = ((1u64 << 13) - 1) | truncate;
    // SAFETY: v1 ruleset_attr consists of a single aligned u64.
    let fd = unsafe { libc::syscall(libc::SYS_landlock_create_ruleset, &handled, 8, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error().into());
    }
    // SAFETY: successful syscall returned a fresh descriptor.
    let rules = unsafe { File::from_raw_fd(fd as RawFd) };
    let allow = |path: &Path, rights: u64| -> io::Result<()> {
        #[repr(C, packed)]
        struct PathBeneath {
            allowed_access: u64,
            parent_fd: i32,
        }
        let file = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_PATH)
            .open(path)?;
        let attr = PathBeneath {
            allowed_access: rights,
            parent_fd: file.as_raw_fd(),
        };
        // SAFETY: LANDLOCK_RULE_PATH_BENEATH, live packed UAPI record and fds.
        if unsafe { libc::syscall(libc::SYS_landlock_add_rule, rules.as_raw_fd(), 1, &attr, 0) }
            != 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    };
    allow(lib, READ | LIST)?;
    let bundled_libs = lib.join("lib");
    if bundled_libs.is_dir() {
        allow(&bundled_libs, EXEC | READ | LIST)?;
    }
    for path in role_exec_paths(lib, role) {
        allow(&path, EXEC | READ)?;
    }
    if matches!(role, LandlockRole::RenderParent { .. }) {
        allow(&job.join("out/frame.png"), WRITE)?;
    }
    allow(&job.join("scene.blend"), READ)?;
    allow(&job.join("jobs"), SCRATCH | truncate)?;
    let linked = job.join("linked");
    if linked.is_dir() {
        allow(&linked, READ | LIST)?;
    }
    for path in [
        "/usr/lib",
        "/usr/lib64",
        "/lib",
        "/lib64",
        "/usr/local/nvidia/lib",
        "/usr/local/nvidia/lib64",
    ] {
        let path = Path::new(path);
        if path.is_dir() {
            allow(path, EXEC | READ | LIST)?;
        }
    }
    for path in [
        "/usr/share/fonts",
        "/usr/share/vulkan",
        "/usr/share/glvnd",
        "/usr/share/nvidia",
        "/usr/share/locale",
        "/usr/share/zoneinfo",
        "/etc/fonts",
        "/etc/vulkan",
        "/etc/ld.so.cache",
        "/etc/localtime",
        "/etc/mime.types",
        "/proc/self",
        "/proc/sys/vm/mmap_min_addr",
        "/proc/cpuinfo",
        "/proc/devices",
        "/proc/meminfo",
        "/proc/driver/nvidia",
        "/sys/devices/system/cpu",
        "/dev/urandom",
        "/dev/random",
    ] {
        let path = Path::new(path);
        if path.exists() {
            allow(path, if path.is_dir() { READ | LIST } else { READ })?;
        }
    }
    // NVIDIA libcuda.so (drivers <= 595.x) names its "cuda-EvtHandlr" helper
    // thread via pthread_setname_np -> openat("/proc/self/task/<tid>/comm", O_RDWR | O_TRUNC).
    // Landlock ABI >= 3 gates O_TRUNC behind LANDLOCK_ACCESS_FS_TRUNCATE (1 << 14).
    let proc_self_task = Path::new("/proc/self/task");
    if proc_self_task.is_dir() {
        allow(proc_self_task, READ | WRITE | LIST | truncate)?;
    }
    allow(Path::new("/dev/null"), READ | WRITE | truncate)?;
    for path in device_binds(device)? {
        allow(&path, READ | WRITE | truncate)?;
    }
    // SAFETY: valid ruleset, no flags; no_new_privs was set before exec.
    if unsafe { libc::syscall(libc::SYS_landlock_restrict_self, rules.as_raw_fd(), 0) } != 0 {
        return Err(io::Error::last_os_error().into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn namespace_denial_only_allows_disposable_unprivileged_containers() {
        let ok = "CapEff:\t0000000000000000\nSeccomp:\t2\n";
        let select = |ephemeral, uid, gid, status: &str| {
            Isolation::select(Probe::NamespaceDenied, ephemeral, || {
                credentials(uid, gid, status)
            })
        };
        assert!(
            !Isolation::select(Probe::Bubblewrap, true, || panic!())
                .unwrap()
                .direct()
        );
        assert!(namespace_denied(
            "bwrap: No permissions to create a new namespace, likely because the kernel does not allow non-privileged user namespaces."
        ));
        assert!(namespace_denied(
            "bwrap: Creating new namespace failed: Operation not permitted"
        ));
        assert!(!namespace_denied(
            "bwrap: Can't mount proc: Permission denied"
        ));
        assert!(!namespace_denied("bwrap: execvp: Operation not permitted"));
        assert!(select(false, 10001, 10001, ok).is_err());
        assert!(select(true, 0, 10001, ok).is_err());
        assert!(select(true, 10001, 0, ok).is_err());
        for invalid in [
            "",
            "Seccomp: 2",
            "CapEff: 0000000000000001\nSeccomp: 2",
            "CapEff: 0000000000000000\nSeccomp: 0",
            "CapEff: 0000000000000000\nSeccomp_filters: 1",
        ] {
            assert!(select(true, 10001, 10001, invalid).is_err());
        }
        assert!(select(true, 10001, 10001, ok).unwrap().direct());
    }

    #[test]
    fn direct_data_limit_scales_for_high_core_gpu_hosts_and_stays_bounded() {
        let s08a_bundle = 601_617_139u64;
        // CPU renders stay pinned to render_memory_limit (matching RLIMIT_AS).
        assert_eq!(
            direct_data_limit(s08a_bundle, Device::Cpu, 120),
            crate::sandbox::render_memory_limit(s08a_bundle)
        );
        // GPU renders on 120-CPU cloud hosts get bounded headroom above real
        // multi-thread VmData (~24 GiB) while staying strictly finite (<= 96 GiB).
        let gpu_8 = direct_data_limit(s08a_bundle, Device::Optix, 8);
        let gpu_32 = direct_data_limit(s08a_bundle, Device::Optix, 32);
        let gpu_120 = direct_data_limit(s08a_bundle, Device::Optix, 120);
        let gpu_max = direct_data_limit(u64::MAX, Device::Cuda, 1024);
        assert!(gpu_8 > crate::sandbox::render_memory_limit(s08a_bundle));
        assert!(gpu_32 > gpu_8);
        assert!(
            gpu_120 >= 48 << 30,
            "120-CPU GPU limit too tight: {gpu_120}"
        );
        assert!(gpu_120 <= 96 << 30);
        assert_eq!(gpu_max, 96 << 30);
        // Zero/huge CPU counts never underflow or overflow.
        assert_eq!(
            direct_data_limit(0, Device::Optix, 0),
            direct_data_limit(0, Device::Optix, 1)
        );
        // Tighter outer hard limits are respected (clamped downward, never raised).
        let clamped = clamp_limit(8_192, 8_192, 1_024);
        assert_eq!((clamped.rlim_cur, clamped.rlim_max), (1_024, 1_024));
        let unbounded = clamp_limit(3_600, 3_660, libc::RLIM_INFINITY);
        assert_eq!((unbounded.rlim_cur, unbounded.rlim_max), (3_600, 3_660));
    }

    #[used]
    #[unsafe(link_section = ".init_array")]
    static TEST_SUBPROCESS_ENTRY: extern "C" fn() = test_subprocess_entry;

    extern "C" fn test_subprocess_entry() {
        let mut args = std::env::args();
        let _ = args.next();
        match args.next().as_deref() {
            Some("--ba-test-cycles-proxy") => {
                let Some(proxy) = args.next() else {
                    unsafe { libc::_exit(2) };
                };
                let rest: Vec<String> = args.collect();
                let code = match proxy_cycles_worker(Path::new(&proxy), &rest) {
                    Ok(()) => 0,
                    Err(err) => {
                        let _ = writeln!(io::stderr(), "{err:#}");
                        1
                    }
                };
                unsafe { libc::_exit(code) };
            }
            Some("--ba-test-worker-probe") => {
                let rest: Vec<String> = args.collect();
                let code = match worker_proc_self_probe(&rest) {
                    Ok(()) => 0,
                    Err(err) => {
                        let _ = writeln!(io::stderr(), "{err:#}");
                        1
                    }
                };
                unsafe { libc::_exit(code) };
            }
            _ => {}
        }
    }

    fn worker_proc_self_probe(args: &[String]) -> Result<()> {
        ensure!(
            args.len() == 3,
            "expected p1_pid, broker_pid and secret_path"
        );
        let p1_pid: u32 = args[0].parse()?;
        let broker_pid: u32 = args[1].parse()?;
        let secret = PathBuf::from(&args[2]);
        let my_pid = std::process::id();
        ensure!(
            my_pid != p1_pid && my_pid != broker_pid,
            "worker PID {my_pid} aliased parent {p1_pid} or broker {broker_pid}"
        );
        let self_link = fs::read_link("/proc/self")?;
        ensure!(
            self_link == Path::new(&my_pid.to_string()),
            "/proc/self resolved to {}, expected {my_pid}",
            self_link.display()
        );
        let maps = fs::read_to_string("/proc/self/maps")?;
        ensure!(
            !maps.is_empty() && maps.contains("ba-cycles-worker"),
            "unexpected /proc/self/maps contents"
        );
        let thread_stat = fs::read_to_string("/proc/thread-self/stat")?;
        ensure!(!thread_stat.is_empty(), "empty /proc/thread-self/stat");
        std::thread::spawn(|| -> Result<()> {
            let t_maps = fs::read_to_string("/proc/self/maps")?;
            ensure!(!t_maps.is_empty(), "worker thread /proc/self/maps empty");
            let t_stat = fs::read_to_string("/proc/thread-self/stat")?;
            ensure!(
                !t_stat.is_empty(),
                "worker thread /proc/thread-self/stat empty"
            );
            Ok(())
        })
        .join()
        .expect("worker thread panicked")?;

        for forbidden in [
            PathBuf::from(format!("/proc/{p1_pid}/maps")),
            PathBuf::from(format!("/proc/{p1_pid}/environ")),
            PathBuf::from(format!("/proc/{broker_pid}/maps")),
            PathBuf::from(format!("/proc/{broker_pid}/environ")),
            PathBuf::from("/etc/passwd"),
            PathBuf::from("/etc/shadow"),
            secret,
        ] {
            let err = fs::read(&forbidden).expect_err(&format!(
                "expected Landlock EACCES on {}",
                forbidden.display()
            ));
            ensure!(
                err.kind() == io::ErrorKind::PermissionDenied,
                "expected PermissionDenied on {}, got {err:?}",
                forbidden.display()
            );
        }
        let dir_err = fs::read_dir("/proc").expect_err("expected Landlock EACCES on /proc readdir");
        ensure!(
            dir_err.kind() == io::ErrorKind::PermissionDenied,
            "expected PermissionDenied listing /proc, got {dir_err:?}"
        );
        let mut out = io::stdout().lock();
        writeln!(out, "{my_pid}")?;
        out.flush()?;
        Ok(())
    }

    #[test]
    fn direct_child_has_private_scratch_and_no_broker_access() -> Result<()> {
        let job = tempfile::tempdir()?;
        let job = job.path();
        fs::create_dir(job.join("out"))?;
        fs::create_dir_all(job.join("lib/colormanagement"))?;
        fs::create_dir_all(job.join("lib/lib"))?;
        let worker = job.join("lib/ba-cycles-worker");
        fs::copy(std::env::current_exe()?, &worker)?;
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o755))?;
        fs::write(job.join("lib/colormanagement/config.ocio"), "ocio")?;
        fs::write(job.join("scene.blend"), "scene")?;
        fs::write(job.join("broker-secret"), "private")?;
        let entry = Entry {
            program: std::env::current_exe()?,
            args: ["--ignored", "direct_child_sentinel", "--test-threads=1"]
                .map(OsString::from)
                .to_vec(),
            lib: Some(job.join("lib")),
            scene: Some(job.join("scene.blend")),
        };
        let output = direct_command(&entry, job, Device::Cpu)?
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()?;
        ensure!(output.status.success(), "sentinel failed: {output:?}");
        assert_eq!(fs::read(job.join("out/frame.png"))?, b"ok");
        Ok(())
    }

    #[test]
    #[ignore = "sentinel: only run by direct_child_has_private_scratch_and_no_broker_access"]
    fn direct_child_sentinel() -> Result<()> {
        let exe = std::env::current_exe()?;
        let job = std::env::current_dir()?.parent().unwrap().to_owned();
        let lib = job.join("lib");
        let expected = child_env(Device::Cpu, &lib, &job.join("jobs"))?;
        assert_eq!(std::env::vars_os().count(), expected.len());
        for (k, v) in expected {
            assert_eq!(std::env::var_os(k), Some(v));
        }
        assert_eq!(fs::metadata(job.join("jobs/home"))?.mode() & 0o777, 0o700);
        assert!(
            std::os::unix::net::UnixStream::connect("/nonexistent")
                .is_err_and(|e| e.raw_os_error() == Some(libc::EPERM))
        );
        // CUDA can create its UVM endpoint, but not contact another process.
        // SAFETY: a fresh local socket, and a null, zero-length address;
        // the filter must reject connect before any address validation.
        unsafe {
            let fd = libc::socket(libc::AF_UNIX, libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC, 0);
            assert!(fd >= 0);
            assert_eq!(libc::connect(fd, std::ptr::null(), 0), -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
            libc::close(fd);
            for (family, kind) in [
                (libc::AF_UNIX, libc::SOCK_DGRAM),
                (libc::AF_INET, libc::SOCK_SEQPACKET),
                (libc::AF_INET6, libc::SOCK_STREAM),
            ] {
                assert_eq!(libc::socket(family, kind, 0), -1);
                assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
            }
        }
        assert!(fs::read_to_string("/proc/self/status")?.contains("NoNewPrivs:\t1"));
        for (resource, cap) in [
            (libc::RLIMIT_DATA, crate::sandbox::render_memory_limit(5)),
            (libc::RLIMIT_CPU, CPU_TIME_LIMIT_SECS),
            (libc::RLIMIT_CORE, 0),
            (libc::RLIMIT_FSIZE, FILE_SIZE_LIMIT),
        ] {
            let mut limit = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            // SAFETY: getrlimit writes to this local structure.
            assert_eq!(unsafe { libc::getrlimit(resource, &mut limit) }, 0);
            assert_eq!(limit.rlim_cur, cap);
        }
        assert_eq!(std::env::var("BA_CYCLES_PRIVATE_SLOTS").as_deref(), Ok("1"));
        // SAFETY: signal 0 tests permission only; setpgid/setsid are denied by seccomp.
        let broker_pid = unsafe { libc::getppid() };
        let p1_pid = std::process::id();
        unsafe {
            assert_eq!(libc::kill(0, 0), 0);
            assert_eq!(libc::kill(broker_pid, 0), -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
            assert_eq!(libc::kill(-1, 0), -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
            assert_eq!(libc::setpgid(0, 0), -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
            assert_eq!(libc::setsid(), -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
        }
        setup_direct_sandbox(&job, &exe, &lib, Device::Cpu)?;
        // P1 itself can read its own /proc/self/maps, while broker/outside files stay EACCES.
        assert!(!fs::read_to_string("/proc/self/maps")?.is_empty());
        assert_eq!(
            fs::read(format!("/proc/{broker_pid}/maps"))
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            fs::read(format!("/proc/{broker_pid}/environ"))
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );

        // Spawn two sequential Cycles workers (P2, then P3) across warm-child frames,
        // proving each receives its own /proc/<Pi> Landlock pin while /proc/<P1> and
        // /proc/<broker> remain EACCES.
        let worker_cmd = std::env::var_os("BA_CYCLES_WORKER").context("BA_CYCLES_WORKER")?;
        let mut seen_pids = Vec::new();
        for round in 0..2 {
            let scratch = tempfile::Builder::new()
                .prefix("ba-cycles-worker-")
                .tempdir_in(job.join("jobs/tmp"))?;
            let out = Command::new(&worker_cmd)
                .args([
                    "--ba-test-worker-probe",
                    &p1_pid.to_string(),
                    &broker_pid.to_string(),
                    path_str(&job.join("broker-secret"))?,
                ])
                .env("TMPDIR", scratch.path())
                .env_remove("LD_LIBRARY_PATH")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()?;
            ensure!(
                out.status.success(),
                "worker probe round {round} failed: status={:?} stderr={}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            );
            let child_pid: u32 = String::from_utf8_lossy(&out.stdout).trim().parse()?;
            assert_ne!(child_pid, p1_pid);
            assert!(!seen_pids.contains(&child_pid));
            seen_pids.push(child_pid);
        }

        // Direct execution of lib/ba-cycles-worker from P1 is blocked (must go via spawner).
        assert!(Command::new(lib.join("ba-cycles-worker")).status().is_err());
        assert!(
            Command::new("/bin/sh")
                .arg("-c")
                .arg("true")
                .status()
                .is_err()
        );
        let untrusted = job.join("jobs/tmp/untrusted");
        fs::copy(lib.join("ba-cycles-worker"), &untrusted)?;
        fs::set_permissions(&untrusted, fs::Permissions::from_mode(0o755))?;
        assert!(Command::new(&untrusted).status().is_err());
        assert!(fs::write("/dev/shm/ba-direct-probe", "x").is_err());
        assert!(fs::read(job.join("broker-secret")).is_err());
        assert_eq!(fs::read(job.join("scene.blend"))?, b"scene");
        assert!(fs::write(job.join("scene.blend"), "changed").is_err());
        assert!(fs::write(job.join("out/extra"), "extra").is_err());
        fs::write(job.join("jobs/cache/data"), "shader")?;
        fs::OpenOptions::new()
            .write(true)
            .open("frame.png")?
            .write_all(b"ok")?;
        Ok(())
    }

    fn discover_installed_cycles_runtime() -> Option<PathBuf> {
        let mut candidates = Vec::new();
        if let Some(worker) = std::env::var_os("BA_CYCLES_WORKER") {
            let path = PathBuf::from(worker);
            if let Some(parent) = path.parent() {
                candidates.push(parent.to_path_buf());
            }
        }
        if let Some(home) = std::env::var_os("HOME") {
            candidates.push(PathBuf::from(home).join(".local/share/baku/current/lib/cycles"));
        }
        candidates.push(PathBuf::from("/opt/baku/lib/cycles"));
        candidates
            .into_iter()
            .filter_map(|p| p.canonicalize().ok())
            .find(|dir| check_lib(dir).is_ok())
    }

    #[test]
    fn direct_child_runs_installed_cycles_worker_with_bundled_libs() -> Result<()> {
        let Some(lib) = discover_installed_cycles_runtime() else {
            eprintln!("skipping installed ba-cycles-worker Landlock check: runtime not installed");
            return Ok(());
        };
        let mut devices = vec![Device::Cpu];
        if device_binds(Device::Optix).is_ok() {
            devices.push(Device::Optix);
        }
        for device in devices {
            let job = tempfile::tempdir()?;
            let job = job.path();
            fs::create_dir(job.join("out"))?;
            fs::write(job.join("scene.blend"), "scene")?;
            let entry = Entry {
                program: std::env::current_exe()?,
                args: [
                    "--ignored",
                    "direct_installed_cycles_sentinel",
                    "--test-threads=1",
                ]
                .map(OsString::from)
                .to_vec(),
                lib: Some(lib.clone()),
                scene: Some(job.join("scene.blend")),
            };
            let output = direct_command(&entry, job, device)?
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()?;
            ensure!(
                output.status.success(),
                "installed ba-cycles-worker failed under direct Landlock ({device:?}): {output:?}"
            );
            assert_eq!(fs::read(job.join("out/frame.png"))?, b"cycles-ok");
        }
        Ok(())
    }

    #[test]
    #[ignore = "sentinel: only run by direct_child_runs_installed_cycles_worker_with_bundled_libs"]
    fn direct_installed_cycles_sentinel() -> Result<()> {
        let exe = std::env::current_exe()?;
        let job = std::env::current_dir()?.parent().unwrap().to_owned();
        let worker_env =
            PathBuf::from(std::env::var_os("BA_CYCLES_WORKER").context("BA_CYCLES_WORKER")?);
        let lib = worker_env.parent().context("runtime root")?.to_owned();
        let device = if std::env::var_os("CUDA_VISIBLE_DEVICES").is_some() {
            Device::Cpu
        } else {
            Device::Optix
        };
        setup_direct_sandbox(&job, &exe, &lib, device)?;
        let trampoline = std::env::var_os("BA_CYCLES_WORKER").context("trampoline")?;

        let version = Command::new(&trampoline)
            .args(["--version", "--features"])
            .env_remove("LD_LIBRARY_PATH")
            .output()?;
        ensure!(
            version.status.success(),
            "ba-cycles-worker --version failed: {version:?}"
        );
        let stdout = String::from_utf8_lossy(&version.stdout);
        ensure!(
            stdout.contains("ba-cycles-worker") && stdout.contains("features="),
            "unexpected ba-cycles-worker version output: {stdout}"
        );

        let scratch = tempfile::Builder::new()
            .prefix("ba-cycles-worker-")
            .tempdir_in(job.join("jobs/tmp"))?;
        let serve = Command::new(&trampoline)
            .args(["--serve", "stdio", "--device", device.backend()])
            .env("TMPDIR", scratch.path())
            .env_remove("LD_LIBRARY_PATH")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()?;
        ensure!(
            serve.status.success(),
            "ba-cycles-worker --serve stdio --device {} failed: status={:?} stderr={}",
            device.backend(),
            serve.status,
            String::from_utf8_lossy(&serve.stderr)
        );
        fs::OpenOptions::new()
            .write(true)
            .open("frame.png")?
            .write_all(b"cycles-ok")?;
        Ok(())
    }

    #[test]
    fn find_ba_ffi_and_render_parent_role_rules() -> Result<()> {
        let root = tempfile::tempdir()?;
        let bin = root.path().join("bin");
        let parent_lib = root.path().join("lib");
        let cycles_lib = root.path().join("cycles");
        fs::create_dir_all(&bin)?;
        fs::create_dir_all(&parent_lib)?;
        fs::create_dir_all(&cycles_lib)?;
        let exe = bin.join("ba-daemon");
        let trampoline = root.path().join("trampoline");
        fs::write(&exe, b"exe")?;
        fs::write(&trampoline, b"trampoline")?;

        // Absent -> not added to RenderParent.
        assert_eq!(crate::sandbox::find_ba_ffi(&exe), None);
        assert_eq!(
            role_exec_paths(
                &cycles_lib,
                LandlockRole::RenderParent {
                    exe: &exe,
                    trampoline: &trampoline,
                },
            ),
            vec![exe.clone(), trampoline.clone()]
        );

        // A directory named libba_ffi.so is ignored.
        let parent_ffi = parent_lib.join("libba_ffi.so");
        fs::create_dir(&parent_ffi)?;
        assert_eq!(crate::sandbox::find_ba_ffi(&exe), None);
        fs::remove_dir(&parent_ffi)?;

        // ../lib/libba_ffi.so (standard pure-Blood release layout).
        fs::write(&parent_ffi, b"parent-ffi")?;
        let parent_ffi_canon = fs::canonicalize(&parent_ffi)?;
        assert_eq!(
            crate::sandbox::find_ba_ffi(&exe).as_deref(),
            Some(parent_ffi_canon.as_path())
        );
        assert_eq!(
            role_exec_paths(
                &cycles_lib,
                LandlockRole::RenderParent {
                    exe: &exe,
                    trampoline: &trampoline,
                },
            ),
            vec![exe.clone(), trampoline.clone(), parent_ffi_canon]
        );
        // CyclesWorker runs standalone ba-cycles-worker and does not get libba_ffi.so.
        assert_eq!(
            role_exec_paths(&cycles_lib, LandlockRole::CyclesWorker),
            vec![cycles_lib.join("ba-cycles-worker")]
        );

        // bin/lib/libba_ffi.so takes precedence over ../lib/libba_ffi.so.
        let nested_lib = bin.join("lib");
        fs::create_dir(&nested_lib)?;
        let nested_ffi = nested_lib.join("libba_ffi.so");
        fs::write(&nested_ffi, b"nested-ffi")?;
        assert_eq!(
            crate::sandbox::find_ba_ffi(&exe),
            Some(fs::canonicalize(&nested_ffi)?)
        );

        // bin/libba_ffi.so takes precedence over bin/lib/libba_ffi.so.
        let sibling_ffi = bin.join("libba_ffi.so");
        fs::write(&sibling_ffi, b"sibling-ffi")?;
        assert_eq!(
            crate::sandbox::find_ba_ffi(&exe),
            Some(fs::canonicalize(&sibling_ffi)?)
        );
        Ok(())
    }

    #[test]
    fn direct_child_allows_staged_parent_libba_ffi() -> Result<()> {
        let layout = tempfile::tempdir()?;
        let bin = layout.path().join("bin");
        let app_lib = layout.path().join("lib");
        fs::create_dir_all(&bin)?;
        fs::create_dir_all(&app_lib)?;
        let staged_exe = bin.join("ba-daemon");
        fs::copy(std::env::current_exe()?, &staged_exe)?;
        fs::set_permissions(&staged_exe, fs::Permissions::from_mode(0o755))?;
        let ffi_so = app_lib.join("libba_ffi.so");
        fs::write(&ffi_so, b"ffi-payload-ok")?;
        fs::set_permissions(&ffi_so, fs::Permissions::from_mode(0o755))?;
        fs::write(app_lib.join("unrelated-secret.so"), b"secret")?;

        let job = tempfile::tempdir()?;
        let job = job.path();
        fs::create_dir(job.join("out"))?;
        fs::create_dir_all(job.join("lib/colormanagement"))?;
        fs::create_dir_all(job.join("lib/lib"))?;
        let worker = job.join("lib/ba-cycles-worker");
        fs::write(&worker, b"worker")?;
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o755))?;
        fs::write(job.join("lib/colormanagement/config.ocio"), "ocio")?;
        fs::write(job.join("scene.blend"), "scene")?;

        let entry = Entry {
            program: staged_exe,
            args: [
                "--ignored",
                "direct_child_libba_ffi_sentinel",
                "--test-threads=1",
            ]
            .map(OsString::from)
            .to_vec(),
            lib: Some(job.join("lib")),
            scene: Some(job.join("scene.blend")),
        };
        let output = direct_command(&entry, job, Device::Cpu)?
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()?;
        ensure!(
            output.status.success(),
            "libba_ffi sentinel failed: {output:?}"
        );
        assert_eq!(fs::read(job.join("out/frame.png"))?, b"ffi-ok");
        Ok(())
    }

    #[test]
    #[ignore = "sentinel: only run by direct_child_allows_staged_parent_libba_ffi"]
    fn direct_child_libba_ffi_sentinel() -> Result<()> {
        let exe = std::env::current_exe()?;
        let job = std::env::current_dir()?.parent().unwrap().to_owned();
        let lib = job.join("lib");
        setup_direct_sandbox(&job, &exe, &lib, Device::Cpu)?;

        let bin_dir = exe.parent().context("exe bin dir")?;
        let app_lib = bin_dir.parent().context("app root")?.join("lib");
        let ffi_rel = bin_dir.join("../lib/libba_ffi.so");
        let ffi_abs = app_lib.join("libba_ffi.so");
        assert_eq!(fs::read(&ffi_rel)?, b"ffi-payload-ok");
        assert_eq!(fs::read(&ffi_abs)?, b"ffi-payload-ok");

        // Verify ld.so-style PROT_READ | PROT_EXEC mapping works on libba_ffi.so.
        let file = File::open(&ffi_abs)?;
        // SAFETY: valid readable file descriptor, private read-exec mapping of 1 page, unmapped immediately.
        unsafe {
            let ptr = libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_EXEC,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            );
            assert_ne!(
                ptr,
                libc::MAP_FAILED,
                "mmap PROT_READ|PROT_EXEC failed: {}",
                io::Error::last_os_error()
            );
            assert_eq!(libc::munmap(ptr, 4096), 0);
        }

        // libba_ffi.so stays read-only, and sibling files / directory listing stay closed.
        assert_eq!(
            fs::OpenOptions::new()
                .write(true)
                .open(&ffi_abs)
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            fs::read(app_lib.join("unrelated-secret.so"))
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            fs::read_dir(&app_lib).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );

        fs::OpenOptions::new()
            .write(true)
            .open("frame.png")?
            .write_all(b"ffi-ok")?;
        Ok(())
    }

    #[test]
    fn cycles_worker_landlock_allows_task_comm_and_dev_null_truncate() -> Result<()> {
        // SAFETY: null attr, zero length and LANDLOCK_CREATE_RULESET_VERSION.
        let abi = unsafe {
            libc::syscall(
                libc::SYS_landlock_create_ruleset,
                std::ptr::null::<u8>(),
                0,
                1,
            )
        };
        if abi < 3 {
            eprintln!("skipping Landlock ABI >= 3 truncate test (host ABI = {abi})");
            return Ok(());
        }
        let mut devices = vec![Device::Cpu];
        if device_binds(Device::Optix).is_ok() {
            devices.push(Device::Optix);
        }
        for device in devices {
            let job = tempfile::tempdir()?;
            let job = job.path();
            fs::create_dir(job.join("out"))?;
            fs::write(job.join("out/frame.png"), b"")?;
            fs::create_dir_all(job.join("jobs/tmp"))?;
            fs::create_dir_all(job.join("lib/lib"))?;
            let worker = job.join("lib/ba-cycles-worker");
            fs::write(&worker, b"worker")?;
            fs::set_permissions(&worker, fs::Permissions::from_mode(0o755))?;
            fs::write(job.join("scene.blend"), b"scene")?;
            fs::write(job.join("broker-secret"), b"private")?;

            let output = Command::new(std::env::current_exe()?)
                .args([
                    "--ignored",
                    "cycles_worker_landlock_truncate_sentinel",
                    "--test-threads=1",
                ])
                .env("BA_TEST_LANDLOCK_JOB", job)
                .env(
                    "BA_TEST_LANDLOCK_DEVICE",
                    if device == Device::Cpu { "cpu" } else { "optix" },
                )
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()?;
            ensure!(
                output.status.success(),
                "CyclesWorker Landlock truncate sentinel failed ({device:?}): status={:?} stdout={} stderr={}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            assert_eq!(fs::read(job.join("broker-secret"))?, b"private");
            assert_eq!(fs::read(job.join("scene.blend"))?, b"scene");
            assert_eq!(fs::read(job.join("out/frame.png"))?, b"");
        }
        Ok(())
    }

    #[test]
    #[ignore = "sentinel: only run by cycles_worker_landlock_allows_task_comm_and_dev_null_truncate"]
    fn cycles_worker_landlock_truncate_sentinel() -> Result<()> {
        let job = PathBuf::from(std::env::var_os("BA_TEST_LANDLOCK_JOB").context("job env")?);
        let device = match std::env::var("BA_TEST_LANDLOCK_DEVICE")?.as_str() {
            "cpu" => Device::Cpu,
            "optix" => Device::Optix,
            other => anyhow::bail!("unexpected device {other}"),
        };
        let lib = job.join("lib");
        // SAFETY: PR_SET_NO_NEW_PRIVS takes (1, 0, 0, 0) and is required before landlock_restrict_self.
        ensure!(
            unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } == 0,
            "PR_SET_NO_NEW_PRIVS failed: {}",
            io::Error::last_os_error()
        );
        restrict_files_for_role(&job, &lib, device, LandlockRole::CyclesWorker)?;

        // Main thread and a spawned helper thread must both be able to open
        // /proc/self/task/<tid>/comm with O_RDWR | O_TRUNC (glibc pthread_setname_np / libcuda.so).
        let rename_self = |name: &[u8]| -> Result<()> {
            // SAFETY: SYS_gettid has no arguments and returns the calling thread's kernel TID.
            let tid = unsafe { libc::syscall(libc::SYS_gettid) };
            let comm = PathBuf::from(format!("/proc/self/task/{tid}/comm"));
            let mut file = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .truncate(true)
                .open(&comm)
                .with_context(|| format!("open {} with O_RDWR | O_TRUNC", comm.display()))?;
            file.write_all(name)?;
            Ok(())
        };
        rename_self(b"ba-ll-main")?;
        std::thread::spawn(move || rename_self(b"cuda-EvtHandlr"))
            .join()
            .expect("helper thread panicked")?;

        // /dev/null must also accept O_RDWR | O_TRUNC under Landlock ABI >= 3.
        let mut dev_null = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .truncate(true)
            .open("/dev/null")
            .context("open /dev/null with O_RDWR | O_TRUNC")?;
        dev_null.write_all(b"ok")?;

        // Unauthorized writes and truncates outside allowed paths must stay PermissionDenied.
        // SAFETY: getppid has no arguments and cannot fail.
        let ppid = unsafe { libc::getppid() };
        for forbidden in [
            job.join("broker-secret"),
            job.join("scene.blend"),
            job.join("out/frame.png"),
            PathBuf::from(format!("/proc/{ppid}/task/{ppid}/comm")),
        ] {
            let err = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .truncate(true)
                .open(&forbidden)
                .expect_err(&format!(
                    "expected PermissionDenied opening {} for write+truncate",
                    forbidden.display()
                ));
            assert_eq!(
                err.kind(),
                io::ErrorKind::PermissionDenied,
                "unexpected error on {}: {err:?}",
                forbidden.display()
            );
        }
        let shm_err = fs::write("/dev/shm/ba-landlock-trunc-probe", b"x")
            .expect_err("expected PermissionDenied writing /dev/shm");
        assert_eq!(shm_err.kind(), io::ErrorKind::PermissionDenied);
        Ok(())
    }
}
