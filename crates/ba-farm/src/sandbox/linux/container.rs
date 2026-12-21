//! A disposable worker may run in an already isolated PID namespace with
//! nested namespaces disabled. The broker selects this path, never the peer.
use super::*;
use std::fs;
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
    // SAFETY: getppid has no arguments.
    let parent = PathBuf::from(format!("/proc/{}", unsafe { libc::getppid() }));
    let args = fs::read(parent.join("cmdline"))?;
    ensure!(
        fs::read_link(parent.join("exe"))? == std::env::current_exe()?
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
    let env = child_env(device, &check_lib(lib)?, &job.join("jobs"))?;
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
    restrict_files(&job, lib, device).context("restricting container render files")?;
    Ok(job)
}

// Landlock applies to the renderer and its future threads and worker child,
// not the broker. /proc/<broker>, credentials, other jobs, container /dev/shm
// and control paths stay closed (BA_CYCLES_PRIVATE_SLOTS=1 keeps worker frame
// slots inside the private jobs scratch tree). Only ba-cycles-worker and the
// system loader/library directories receive EXECUTE.
fn restrict_files(job: &Path, lib: &Path, device: Device) -> Result<()> {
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
    allow(&lib.join("ba-cycles-worker"), EXEC | READ)?;
    allow(&job.join("scene.blend"), READ)?;
    allow(&job.join("jobs"), SCRATCH | truncate)?;
    allow(&job.join("out/frame.png"), WRITE)?;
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
    allow(Path::new("/dev/null"), READ | WRITE)?;
    for path in device_binds(device)? {
        allow(&path, READ | WRITE)?;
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

    #[test]
    fn direct_child_has_private_scratch_and_no_broker_access() -> Result<()> {
        let job = tempfile::tempdir()?;
        let job = job.path();
        fs::create_dir(job.join("out"))?;
        fs::create_dir_all(job.join("lib/colormanagement"))?;
        let true_bin = if Path::new("/usr/bin/true").is_file() {
            "/usr/bin/true"
        } else {
            "/bin/true"
        };
        let worker = job.join("lib/ba-cycles-worker");
        fs::copy(true_bin, &worker)?;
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
        unsafe {
            assert_eq!(libc::kill(0, 0), 0);
            assert_eq!(libc::kill(libc::getppid(), 0), -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
            assert_eq!(libc::kill(-1, 0), -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
            assert_eq!(libc::setpgid(0, 0), -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
            assert_eq!(libc::setsid(), -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
        }
        restrict_files(&job, &lib, Device::Cpu)?;
        assert!(
            Command::new(lib.join("ba-cycles-worker"))
                .status()?
                .success()
        );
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
        assert!(fs::read(format!("/proc/{}/environ", unsafe { libc::getppid() })).is_err());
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
}
