//! The GPU driver and compute runtimes this process renders with, for derivative reuse keys
//! (task recipes): a driver or runtime update changes the key even when the GPU and Blender's
//! own GPU version string stay the same. The passive identity is safe for software and CPU
//! renders. Only a GPU renderer may add NVML: it opens the driver's device nodes.

use serde_json::{Value, json};
#[cfg(target_os = "linux")]
use std::path::{Path, PathBuf};

/// Shared objects of the GPU compute runtimes Cycles loads: CUDA and OptiX (NVIDIA), HIP and HSA
/// (AMD ROCm), Level Zero and SYCL (Intel oneAPI). The NVIDIA ones ship with the driver; ROCm and
/// oneAPI are installed and updated on their own.
#[cfg(target_os = "linux")]
const RUNTIMES: &[&str] = &[
    "libcuda.so",
    "libnvoptix.so",
    "libnvidia-",
    "libamdhip64.so",
    "libhsa-runtime64.so",
    "libamd_comgr.so",
    "libze_",
    "libsycl.so",
    "libEGL_mesa.so",
    "libGLX_mesa.so",
    "libgallium",
    "libvulkan",
    "libLLVM",
];

/// The installed NVIDIA driver, the compute and software graphics runtimes
/// mapped into this process (path, size and modification time), and the operating system build
/// where it carries the GPU compiler (macOS: Metal). An NVIDIA driver whose version cannot be
/// read is an error rather than a guess.
pub fn identity() -> Result<Value, String> {
    Ok(json!({
        "nvidia": if ba_protocol::platform::nvidia_driver_present() {
            json!({"module": kernel_module()?})
        } else { Value::Null },
        "runtimes": runtimes()?,
        "os": os_build()?,
    }))
}

/// Include the live driver's API versions when the process owns a GPU.
pub fn gpu_identity() -> Result<Value, String> {
    // Query NVML before `identity()` reads `/proc/self/maps`: `nvidia_driver()`
    // lazily `dlopen`s `libnvidia-ml.so.1`, which matches `RUNTIMES`. Loading it
    // first keeps the cold first call and all subsequent calls byte-identical.
    let nvidia = ba_protocol::platform::nvidia_driver_present()
        .then(|| crate::vram::nvidia_driver().unwrap_or_default());
    let mut id = identity()?;
    if let Some((driver, cuda)) = nvidia
        && !id["nvidia"].is_null()
    {
        id["nvidia"]["driver"] = json!(driver);
        id["nvidia"]["cuda"] = json!(cuda);
    }
    Ok(id)
}

/// The first line of /proc/driver/nvidia/version: the kernel module's version and build.
#[cfg(target_os = "linux")]
fn kernel_module() -> Result<String, String> {
    let path = "/proc/driver/nvidia/version";
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    text.lines()
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| "empty NVIDIA kernel module version".to_string())
}

#[cfg(windows)]
fn kernel_module() -> Result<String, String> {
    let root = std::env::var_os("SystemRoot").ok_or("missing SystemRoot")?;
    let path = std::path::PathBuf::from(root)
        .join("System32")
        .join("nvapi64.dll");
    let mut hash = blake3::Hasher::new();
    hash.update_reader(std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(hash.finalize().to_hex().to_string())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn kernel_module() -> Result<String, String> {
    Err("unknown NVIDIA driver identity".into())
}

#[cfg(target_os = "linux")]
fn runtimes() -> Result<Value, String> {
    let maps = std::fs::read_to_string("/proc/self/maps")
        .map_err(|e| format!("read /proc/self/maps: {e}"))?;
    let mut out = Vec::new();
    for path in runtime_paths(&maps) {
        let meta = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let modified = meta
            .modified()
            .and_then(|t| {
                t.duration_since(std::time::UNIX_EPOCH)
                    .map_err(std::io::Error::other)
            })
            .map_err(|e| format!("{}: {e}", path.display()))?;
        out.push(json!([path, meta.len(), modified.as_nanos().to_string()]));
    }
    Ok(Value::Array(out))
}

/// Windows and macOS ship their compute runtimes with the display driver or the system, which
/// the GPU version string and the OS build already name.
#[cfg(not(target_os = "linux"))]
fn runtimes() -> Result<Value, String> {
    Ok(Value::Array(Vec::new()))
}

/// The compute runtime files mapped in a /proc/<pid>/maps listing, sorted and once each.
#[cfg(target_os = "linux")]
fn runtime_paths(maps: &str) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = maps
        .lines()
        .filter_map(|line| line.split_whitespace().nth(5))
        .map(Path::new)
        .filter(|path| {
            path.is_absolute()
                && path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    n.ends_with("_dri.so") || RUNTIMES.iter().any(|r| n.starts_with(r))
                })
        })
        .map(Path::to_path_buf)
        .collect();
    paths.sort();
    paths.dedup();
    paths
}

/// Metal compiles kernels with the system's compiler: the OS build names it.
#[cfg(target_os = "macos")]
fn os_build() -> Result<Value, String> {
    let path = "/System/Library/CoreServices/SystemVersion.plist";
    std::fs::read_to_string(path)
        .map(Value::String)
        .map_err(|e| format!("read {path}: {e}"))
}

#[cfg(not(target_os = "macos"))]
fn os_build() -> Result<Value, String> {
    Ok(Value::Null)
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn mapped_software_graphics_drivers_are_part_of_the_identity() {
        let maps = "ab-cd r-xp 0000 01:01 0 /lib/dri/swrast_dri.so\n\
                  ab-cd r-xp 0000 01:01 0 /lib/libEGL_mesa.so.0.0.0\n\
                  ab-cd r-xp 0000 01:01 0 /lib/libvulkan_lvp.so\n";
        assert_eq!(
            runtime_paths(maps),
            [
                "/lib/dri/swrast_dri.so",
                "/lib/libEGL_mesa.so.0.0.0",
                "/lib/libvulkan_lvp.so"
            ]
            .map(PathBuf::from)
        );
    }

    #[test]
    fn runtime_paths_are_the_mapped_compute_runtimes() {
        let maps = "\
7f00-7f01 r--p 00000000 103:02 1 /usr/lib/x86_64-linux-gnu/libcuda.so.580.82.07
7f01-7f02 r-xp 00001000 103:02 1 /usr/lib/x86_64-linux-gnu/libcuda.so.580.82.07
7f02-7f03 r--p 00000000 103:02 2 /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.580.82.07
7f03-7f04 r--p 00000000 103:02 3 /opt/rocm/lib/libamdhip64.so.6.4.60400
7f04-7f05 r--p 00000000 103:02 4 /usr/lib/x86_64-linux-gnu/libc.so.6
7f05-7f06 rw-p 00000000 00:00 0 [heap]
7f06-7f07 rw-p 00000000 00:00 0
7f07-7f08 r--p 00000000 103:02 5 /home/u/cuda_libcuda.so.notes
";
        assert_eq!(
            runtime_paths(maps),
            [
                "/opt/rocm/lib/libamdhip64.so.6.4.60400",
                "/usr/lib/x86_64-linux-gnu/libcuda.so.580.82.07",
                "/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.580.82.07",
            ]
            .map(PathBuf::from)
        );
    }

    #[test]
    fn gpu_identity_is_stable_across_cold_and_warm_calls() {
        // Run in a fresh subprocess so NVML's OnceLock cannot be pre-warmed by
        // another test in this binary.
        let exe = std::env::current_exe().expect("current_exe");
        let out = std::process::Command::new(exe)
            .args([
                "--ignored",
                "gpu_identity_cold_warm_sentinel",
                "--test-threads=1",
            ])
            .output()
            .expect("spawn gpu_identity sentinel");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "sentinel failed: status={:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            out.status
        );
    }

    #[test]
    #[ignore = "sentinel: only run by gpu_identity_is_stable_across_cold_and_warm_calls"]
    fn gpu_identity_cold_warm_sentinel() {
        let before_maps = std::fs::read_to_string("/proc/self/maps").expect("read maps");
        assert!(
            !before_maps.contains("libnvidia-ml.so"),
            "NVML must not be mapped before the first gpu_identity() call"
        );
        let first = gpu_identity().expect("cold gpu_identity");
        let second = gpu_identity().expect("warm gpu_identity");
        assert_eq!(first, second, "gpu_identity drifted between call 1 and 2");
        assert_eq!(
            first.to_string(),
            second.to_string(),
            "gpu_identity serialization drifted between call 1 and 2"
        );
    }
}
