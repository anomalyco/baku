//! Stateless OS/driver GPU, cohort and Cycles/OCIO probe (opcode 43).
//!
//! GP_DEVICES never opens a device node; GP_COHORT/GP_INFO read only the
//! platform probes and the Cycles runtime identity. Zero JSON escapes here.

use crate::{set_err, set_out_vec};
use ba_core::engine_abi::platform::nvidia_driver_present;
#[cfg(target_os = "macos")]
use ba_core::engine_abi::platform::usable_gpu_device;
#[cfg(target_os = "linux")]
use ba_core::engine_abi::platform::{ENV_GPU_DEVICE_PROBE, nvidia_cards};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;

const GP_DEVICES: u8 = 1;
const GP_COHORT: u8 = 2;
const GP_INFO: u8 = 3;
const GP_MIXED_GPU_ABI: u8 = 4;

#[cfg(any(target_os = "linux", windows))]
const UNKNOWN_GPU: [u8; 32] = [0xff; 32];

const DEV_CPU: u8 = 0;
const DEV_OPTIX: u8 = 1;
const DEV_CUDA: u8 = 2;
const DEV_HIP: u8 = 3;
const DEV_ONEAPI: u8 = 4;
const DEV_METAL: u8 = 5;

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

pub(crate) fn gpu_probe_op(payload: &[u8]) -> i32 {
    match run_gpu_probe(payload) {
        Ok(code) => code,
        Err(message) => {
            set_err(message);
            -1
        }
    }
}

fn run_gpu_probe(payload: &[u8]) -> Result<i32, String> {
    let Some((&sub, rest)) = payload.split_first() else {
        return Err("GPU probe payload is missing its subopcode".into());
    };
    match sub {
        GP_DEVICES => {
            if !rest.is_empty() {
                return Err("GPU device probe takes no fields".into());
            }
            gpu_devices()
        }
        GP_COHORT => {
            if rest.len() != 2 {
                return Err("GPU cohort payload must carry device and mixed flags".into());
            }
            gpu_cohort_op(rest[0], rest[1])
        }
        GP_INFO => {
            if !rest.is_empty() {
                return Err("GPU info probe takes no fields".into());
            }
            gpu_info()
        }
        GP_MIXED_GPU_ABI => {
            if !rest.is_empty() {
                return Err("mixed GPU ABI probe takes no fields".into());
            }
            gpu_mixed_gpu_abi_op()
        }
        other => Err(format!("unknown GPU probe subopcode {other}")),
    }
}

fn decode_device(code: u8) -> Result<ba_commands::farm_abi::Device, String> {
    use ba_commands::farm_abi::Device;
    Ok(match code {
        0 => Device::Cpu,
        1 => Device::Optix,
        2 => Device::Cuda,
        3 => Device::Hip,
        4 => Device::Oneapi,
        5 => Device::Metal,
        other => return Err(format!("unknown GPU probe device code {other}")),
    })
}

fn encode_device(device: ba_commands::farm_abi::Device) -> u8 {
    use ba_commands::farm_abi::Device;
    match device {
        Device::Cpu => DEV_CPU,
        Device::Optix => DEV_OPTIX,
        Device::Cuda => DEV_CUDA,
        Device::Hip => DEV_HIP,
        Device::Oneapi => DEV_ONEAPI,
        Device::Metal => DEV_METAL,
    }
}

#[cfg(target_os = "linux")]
fn assigned_gpu() -> bool {
    !std::env::var(ENV_GPU_DEVICE_PROBE).is_ok_and(|value| value.trim() == "none")
        && !nvidia_cards(Path::new("/dev")).is_empty()
}

fn platform_devices() -> Vec<u8> {
    #[cfg(target_os = "linux")]
    {
        if assigned_gpu() {
            vec![DEV_OPTIX, DEV_CUDA]
        } else {
            Vec::new()
        }
    }
    #[cfg(target_os = "macos")]
    {
        if usable_gpu_device().is_some() {
            vec![DEV_METAL]
        } else {
            Vec::new()
        }
    }
    #[cfg(windows)]
    {
        if nvidia_driver_present() {
            vec![DEV_OPTIX, DEV_CUDA, DEV_HIP, DEV_ONEAPI]
        } else {
            vec![DEV_HIP, DEV_ONEAPI]
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        Vec::new()
    }
}

fn gpu_devices() -> Result<i32, String> {
    let devices = platform_devices();
    let mut out = Vec::with_capacity(1 + devices.len());
    let count = u8::try_from(devices.len()).map_err(|_| "too many GPU devices".to_owned())?;
    out.push(count);
    out.extend_from_slice(&devices);
    set_out_vec(out);
    Ok(0)
}

fn known_release() -> bool {
    let commit = env!("BA_FARM_COMMIT");
    commit.len() == 40
        && commit.bytes().all(|b| b.is_ascii_hexdigit())
        && !env!("BA_BUILD_COMMIT").ends_with("-dirty")
}

fn fingerprint(h: &mut Sha256, path: &Path) -> Result<(), String> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let metadata = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err(format!("missing runtime resource: {}", path.display()));
    }
    h.update(metadata.len().to_be_bytes());
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(())
}

fn base_abi_hasher(ocio: &Path) -> Result<Sha256, String> {
    let mut h = Sha256::new();
    h.update(b"baku/render/2:bundle/2:");
    h.update(env!("BA_FARM_COMMIT").as_bytes());
    h.update(env!("BA_BUILD_VERSION").as_bytes());
    h.update([0u8]);
    fingerprint(&mut h, ocio)?;
    Ok(h)
}

#[derive(Clone, Copy)]
struct Cohort {
    abi: [u8; 32],
    profile: [u8; 32],
    device: ba_commands::farm_abi::Device,
}

#[cfg(target_os = "macos")]
fn apple_profile(profile: &mut Sha256) -> Result<(), String> {
    for key in [c"machdep.cpu.brand_string", c"kern.osversion"] {
        let mut value = [0u8; 256];
        let mut n = value.len();
        // SAFETY: the supplied read-only sysctl name and bounded destination
        // are valid for the call, and no replacement value is passed.
        let rc = unsafe {
            libc::sysctlbyname(
                key.as_ptr(),
                value.as_mut_ptr().cast(),
                &mut n,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 || n > value.len() {
            return Err("unknown Apple GPU profile".to_owned());
        }
        profile.update(&value[..n]);
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn apple_sysctl(key: &std::ffi::CStr) -> Option<String> {
    let mut value = [0u8; 256];
    let mut n = value.len();
    // SAFETY: read-only sysctl name and bounded destination buffer.
    let rc = unsafe {
        libc::sysctlbyname(
            key.as_ptr(),
            value.as_mut_ptr().cast(),
            &mut n,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || n > value.len() {
        return None;
    }
    let bytes = &value[..n];
    let trimmed = bytes.strip_suffix(&[0]).unwrap_or(bytes);
    Some(String::from_utf8_lossy(trimmed).trim().to_owned())
}

#[cfg(target_os = "linux")]
fn nvidia_models() -> Result<Vec<String>, String> {
    let cards = nvidia_cards(Path::new("/dev"));
    if cards.is_empty() {
        return Err("no accessible NVIDIA GPU".into());
    }
    let gpus = Path::new("/proc/driver/nvidia/gpus");
    let mut models = std::collections::BTreeMap::new();
    let entries = std::fs::read_dir(gpus).map_err(|e| format!("read {}: {e}", gpus.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("read {}: {e}", gpus.display()))?;
        let kind = entry
            .file_type()
            .map_err(|e| format!("{}: {e}", entry.path().display()))?;
        if !kind.is_dir() {
            continue;
        }
        let info = match std::fs::read_to_string(entry.path().join("information")) {
            Ok(info) => info,
            Err(_) => continue,
        };
        let mut fields = info.lines().filter_map(|l| l.strip_prefix("Device Minor:"));
        let Some(field) = fields.next().map(str::trim) else {
            continue;
        };
        let Ok(minor) = field.parse::<u32>() else {
            continue;
        };
        if !cards.contains(&minor) {
            continue;
        }
        if field != minor.to_string() || fields.next().is_some() {
            return Err("invalid NVIDIA minor".into());
        }
        let model = info
            .lines()
            .find(|l| l.starts_with("Model:"))
            .ok_or_else(|| "unknown NVIDIA device".to_owned())?;
        if models.insert(minor, model.to_owned()).is_some() {
            return Err("duplicate NVIDIA minor".into());
        }
    }
    if models.len() != cards.len() {
        return Err("missing NVIDIA card information".into());
    }
    let mut names: Vec<String> = models.into_values().collect();
    names.sort();
    Ok(names)
}

#[cfg(windows)]
struct WinAdapter {
    id: String,
    driver: String,
    name: String,
}

#[cfg(windows)]
fn windows_adapters() -> Option<Vec<WinAdapter>> {
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::{
        Devices::{DeviceAndDriverInstallation::*, Properties::*},
        Foundation::{DEVPROPKEY, ERROR_NO_MORE_ITEMS, GetLastError},
    };
    struct Set(HDEVINFO);
    impl Drop for Set {
        fn drop(&mut self) {
            // SAFETY: sole owner of a successful SetupDiGetClassDevsW result.
            unsafe {
                SetupDiDestroyDeviceInfoList(self.0);
            }
        }
    }
    // SAFETY: static display class, no enumerator or window.
    let handle =
        unsafe { SetupDiGetClassDevsW(&GUID_DEVCLASS_DISPLAY, null(), null_mut(), DIGCF_PRESENT) };
    if handle == -1 {
        return None;
    }
    let set = Set(handle);
    let mut result = Vec::new();
    for index in 0.. {
        let mut info = SP_DEVINFO_DATA {
            cbSize: size_of::<SP_DEVINFO_DATA>() as u32,
            ..Default::default()
        };
        // SAFETY: info is writable and sized for this platform; set is live.
        if unsafe { SetupDiEnumDeviceInfo(set.0, index, &mut info) } == 0 {
            // SAFETY: read the immediately preceding API error.
            return (unsafe { GetLastError() } == ERROR_NO_MORE_ITEMS).then_some(result);
        }
        let property = |key: &DEVPROPKEY, expected: u32| -> Option<String> {
            let mut buf = [0u16; 2048];
            let mut kind = 0;
            let mut len = 0;
            // SAFETY: SetupAPI receives the byte size of the aligned UTF-16
            // buffer. Only complete properties of the requested type are used.
            if unsafe {
                SetupDiGetDevicePropertyW(
                    set.0,
                    &info,
                    key,
                    &mut kind,
                    buf.as_mut_ptr().cast(),
                    size_of_val(&buf) as u32,
                    &mut len,
                    0,
                )
            } == 0
                || kind != expected
                || len % 2 != 0
            {
                return None;
            }
            let words = buf.get(..len as usize / 2)?;
            String::from_utf16(words.split(|&v| v == 0).next()?).ok()
        };
        let Some(id) = property(&DEVPKEY_Device_HardwareIds, DEVPROP_TYPE_STRING_LIST) else {
            continue;
        };
        let id = id.to_ascii_uppercase();
        let driver =
            property(&DEVPKEY_Device_DriverVersion, DEVPROP_TYPE_STRING).unwrap_or_default();
        let name =
            property(&DEVPKEY_Device_DeviceDesc, DEVPROP_TYPE_STRING).unwrap_or_else(|| id.clone());
        result.push(WinAdapter { id, driver, name });
    }
    None
}

#[cfg(windows)]
fn windows_profile(
    mut hash: Sha256,
    device: ba_commands::farm_abi::Device,
    adapters: &[WinAdapter],
) -> [u8; 32] {
    use ba_commands::farm_abi::Device;
    let vendor = match device {
        Device::Cuda | Device::Optix => "PCI\\VEN_10DE&DEV_",
        Device::Hip => "PCI\\VEN_1002&DEV_",
        Device::Oneapi => "PCI\\VEN_8086&DEV_",
        _ => return UNKNOWN_GPU,
    };
    let mut candidates = adapters.iter().filter(|a| a.id.starts_with(vendor));
    let Some(adapter) = candidates.next() else {
        return UNKNOWN_GPU;
    };
    if candidates.next().is_some()
        || adapter.id.len() < vendor.len() + 4
        || adapter.driver.trim().is_empty()
    {
        return UNKNOWN_GPU;
    }
    hash.update(adapter.id.as_bytes());
    hash.update([0]);
    hash.update(adapter.driver.as_bytes());
    hash.finalize().into()
}

fn cohort(device: ba_commands::farm_abi::Device, mixed: bool) -> Result<Cohort, String> {
    use ba_commands::farm_abi::Device;
    let runtime = crate::support::cycles_runtime()?;
    let worker = runtime.worker;
    let ocio = runtime.ocio_config;
    let mut h = base_abi_hasher(&ocio)?;
    if mixed {
        if !known_release() {
            return Err("unknown release identity".into());
        }
        h.update(if device == Device::Cpu {
            b"mixed-cpu/1"
        } else {
            b"mixed-gpu/1"
        });
    }
    let common: [u8; 32] = h.clone().finalize().into();
    h.update(std::env::consts::OS.as_bytes());
    h.update(std::env::consts::ARCH.as_bytes());
    let exe = std::env::current_exe().map_err(|e| format!("current executable: {e}"))?;
    fingerprint(&mut h, &exe)?;
    fingerprint(&mut h, &worker)?;
    let native: [u8; 32] = h.finalize().into();
    let abi = if mixed { common } else { native };
    let mut profile = Sha256::new();
    profile.update(native);
    profile.update(device.backend().as_bytes());
    #[cfg(target_os = "macos")]
    apple_profile(&mut profile)?;
    #[cfg(target_os = "linux")]
    if device == Device::Cpu {
        let info = std::fs::read_to_string("/proc/cpuinfo")
            .map_err(|e| format!("read /proc/cpuinfo: {e}"))?;
        for line in info.lines().take_while(|l| !l.is_empty()).filter(|l| {
            l.starts_with("model name") || l.starts_with("flags") || l.starts_with("Features")
        }) {
            profile.update(line.as_bytes());
        }
    } else if matches!(device, Device::Optix | Device::Cuda) {
        let proc_gpus = Path::new("/proc/driver/nvidia/gpus");
        let proc_version = Path::new("/proc/driver/nvidia/version");
        if !proc_gpus.try_exists().unwrap_or(false) || !proc_version.try_exists().unwrap_or(false) {
            if nvidia_cards(Path::new("/dev")).is_empty() {
                return Err("no accessible NVIDIA GPU".into());
            }
            return Ok(Cohort {
                abi,
                device,
                profile: UNKNOWN_GPU,
            });
        }
        let version = std::fs::read_to_string(proc_version)
            .map_err(|e| format!("read {}: {e}", proc_version.display()))?;
        profile.update(version.as_bytes());
        for model in nvidia_models()? {
            profile.update(model.as_bytes());
        }
    }
    #[cfg(windows)]
    if device != Device::Cpu {
        let adapters = windows_adapters().unwrap_or_default();
        return Ok(Cohort {
            abi,
            device,
            profile: windows_profile(profile, device, &adapters),
        });
    }
    Ok(Cohort {
        abi,
        profile: profile.finalize().into(),
        device,
    })
}

/// Deterministic `mixed-gpu/1` common ABI digest for this clean release.
/// Requires no local GPU hardware or driver so CPU-only Home hosts can admit
/// and schedule cloud GPU workers.
fn gpu_mixed_gpu_abi_op() -> Result<i32, String> {
    if !known_release() {
        return Err("unknown release identity".into());
    }
    let runtime = crate::support::cycles_runtime()?;
    let mut h = base_abi_hasher(&runtime.ocio_config)?;
    h.update(b"mixed-gpu/1");
    let abi: [u8; 32] = h.finalize().into();
    set_out_vec(abi.to_vec());
    Ok(0)
}

fn gpu_cohort_op(device_code: u8, mixed: u8) -> Result<i32, String> {
    let device = decode_device(device_code)?;
    let mixed = match mixed {
        0 => false,
        1 => true,
        other => return Err(format!("invalid GPU cohort mixed flag {other}")),
    };
    let cohort = cohort(device, mixed)?;
    let known = known_release();
    let mut out = Vec::with_capacity(66);
    out.extend_from_slice(&cohort.abi);
    out.extend_from_slice(&cohort.profile);
    out.push(encode_device(cohort.device));
    out.push(u8::from(known));
    set_out_vec(out);
    Ok(0)
}

struct InfoGpu {
    code: u8,
    model: String,
}

fn sha256_file(path: &Path) -> Result<[u8; 32], String> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().into())
}

fn ocio_hash(ocio_config: &Path) -> Result<[u8; 32], String> {
    let root = ocio_config
        .parent()
        .ok_or_else(|| "missing OCIO config directory".to_owned())?
        .to_path_buf();
    if !root.join("config.ocio").is_file() {
        return Err("missing config.ocio".into());
    }
    let mut hash = Sha256::new();
    hash.update(b"baku/ocio/1");
    let mut dirs = vec![root.clone()];
    let mut files: Vec<(String, std::path::PathBuf)> = Vec::new();
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
            let kind = entry
                .file_type()
                .map_err(|e| format!("{}: {e}", entry.path().display()))?;
            if kind.is_dir() {
                dirs.push(entry.path());
            } else if kind.is_file() {
                let path = entry.path();
                let rel = path
                    .strip_prefix(&root)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                let name = rel
                    .to_str()
                    .ok_or_else(|| "non-UTF8 LUT path".to_owned())?
                    .replace('\\', "/");
                files.push((name, path));
            } else {
                return Err("unexpected OCIO entry".into());
            }
        }
    }
    files.sort_unstable();
    let mut buf = [0u8; 64 * 1024];
    for (name, path) in files {
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        let mut file =
            std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut file_hash = Sha256::new();
        loop {
            let n = file
                .read(&mut buf)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            if n == 0 {
                break;
            }
            file_hash.update(&buf[..n]);
        }
        hash.update(file_hash.finalize());
    }
    Ok(hash.finalize().into())
}

fn nvidia_kernel_module() -> Result<String, String> {
    if !nvidia_driver_present() {
        return Ok(String::new());
    }
    #[cfg(target_os = "linux")]
    {
        let path = "/proc/driver/nvidia/version";
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        let line = text
            .lines()
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "empty NVIDIA kernel module version".to_owned())?;
        Ok(line.to_owned())
    }
    #[cfg(windows)]
    {
        let root = std::env::var_os("SystemRoot")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"));
        let path = root.join("System32").join("nvapi64.dll");
        let digest = sha256_file(&path)?;
        let mut text = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(text, "{byte:02x}");
        }
        Ok(text)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        Ok(String::new())
    }
}

fn os_build() -> Result<String, String> {
    #[cfg(target_os = "macos")]
    {
        let path = "/System/Library/CoreServices/SystemVersion.plist";
        std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        Ok(String::new())
    }
}

#[cfg(target_os = "linux")]
fn runtime_entries() -> Result<Vec<(String, u64, u64)>, String> {
    let maps = std::fs::read_to_string("/proc/self/maps")
        .map_err(|e| format!("read /proc/self/maps: {e}"))?;
    let mut paths: Vec<std::path::PathBuf> = maps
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
    let mut out = Vec::with_capacity(paths.len());
    for path in paths {
        let meta = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let modified = meta
            .modified()
            .and_then(|t| {
                t.duration_since(std::time::UNIX_EPOCH)
                    .map_err(std::io::Error::other)
            })
            .map_err(|e| format!("{}: {e}", path.display()))?;
        out.push((
            path.to_string_lossy().into_owned(),
            meta.len(),
            u64::try_from(modified.as_nanos()).unwrap_or(u64::MAX),
        ));
    }
    Ok(out)
}

#[cfg(not(target_os = "linux"))]
fn runtime_entries() -> Result<Vec<(String, u64, u64)>, String> {
    Ok(Vec::new())
}

fn info_gpus() -> Vec<InfoGpu> {
    #[cfg(target_os = "linux")]
    {
        if nvidia_driver_present() {
            return nvidia_models()
                .unwrap_or_default()
                .into_iter()
                .map(|model| InfoGpu {
                    code: DEV_OPTIX,
                    model,
                })
                .collect();
        }
        Vec::new()
    }
    #[cfg(target_os = "macos")]
    {
        if usable_gpu_device().is_some()
            && let Some(brand) = apple_sysctl(c"machdep.cpu.brand_string")
            && !brand.is_empty()
        {
            return vec![InfoGpu {
                code: DEV_METAL,
                model: brand,
            }];
        }
        Vec::new()
    }
    #[cfg(windows)]
    {
        let mut out = Vec::new();
        for adapter in windows_adapters().unwrap_or_default() {
            let code = if adapter.id.starts_with("PCI\\VEN_10DE&DEV_") {
                DEV_OPTIX
            } else if adapter.id.starts_with("PCI\\VEN_1002&DEV_") {
                DEV_HIP
            } else if adapter.id.starts_with("PCI\\VEN_8086&DEV_") {
                DEV_ONEAPI
            } else {
                DEV_CPU
            };
            out.push(InfoGpu {
                code,
                model: adapter.name,
            });
        }
        out
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        Vec::new()
    }
}

fn push_lp(out: &mut Vec<u8>, s: &str) -> Result<(), String> {
    let len = u32::try_from(s.len()).map_err(|_| "probe string too long".to_owned())?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn gpu_info() -> Result<i32, String> {
    let runtime = crate::support::cycles_runtime()?;
    let worker = runtime.worker;
    let ocio_config = runtime.ocio_config;
    let worker_meta =
        std::fs::metadata(&worker).map_err(|e| format!("{}: {e}", worker.display()))?;
    let worker_len = worker_meta.len();
    let worker_modified = worker_meta
        .modified()
        .and_then(|t| {
            t.duration_since(std::time::UNIX_EPOCH)
                .map_err(std::io::Error::other)
        })
        .map_err(|e| format!("{}: {e}", worker.display()))?;
    let worker_mtime_ns = u64::try_from(worker_modified.as_nanos()).unwrap_or(u64::MAX);
    let worker_sha = sha256_file(&worker)?;
    let ocio_digest = ocio_hash(&ocio_config)?;
    // Query NVML before reading /proc/self/maps so the mapped runtime list
    // is byte-identical across cold and warm calls.
    let nvidia = if nvidia_driver_present() {
        ba_commands::engine_os::vram::nvidia_driver()
    } else {
        None
    };
    let (nvidia_driver, cuda_driver_version) = match nvidia {
        Some((driver, cuda)) => (driver.unwrap_or_default(), cuda.unwrap_or(0)),
        None => (String::new(), 0),
    };
    let kernel_module = nvidia_kernel_module()?;
    let os_build = os_build()?;
    let runtimes = runtime_entries()?;
    let gpus = info_gpus();
    let mut out = Vec::new();
    out.push(1u8);
    push_lp(&mut out, std::env::consts::OS)?;
    push_lp(&mut out, std::env::consts::ARCH)?;
    push_lp(&mut out, env!("BA_BUILD_VERSION"))?;
    push_lp(&mut out, env!("BA_BUILD_COMMIT"))?;
    push_lp(&mut out, env!("BA_BUILD_DATE"))?;
    push_lp(&mut out, worker.to_string_lossy().as_ref())?;
    out.extend_from_slice(&worker_len.to_le_bytes());
    out.extend_from_slice(&worker_mtime_ns.to_le_bytes());
    out.extend_from_slice(&worker_sha);
    push_lp(&mut out, ocio_config.to_string_lossy().as_ref())?;
    out.extend_from_slice(&ocio_digest);
    out.extend_from_slice(&1u32.to_le_bytes());
    push_lp(&mut out, &kernel_module)?;
    push_lp(&mut out, &nvidia_driver)?;
    out.extend_from_slice(&cuda_driver_version.to_le_bytes());
    push_lp(&mut out, &os_build)?;
    let runtime_count =
        u32::try_from(runtimes.len()).map_err(|_| "too many mapped GPU runtimes".to_owned())?;
    out.extend_from_slice(&runtime_count.to_le_bytes());
    for (path, len, mtime_ns) in runtimes {
        push_lp(&mut out, &path)?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&mtime_ns.to_le_bytes());
    }
    let gpu_count = u32::try_from(gpus.len()).map_err(|_| "too many GPU adapters".to_owned())?;
    out.extend_from_slice(&gpu_count.to_le_bytes());
    for gpu in gpus {
        out.push(gpu.code);
        push_lp(&mut out, &gpu.model)?;
    }
    set_out_vec(out);
    Ok(0)
}
