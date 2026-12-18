//! Physical memory in bytes. Missing counters leave count-based admission intact.
const MIB: u64 = 1 << 20;
const GIANT: u64 = 8192 * MIB;

pub(crate) fn headroom() -> Option<i128> {
    let (total, available) = system()?;
    let floor = std::env::var("BAKU_RENDERER_MIN_FREE_MIB")
        .ok()
        .and_then(|s| s.parse::<u64>().ok()?.checked_mul(MIB))
        .unwrap_or_else(|| GIANT.max(total / 100 * 15));
    Some(i128::from(available) - i128::from(floor))
}

pub(super) fn pressure(reserve: u64) -> bool {
    headroom().is_some_and(|free| free < i128::from(reserve))
}

/// Under system pressure retire in LRU order. Above the floor, only
/// retire a giant replica that would leave no room for another like it.
pub fn retire(oldest: impl FnOnce() -> bool) -> bool {
    headroom().is_some_and(|free| {
        if free < 0 {
            oldest()
        } else {
            rss().is_some_and(|bytes| bytes >= GIANT && i128::from(bytes) > free)
        }
    })
}

#[cfg(target_os = "linux")]
fn system() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let bytes = |key| {
        text.lines()
            .find_map(|line| line.strip_prefix(key))?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()?
            .checked_mul(1024)
    };
    Some((bytes("MemTotal:")?, bytes("MemAvailable:")?))
}

#[cfg(target_os = "linux")]
pub fn rss() -> Option<u64> {
    let pages = std::fs::read_to_string("/proc/self/statm")
        .ok()?
        .split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()?;
    // SAFETY: sysconf takes a constant selector and no pointers.
    pages.checked_mul(u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?)
}

#[cfg(target_os = "macos")]
fn system() -> Option<(u64, u64)> {
    // mach_host_self returns a send right. Reuse one for the process lifetime.
    static HOST: std::sync::OnceLock<libc::mach_port_t> = std::sync::OnceLock::new();
    // SAFETY: the VM_INFO64 count is in integer_t units for this exact
    // structure. The kernel fills it synchronously; no pointer escapes.
    unsafe {
        unsafe extern "C" {
            fn mach_host_self() -> libc::mach_port_t;
        }
        let host = *HOST.get_or_init(|| mach_host_self());
        let mut vm: libc::vm_statistics64 = std::mem::zeroed();
        let mut count = libc::HOST_VM_INFO64_COUNT;
        if libc::host_statistics64(host, libc::HOST_VM_INFO64, (&raw mut vm).cast(), &mut count)
            != 0
        {
            return None;
        }
        let page = u64::try_from(libc::sysconf(libc::_SC_PAGESIZE)).ok()?;
        let total = u64::try_from(libc::sysconf(libc::_SC_PHYS_PAGES)).ok()?;
        let available = u64::from(vm.free_count) + u64::from(vm.inactive_count);
        Some((total.checked_mul(page)?, available.checked_mul(page)?))
    }
}

#[cfg(target_os = "macos")]
pub fn rss() -> Option<u64> {
    // SAFETY: PROC_PIDTASKINFO writes a proc_taskinfo of the supplied size.
    unsafe {
        let mut info: libc::proc_taskinfo = std::mem::zeroed();
        let size = size_of_val(&info) as i32;
        (libc::proc_pidinfo(
            libc::getpid(),
            libc::PROC_PIDTASKINFO,
            0,
            (&raw mut info).cast(),
            size,
        ) == size)
            .then_some(info.pti_resident_size)
    }
}

#[cfg(windows)]
fn system() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut info = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: dwLength matches the writable structure.
    (unsafe { GlobalMemoryStatusEx(&mut info) } != 0)
        .then_some((info.ullTotalPhys, info.ullAvailPhys))
}

#[cfg(windows)]
pub fn rss() -> Option<u64> {
    use windows_sys::Win32::System::{
        ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS},
        Threading::GetCurrentProcess,
    };
    let mut info = PROCESS_MEMORY_COUNTERS::default();
    // SAFETY: the pseudo-handle needs no close and the buffer is exactly cb bytes.
    let size = size_of_val(&info) as u32;
    (unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut info, size) } != 0)
        .then_some(info.WorkingSetSize as u64)
}

#[cfg(test)]
#[test]
fn local_counters_report_bytes() {
    let (total, available) = system().unwrap();
    assert!(total >= MIB && available <= total);
    assert!(rss().unwrap() > 0);
}
