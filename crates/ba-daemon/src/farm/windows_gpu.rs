//! Match the Cycles backend to one present display adapter. If several
//! could have rendered, we cannot claim to know which one Cycles used.
use ba_farm::{Device, Hash, broker::Cohort};
use sha2::{Digest, Sha256};

pub(super) fn profile(mut hash: Sha256, device: Device, adapters: &[(String, String)]) -> Hash {
    let vendor = match device {
        Device::Cuda | Device::Optix => "PCI\\VEN_10DE&DEV_",
        Device::Hip => "PCI\\VEN_1002&DEV_",
        Device::Oneapi => "PCI\\VEN_8086&DEV_",
        _ => return Cohort::UNKNOWN_GPU,
    };
    let mut candidates = adapters.iter().filter(|(id, _)| id.starts_with(vendor));
    let Some((model, driver)) = candidates.next() else {
        return Cohort::UNKNOWN_GPU;
    };
    if candidates.next().is_some() || model.len() < vendor.len() + 4 || driver.trim().is_empty() {
        return Cohort::UNKNOWN_GPU;
    }
    hash.update(model);
    hash.update([0]);
    hash.update(driver);
    hash.finalize().into()
}

#[cfg(windows)]
pub(super) fn adapters() -> Option<Vec<(String, String)>> {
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
    let mut result = vec![];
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
        let property = |key: &DEVPROPKEY, expected: u32| {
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
            // The first hardware ID is the most specific (model, subsystem, revision).
            String::from_utf16(words.split(|&v| v == 0).next()?).ok()
        };
        let id =
            property(&DEVPKEY_Device_HardwareIds, DEVPROP_TYPE_STRING_LIST)?.to_ascii_uppercase();
        let driver =
            property(&DEVPKEY_Device_DriverVersion, DEVPROP_TYPE_STRING).unwrap_or_default();
        result.push((id, driver));
    }
    None
}

#[test]
fn windows_exact_profile_requires_one_known_adapter_and_driver() {
    let card =
        |model: &str, driver: &str| (format!("PCI\\VEN_10DE&DEV_{model}"), driver.to_string());
    let hash = |cards: &[_]| profile(Sha256::new(), Device::Optix, cards);
    let a = card("2684", "32.0.15.7200");
    let b = card("1F08", "32.0.15.7200");
    let c = card("2684", "31.0.15.1600");
    let p = hash(std::slice::from_ref(&a));
    assert_ne!(p, Cohort::UNKNOWN_GPU);
    assert_ne!(p, hash(std::slice::from_ref(&b)));
    assert_ne!(p, hash(&[c]));
    assert_eq!(hash(&[a, b]), Cohort::UNKNOWN_GPU);
    assert_eq!(hash(&[card("2684", "")]), Cohort::UNKNOWN_GPU);
    assert_eq!(hash(&[]), Cohort::UNKNOWN_GPU);
}
