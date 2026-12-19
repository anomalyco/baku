//! An unnamed page-file section. The writable handle and mapping never
//! escape create(), including on unwind. No temporary name, path or flush.
use std::{
    io,
    ops::Deref,
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    process::Child,
    ptr,
};
use windows_sys::Win32::{
    Foundation::{DuplicateHandle, HANDLE, INVALID_HANDLE_VALUE},
    System::{
        Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS,
            MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        },
        Threading::GetCurrentProcess,
    },
};

pub struct Region {
    handle: OwnedHandle,
    len: usize,
}
struct Mapping(MEMORY_MAPPED_VIEW_ADDRESS);
impl Mapping {
    fn new(handle: &OwnedHandle, access: u32, len: usize) -> io::Result<Self> {
        if len == 0 || len > isize::MAX as usize {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        // SAFETY: live section handle; OS checks requested access and bounds.
        let map = unsafe { MapViewOfFile(handle.as_raw_handle(), access, 0, 0, len) };
        if map.Value.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(Self(map))
    }
}
impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: only the mapping owner unmaps the original base address.
        unsafe {
            UnmapViewOfFile(self.0);
        }
    }
}

fn duplicate(source: &OwnedHandle, target: HANDLE) -> io::Result<HANDLE> {
    let mut out = ptr::null_mut();
    // SAFETY: live source/target handles; only SECTION_MAP_READ is granted.
    if unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            source.as_raw_handle(),
            target,
            &mut out,
            FILE_MAP_READ,
            0,
            0,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(out)
}
impl Region {
    pub fn create(len: usize, fill: impl FnOnce(&mut [u8])) -> io::Result<Self> {
        if len == 0 || len > isize::MAX as usize {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        // SAFETY: no name or inheritable handle; page-file backing of exactly len bytes.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                ptr::null(),
                PAGE_READWRITE,
                ((len as u64) >> 32) as u32,
                len as u32,
                ptr::null(),
            )
        };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: newly created, exclusively owned handle.
        let writer = unsafe { OwnedHandle::from_raw_handle(handle) };
        {
            let mapping = Mapping::new(&writer, FILE_MAP_WRITE, len)?;
            // SAFETY: exclusive writable view, exactly len bytes, dropped before publication.
            fill(unsafe { std::slice::from_raw_parts_mut(mapping.0.Value.cast(), len) });
        }
        // SAFETY: the duplicate belongs to this process and is not otherwise owned.
        let handle =
            unsafe { OwnedHandle::from_raw_handle(duplicate(&writer, GetCurrentProcess())?) };
        Ok(Self { handle, len })
    }
    pub fn map(&self, len: usize) -> io::Result<View> {
        if len > self.len {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Ok(View {
            mapping: Mapping::new(&self.handle, FILE_MAP_READ, len)?,
            len,
        })
    }
    /// Value owned by the child; convey via the authenticated control channel.
    pub fn duplicate_to(&self, child: &Child) -> io::Result<usize> {
        Ok(duplicate(&self.handle, child.as_raw_handle())?.addr())
    }
    /// # Safety
    /// `handle` must be the read-only section duplicate from a trusted publisher
    /// that has retired every writable alias. The OS checks the actual extent
    /// of imported sections at MapViewOfFile time.
    pub unsafe fn from_handle(handle: OwnedHandle) -> io::Result<Self> {
        Ok(Self {
            handle,
            len: isize::MAX as usize,
        })
    }
}

pub struct View {
    mapping: Mapping,
    len: usize,
}
// SAFETY: the mapping is immutable, independently OS-pinned and may be
// unmapped on any thread only after its last borrow ends.
unsafe impl Send for View {}
unsafe impl Sync for View {}
impl Deref for View {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        // SAFETY: Mapping::new established this read-only range for self's lifetime.
        unsafe { std::slice::from_raw_parts(self.mapping.0.Value.cast(), self.len) }
    }
}

#[test]
fn section_is_read_only() {
    let r = Region::create(64, |b| b.fill(5)).unwrap();
    assert!(Mapping::new(&r.handle, FILE_MAP_WRITE, 64).is_err());
    assert!(r.map(65).is_err());
    let view = r.map(64).unwrap();
    drop(r);
    assert_eq!(&*view, &[5; 64]);
}
