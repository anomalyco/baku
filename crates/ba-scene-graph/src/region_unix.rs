//! Map only after retiring the unique writable mapping. Unix capabilities
//! can be sent with SCM_RIGHTS or explicitly inherited across exec.
use std::{
    fs::File,
    io,
    os::{
        fd::{AsFd, AsRawFd, BorrowedFd},
        unix::fs::MetadataExt,
    },
};
pub type View = memmap2::Mmap;
pub struct Region {
    file: File,
}
impl AsFd for Region {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.file.as_fd()
    }
}

fn invalid(why: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}

#[cfg(target_os = "linux")]
const SEALS: libc::c_int =
    libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE;

#[cfg(target_os = "linux")]
fn create_pair() -> io::Result<(File, File)> {
    use std::os::fd::FromRawFd;
    // SAFETY: static C string, valid flags, ownership transferred once.
    let fd = unsafe {
        libc::memfd_create(
            c"bsg1-region".as_ptr(),
            libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let file = unsafe { File::from_raw_fd(fd) };
    Ok((file.try_clone()?, file))
}

#[cfg(not(target_os = "linux"))]
fn create_pair() -> io::Result<(File, File)> {
    let tmp = tempfile::NamedTempFile::new()?;
    let reader = File::open(tmp.path())?;
    let (writer, path) = tmp.into_parts();
    // Unlink *before* the first write, including if the producer is killed.
    path.close()?;
    let (a, b) = (writer.metadata()?, reader.metadata()?);
    if (a.dev(), a.ino(), 0) != (b.dev(), b.ino(), b.nlink()) {
        return Err(invalid("private backing identity"));
    }
    Ok((writer, reader))
}

impl Region {
    pub fn create(len: usize, fill: impl FnOnce(&mut [u8])) -> io::Result<Self> {
        if len == 0 || len > isize::MAX as usize {
            return Err(invalid("region length"));
        }
        let (writer, file) = create_pair()?;
        writer.set_len(len as u64)?;
        {
            // SAFETY: sole trusted writer to an unlinked, private backing,
            // no published mapping or concurrent resize.
            let mut map = unsafe { memmap2::MmapOptions::new().len(len).map_mut(&writer)? };
            fill(&mut map);
        }
        drop(writer);
        #[cfg(target_os = "linux")]
        // SAFETY: file owns the descriptor; the writable view is gone.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, SEALS) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { file })
    }

    /// # Safety
    /// `file` must be a capability received from a trusted publisher. On
    /// unsealed platforms all writable aliases must have been retired.
    pub unsafe fn from_file(file: File) -> io::Result<Self> {
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.nlink() != 0 {
            return Err(invalid("not a private file"));
        }
        let fd = file.as_raw_fd();
        #[cfg(target_os = "linux")]
        {
            // SAFETY: fd is owned by file.
            let seals = unsafe { libc::fcntl(fd, libc::F_GET_SEALS) };
            if seals < 0 || seals & SEALS != SEALS {
                return Err(invalid("missing memfd seals"));
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            // SAFETY: fd is owned by file.
            let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
            if flags < 0 || flags & libc::O_ACCMODE != libc::O_RDONLY {
                return Err(invalid("writable backing"));
            }
        }
        Ok(Self { file })
    }
    pub fn map(&self, len: usize) -> io::Result<View> {
        if len == 0 || len > isize::MAX as usize || self.file.metadata()?.len() != len as u64 {
            return Err(invalid("mapping length"));
        }
        // SAFETY: create/from_file establish an immutable backing. mmap
        // keeps an independent OS reference after the descriptor closes.
        unsafe { memmap2::MmapOptions::new().len(len).map(&self.file) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn view_is_send_sync() {
        assert_send_sync::<View>();
    }

    #[test]
    fn create_map_and_bounds() {
        let data: Vec<u8> = (0u8..64).collect();
        let region = Region::create(data.len(), |bytes| bytes.copy_from_slice(&data)).unwrap();
        let view = region.map(data.len()).unwrap();
        assert_eq!(&view[..], data.as_slice());
        assert!(region.map(data.len() + 1).is_err());
        assert!(region.map(usize::MAX).is_err());
    }

    #[test]
    fn view_outlives_region() {
        let data = b"immutable region bytes";
        let region = Region::create(data.len(), |bytes| bytes.copy_from_slice(data)).unwrap();
        let view = region.map(data.len()).unwrap();
        drop(region);
        let noise: Vec<Vec<u8>> = (0u8..64).map(|byte| vec![byte; 8192]).collect();
        assert_eq!(&view[..], &data[..]);
        drop(noise);
        assert_eq!(&view[..], &data[..]);
    }

    #[cfg(unix)]
    #[test]
    fn backing_rejects_writes() {
        let region = Region::create(8, |bytes| bytes.fill(7)).unwrap();
        let fd = region.as_fd().as_raw_fd();
        let byte = 9u8;
        // SAFETY: fd is live for this call and the pointer is valid for one byte.
        let written = unsafe { libc::write(fd, std::ptr::from_ref(&byte).cast(), 1) };
        assert_eq!(written, -1, "immutable region accepted a write");
        let view = region.map(8).unwrap();
        assert_eq!(&view[..], &[7; 8]);
    }

    #[cfg(unix)]
    #[test]
    fn from_file_roundtrip() {
        let region = Region::create(5, |bytes| bytes.copy_from_slice(b"hello")).unwrap();
        let duplicate = region.as_fd().try_clone_to_owned().unwrap();
        // SAFETY: cloned descriptor references the same immutable backing.
        let imported = unsafe { Region::from_file(File::from(duplicate)) }.unwrap();
        let view = imported.map(5).unwrap();
        assert_eq!(&view[..], b"hello");
    }

    #[cfg(unix)]
    #[test]
    fn from_file_rejects_writable() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let writable = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(tmp.path())
            .unwrap();
        // SAFETY: testing validation of an ordinary writable file.
        assert!(unsafe { Region::from_file(writable) }.is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memfd_is_fully_sealed() {
        let region = Region::create(4, |bytes| bytes.fill(1)).unwrap();
        // SAFETY: fd is live for this call.
        let seals = unsafe { libc::fcntl(region.as_fd().as_raw_fd(), libc::F_GET_SEALS) };
        assert!(seals >= 0);
        assert_eq!(seals & SEALS, SEALS);
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    #[test]
    fn backing_is_read_only() {
        let region = Region::create(4, |bytes| bytes.fill(1)).unwrap();
        // SAFETY: fd is live for this call.
        let flags = unsafe { libc::fcntl(region.as_fd().as_raw_fd(), libc::F_GETFL) };
        assert!(flags >= 0);
        assert_eq!(flags & libc::O_ACCMODE, libc::O_RDONLY);
    }
}
