//! Reads anchored to the directory opened by `Project::open`. The name is
//! checked again around the read, but only the original handle supplies bytes.
use crate::Project;
use anyhow::{Result, ensure};
use std::{
    fs::File,
    io::{Read, Take},
    path::{Component, Path},
};

pub(crate) use platform::open_root;

impl Project {
    /// Read a regular file under the project, rejecting links (including
    /// directory links), ambiguous paths and files larger than `limit`.
    /// `hint` is a slash-separated project path, not an absolute OS path.
    pub fn read_scoped(&self, hint: &str, limit: usize) -> Result<Vec<u8>> {
        ensure!(
            !hint.contains(['\\', ':', '\0'])
                && hint.split('/').all(|part| !matches!(part, "" | "." | "..")),
            "expected a project-relative file"
        );
        self.read_local(&self.root.join(hint), limit)
    }

    pub(crate) fn read_local(&self, path: &Path, limit: usize) -> Result<Vec<u8>> {
        self.with_file(path, limit as u64, |input| {
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(usize::try_from(input.limit())?)?;
            input.read_to_end(&mut bytes)?;
            Ok(bytes)
        })
    }

    pub(crate) fn verify_root(&self) -> Result<()> {
        ensure!(
            self.root.canonicalize()? == self.root,
            "project directory moved"
        );
        platform::verify(&self.root_handle, &self.root)
    }

    /// Limit even streaming reads to the length witnessed on the open file.
    /// The callback must consume the full stream.
    pub fn with_file<T>(
        &self,
        path: &Path,
        limit: u64,
        read: impl FnOnce(&mut Take<&File>) -> Result<T>,
    ) -> Result<T> {
        let (anchor_root, anchor, rel) = if let Ok(rel) = path.strip_prefix(&self.root) {
            self.verify_root()?;
            (&self.root, &self.root_handle, rel)
        } else if let Some((mr, mr_handle)) = &self.media_root
            && let Ok(rel) = path.strip_prefix(mr)
        {
            ensure!(
                mr.canonicalize()? == *mr,
                "media root directory moved"
            );
            platform::verify(mr_handle, mr)?;
            (mr, mr_handle, rel)
        } else {
            self.verify_root()?;
            (&self.root, &self.root_handle, path.strip_prefix(&self.root)?)
        };
        let mut parts = rel.components().peekable();
        let mut parent: Option<File> = None;
        let file = loop {
            let Some(Component::Normal(name)) = parts.next() else {
                anyhow::bail!("invalid project file")
            };
            let directory = parts.peek().is_some();
            let file = platform::open_at(
                parent.as_ref().unwrap_or(anchor),
                name,
                directory,
            )?;
            if !directory {
                break file;
            }
            parent = Some(file);
        };
        let before = file.metadata()?;
        ensure!(before.is_file(), "expected a regular project file");
        ensure!(
            before.len() <= limit.min(self.read_limit),
            "project file exceeds byte limit"
        );
        let verify = || -> Result<()> {
            ensure!(
                path.canonicalize()?.starts_with(anchor_root),
                "file outside project"
            );
            platform::verify(&file, path)
        };
        verify()?;
        let mut input = (&file).take(before.len());
        let result = read(&mut input)?;
        ensure!(input.limit() == 0, "short project file");
        let after = file.metadata()?;
        ensure!(
            before.len() == after.len() && before.modified()? == after.modified()?,
            "project file changed during read"
        );
        verify()?;
        if anchor_root == &self.root {
            self.verify_root()?;
        } else {
            ensure!(
                anchor_root.canonicalize()? == *anchor_root,
                "media root directory moved"
            );
            platform::verify(anchor, anchor_root)?;
        }
        Ok(result)
    }
}

#[cfg(unix)]
mod platform {
    use anyhow::{Result, ensure};
    use std::{
        ffi::{CString, OsStr},
        fs::{File, OpenOptions},
        io,
        os::{
            fd::{AsRawFd, FromRawFd},
            unix::{
                ffi::OsStrExt,
                fs::{MetadataExt, OpenOptionsExt},
            },
        },
        path::Path,
    };

    pub(crate) fn open_root(path: &Path) -> Result<File> {
        Ok(OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(path)?)
    }

    pub(super) fn open_at(parent: &File, name: &OsStr, directory: bool) -> Result<File> {
        let name = CString::new(name.as_bytes())?;
        // Nonblocking prevents a FIFO from hanging the reader before fstat.
        let mut flags =
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_NOCTTY;
        if directory {
            flags |= libc::O_DIRECTORY;
        }
        // SAFETY: parent and the terminated single component live through
        // openat. No creation flags; a successful fd is owned exactly once.
        let fd = unsafe { libc::openat(parent.as_raw_fd(), name.as_ptr(), flags) };
        if fd < 0 {
            return Err(io::Error::last_os_error().into());
        }
        // SAFETY: openat returned a new, valid descriptor.
        Ok(unsafe { File::from_raw_fd(fd) })
    }

    pub(super) fn verify(file: &File, path: &Path) -> Result<()> {
        let opened = file.metadata()?;
        let named = path.symlink_metadata()?;
        ensure!(
            opened.dev() == named.dev() && opened.ino() == named.ino(),
            "project file replaced"
        );
        Ok(())
    }
}

#[cfg(windows)]
mod platform {
    use anyhow::{Result, ensure};
    use std::{
        ffi::OsStr,
        fs::{File, OpenOptions},
        io,
        os::windows::{
            ffi::OsStrExt,
            fs::{MetadataExt, OpenOptionsExt},
            io::{AsRawHandle, FromRawHandle},
        },
        path::Path,
        ptr,
    };
    use windows_sys::{
        Wdk::{
            Foundation::OBJECT_ATTRIBUTES,
            Storage::FileSystem::{
                FILE_DIRECTORY_FILE, FILE_NON_DIRECTORY_FILE, FILE_OPEN_REPARSE_POINT,
                FILE_SYNCHRONOUS_IO_NONALERT, NtOpenFile,
            },
        },
        Win32::{
            Foundation::{
                OBJ_CASE_INSENSITIVE, OBJ_DONT_REPARSE, RtlNtStatusToDosError, UNICODE_STRING,
            },
            Storage::FileSystem::{
                BY_HANDLE_FILE_INFORMATION, FILE_ATTRIBUTE_REPARSE_POINT,
                FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_GENERIC_READ,
                FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, GetFileInformationByHandle,
            },
            System::IO::IO_STATUS_BLOCK,
        },
    };

    pub(crate) fn open_root(path: &Path) -> Result<File> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)?;
        let meta = file.metadata()?;
        ensure!(
            meta.is_dir() && meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0,
            "invalid project directory"
        );
        Ok(file)
    }

    pub(super) fn open_at(parent: &File, name: &OsStr, directory: bool) -> Result<File> {
        // CreateFileW only has a path-based interface. Use the native open
        // with RootDirectory to bind each lookup to its already-open parent.
        let mut chars: Vec<u16> = name.encode_wide().collect();
        let len = u16::try_from(size_of_val(chars.as_slice()))?;
        let name = UNICODE_STRING {
            Length: len,
            MaximumLength: len,
            Buffer: chars.as_mut_ptr(),
        };
        let attrs = OBJECT_ATTRIBUTES {
            Length: size_of::<OBJECT_ATTRIBUTES>() as u32,
            RootDirectory: parent.as_raw_handle(),
            ObjectName: &name,
            Attributes: OBJ_CASE_INSENSITIVE | OBJ_DONT_REPARSE,
            ..Default::default()
        };
        let mut handle = ptr::null_mut();
        let mut status = IO_STATUS_BLOCK::default();
        let kind = if directory {
            FILE_DIRECTORY_FILE
        } else {
            FILE_NON_DIRECTORY_FILE
        };
        // SAFETY: the handle, object attributes and counted component are
        // live for this synchronous open. The output slots are writable.
        let result = unsafe {
            NtOpenFile(
                &mut handle,
                FILE_GENERIC_READ,
                &attrs,
                &mut status,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                kind | FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT,
            )
        };
        if result < 0 || handle.is_null() {
            // SAFETY: converts the NTSTATUS just returned by NtOpenFile.
            return Err(io::Error::from_raw_os_error(
                unsafe { RtlNtStatusToDosError(result) } as i32
            )
            .into());
        }
        // SAFETY: a successful synchronous open transferred a fresh handle.
        let file = unsafe { File::from_raw_handle(handle) };
        ensure!(
            file.metadata()?.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0,
            "project reparse point"
        );
        Ok(file)
    }

    fn identity(file: &File) -> Result<(u32, u32, u32)> {
        let mut info = BY_HANDLE_FILE_INFORMATION::default();
        // SAFETY: the handle is live and info points to a full output struct.
        if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
            return Err(io::Error::last_os_error().into());
        }
        Ok((
            info.dwVolumeSerialNumber,
            info.nFileIndexHigh,
            info.nFileIndexLow,
        ))
    }

    pub(super) fn verify(file: &File, path: &Path) -> Result<()> {
        let named = OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)?;
        ensure!(
            identity(file)? == identity(&named)?,
            "project file replaced"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::{Op, Timeline};
    use std::fs;

    #[test]
    fn scoped_files_are_regular_bounded_and_relative() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = Project::open(dir.path())?;
        fs::create_dir(p.root.join("sub"))?;
        fs::write(p.root.join("sub/file"), b"abc")?;
        assert_eq!(p.read_scoped("sub/file", 3)?, b"abc");
        assert_eq!(p.read_scoped("sub/file", usize::MAX)?, b"abc");
        assert!(p.read_scoped("sub/file", 2).is_err());
        for bad in [
            "",
            ".",
            "..",
            "sub",
            "/sub/file",
            "sub/../sub/file",
            "./sub/file",
            "sub//file",
            "sub/file/",
            "sub\\file",
            "sub/file:stream",
            "sub/file\0",
        ] {
            assert!(p.read_scoped(bad, 64).is_err(), "{bad:?}");
        }
        Ok(())
    }

    #[test]
    fn a_replaced_file_is_not_returned() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = Project::open(dir.path())?;
        let path = p.root.join("frame");
        fs::write(&path, b"old")?;
        let result = p.with_file(&path, 3, |input| {
            let mut bytes = [0; 3];
            input.read_exact(&mut bytes)?;
            fs::rename(&path, p.root.join("previous"))?;
            fs::write(&path, b"new")?;
            Ok(bytes)
        });
        assert!(result.is_err());
        assert_eq!(p.read_scoped("frame", 3)?, b"new");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn links_are_rejected_even_on_existing_project_handles() -> Result<()> {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("cut");
        fs::create_dir(&root)?;
        let p = Project::open(&root)?;
        p.init(Timeline::default())?;
        fs::write(dir.path().join("outside"), b"test")?;
        symlink(dir.path(), root.join("alias"))?;
        assert!(p.read_scoped("alias/outside", 4).is_err());

        let original = root.join("original");
        fs::rename(root.join("project.json"), &original)?;
        symlink(&original, root.join("project.json"))?;
        assert!(p.read_scoped("project.json", 1 << 20).is_err());
        assert!(p.inspect().is_err());
        assert!(
            p.apply(0, "linked", vec![Op::Select { id: "main".into() }])
                .is_err()
        );

        fs::rename(&root, dir.path().join("old"))?;
        fs::create_dir(&root)?;
        fs::write(root.join("original"), b"replacement")?;
        assert!(p.read_scoped("original", 1 << 20).is_err());
        Ok(())
    }
}
