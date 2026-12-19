//! Private Windows transport and read-only lease exchange.
//!
//! The logical endpoint path is never touched on disk. It is hashed with
//! BLAKE3 into a session-local named-pipe name. Every pipe instance has a
//! protected DACL granting full control only to the current token user,
//! rejects remote clients, and the first instance is created with
//! `FILE_FLAG_FIRST_PIPE_INSTANCE` so an existing or squatted endpoint cannot
//! be reused. A server keeps the next listening instance ready before
//! returning an accepted stream, and clients retry busy instances.
//!
//! A region capability is never sent as a raw handle. The sender copies the
//! lease bytes once into a randomly named page-file
//! section, retires the writable mapping and handle, and sends the
//! fixed 32-byte random section token over the already authenticated private
//! pipe. The receiver opens its own `FILE_MAP_READ` handle, constructs a
//! `Region` from it, and acknowledges with one byte before the sender drops
//! its section handle.
use ba_scene_graph::lease::{LeaseGuard, Region};
use std::{
    ffi::c_void,
    fs::File,
    io::{self, Read, Write},
    mem::size_of,
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    path::Path,
    ptr, slice,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use windows_sys::Win32::{
    Foundation::{
        ERROR_ALREADY_EXISTS, ERROR_BROKEN_PIPE, ERROR_NO_DATA, ERROR_PIPE_BUSY,
        ERROR_PIPE_CONNECTED, ERROR_PIPE_NOT_CONNECTED, ERROR_SEM_TIMEOUT, GENERIC_READ,
        GENERIC_WRITE, HANDLE, INVALID_HANDLE_VALUE, LocalFree,
    },
    Security::{
        Authorization::{
            ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW,
            SDDL_REVISION_1,
        },
        GetTokenInformation, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES, TOKEN_QUERY, TOKEN_USER,
        TokenUser,
    },
    Storage::FileSystem::{
        CreateFileW, FILE_FLAG_FIRST_PIPE_INSTANCE, OPEN_EXISTING, PIPE_ACCESS_DUPLEX,
        SECURITY_IDENTIFICATION, SECURITY_SQOS_PRESENT,
    },
    System::{
        Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MapViewOfFile, OpenFileMappingW,
            PAGE_READWRITE, UnmapViewOfFile,
        },
        Pipes::{
            ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, PIPE_READMODE_BYTE,
            PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES, PIPE_WAIT,
            WaitNamedPipeW,
        },
        Threading::{GetCurrentProcess, OpenProcessToken},
    },
};

// A duplicated Windows pipe handle refers to the same synchronous file
// object. DisconnectNamedPipe can deadlock behind a blocked read on it.
// CancelIoEx cancels only *pending* requests, so latch cancellation across
// calls and cover the gap between entering the guard and issuing the IRP.
#[derive(Default)]
struct State {
    cancelled: AtomicBool,
    active: Mutex<()>,
}

pub struct Stream {
    file: File,
    state: Arc<State>,
}

impl Stream {
    fn new(file: File) -> Self {
        Self {
            file,
            state: Arc::default(),
        }
    }

    pub fn try_clone(&self) -> io::Result<Self> {
        Ok(Self {
            file: self.file.try_clone()?,
            state: self.state.clone(),
        })
    }

    fn run<T>(&mut self, f: impl FnOnce(&mut File) -> io::Result<T>) -> io::Result<T> {
        let _active = self.state.active.lock().unwrap();
        if self.state.cancelled.load(Ordering::Acquire) {
            return Err(io::ErrorKind::ConnectionAborted.into());
        }
        f(&mut self.file)
    }

    pub fn interrupt(&self) {
        self.state.cancelled.store(true, Ordering::Release);
        while let Err(std::sync::TryLockError::WouldBlock) = self.state.active.try_lock() {
            // SAFETY: this owned duplicate pins the same pipe file object.
            unsafe {
                windows_sys::Win32::System::IO::CancelIoEx(self.file.as_raw_handle(), ptr::null());
            }
            std::thread::park_timeout(Duration::from_millis(1));
        }
    }
}

impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.run(|f| f.read(buf))
    }
}
impl Write for Stream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.run(|f| f.write(buf))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

const PIPE_PREFIX: &str = r"\\.\pipe\ba-core-";
const SECTION_PREFIX: &str = r"Local\ba-core-";
const NAME_BYTES: usize = 32;
const WAIT_SLICE_MS: u32 = 100;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const ACK: u8 = 1;

/// A listener owns the currently listening server pipe instance. Accepting a
/// connection replaces it with a fresh listener before returning the stream.
pub struct Listener {
    pipe: OwnedHandle,
    name: Vec<u16>,
    sddl: Vec<u16>,
}

fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

fn pipe_name(path: &Path) -> Vec<u16> {
    let digest = blake3::hash(path.as_os_str().as_encoded_bytes());
    let mut name = String::from(PIPE_PREFIX);
    name.push_str(&digest.to_hex());
    wide(&name)
}

fn section_name(token: &[u8; NAME_BYTES]) -> Vec<u16> {
    wide(&format!(
        "{SECTION_PREFIX}{}",
        blake3::Hash::from_bytes(*token).to_hex()
    ))
}

/// A self-relative security descriptor returned by the SDDL parser.
struct PrivateSd {
    raw: PSECURITY_DESCRIPTOR,
}

impl PrivateSd {
    fn new(sddl: &[u16]) -> io::Result<Self> {
        let mut raw = ptr::null_mut();
        // SAFETY: sddl is NUL-terminated UTF-16; raw is an out-parameter.
        let converted = unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl.as_ptr(),
                SDDL_REVISION_1,
                &mut raw,
                ptr::null_mut(),
            )
        };
        if converted == 0 {
            return Err(io::Error::last_os_error());
        }
        if raw.is_null() {
            return Err(invalid_data("empty private security descriptor"));
        }
        Ok(Self { raw })
    }

    fn attributes(&self) -> SECURITY_ATTRIBUTES {
        SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: self.raw,
            bInheritHandle: 0,
        }
    }
}

impl Drop for PrivateSd {
    fn drop(&mut self) {
        // SAFETY: raw came from the SDDL API and is freed exactly once here.
        unsafe {
            LocalFree(self.raw);
        }
    }
}

/// Build a protected DACL granting the specified rights only to this token's user.
fn private_sddl(rights: &str) -> io::Result<Vec<u16>> {
    let mut token: HANDLE = ptr::null_mut();
    // SAFETY: token is an out-parameter; GetCurrentProcess needs no rights.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
        return Err(io::Error::last_os_error());
    }
    if token.is_null() || token == INVALID_HANDLE_VALUE {
        return Err(invalid_data("invalid process token"));
    }
    // SAFETY: newly opened token handle uniquely owned here.
    let token = unsafe { OwnedHandle::from_raw_handle(token) };

    let mut needed = 0u32;
    // SAFETY: a zero-length probe writes the required size into needed.
    unsafe {
        GetTokenInformation(
            token.as_raw_handle(),
            TokenUser,
            ptr::null_mut(),
            0,
            &mut needed,
        );
    }
    if needed < size_of::<TOKEN_USER>() as u32 {
        return Err(invalid_data("process token has no user SID"));
    }
    // TOKEN_USER holds a pointer, so keep the buffer pointer aligned.
    let mut buffer: Vec<u64> = vec![0; (needed as usize).div_ceil(size_of::<u64>())];
    // SAFETY: buffer is pointer-aligned and needed bytes long; token is live.
    if unsafe {
        GetTokenInformation(
            token.as_raw_handle(),
            TokenUser,
            buffer.as_mut_ptr().cast::<c_void>(),
            needed,
            &mut needed,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the API filled TOKEN_USER at the start of the aligned buffer.
    let sid = unsafe { (*buffer.as_ptr().cast::<TOKEN_USER>()).User.Sid };
    if sid.is_null() {
        return Err(invalid_data("process token has no user SID"));
    }
    let mut text: *mut u16 = ptr::null_mut();
    // SAFETY: sid is valid for the token buffer lifetime; text is an out-param.
    if unsafe { ConvertSidToStringSidW(sid, &mut text) } == 0 {
        return Err(io::Error::last_os_error());
    }
    if text.is_null() {
        return Err(invalid_data("empty user SID text"));
    }
    // SAFETY: text is a NUL-terminated LocalAlloc string.
    let len = unsafe { (0..256).take_while(|&i| *text.add(i) != 0).count() };
    // SAFETY: text has at least len UTF-16 units before its terminator.
    let sid_text = String::from_utf16_lossy(unsafe { slice::from_raw_parts(text, len) });
    // SAFETY: text came from LocalAlloc and is not used again.
    unsafe {
        LocalFree(text.cast::<c_void>());
    }
    Ok(wide(&format!("D:P(A;;{rights};;;{sid_text})")))
}

fn create_instance(name: &[u16], sddl: &[u16], first: bool) -> io::Result<OwnedHandle> {
    let sd = PrivateSd::new(sddl)?;
    let attributes = sd.attributes();
    let open_mode = if first {
        PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE
    } else {
        PIPE_ACCESS_DUPLEX
    };
    // SAFETY: name is NUL-terminated; attributes and descriptor outlive the
    // call; mode requests byte-stream synchronous duplex owner-only pipe that
    // rejects remote clients. No handle inheritance.
    let handle = unsafe {
        CreateNamedPipeW(
            name.as_ptr(),
            open_mode,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
            PIPE_UNLIMITED_INSTANCES,
            0,
            0,
            0,
            &attributes,
        )
    };
    if handle == INVALID_HANDLE_VALUE || handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: newly created handle is unowned until wrapped here.
    Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
}

/// Bind the private pipe name derived from `path`.
pub fn bind(path: &Path) -> io::Result<Listener> {
    let name = pipe_name(path);
    let sddl = private_sddl("GA")?;
    let pipe = create_instance(&name, &sddl, true)?;
    Ok(Listener { pipe, name, sddl })
}

impl Listener {
    /// Wait for one client, then prepare the next listening instance before
    /// returning the connected server stream.
    pub fn accept(&mut self) -> io::Result<Stream> {
        let handle = self.pipe.as_raw_handle();
        loop {
            // SAFETY: handle is the live server pipe instance; null OVERLAPPED
            // makes this a synchronous wait.
            let connected = unsafe { ConnectNamedPipe(handle, ptr::null_mut()) };
            if connected != 0 {
                break;
            }
            let error = io::Error::last_os_error();
            match error.raw_os_error() {
                Some(code) if code == ERROR_PIPE_CONNECTED as i32 => break,
                Some(code)
                    if code == ERROR_NO_DATA as i32
                        || code == ERROR_PIPE_NOT_CONNECTED as i32
                        || code == ERROR_BROKEN_PIPE as i32 =>
                {
                    // SAFETY: reset this server instance after a raced client
                    // disappeared before accept; then listen again.
                    unsafe {
                        DisconnectNamedPipe(handle);
                    }
                }
                _ => return Err(error),
            }
        }

        let next = create_instance(&self.name, &self.sddl, false)?;
        Ok(Stream::new(File::from(std::mem::replace(
            &mut self.pipe,
            next,
        ))))
    }
}

/// Connect to the private pipe derived from `path`, waiting through busy
/// instances with bounded retries. The client requests identification-level
/// SQOS so the server cannot impersonate it beyond identification.
pub fn connect(path: &Path) -> io::Result<Stream> {
    let name = pipe_name(path);
    let deadline = Instant::now() + CONNECT_TIMEOUT;
    loop {
        // SAFETY: name is NUL-terminated; no handle inheritance; SQOS limits
        // server impersonation and OPEN_EXISTING connects only to an instance.
        let handle = unsafe {
            CreateFileW(
                name.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                0,
                ptr::null(),
                OPEN_EXISTING,
                SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION,
                ptr::null_mut(),
            )
        };
        if handle != INVALID_HANDLE_VALUE && !handle.is_null() {
            // SAFETY: newly opened handle ownership is transferred to File.
            return Ok(Stream::new(unsafe { File::from_raw_handle(handle) }));
        }
        let error = io::Error::last_os_error();
        if error.raw_os_error() != Some(ERROR_PIPE_BUSY as i32) {
            return Err(error);
        }
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "named pipe stayed busy",
            ));
        }
        // SAFETY: name is NUL-terminated; wait for a new instance or timeout.
        let waited = unsafe { WaitNamedPipeW(name.as_ptr(), WAIT_SLICE_MS) };
        if waited == 0 {
            let wait_error = io::Error::last_os_error();
            if wait_error.raw_os_error() != Some(ERROR_SEM_TIMEOUT as i32) {
                return Err(wait_error);
            }
        }
    }
}

/// Copy a lease into a private named page-file section and
/// send its fixed 32-byte random token over the authenticated stream. The
/// writable section handle is retired before the token is sent; the section stays
/// alive until the peer acknowledges that it opened its own read-only handle.
pub fn send_region(stream: &mut Stream, guard: &LeaseGuard) -> io::Result<()> {
    let mut total = 0usize;
    for entry in &guard.ticket().entries {
        let len = usize::try_from(entry.allocation_len)
            .map_err(|_| invalid_data("lease allocation length overflow"))?;
        total = total
            .checked_add(len)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| invalid_data("lease allocation length overflow"))?;
    }
    let view = guard.region().map(total)?;
    let mut token = [0u8; NAME_BYTES];
    getrandom::fill(&mut token).map_err(|e| io::Error::other(e.to_string()))?;
    let name = section_name(&token);
    // DACL permits the user to open ONLY SECTION_MAP_READ, even while
    // the original creator handle is filling the page-file mapping.
    let sd = PrivateSd::new(&private_sddl("0x0004")?)?;
    let attributes = sd.attributes();
    // SAFETY: fresh page-file section with checked size, private name,
    // non-inheritable handle and descriptor live through this call.
    let raw = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            &attributes,
            PAGE_READWRITE,
            ((total as u64) >> 32) as u32,
            total as u32,
            name.as_ptr(),
        )
    };
    if raw.is_null() {
        return Err(io::Error::last_os_error());
    }
    let created = io::Error::last_os_error();
    // SAFETY: take ownership of the returned handle exactly once.
    let writer = unsafe { OwnedHandle::from_raw_handle(raw) };
    if created.raw_os_error() == Some(ERROR_ALREADY_EXISTS as i32) {
        return Err(created);
    }
    // SAFETY: a live, newly created section of exactly total bytes.
    let mapping = unsafe { MapViewOfFile(writer.as_raw_handle(), FILE_MAP_WRITE, 0, 0, total) };
    if mapping.Value.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: disjoint mappings of checked equal length; the sole writer
    // unmaps before sharing the section name.
    unsafe {
        ptr::copy_nonoverlapping(view.as_ptr(), mapping.Value.cast(), total);
        if UnmapViewOfFile(mapping) == 0 {
            return Err(io::Error::last_os_error());
        }
    }
    let section = open_reader(&name)?;
    drop(writer);
    drop(view);

    stream.write_all(&token)?;
    let mut ack = [0u8; 1];
    stream.read_exact(&mut ack)?;
    if ack != [ACK] {
        return Err(invalid_data("invalid section acknowledgement"));
    }
    // The peer owns a read-only section handle now; release our named section.
    drop(section);
    Ok(())
}

/// Receive a region capability as a bounded 32-byte random section token,
/// open a read-only mapping handle and acknowledge before returning.
///
/// # Safety
/// `stream` must be a private, authenticated pipe connected to a trusted
/// publisher. That publisher must only send read-only sections after retiring
/// every writable alias; this function never imports a handle from the wire.
pub unsafe fn recv_region(stream: &mut Stream) -> io::Result<Region> {
    let mut token = [0u8; NAME_BYTES];
    stream.read_exact(&mut token)?;
    let name = section_name(&token);
    let section = open_reader(&name)?;
    // SAFETY: caller trusts the broker; this section was opened read-only and
    // Windows enforces the actual section extent when MapViewOfFile is called.
    let region = unsafe { Region::from_handle(section) }?;
    stream.write_all(&[ACK])?;
    Ok(region)
}

fn open_reader(name: &[u16]) -> io::Result<OwnedHandle> {
    // SAFETY: name is NUL-terminated; OpenFileMappingW creates our own handle
    // with only FILE_MAP_READ and no inheritance.
    let raw = unsafe { OpenFileMappingW(FILE_MAP_READ, 0, name.as_ptr()) };
    if raw.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: newly opened section handle is uniquely owned here.
    let section = unsafe { OwnedHandle::from_raw_handle(raw) };
    Ok(section)
}
