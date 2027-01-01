//! BSG1 lease transport client backed by the pure-Blood
//! `ba_scene_graph.{ReadLease,Region,EpochState}` tables in `blood/ba-data`.

#[cfg(unix)]
use std::fs::File;
use std::io;
#[cfg(unix)]
use std::os::fd::{AsFd, BorrowedFd, FromRawFd, IntoRawFd};
#[cfg(windows)]
use std::os::windows::io::{AsRawHandle, IntoRawHandle, OwnedHandle};
use std::process::{Child, ExitStatus};
#[cfg(unix)]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::hook;
use crate::wire::{R, W};

use super::{
    Camera, ColorConfig, Entity, Error, H, Id, Light, MaterialGraph, MeshRecord, MeshView,
    RenderSettings, Root, Snapshot, World, decode_err, read_snapshot, write_snapshot,
};

const OP_EPOCH_NEW: u32 = 0x0510;
const OP_EPOCH_LEASE: u32 = 0x0511;
const OP_EPOCH_PUBLISH: u32 = 0x0512;
const OP_EPOCH_RETIRE: u32 = 0x0513;
const OP_EPOCH_DROP: u32 = 0x0514;
const OP_LEASE_DROP: u32 = 0x0515;

const OP_DESC_ENCODE: u32 = 0x0520;
const OP_DESC_DECODE: u32 = 0x0521;
const OP_REGION_CREATE: u32 = 0x0522;
#[cfg(unix)]
const OP_REGION_FROM_FD: u32 = 0x0523;
#[cfg(windows)]
const OP_REGION_FROM_HANDLE: u32 = 0x0524;
const OP_REGION_MAP_COPY: u32 = 0x0525;
const OP_REGION_DROP: u32 = 0x0526;
const OP_REGION_DUP_FD: u32 = 0x0527;
#[cfg(windows)]
const OP_REGION_WIN_DUP_TO_PROC: u32 = 0x0528;
const OP_RL_MAP: u32 = 0x0529;
const OP_RL_MAP_FROM_GUARD: u32 = 0x052A;
const OP_RL_CLOSE: u32 = 0x052B;

fn message_of(rc: i32, out: &[u8]) -> String {
    if rc == 1 && !out.is_empty() {
        String::from_utf8_lossy(&out[1..]).into_owned()
    } else {
        String::from_utf8_lossy(out).into_owned()
    }
}

fn io_from_error(err: Error) -> io::Error {
    match err {
        Error::Io(io_err) => io_err,
        other => io::Error::other(other.to_string()),
    }
}

fn proto_error(msg: String) -> Error {
    Error::Invalid(msg)
}

/// Required allocation alignment for a lease region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alignment {
    Cpu,
    Metal,
    Windows,
}

impl Alignment {
    fn code(self) -> u8 {
        match self {
            Self::Cpu => 0,
            Self::Metal => 1,
            Self::Windows => 2,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Locator {
    pub hash: H,
    pub region_slot: u32,
    pub flags: u32,
    pub offset: u64,
    pub allocation_len: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseDescriptor {
    pub lease_id: u64,
    pub revision: u64,
    pub root: H,
    pub entries: Vec<Locator>,
}

fn read_descriptor(r: &mut R<'_>) -> Result<LeaseDescriptor, String> {
    let lease_id = r.u64()?;
    let revision = r.u64()?;
    let root = r.b32()?;
    let n = r.count(56)?;
    let mut entries = Vec::with_capacity(n);
    for _ in 0..n {
        let hash = r.b32()?;
        let region_slot = r.u32()?;
        let flags = r.u32()?;
        let offset = r.u64()?;
        let allocation_len = r.u64()?;
        entries.push(Locator {
            hash,
            region_slot,
            flags,
            offset,
            allocation_len,
        });
    }
    Ok(LeaseDescriptor {
        lease_id,
        revision,
        root,
        entries,
    })
}

impl LeaseDescriptor {
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        let mut w = W::new();
        w.u64(self.lease_id);
        w.u64(self.revision);
        w.b32(self.root);
        w.u64(self.entries.len() as u64);
        for l in &self.entries {
            w.b32(l.hash);
            w.u32(l.region_slot);
            w.u32(l.flags);
            w.u64(l.offset);
            w.u64(l.allocation_len);
        }
        let (rc, out) = hook::call(OP_DESC_ENCODE, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        r.bytes().map_err(proto_error)
    }

    pub fn decode(b: &[u8]) -> Result<Self, Error> {
        let (rc, out) = hook::call(OP_DESC_DECODE, b, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        read_descriptor(&mut r).map_err(proto_error)
    }
}

#[derive(Clone, Copy)]
enum RegionSource {
    Table(u64),
    Lease(u64),
}

/// OS-backed private immutable region, or a view of a lease's region.
pub struct Region {
    source: RegionSource,
    #[cfg(unix)]
    fd: OnceLock<File>,
}

/// Read-only validated bytes of a mapped region.
pub struct View {
    bytes: Vec<u8>,
}

impl std::ops::Deref for View {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Region {
    fn kind(&self) -> u8 {
        match self.source {
            RegionSource::Table(_) => 0,
            RegionSource::Lease(_) => 1,
        }
    }

    fn handle(&self) -> u64 {
        match self.source {
            RegionSource::Table(handle) | RegionSource::Lease(handle) => handle,
        }
    }

    fn iface(handle: u64) -> Self {
        Self {
            source: RegionSource::Table(handle),
            #[cfg(unix)]
            fd: OnceLock::new(),
        }
    }

    fn lease_view(handle: u64) -> Self {
        Self {
            source: RegionSource::Lease(handle),
            #[cfg(unix)]
            fd: OnceLock::new(),
        }
    }

    pub fn create(len: usize, fill: impl FnOnce(&mut [u8])) -> io::Result<Self> {
        if len == 0 || len > isize::MAX as usize {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "region length"));
        }
        let mut data = vec![0u8; len];
        fill(data.as_mut_slice());
        let mut w = W::new();
        w.bytes(&data);
        let (rc, out) = hook::call(OP_REGION_CREATE, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(io_from_error(decode_err(rc, &out)));
        }
        let mut r = R::new(&out);
        let handle = r.u64().map_err(io::Error::other)?;
        Ok(Self::iface(handle))
    }

    #[cfg(unix)]
    /// # Safety
    /// `file` must be an immutable region capability from a trusted publisher
    /// with all writable aliases retired.
    pub unsafe fn from_file(file: File) -> io::Result<Self> {
        hook::ensure();
        if !hook::is_installed() {
            return Err(io::Error::other("ba_data hook is not installed"));
        }
        let fd = file.into_raw_fd();
        let input = i64::from(fd).to_le_bytes();
        let (rc, out) = hook::call(OP_REGION_FROM_FD, &input, &[], &[]);
        if rc != 0 {
            return Err(io_from_error(decode_err(rc, &out)));
        }
        let mut r = R::new(&out);
        let handle = r.u64().map_err(io::Error::other)?;
        Ok(Self::iface(handle))
    }

    pub fn map(&self, len: usize) -> io::Result<View> {
        let mut w = W::new();
        w.u8(self.kind());
        w.u64(self.handle());
        w.u64(len as u64);
        let (rc, out) = hook::call(OP_REGION_MAP_COPY, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(io_from_error(decode_err(rc, &out)));
        }
        let mut r = R::new(&out);
        let bytes = r.bytes().map_err(io::Error::other)?;
        Ok(View { bytes })
    }

    #[cfg(unix)]
    fn dup_fd(&self) -> Result<i64, Error> {
        let mut w = W::new();
        w.u8(self.kind());
        w.u64(self.handle());
        let (rc, out) = hook::call(OP_REGION_DUP_FD, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        r.i64().map_err(proto_error)
    }

    #[cfg(windows)]
    pub fn duplicate_to(&self, child: &Child) -> io::Result<usize> {
        let proc_handle = child.as_raw_handle() as usize as u64;
        let mut w = W::new();
        w.u8(self.kind());
        w.u64(self.handle());
        w.u64(proc_handle);
        let (rc, out) = hook::call(OP_REGION_WIN_DUP_TO_PROC, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(io_from_error(decode_err(rc, &out)));
        }
        let mut r = R::new(&out);
        let handle = r.u64().map_err(io::Error::other)?;
        usize::try_from(handle).map_err(|_| io::Error::other("duplicated handle exceeds usize"))
    }

    #[cfg(windows)]
    /// # Safety
    /// `handle` must be a read-only section handle from a trusted publisher
    /// with all writable aliases retired.
    pub unsafe fn from_handle(handle: OwnedHandle) -> io::Result<Self> {
        hook::ensure();
        if !hook::is_installed() {
            return Err(io::Error::other("ba_data hook is not installed"));
        }
        let raw = handle.into_raw_handle() as usize as u64;
        let input = raw.to_le_bytes();
        let (rc, out) = hook::call(OP_REGION_FROM_HANDLE, &input, &[], &[]);
        if rc != 0 {
            return Err(io_from_error(decode_err(rc, &out)));
        }
        let mut r = R::new(&out);
        let table_handle = r.u64().map_err(io::Error::other)?;
        Ok(Self::iface(table_handle))
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        if let RegionSource::Table(handle) = self.source
            && handle != 0
            && hook::is_installed()
        {
            let _ = hook::call(OP_REGION_DROP, &handle.to_le_bytes(), &[], &[]);
        }
    }
}

#[cfg(unix)]
impl AsFd for Region {
    fn as_fd(&self) -> BorrowedFd<'_> {
        let file = self.fd.get_or_init(|| {
            let fd = self
                .dup_fd()
                .unwrap_or_else(|err| panic!("bsg region dup_fd failed: {err}"));
            let raw = i32::try_from(fd)
                .unwrap_or_else(|_| panic!("bsg region dup_fd out of range: {fd}"));
            // SAFETY: Blood created a fresh duplicated descriptor owned by this Region.
            unsafe { File::from_raw_fd(raw) }
        });
        file.as_fd()
    }
}

#[derive(Default)]
struct Counts {
    leases: AtomicUsize,
    regions: AtomicUsize,
}

struct Backing {
    lease_handle: u64,
    ticket: LeaseDescriptor,
    wire: Vec<u8>,
    counts: Arc<Counts>,
    region: Region,
}

impl Drop for Backing {
    fn drop(&mut self) {
        if self.lease_handle != 0 && hook::is_installed() {
            let _ = hook::call(OP_LEASE_DROP, &self.lease_handle.to_le_bytes(), &[], &[]);
        }
        self.counts.regions.fetch_sub(1, Ordering::Release);
    }
}

/// Publisher-side pin and mapped lease backing for one snapshot.
pub struct LeaseGuard(Arc<Backing>);

impl Clone for LeaseGuard {
    fn clone(&self) -> Self {
        self.0.counts.leases.fetch_add(1, Ordering::Relaxed);
        Self(Arc::clone(&self.0))
    }
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        self.0.counts.leases.fetch_sub(1, Ordering::Release);
    }
}

impl LeaseGuard {
    pub fn region(&self) -> &Region {
        &self.0.region
    }

    pub fn ticket(&self) -> &LeaseDescriptor {
        &self.0.ticket
    }

    pub fn descriptor(&self) -> &[u8] {
        &self.0.wire
    }

    pub fn map(&self) -> Result<ReadLease, Error> {
        let input = self.0.lease_handle.to_le_bytes();
        let (rc, out) = hook::call(OP_RL_MAP_FROM_GUARD, &input, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let handle = r.u64().map_err(proto_error)?;
        let snapshot = read_snapshot(&mut r).map_err(proto_error)?;
        Ok(ReadLease {
            handle,
            snapshot,
            owner: Some(Arc::clone(&self.0)),
        })
    }

    /// Transfer this remote reference to a supervisor. A failed wait or timeout
    /// leaves it pinned. No dependence on child destructors running.
    pub fn track(self, child: Child) -> RemoteLease {
        RemoteLease {
            child,
            guard: Some(self),
        }
    }
}

/// An owned one-shot worker. Dropping its supervisor before completion
/// cancels and waits for the process before releasing the publisher's pin.
pub struct RemoteLease {
    child: Child,
    guard: Option<LeaseGuard>,
}

impl Drop for RemoteLease {
    fn drop(&mut self) {
        if self.guard.is_some() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

impl RemoteLease {
    pub fn kill(&mut self) -> io::Result<()> {
        self.child.kill()
    }

    pub fn reap(&mut self) -> io::Result<ExitStatus> {
        let status = self.child.wait()?;
        self.guard.take();
        Ok(status)
    }

    pub fn try_reap(&mut self) -> io::Result<Option<ExitStatus>> {
        let status = self.child.try_wait()?;
        if status.is_some() {
            self.guard.take();
        }
        Ok(status)
    }
}

/// All ranges are established once, before publication. The mapping itself
/// holds an OS reference even after every descriptor has been closed.
pub struct ReadLease {
    handle: u64,
    snapshot: Snapshot,
    owner: Option<Arc<Backing>>,
}

impl Drop for ReadLease {
    fn drop(&mut self) {
        let _keep = self.owner.as_ref();
        if self.handle != 0 && hook::is_installed() {
            let _ = hook::call(OP_RL_CLOSE, &self.handle.to_le_bytes(), &[], &[]);
        }
    }
}

impl ReadLease {
    pub fn map(
        region: &Region,
        ticket: &LeaseDescriptor,
        wire: &[u8],
        align: Alignment,
    ) -> Result<Self, Error> {
        let ticket_bytes = ticket.encode()?;
        let mut w = W::new();
        w.u8(region.kind());
        w.u64(region.handle());
        w.bytes(&ticket_bytes);
        w.bytes(wire);
        w.u8(align.code());
        let (rc, out) = hook::call(OP_RL_MAP, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let handle = r.u64().map_err(proto_error)?;
        let snapshot = read_snapshot(&mut r).map_err(proto_error)?;
        Ok(Self {
            handle,
            snapshot,
            owner: None,
        })
    }

    pub fn root(&self) -> H {
        self.snapshot.root()
    }

    pub fn revision(&self) -> u64 {
        self.snapshot.revision()
    }

    pub fn bytes(&self, hash: H) -> Option<&[u8]> {
        self.snapshot.bytes(hash)
    }

    pub fn root_record(&self) -> Root {
        self.snapshot.root_record()
    }

    pub fn entity(&self, id: Id) -> Option<Entity> {
        self.snapshot.entity(id)
    }

    pub fn mesh(&self, id: Id) -> Option<MeshRecord> {
        self.snapshot.mesh(id)
    }

    pub fn mesh_view(&self, id: Id) -> Option<MeshView<'_>> {
        self.snapshot.mesh_view(id)
    }

    pub fn material(&self, id: Id) -> Option<MaterialGraph> {
        self.snapshot.material(id)
    }

    pub fn camera(&self, id: Id) -> Option<Camera> {
        self.snapshot.camera(id)
    }

    pub fn light(&self, id: Id) -> Option<Light> {
        self.snapshot.light(id)
    }

    pub fn world(&self) -> World {
        self.snapshot.world()
    }

    pub fn render_settings(&self) -> RenderSettings {
        self.snapshot.render_settings()
    }

    pub fn color_config(&self) -> ColorConfig {
        self.snapshot.color_config()
    }

    pub fn asset(&self, id: Id) -> Option<&[u8]> {
        self.snapshot.asset(id)
    }
}

/// One epoch per document; publishes only strictly newer revisions.
pub struct Epoch {
    handle: AtomicU64,
    published: Mutex<Option<Arc<ReadLease>>>,
    counts: Arc<Counts>,
}

impl Default for Epoch {
    fn default() -> Self {
        Self {
            handle: AtomicU64::new(0),
            published: Mutex::new(None),
            counts: Arc::new(Counts::default()),
        }
    }
}

impl Epoch {
    fn ensure_handle(&self) -> u64 {
        let existing = self.handle.load(Ordering::Acquire);
        if existing != 0 {
            return existing;
        }
        let (rc, out) = hook::call(OP_EPOCH_NEW, &[], &[], &[]);
        if rc != 0 {
            panic!("bsg epoch new failed: {}", message_of(rc, &out));
        }
        let mut r = R::new(&out);
        let created = r
            .u64()
            .unwrap_or_else(|e| panic!("bsg epoch new decode failed: {e}"));
        match self
            .handle
            .compare_exchange(0, created, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => created,
            Err(winner) => {
                if hook::is_installed() {
                    let _ = hook::call(OP_EPOCH_DROP, &created.to_le_bytes(), &[], &[]);
                }
                winner
            }
        }
    }

    pub fn lease(&self, s: &Snapshot, align: Alignment) -> Result<LeaseGuard, Error> {
        let handle = self.ensure_handle();
        let mut w = W::new();
        w.u64(handle);
        w.u8(align.code());
        write_snapshot(&mut w, s);
        let (rc, out) = hook::call(OP_EPOCH_LEASE, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let lease_handle = r.u64().map_err(proto_error)?;
        let ticket_bytes = r.bytes().map_err(proto_error)?;
        let wire = r.bytes().map_err(proto_error)?;
        let ticket = LeaseDescriptor::decode(&ticket_bytes)?;
        self.counts.regions.fetch_add(1, Ordering::Relaxed);
        self.counts.leases.fetch_add(1, Ordering::Relaxed);
        let backing = Arc::new(Backing {
            lease_handle,
            ticket,
            wire,
            counts: Arc::clone(&self.counts),
            region: Region::lease_view(lease_handle),
        });
        Ok(LeaseGuard(backing))
    }

    /// One epoch per document. A slow validation finishing out of order
    /// must not roll a newer published revision back. Undo has a fresh revision.
    pub fn publish(&self, reader: ReadLease) -> bool {
        let revision = reader.revision();
        let handle = self.ensure_handle();
        let mut slot = self
            .published
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut w = W::new();
        w.u64(handle);
        w.u64(revision);
        let (rc, out) = hook::call(OP_EPOCH_PUBLISH, &w.buf, &[], &[]);
        if rc != 0 {
            return false;
        }
        let mut r = R::new(&out);
        if !r.bool().unwrap_or(false) {
            return false;
        }
        *slot = Some(Arc::new(reader));
        true
    }

    pub fn pin(&self) -> Option<Arc<ReadLease>> {
        self.published
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn retire(&self) {
        let old = {
            let mut slot = self
                .published
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let handle = self.handle.load(Ordering::Acquire);
            if handle != 0 && hook::is_installed() {
                let _ = hook::call(OP_EPOCH_RETIRE, &handle.to_le_bytes(), &[], &[]);
            }
            slot.take()
        };
        drop(old);
    }

    pub fn live_leases(&self) -> usize {
        self.counts.leases.load(Ordering::Acquire)
    }

    /// Includes deliberately pinned retired mappings. Zero after quiescence.
    pub fn live_regions(&self) -> usize {
        self.counts.regions.load(Ordering::Acquire)
    }
}

impl Drop for Epoch {
    fn drop(&mut self) {
        let handle = self.handle.load(Ordering::Acquire);
        if handle != 0 && hook::is_installed() {
            let _ = hook::call(OP_EPOCH_DROP, &handle.to_le_bytes(), &[], &[]);
        }
    }
}
