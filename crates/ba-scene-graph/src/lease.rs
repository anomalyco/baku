//! Local transport; the capability goes over a trusted channel, never into
//! BSG1. One whole-region mapping per ticket (Windows mapping offset zero).
//! The owner tracks one guard per outstanding remote request, retiring it
//! after an authenticated release/final GPU fence or confirmed process exit.
//! In-process mappings pin that same allocation through the local grace period.
pub use crate::region::Region;
use crate::{
    region::View,
    wire::{self, Codec},
    *,
};
use arc_swap::ArcSwapOption;
use std::{
    collections::BTreeMap,
    io,
    process::{Child, ExitStatus},
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

#[derive(Clone, Copy, Debug)]
pub enum Alignment {
    Cpu,
    Metal,
    Windows,
}
impl Alignment {
    fn bytes(self) -> u64 {
        match self {
            Self::Cpu => 64,
            Self::Metal => 16384,
            Self::Windows => 65536,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Locator {
    pub hash: H,
    pub region_slot: u32,
    pub flags: u32,
    pub offset: u64,
    pub allocation_len: u64,
}
#[derive(Clone, Debug)]
pub struct LeaseDescriptor {
    pub lease_id: u64,
    pub revision: u64,
    pub root: H,
    pub entries: Vec<Locator>,
}

fn rounded(n: u64, align: u64) -> Result<u64, Error> {
    n.max(1).checked_next_multiple_of(align).ok_or(Error::Size)
}

impl LeaseDescriptor {
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        let mut b = self.lease_id.encode();
        self.revision.put(&mut b);
        self.root.put(&mut b);
        u32::try_from(self.entries.len())
            .map_err(|_| Error::Size)?
            .put(&mut b);
        for l in &self.entries {
            l.hash.put(&mut b);
            l.region_slot.put(&mut b);
            l.flags.put(&mut b);
            l.offset.put(&mut b);
            l.allocation_len.put(&mut b);
        }
        Ok(b)
    }
    pub fn decode(mut b: &[u8]) -> Result<Self, Error> {
        let lease_id = u64::read(&mut b)?;
        let revision = u64::read(&mut b)?;
        let root = H::read(&mut b)?;
        let n = u32::read(&mut b)? as usize;
        if n > wire::MAX_ENTRIES || b.len() != 56 * n {
            return Err(Error::Size);
        }
        let mut entries = Vec::with_capacity(n);
        for _ in 0..n {
            entries.push(Locator {
                hash: H::read(&mut b)?,
                region_slot: u32::read(&mut b)?,
                flags: u32::read(&mut b)?,
                offset: u64::read(&mut b)?,
                allocation_len: u64::read(&mut b)?,
            });
        }
        Ok(Self {
            lease_id,
            revision,
            root,
            entries,
        })
    }

    // Canonical dense packing in descriptor order. This also excludes all
    // gaps, overlaps, oversized allocations and aliases (including empty slabs).
    fn ranges(
        &self,
        wire: &[u8],
        align: Alignment,
    ) -> Result<(usize, Vec<std::ops::Range<usize>>), Error> {
        let (rev, root, table) = wire::parse(wire)?;
        require(
            self.lease_id != 0
                && self.revision == rev
                && self.root == root
                && table.len() == self.entries.len(),
            "lease identity/count",
        )?;
        let mut offset = 0u64;
        let mut ranges = Vec::with_capacity(table.len());
        for (l, e) in self.entries.iter().zip(table) {
            let len = rounded(e.byte_len, align.bytes())?;
            require(
                l.hash == e.hash
                    && l.region_slot == 0
                    && l.flags == 0
                    && l.offset == offset
                    && l.allocation_len == len,
                "lease range",
            )?;
            let end = offset.checked_add(e.byte_len).ok_or(Error::Size)?;
            offset = offset
                .checked_add(len)
                .filter(|&n| n <= isize::MAX as u64)
                .ok_or(Error::Size)?;
            ranges.push(l.offset as usize..end as usize);
        }
        Ok((offset as usize, ranges))
    }
}

#[derive(Default)]
struct Counts {
    leases: AtomicUsize,
    regions: AtomicUsize,
}
static NEXT: AtomicU64 = AtomicU64::new(1);

#[derive(Default)]
pub struct Epoch {
    published: ArcSwapOption<ReadLease>,
    counts: Arc<Counts>,
}
impl Epoch {
    pub fn lease(&self, s: &Snapshot, align: Alignment) -> Result<LeaseGuard, Error> {
        let mut offset = 0u64;
        let mut entries = Vec::with_capacity(s.slabs().len());
        for slab in s.slabs() {
            let allocation_len = rounded(slab.entry.byte_len, align.bytes())?;
            entries.push(Locator {
                hash: slab.entry.hash,
                region_slot: 0,
                flags: 0,
                offset,
                allocation_len,
            });
            offset = offset
                .checked_add(allocation_len)
                .filter(|&n| n <= isize::MAX as u64)
                .ok_or(Error::Size)?;
        }
        let lease_id = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| Error::Size)?;
        let ticket = LeaseDescriptor {
            lease_id,
            revision: s.revision(),
            root: s.root(),
            entries,
        };
        let region = Region::create(offset as usize, |mut tail| {
            // The writable mapping is private until create returns. Split it
            // at allocation boundaries, leaving all alignment padding zero.
            let mut copies = Vec::new();
            for (l, slab) in ticket.entries.iter().zip(s.slabs()) {
                let (allocation, rest) = tail.split_at_mut(l.allocation_len as usize);
                tail = rest;
                let src = slab.bytes();
                let dst = &mut allocation[..src.len()];
                if src.len() < crate::PARALLEL_BYTES {
                    dst.copy_from_slice(src);
                } else {
                    const CHUNK: usize = 4 << 20;
                    copies.extend(dst.chunks_mut(CHUNK).zip(src.chunks(CHUNK)));
                }
            }
            let count = copies.len();
            crate::parallel(&mut copies, count, |(dst, src)| dst.copy_from_slice(src));
        })?;
        self.counts.regions.fetch_add(1, Ordering::Relaxed);
        self.counts.leases.fetch_add(1, Ordering::Relaxed);
        Ok(LeaseGuard(Arc::new(Backing {
            region,
            ticket,
            wire: s.descriptor(),
            align,
            counts: self.counts.clone(),
        })))
    }
    /// One epoch per document. A slow validation finishing out of order
    /// must not roll a newer published revision back. Undo has a fresh revision.
    pub fn publish(&self, reader: ReadLease) -> bool {
        let next = Arc::new(reader);
        loop {
            let current = self.published.load_full();
            if current
                .as_ref()
                .is_some_and(|r| r.revision() >= next.revision())
            {
                return false;
            }
            let old = self
                .published
                .compare_and_swap(&current, Some(next.clone()));
            if old.as_ref().map(Arc::as_ptr) == current.as_ref().map(Arc::as_ptr) {
                return true;
            }
        }
    }
    pub fn pin(&self) -> Option<Arc<ReadLease>> {
        self.published.load_full()
    }
    pub fn retire(&self) {
        self.published.store(None)
    }
    pub fn live_leases(&self) -> usize {
        self.counts.leases.load(Ordering::Acquire)
    }
    /// Includes deliberately pinned retired mappings. Zero after quiescence.
    pub fn live_regions(&self) -> usize {
        self.counts.regions.load(Ordering::Acquire)
    }
}

struct Backing {
    region: Region,
    ticket: LeaseDescriptor,
    wire: Vec<u8>,
    align: Alignment,
    counts: Arc<Counts>,
}
impl Drop for Backing {
    fn drop(&mut self) {
        self.counts.regions.fetch_sub(1, Ordering::Release);
    }
}

pub struct LeaseGuard(Arc<Backing>);
impl Drop for LeaseGuard {
    fn drop(&mut self) {
        self.0.counts.leases.fetch_sub(1, Ordering::Release);
    }
}
impl Clone for LeaseGuard {
    fn clone(&self) -> Self {
        self.0.counts.leases.fetch_add(1, Ordering::Relaxed);
        Self(self.0.clone())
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
        let mut reader = ReadLease::map(
            self.region(),
            self.ticket(),
            self.descriptor(),
            self.0.align,
        )?;
        reader.owner = Some(self.0.clone());
        Ok(reader)
    }
    /// Transfer this remote reference to a supervisor. A timeout or failed
    /// wait leaves it pinned. No dependence on child destructors running.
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
    view: View,
    owner: Option<Arc<Backing>>,
    root: H,
    revision: u64,
    ranges: BTreeMap<H, std::ops::Range<usize>>,
}
impl ReadLease {
    pub fn map(
        region: &Region,
        ticket: &LeaseDescriptor,
        wire: &[u8],
        align: Alignment,
    ) -> Result<Self, Error> {
        let (size, ranges) = ticket.ranges(wire, align)?;
        let view = region.map(size)?;
        require(
            view.len() == size && (view.as_ptr() as usize).is_multiple_of(64),
            "mapping alignment/length",
        )?;
        Validated::new(wire, ranges.iter().map(|r| &view[r.clone()]))?;
        let ranges = ticket.entries.iter().map(|e| e.hash).zip(ranges).collect();
        Ok(Self {
            view,
            root: ticket.root,
            revision: ticket.revision,
            ranges,
            owner: None,
        })
    }
    pub fn root(&self) -> H {
        self.root
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn bytes(&self, hash: H) -> Option<&[u8]> {
        self.view.get(self.ranges.get(&hash)?.clone())
    }
}
