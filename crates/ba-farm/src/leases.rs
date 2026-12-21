//! Lease identity and fencing.
//!
//! The broker calls this module under its own lock. Nothing here reads the
//! clock, the network or the disk: every decision takes the caller's monotonic
//! `Instant`, so a lease can be replayed in a test and reasoned about without
//! hidden state. A lease is a promise that one connection epoch of one peer may
//! produce at most one verified result per unit until its deadline, and that
//! anything it says afterwards is ignored.

use crate::{Hash, Id, Unit};
use std::time::{Duration, Instant};

/// Length of one renewable lease. Workers must stop before it runs out; the
/// broker renews it on its heartbeat while the worker is alive.
pub const LEASE_TTL: Duration = Duration::from_secs(15);

/// Random scheduler prefix plus a globally monotonic sequence number.
pub const ATTEMPT_PREFIX_BYTES: usize = 8;

/// Build an attempt token. The prefix keeps the token unpredictable while the
/// trailing big-endian sequence gives every newly issued attempt a strictly
/// increasing order, even across reconnects and schedulers.
pub fn attempt_token(prefix: [u8; ATTEMPT_PREFIX_BYTES], sequence: u64) -> Id {
    let mut attempt = [0u8; 16];
    attempt[..ATTEMPT_PREFIX_BYTES].copy_from_slice(&prefix);
    attempt[ATTEMPT_PREFIX_BYTES..].copy_from_slice(&sequence.to_be_bytes());
    attempt
}

/// The scheduler prefix encoded in an attempt token.
pub fn attempt_prefix(attempt: Id) -> [u8; ATTEMPT_PREFIX_BYTES] {
    let mut prefix = [0u8; ATTEMPT_PREFIX_BYTES];
    prefix.copy_from_slice(&attempt[..ATTEMPT_PREFIX_BYTES]);
    prefix
}

/// The monotonic sequence encoded in an attempt token.
pub fn attempt_sequence(attempt: Id) -> u64 {
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&attempt[ATTEMPT_PREFIX_BYTES..]);
    u64::from_be_bytes(raw)
}

/// Which connection may produce results, not which machine.
///
/// A peer that reconnects is `peer` with a fresh `epoch`, so it cannot commit
/// for a lease issued over its previous connection even if the transport reuses
/// a stream or a queued message arrives late.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Owner {
    /// Peer identity (a hash of the authenticated endpoint key). All zero is
    /// the home lane, which has no connection.
    pub peer: Hash,
    /// Connection generation, rotated on every connect. Zero for home.
    pub epoch: u64,
}

impl Owner {
    /// The local home render lane: peer zero, epoch zero.
    pub const HOME: Self = Self {
        peer: [0; 32],
        epoch: 0,
    };

    /// A freshly authenticated connection for `peer`.
    pub const fn new(peer: Hash, epoch: u64) -> Self {
        Self { peer, epoch }
    }

    /// True for the home lane.
    pub fn is_home(self) -> bool {
        self.peer == [0; 32]
    }
}

/// One granted slice of work.
///
/// `units` are contiguous ordinals of one recipe. Renewal moves the scheduler's
/// deadline, not this value: keep the `attempt` for fencing and use
/// `Scheduler::renew`. `expires` is the deadline as issued, which is what the
/// wire `ttl_ms` and local logging report.
#[derive(Clone, Debug)]
pub struct Lease {
    /// Who may compute these units.
    pub owner: Owner,
    /// Fencing token for every result from this slice. The trailing 8 bytes
    /// carry a monotonic sequence repeated by `Lease::attempt_sequence`.
    pub attempt: Id,
    /// Contiguous units in run order; never empty.
    pub units: Vec<Unit>,
    /// Monotonic deadline. The lease is not current at or after it.
    pub expires: Instant,
}

impl Lease {
    /// The lease length, constant until a renewal.
    pub const fn ttl(&self) -> Duration {
        LEASE_TTL
    }

    /// Whether a result for these units may still be accepted at `now`.
    pub fn current(&self, now: Instant) -> bool {
        now < self.expires
    }

    /// Monotonic sequence of this attempt token.
    pub fn attempt_sequence(&self) -> u64 {
        attempt_sequence(self.attempt)
    }

    /// Ordinals of the slice, in run order.
    pub fn ordinals(&self) -> impl Iterator<Item = u32> + '_ {
        self.units.iter().map(|unit| unit.ordinal)
    }
}
