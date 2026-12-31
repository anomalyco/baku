//! T23-deep: Baku Farm scheduling, frame selection, multi-job concurrency, cancellation, and capability routing hardening.
//!
//! 100% transport-implementation-agnostic black-box suite (zero internal Baku
//! crate dependencies; drives real `ba` and `ba-daemon` binaries only).
#![cfg(unix)]

mod farm_deep_common;

#[path = "t23_farm_scheduling_deep/p01.rs"]
mod p01;
#[path = "t23_farm_scheduling_deep/p02.rs"]
mod p02;
#[path = "t23_farm_scheduling_deep/p03.rs"]
mod p03;
#[path = "t23_farm_scheduling_deep/p04.rs"]
mod p04;
#[path = "t23_farm_scheduling_deep/p05.rs"]
mod p05;
