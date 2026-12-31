//! T24-deep: Baku Farm CAS sync, live/synthetic sim bundles, linked masters, corruption self-healing, P2P dedup, extensions, and parked sessions.
//!
//! 100% transport-implementation-agnostic black-box suite (zero internal Baku
//! crate dependencies; drives real `ba` and `ba-daemon` binaries only).
#![cfg(unix)]

mod farm_deep_common;

#[path = "t24_farm_cas_sim_deep/p01.rs"]
mod p01;
#[path = "t24_farm_cas_sim_deep/p02.rs"]
mod p02;
#[path = "t24_farm_cas_sim_deep/p03.rs"]
mod p03;
#[path = "t24_farm_cas_sim_deep/p04.rs"]
mod p04;
#[path = "t24_farm_cas_sim_deep/p05.rs"]
mod p05;
