//! T22-deep: Baku Farm topology, pairing, auth, multi-home isolation, ephemeral lifecycle, and restart/resume hardening.
//!
//! 100% transport-implementation-agnostic black-box suite (zero internal Baku
//! crate dependencies; drives real `ba` and `ba-daemon` binaries only).
#![cfg(unix)]

mod farm_deep_common;

#[path = "t22_farm_topology_deep/p01.rs"]
mod p01;
#[path = "t22_farm_topology_deep/p02.rs"]
mod p02;
#[path = "t22_farm_topology_deep/p03.rs"]
mod p03;
#[path = "t22_farm_topology_deep/p04.rs"]
mod p04;
#[path = "t22_farm_topology_deep/p05.rs"]
mod p05;
