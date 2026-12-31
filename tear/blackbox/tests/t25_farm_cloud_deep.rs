//! T25-deep: Baku Farm cloud broker fallback, spend caps/ledger, keep-warm reuse, HTTP fault injection, and SSRF/security hardening.
//!
//! 100% transport-implementation-agnostic black-box suite (zero internal Baku
//! crate dependencies; drives real `ba` and `ba-daemon` binaries only).
#![cfg(unix)]

mod farm_deep_common;

#[path = "t25_farm_cloud_deep/p01.rs"]
mod p01;
#[path = "t25_farm_cloud_deep/p02.rs"]
mod p02;
#[path = "t25_farm_cloud_deep/p03.rs"]
mod p03;
#[path = "t25_farm_cloud_deep/p04.rs"]
mod p04;
#[path = "t25_farm_cloud_deep/p05.rs"]
mod p05;
