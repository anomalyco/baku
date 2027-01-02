//! T26: Baku Farm Chaos Monkey — SIGKILL storms, SIGSTOP/SIGCONT split-brain, flapping churn, home/session crashes, and seeded multi-fault PBTs.
//!
//! 100% transport-implementation-agnostic black-box suite (zero internal Baku
//! crate dependencies; drives real `ba` and `ba-daemon` binaries only).
#![cfg(unix)]

mod farm_deep_common;

#[path = "t26_farm_chaos_monkey/p01.rs"]
mod p01;
#[path = "t26_farm_chaos_monkey/p02.rs"]
mod p02;
#[path = "t26_farm_chaos_monkey/p03.rs"]
mod p03;
#[path = "t26_farm_chaos_monkey/p04.rs"]
mod p04;
#[path = "t26_farm_chaos_monkey/p05.rs"]
mod p05;
#[path = "t26_farm_chaos_monkey/p06.rs"]
mod p06;
