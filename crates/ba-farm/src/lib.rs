//! Paired render brokers. This crate has no Blender linkage.

// Feature-only dependencies: transport libraries use both facades.
use {log as _, tracing as _};

pub mod broker;
pub mod bsg;
mod capabilities;
pub mod channels;
pub mod cloud_broker;
pub mod cycles;
pub mod diagnostic;
pub mod endpoint;
pub mod ext;
pub mod health;
pub mod home;
pub mod invite;
pub mod journal;
pub mod leases;
mod link;
pub mod locality;
pub mod manifest;
pub mod mesh;
pub mod outbox;
pub mod png;
pub mod sandbox;
pub mod scheduler;
mod slices;
#[cfg(feature = "test-hooks")]
pub use slices::{ProjectedSimBundle, test_project_sim_bundle};
pub mod store;
mod swarm;
mod transfer;
pub use transfer::MAX_SCENE;
pub mod trust;
pub mod watch;
pub mod wire;
pub mod worker;

pub use ba_protocol::farm::{Device, Product, Recipe, Unit};
pub use iroh;
pub use locality::Locality;
use sha2::{Digest, Sha256};
pub use tokio_util::sync::CancellationToken;

pub type Id = [u8; 16];
pub type Hash = [u8; 32];

pub fn random<const N: usize>() -> [u8; N] {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).expect("OS entropy");
    bytes
}

pub fn sha256(data: &[u8]) -> Hash {
    Sha256::digest(data).into()
}
