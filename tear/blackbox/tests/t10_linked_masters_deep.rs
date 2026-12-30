//! T10 deep: linked libraries, asset masters, nested links, overrides, reload, and parking.
#![cfg(unix)]

#[path = "common_g2/mod.rs"]
mod common;

#[path = "t10_linked_masters_deep/s01_link_datablocks.rs"]
mod s01_link_datablocks;
#[path = "t10_linked_masters_deep/s02_multi_instance_sharing.rs"]
mod s02_multi_instance_sharing;
#[path = "t10_linked_masters_deep/s03_nested_chains.rs"]
mod s03_nested_chains;
#[path = "t10_linked_masters_deep/s04_overrides_mutation_recovery.rs"]
mod s04_overrides_mutation_recovery;
#[path = "t10_linked_masters_deep/s05_checkpoint_park_wake.rs"]
mod s05_checkpoint_park_wake;
