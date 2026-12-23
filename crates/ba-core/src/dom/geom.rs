//! Exact queries over world-space triangle soups, independent of the document they came
//! from. [`bvh`] answers distance, crossing, ray and containment questions and [`math`] is
//! the vector and matrix arithmetic it shares with its callers. The daemon's command
//! module and the CLI's in-process host both measure with this one kernel.

pub mod bvh;
pub mod math;
pub mod solid;

pub use bvh::{PairHit, PointHit, RayHit, TriBvh};
pub use math::{M4, V3};
