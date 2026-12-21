//! Evaluated world-space geometry of the open scene and exact queries over it.
//!
//! [`capture`] reads objects, cameras and evaluated triangle surfaces from the engine,
//! [`bvh`] answers distance, crossing, ray and containment questions about triangle soups,
//! [`author`] writes mesh objects into the document, [`select`] reads which frames and
//! objects a request names, [`ears`] cuts a polygon's outline into triangles and [`math`] is
//! the vector and matrix arithmetic they share.

pub mod author;
pub mod bvh;
pub mod capture;
pub mod ears;
pub mod math;
pub mod select;

pub use bvh::{PairHit, PointHit, RayHit, TriBvh};
pub use capture::{CameraView, ObjectInfo, SensorFit, Surface};
pub use math::{M4, V3};
