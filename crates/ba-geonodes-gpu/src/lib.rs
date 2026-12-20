//! SoA mesh evaluation. Polygon connectivity is planned on the host; numeric
//! streams stay on the selected backend until explicitly downloaded.
#![forbid(unsafe_code)]
mod animation;
pub use animation::AnimatedRig;
mod backend;
mod det;
pub mod geonodes;
mod mesh;
pub mod modifiers;
mod noise;
pub use anyhow::{Result, anyhow, bail, ensure};
pub use backend::*;
pub use geonodes::*;
pub use glam::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
pub use mesh::*;
pub use modifiers::*;
