//! Native, headless evaluation of Blender animation and rig channels.
#![forbid(unsafe_code)]
pub mod action;
pub mod armature;
mod bendy;
pub mod binding;
pub mod constraints;
mod dense;
pub mod driver;
pub mod fcurve;
pub mod ik;
mod planar;
pub mod pose;
pub mod rig;
pub mod shape;
pub mod video_frame;
