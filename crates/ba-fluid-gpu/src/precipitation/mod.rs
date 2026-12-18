//! Analytic precipitation with GPU impacts on optional capillary receivers.
//! The field has no FLIP session, voxel grid or particle history.
mod cache;
mod config;
mod gpu;
mod params;
pub use cache::{RAIN_MANIFEST, RainSequence};
pub use config::{Canopy, RainCamera, RainConfig, RainOptics, RainPreset, presets_json};
pub use gpu::{PrecipitationField, RainTiming};

/// A shutter interval in metres, directly shared with WGSL and the disk cache.
/// The fourth lanes are diameter, relative glint and kind (rain, ice, crown, mist).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Streak {
    pub head: [f32; 4],
    pub tail: [f32; 4],
    pub motion: [f32; 4],
}

/// Only the camera stream and the requested receiver snapshots leave the GPU.
#[derive(Clone, Debug, PartialEq)]
pub struct RainFrame {
    pub frame: u32,
    pub streaks: Vec<Streak>,
    pub water: Vec<[f32; 4]>,
    pub film: Vec<[f32; 4]>,
}
