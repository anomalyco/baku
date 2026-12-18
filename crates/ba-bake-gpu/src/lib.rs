//! Single-atlas texture baking. All positions and unit normals are in the low
//! object's coordinates. UVs have a bottom-left origin; images are top down.
mod geometry;
mod gpu;
pub use gpu::release_idle;
mod output;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default)]
pub struct Corner {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 3],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Triangle {
    pub corners: [Corner; 3],
    pub material: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u32)]
pub enum Map {
    Normal,
    ObjectNormal,
    Ao,
    BentNormal,
    Curvature,
    Thickness,
    Height,
    MaterialId,
    VertexColor,
}

impl Map {
    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::ObjectNormal => "object_normal",
            Self::Ao => "ao",
            Self::BentNormal => "bent_normal",
            Self::Curvature => "curvature",
            Self::Thickness => "thickness",
            Self::Height => "height",
            Self::MaterialId => "material_id",
            Self::VertexColor => "vertex_color",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Png8,
    Png16,
    Exr32,
}
impl Format {
    pub fn extension(self) -> &'static str {
        if self == Self::Exr32 { "exr" } else { "png" }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    pub resolution: u32,
    pub maps: Vec<Map>,
    pub format: Format,
    pub directx: bool,
    pub aa: u32,
    pub ao_samples: u32,
    pub ao_distance: f32,
    pub cage_extrusion: f32,
    pub max_ray_distance: f32,
    pub margin_px: u32,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            resolution: 1024,
            maps: vec![Map::Normal],
            format: Format::Png8,
            directx: false,
            aa: 1,
            ao_samples: 16,
            ao_distance: 1.,
            cage_extrusion: 0.1,
            max_ray_distance: 0.1,
            margin_px: 16,
        }
    }
}
impl Settings {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=4096).contains(&self.resolution),
            "resolution must be 1..4096"
        );
        ensure!(
            !self.maps.is_empty()
                && self
                    .maps
                    .iter()
                    .enumerate()
                    .all(|(i, m)| !self.maps[..i].contains(m)),
            "choose one or more distinct maps"
        );
        ensure!(matches!(self.aa, 1 | 2 | 4), "aa must be 1, 2 or 4");
        ensure!(
            (1..=64).contains(&self.ao_samples),
            "ao_samples must be 1..64"
        );
        ensure!(self.margin_px <= 64, "margin_px must be 0..64");
        ensure!(
            self.ao_distance.is_finite()
                && self.ao_distance > 0.
                && self.max_ray_distance.is_finite()
                && self.max_ray_distance > 0.
                && self.cage_extrusion.is_finite()
                && self.cage_extrusion >= 0.,
            "expected finite positive distances and non-negative cage_extrusion"
        );
        Ok(())
    }
}

#[derive(Debug, Serialize, Default)]
pub struct Metrics {
    pub adapter: String,
    pub covered: u32,
    pub build_ms: f64,
    /// GPU timestamps for raster + tracing, excluding padding and copies.
    pub gpu_ms: Option<f64>,
    pub padding_ms: Option<f64>,
    /// Host mapping and copy after submission completes.
    pub readback_ms: f64,
}
#[derive(Debug)]
pub struct Bake {
    pub metrics: Metrics,
    settings: Settings,
    seeds: Vec<u32>,
    lookup: Vec<u32>,
    data: Vec<u32>,
}

/// No high mesh means self-baking: skip projection but keep visibility rays.
pub fn bake(
    low: &[Triangle],
    high: Option<&[Triangle]>,
    cage: Option<&[Triangle]>,
    settings: &Settings,
) -> Result<Bake> {
    settings.validate()?;
    let start = Instant::now();
    let scene = geometry::prepare(low, high, cage, settings)?;
    gpu::run(scene, settings, start.elapsed().as_secs_f64() * 1000.)
}
