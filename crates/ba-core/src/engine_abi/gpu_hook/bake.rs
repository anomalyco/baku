//! Pure-Blood GPU texture-bake façade over the engine GPU hook.

use anyhow::{Result, ensure};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    thread,
};

use super::wire::{Reader, Writer};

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

    fn tag(self) -> u32 {
        self as u32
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

    fn tag(self) -> u32 {
        self as u32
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
        let mut writer = Writer::new_with_header();
        push_settings(&mut writer, self);
        let out = super::invoke(super::GPU_BAKE_VALIDATE, &writer.into_vec())?;
        ensure!(out.is_empty(), "unexpected payload from GPU_BAKE_VALIDATE");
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

impl Bake {
    fn index(&self, x: u32, y: u32) -> Option<usize> {
        let n = self.settings.resolution;
        if x >= n || y >= n {
            return None;
        }
        let p = self.seeds[(x + y * n) as usize].checked_sub(1)?;
        let (x, y) = (p % n, p / n);
        let tile = self.lookup[(x / 8 + y / 8 * n.div_ceil(8)) as usize];
        Some((tile * 64 + (y % 8) * 8 + x % 8) as usize)
    }

    fn read(&self, map: usize, pixel: usize) -> [f32; 3] {
        let at = pixel * self.settings.maps.len() + map;
        if self.settings.format == Format::Png8 {
            let bytes = self.data[at].to_le_bytes();
            return std::array::from_fn(|i| f32::from(bytes[i]) / 255.);
        }
        let offset = at * 3;
        std::array::from_fn(|i| f32::from_bits(self.data[offset + i]))
    }

    pub fn pixel(&self, map: Map, x: u32, y: u32) -> Option<[f32; 3]> {
        let i = self.settings.maps.iter().position(|m| *m == map)?;
        Some(self.read(i, self.index(x, y)?))
    }

    fn encode(&self, map: usize, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let n = self.settings.resolution;
        let rgb = |x: u32, y: u32| self.index(x, y).map_or([0.; 3], |p| self.read(map, p));
        if self.settings.format == Format::Exr32 {
            exr::prelude::write_rgb_file(path, n as usize, n as usize, |x, y| {
                let [r, g, b] = rgb(x as u32, y as u32);
                (r, g, b)
            })?;
            return Ok(());
        }
        let wide = self.settings.format == Format::Png16;
        let mut bytes = Vec::with_capacity((n as usize) * (n as usize) * if wide { 6 } else { 3 });
        for y in 0..n {
            for x in 0..n {
                if wide {
                    for v in rgb(x, y) {
                        // image's Rgb16 encoder expects native-endian samples and
                        // converts them to PNG big-endian order itself.
                        let sample = ((v * 65535.0).round() as u16).to_ne_bytes();
                        bytes.extend_from_slice(&sample);
                    }
                } else {
                    let packed = self
                        .index(x, y)
                        .map_or(0, |p| self.data[p * self.settings.maps.len() + map]);
                    bytes.extend_from_slice(&packed.to_le_bytes()[..3]);
                }
            }
        }
        let mut writer = BufWriter::new(File::create(path)?);
        let encoder =
            PngEncoder::new_with_quality(&mut writer, CompressionType::Fast, FilterType::Adaptive);
        let color = if wide {
            ExtendedColorType::Rgb16
        } else {
            ExtendedColorType::Rgb8
        };
        encoder.write_image(&bytes, n, n, color)?;
        writer.flush()?;
        Ok(())
    }

    /// Callers that publish sets transactionally should supply staged paths.
    pub fn write(&self, paths: &[PathBuf]) -> Result<()> {
        ensure!(
            paths.len() == self.settings.maps.len(),
            "provide one output per map"
        );
        thread::scope(|scope| -> Result<()> {
            let threads: Vec<_> = paths
                .iter()
                .enumerate()
                .map(|(i, path)| scope.spawn(move || self.encode(i, path)))
                .collect();
            for t in threads {
                t.join().map_err(|_| anyhow::anyhow!("encoder panic"))??;
            }
            Ok(())
        })
    }
}

fn push_corner(writer: &mut Writer, corner: &Corner) {
    writer.push_f32x3(corner.position);
    writer.push_f32x3(corner.normal);
    writer.push_f32x2(corner.uv);
    writer.push_f32x3(corner.color);
}

fn push_triangles(writer: &mut Writer, triangles: &[Triangle]) {
    writer.push_u64(u64::try_from(triangles.len()).expect("triangle count fits u64"));
    for triangle in triangles {
        for corner in &triangle.corners {
            push_corner(writer, corner);
        }
        writer.push_u32(triangle.material);
    }
}

fn push_optional_triangles(writer: &mut Writer, triangles: Option<&[Triangle]>) {
    match triangles {
        Some(triangles) => {
            writer.push_bool(true);
            push_triangles(writer, triangles);
        }
        None => writer.push_bool(false),
    }
}

fn push_settings(writer: &mut Writer, settings: &Settings) {
    writer.push_u32(settings.resolution);
    writer.push_u64(u64::try_from(settings.maps.len()).expect("map count fits u64"));
    for map in &settings.maps {
        writer.push_u32(map.tag());
    }
    writer.push_u32(settings.format.tag());
    writer.push_u8(u8::from(settings.directx));
    writer.push_u32(settings.aa);
    writer.push_u32(settings.ao_samples);
    writer.push_f32(settings.ao_distance);
    writer.push_f32(settings.cage_extrusion);
    writer.push_f32(settings.max_ray_distance);
    writer.push_u32(settings.margin_px);
}

fn decode_bake(out: &[u8], settings: &Settings) -> Result<Bake> {
    let mut reader = Reader::new_with_header(out)?;
    let adapter = reader.read_str()?;
    let covered = reader.read_u32()?;
    let build_ms = reader.read_f64()?;
    let gpu_ms = reader.read_opt_f64()?;
    let padding_ms = reader.read_opt_f64()?;
    let readback_ms = reader.read_f64()?;
    let seeds = reader.read_u32_vec()?;
    let lookup = reader.read_u32_vec()?;
    let data = reader.read_u32_vec()?;
    reader.finish()?;
    Ok(Bake {
        metrics: Metrics {
            adapter,
            covered,
            build_ms,
            gpu_ms,
            padding_ms,
            readback_ms,
        },
        settings: settings.clone(),
        seeds,
        lookup,
        data,
    })
}

/// No high mesh means self-baking: skip projection but keep visibility rays.
pub fn bake(
    low: &[Triangle],
    high: Option<&[Triangle]>,
    cage: Option<&[Triangle]>,
    settings: &Settings,
) -> Result<Bake> {
    let mut writer = Writer::new_with_header();
    push_settings(&mut writer, settings);
    push_triangles(&mut writer, low);
    push_optional_triangles(&mut writer, high);
    push_optional_triangles(&mut writer, cage);
    let out = super::invoke(super::GPU_BAKE_RUN, &writer.into_vec())?;
    decode_bake(&out, settings)
}

pub fn release_idle() {
    super::release_idle();
}
