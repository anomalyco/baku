//! Independent, zero-Baku-dependency filesystem and geometry oracles:
//! PNG/JPEG, OpenEXR, Blender 5.0+ `.blend` (raw, zstd, gzip), `.glb` (glTF 2.0),
//! `.fbx` (via `ufbx`), `.obj`, `.stl`, `BAMESH01`, `TriMesh` topology/volume/
//! watertightness checks, `.wav` (via `hound`), and `.mp4` (ISO BMFF box parser).

use crate::locks::{fnv1a64, fnv1a64_update};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::Path;

// ---------------------------------------------------------------------------
// Hashing & magic helpers
// ---------------------------------------------------------------------------

pub fn file_blake3(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

pub fn file_sha256(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let digest = Sha256::digest(&bytes);
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push_str(&format!("{b:02x}"));
    }
    Ok(s)
}

#[must_use]
pub fn has_magic(path: &Path, magic: &[u8]) -> bool {
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut buf = vec![0u8; magic.len()];
    f.read_exact(&mut buf).is_ok() && buf == magic
}

// ---------------------------------------------------------------------------
// PNG / JPEG image oracle
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ImageStats {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub mean_rgb: [f64; 3],
    pub mean_alpha: f64,
    pub min_rgb: [u8; 3],
    pub max_rgb: [u8; 3],
    pub mean_luma: f64,
    pub luma_stddev: f64,
    pub non_black_frac: f64,
    pub non_transparent_frac: f64,
    pub distinct_colors: usize,
}

impl ImageStats {
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let idx = ((y * self.width + x) * 4) as usize;
        [
            self.rgba[idx],
            self.rgba[idx + 1],
            self.rgba[idx + 2],
            self.rgba[idx + 3],
        ]
    }

    /// Mean `[R, G, B, A]` over `[x0..x1, y0..y1]` (clamped to image bounds).
    #[must_use]
    pub fn roi_mean(&self, x0: u32, y0: u32, x1: u32, y1: u32) -> [f64; 4] {
        let x1 = x1.min(self.width);
        let y1 = y1.min(self.height);
        let mut sum = [0.0f64; 4];
        let mut n = 0u64;
        for y in y0..y1 {
            for x in x0..x1 {
                let p = self.pixel(x, y);
                for c in 0..4 {
                    sum[c] += f64::from(p[c]);
                }
                n += 1;
            }
        }
        if n == 0 {
            return [0.0; 4];
        }
        let inv = 1.0 / (n as f64);
        [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv]
    }
}

pub fn read_image(path: &Path) -> Result<ImageStats> {
    let img = image::open(path)
        .with_context(|| format!("decode image {}", path.display()))?
        .to_rgba8();
    let (width, height) = img.dimensions();
    let rgba = img.into_raw();
    let count = (width as usize) * (height as usize);
    ensure!(count > 0, "empty image {}", path.display());

    let mut sum = [0.0f64; 4];
    let mut min_rgb = [255u8; 3];
    let mut max_rgb = [0u8; 3];
    let mut luma_sum = 0.0f64;
    let mut luma_sq = 0.0f64;
    let mut non_black = 0usize;
    let mut non_trans = 0usize;
    let mut colors = HashSet::new();

    for px in rgba.as_chunks::<4>().0 {
        let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
        sum[0] += f64::from(r);
        sum[1] += f64::from(g);
        sum[2] += f64::from(b);
        sum[3] += f64::from(a);
        min_rgb[0] = min_rgb[0].min(r);
        min_rgb[1] = min_rgb[1].min(g);
        min_rgb[2] = min_rgb[2].min(b);
        max_rgb[0] = max_rgb[0].max(r);
        max_rgb[1] = max_rgb[1].max(g);
        max_rgb[2] = max_rgb[2].max(b);
        let l = 0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b);
        luma_sum += l;
        luma_sq += l * l;
        if r > 2 || g > 2 || b > 2 {
            non_black += 1;
        }
        if a > 0 {
            non_trans += 1;
        }
        if colors.len() < 65_536 {
            colors.insert(u32::from_le_bytes([r, g, b, a]));
        }
    }
    let n = count as f64;
    let mean_luma = luma_sum / n;
    let var = (luma_sq / n - mean_luma * mean_luma).max(0.0);
    Ok(ImageStats {
        width,
        height,
        rgba,
        mean_rgb: [sum[0] / n, sum[1] / n, sum[2] / n],
        mean_alpha: sum[3] / n,
        min_rgb,
        max_rgb,
        mean_luma,
        luma_stddev: var.sqrt(),
        non_black_frac: (non_black as f64) / n,
        non_transparent_frac: (non_trans as f64) / n,
        distinct_colors: colors.len(),
    })
}

#[derive(Clone, Copy, Debug)]
pub struct ImageDiff {
    pub mae: f64,
    pub rmse: f64,
    pub max_err: u8,
    pub changed_frac: f64,
}

pub fn image_diff(a: &ImageStats, b: &ImageStats) -> Result<ImageDiff> {
    ensure!(
        a.width == b.width && a.height == b.height,
        "image size mismatch: {}x{} vs {}x{}",
        a.width,
        a.height,
        b.width,
        b.height
    );
    let mut abs_sum = 0.0f64;
    let mut sq_sum = 0.0f64;
    let mut max_err = 0u8;
    let mut changed = 0usize;
    let px_count = (a.width as usize) * (a.height as usize);
    for (pa, pb) in a.rgba.as_chunks::<4>().0.iter().zip(b.rgba.as_chunks::<4>().0) {
        let mut px_diff = false;
        for c in 0..4 {
            let d = pa[c].abs_diff(pb[c]);
            if d > 0 {
                px_diff = true;
            }
            max_err = max_err.max(d);
            let df = f64::from(d);
            abs_sum += df;
            sq_sum += df * df;
        }
        if px_diff {
            changed += 1;
        }
    }
    let chans = (px_count * 4) as f64;
    Ok(ImageDiff {
        mae: abs_sum / chans,
        rmse: (sq_sum / chans).sqrt(),
        max_err,
        changed_frac: (changed as f64) / (px_count as f64),
    })
}

pub fn write_solid_png(path: &Path, width: u32, height: u32, rgba: [u8; 4]) -> Result<()> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    let img = image::RgbaImage::from_pixel(width, height, image::Rgba(rgba));
    img.save(path)
        .with_context(|| format!("write PNG {}", path.display()))
}

pub fn write_checker_png(
    path: &Path,
    width: u32,
    height: u32,
    cell: u32,
    a: [u8; 4],
    b: [u8; 4],
) -> Result<()> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    let cell = cell.max(1);
    let img = image::RgbaImage::from_fn(width, height, |x, y| {
        if ((x / cell) + (y / cell)).is_multiple_of(2) {
            image::Rgba(a)
        } else {
            image::Rgba(b)
        }
    });
    img.save(path)
        .with_context(|| format!("write checker PNG {}", path.display()))
}

// ---------------------------------------------------------------------------
// OpenEXR oracle
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ExrChannelStats {
    pub min: f32,
    pub max: f32,
    pub mean: f64,
    pub nan_count: usize,
    pub inf_count: usize,
    pub nonzero_count: usize,
    pub samples: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct ExrInfo {
    pub width: usize,
    pub height: usize,
    pub layer_count: usize,
    /// Map of `<layer>.<channel>` (or `<channel>` when layer is unnamed) to stats.
    pub channels: BTreeMap<String, ExrChannelStats>,
}

pub fn read_exr(path: &Path) -> Result<ExrInfo> {
    use exr::prelude::*;
    let img = read_all_flat_layers_from_file(path)
        .with_context(|| format!("read EXR {}", path.display()))?;
    ensure!(!img.layer_data.is_empty(), "EXR has no layers: {}", path.display());
    let first_size = img.layer_data[0].size;
    let mut channels = BTreeMap::new();
    for layer in &img.layer_data {
        let prefix = layer
            .attributes
            .layer_name
            .as_ref()
            .map(|t| t.to_string())
            .filter(|s| !s.is_empty());
        for ch in &layer.channel_data.list {
            let cname = match &prefix {
                Some(p) => format!("{p}.{}", ch.name),
                None => ch.name.to_string(),
            };
            let samples: Vec<f32> = match &ch.sample_data {
                FlatSamples::F16(v) => v.iter().map(|x| x.to_f32()).collect(),
                FlatSamples::F32(v) => v.clone(),
                FlatSamples::U32(v) => v.iter().map(|&x| x as f32).collect(),
            };
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            let mut sum = 0.0f64;
            let mut finite = 0usize;
            let mut nan_count = 0usize;
            let mut inf_count = 0usize;
            let mut nonzero_count = 0usize;
            for &s in &samples {
                if s.is_nan() {
                    nan_count += 1;
                } else if s.is_infinite() {
                    inf_count += 1;
                } else {
                    min = min.min(s);
                    max = max.max(s);
                    sum += f64::from(s);
                    finite += 1;
                    if s != 0.0 {
                        nonzero_count += 1;
                    }
                }
            }
            let mean = if finite > 0 { sum / (finite as f64) } else { 0.0 };
            channels.insert(
                cname,
                ExrChannelStats {
                    min,
                    max,
                    mean,
                    nan_count,
                    inf_count,
                    nonzero_count,
                    samples,
                },
            );
        }
    }
    Ok(ExrInfo {
        width: first_size.x(),
        height: first_size.y(),
        layer_count: img.layer_data.len(),
        channels,
    })
}

// ---------------------------------------------------------------------------
// Blender 5.0+ `.blend` oracle (raw, zstd, gzip)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct BlendInfo {
    pub compressed: &'static str,
    pub raw_len: usize,
    pub version: u16,
    pub pointer_size: usize,
    pub block_count: usize,
    pub block_codes: BTreeMap<String, usize>,
    pub has_dna1: bool,
    pub has_endb: bool,
    pub has_basim001_trailer: bool,
}

pub fn read_blend(path: &Path) -> Result<BlendInfo> {
    let file_bytes = fs::read(path).with_context(|| format!("read blend {}", path.display()))?;
    let has_basim001_trailer = file_bytes.ends_with(b"BASIM001");
    let (compressed, raw) = if file_bytes.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
        let mut dec = ruzstd::decoding::StreamingDecoder::new(&file_bytes[..])
            .context("init zstd decoder for .blend")?;
        let mut out = Vec::new();
        dec.read_to_end(&mut out).context("decompress zstd .blend")?;
        ("zstd", out)
    } else if file_bytes.starts_with(&[0x1f, 0x8b]) {
        let mut dec = flate2::read::GzDecoder::new(&file_bytes[..]);
        let mut out = Vec::new();
        dec.read_to_end(&mut out).context("decompress gzip .blend")?;
        ("gzip", out)
    } else {
        ("none", file_bytes)
    };

    ensure!(raw.len() >= 17, "truncated .blend header ({} bytes)", raw.len());
    ensure!(&raw[..7] == b"BLENDER", "invalid .blend magic");
    ensure!(
        &raw[7..13] == b"17-01v",
        "expected Blender 5.0+ 17-byte header (BLENDER17-01v####), got {:?}",
        String::from_utf8_lossy(&raw[..17])
    );
    let ver_str = std::str::from_utf8(&raw[13..17]).context("non-UTF-8 .blend version")?;
    let version: u16 = ver_str.parse().context("invalid .blend version digits")?;
    ensure!(version >= 500, "expected Blender >= 5.0, got {version}");

    let mut pos = 17usize;
    let mut block_count = 0usize;
    let mut block_codes: BTreeMap<String, usize> = BTreeMap::new();
    let mut has_dna1 = false;
    let mut has_endb = false;
    while pos < raw.len() {
        ensure!(pos + 32 <= raw.len(), "truncated LargeBHead8 at offset {pos}");
        let code_bytes = &raw[pos..pos + 4];
        let sdna = i32::from_le_bytes(raw[pos + 4..pos + 8].try_into()?);
        let len = i64::from_le_bytes(raw[pos + 16..pos + 24].try_into()?);
        let count = i64::from_le_bytes(raw[pos + 24..pos + 32].try_into()?);
        ensure!(sdna >= 0 && len >= 0 && count >= 0, "negative block field at {pos}");
        let len = usize::try_from(len)?;
        let end = (pos + 32).checked_add(len).context("block len overflow")?;
        ensure!(end <= raw.len(), "truncated block payload at {pos} (need {end}, have {})", raw.len());
        let code = String::from_utf8_lossy(code_bytes)
            .trim_end_matches('\0')
            .to_owned();
        if code_bytes == b"DNA1" {
            has_dna1 = true;
        }
        *block_codes.entry(code).or_insert(0) += 1;
        block_count += 1;
        pos = end;
        if code_bytes == b"ENDB" {
            has_endb = true;
            break;
        }
    }
    ensure!(has_endb, ".blend missing ENDB terminator: {}", path.display());
    Ok(BlendInfo {
        compressed,
        raw_len: raw.len(),
        version,
        pointer_size: 8,
        block_count,
        block_codes,
        has_dna1,
        has_endb,
        has_basim001_trailer,
    })
}

// ---------------------------------------------------------------------------
// Triangle mesh geometry oracle
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct TriMesh {
    pub positions: Vec<[f64; 3]>,
    pub normals: Vec<[f64; 3]>,
    pub indices: Vec<[u32; 3]>,
}

impl TriMesh {
    #[must_use]
    pub fn all_finite(&self) -> bool {
        self.positions
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite()))
            && self.normals.iter().all(|n| n.iter().all(|v| v.is_finite()))
    }

    #[must_use]
    pub fn bounds(&self) -> Option<([f64; 3], [f64; 3])> {
        let first = *self.positions.first()?;
        let mut mn = first;
        let mut mx = first;
        for p in &self.positions[1..] {
            for i in 0..3 {
                mn[i] = mn[i].min(p[i]);
                mx[i] = mx[i].max(p[i]);
            }
        }
        Some((mn, mx))
    }

    /// Signed volume via divergence theorem (positive for outward CCW winding).
    #[must_use]
    pub fn signed_volume(&self) -> f64 {
        let mut sum = 0.0f64;
        for &[i0, i1, i2] in &self.indices {
            let a = self.positions[i0 as usize];
            let b = self.positions[i1 as usize];
            let c = self.positions[i2 as usize];
            let cx = b[1] * c[2] - b[2] * c[1];
            let cy = b[2] * c[0] - b[0] * c[2];
            let cz = b[0] * c[1] - b[1] * c[0];
            sum += a[0] * cx + a[1] * cy + a[2] * cz;
        }
        sum / 6.0
    }

    #[must_use]
    pub fn surface_area(&self) -> f64 {
        let mut sum = 0.0f64;
        for &[i0, i1, i2] in &self.indices {
            let a = self.positions[i0 as usize];
            let b = self.positions[i1 as usize];
            let c = self.positions[i2 as usize];
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cx = u[1] * v[2] - u[2] * v[1];
            let cy = u[2] * v[0] - u[0] * v[2];
            let cz = u[0] * v[1] - u[1] * v[0];
            sum += 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
        }
        sum
    }

    /// Weld coincident vertices (quantized to `eps`, e.g. `1e-5`) before
    /// checking watertightness on formats like GLB/STL that split UV/normal seams.
    #[must_use]
    pub fn welded(&self, eps: f64) -> Self {
        let inv = 1.0 / eps.max(1e-12);
        let mut map: HashMap<[i64; 3], u32> = HashMap::new();
        let mut positions = Vec::new();
        let mut remap = Vec::with_capacity(self.positions.len());
        for &p in &self.positions {
            let key = [
                (p[0] * inv).round() as i64,
                (p[1] * inv).round() as i64,
                (p[2] * inv).round() as i64,
            ];
            let idx = *map.entry(key).or_insert_with(|| {
                let id = positions.len() as u32;
                positions.push(p);
                id
            });
            remap.push(idx);
        }
        let mut indices = Vec::with_capacity(self.indices.len());
        for &[a, b, c] in &self.indices {
            let (ra, rb, rc) = (remap[a as usize], remap[b as usize], remap[c as usize]);
            if ra != rb && rb != rc && rc != ra {
                indices.push([ra, rb, rc]);
            }
        }
        Self {
            positions,
            normals: Vec::new(),
            indices,
        }
    }

    /// Return `(boundary_edges, non_manifold_edges, inconsistent_directed_edges)`.
    #[must_use]
    pub fn edge_stats(&self) -> (usize, usize, usize) {
        let mut undirected: HashMap<(u32, u32), usize> = HashMap::new();
        let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
        for &[a, b, c] in &self.indices {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *undirected.entry(key).or_insert(0) += 1;
                *directed.entry((u, v)).or_insert(0) += 1;
            }
        }
        let boundary = undirected.values().filter(|&&n| n == 1).count();
        let non_manifold = undirected.values().filter(|&&n| n > 2).count();
        let bad_dir = directed.values().filter(|&&n| n > 1).count();
        (boundary, non_manifold, bad_dir)
    }

    /// `true` when non-empty and every undirected edge is shared by exactly 2
    /// oppositely-oriented triangles.
    #[must_use]
    pub fn is_watertight_closed(&self) -> bool {
        if self.indices.is_empty() {
            return false;
        }
        let (b, nm, bd) = self.edge_stats();
        b == 0 && nm == 0 && bd == 0
    }

    /// `true` when every stored normal has length within `tol` of 1.0.
    #[must_use]
    pub fn unit_normals_ok(&self, tol: f64) -> bool {
        self.normals.iter().all(|n| {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            len.is_finite() && (len - 1.0).abs() <= tol
        })
    }
}

// ---------------------------------------------------------------------------
// GLB (glTF 2.0 binary) oracle
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct GlbInfo {
    pub version: u32,
    pub total_len: u32,
    pub json: Value,
    pub bin: Vec<u8>,
}

impl GlbInfo {
    #[must_use]
    pub fn node_names(&self) -> Vec<String> {
        self.json
            .get("nodes")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|n| n.get("name").and_then(Value::as_str).map(str::to_owned))
            .collect()
    }

    #[must_use]
    pub fn material_names(&self) -> Vec<String> {
        self.json
            .get("materials")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|m| m.get("name").and_then(Value::as_str).map(str::to_owned))
            .collect()
    }

    #[must_use]
    pub fn animation_count(&self) -> usize {
        self.json
            .get("animations")
            .and_then(Value::as_array)
            .map_or(0, Vec::len)
    }

    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.json
            .get("meshes")
            .and_then(Value::as_array)
            .map_or(0, Vec::len)
    }

    fn accessor_slice(&self, idx: usize) -> Result<(&Value, &[u8], usize, usize)> {
        let acc = self
            .json
            .get("accessors")
            .and_then(Value::as_array)
            .and_then(|a| a.get(idx))
            .with_context(|| format!("missing accessor {idx}"))?;
        let bv_idx = acc
            .get("bufferView")
            .and_then(Value::as_u64)
            .context("accessor missing bufferView")? as usize;
        let bv = self
            .json
            .get("bufferViews")
            .and_then(Value::as_array)
            .and_then(|a| a.get(bv_idx))
            .with_context(|| format!("missing bufferView {bv_idx}"))?;
        let bv_off = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
        let bv_len = bv
            .get("byteLength")
            .and_then(Value::as_u64)
            .context("bufferView missing byteLength")? as usize;
        let acc_off = acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
        let stride = bv.get("byteStride").and_then(Value::as_u64).unwrap_or(0) as usize;
        let count = acc
            .get("count")
            .and_then(Value::as_u64)
            .context("accessor missing count")? as usize;
        let start = bv_off + acc_off;
        let end = bv_off + bv_len;
        ensure!(end <= self.bin.len() && start <= end, "GLB bufferView out of bounds");
        Ok((acc, &self.bin[start..end], stride, count))
    }

    /// Read a `VEC3` `FLOAT` accessor.
    pub fn read_vec3_f32(&self, accessor_idx: usize) -> Result<Vec<[f64; 3]>> {
        let (acc, data, stride, count) = self.accessor_slice(accessor_idx)?;
        ensure!(
            acc.get("componentType").and_then(Value::as_u64) == Some(5126),
            "expected FLOAT (5126) accessor"
        );
        let step = if stride == 0 { 12 } else { stride };
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let off = i * step;
            ensure!(off + 12 <= data.len(), "GLB VEC3 accessor truncated");
            let x = f32::from_le_bytes(data[off..off + 4].try_into()?);
            let y = f32::from_le_bytes(data[off + 4..off + 8].try_into()?);
            let z = f32::from_le_bytes(data[off + 8..off + 12].try_into()?);
            out.push([f64::from(x), f64::from(y), f64::from(z)]);
        }
        Ok(out)
    }

    /// Read a scalar index accessor (u8/u16/u32).
    pub fn read_indices(&self, accessor_idx: usize) -> Result<Vec<u32>> {
        let (acc, data, stride, count) = self.accessor_slice(accessor_idx)?;
        let ct = acc
            .get("componentType")
            .and_then(Value::as_u64)
            .context("missing componentType")?;
        let mut out = Vec::with_capacity(count);
        match ct {
            5121 => {
                let step = if stride == 0 { 1 } else { stride };
                for i in 0..count {
                    out.push(u32::from(*data.get(i * step).context("truncated u8 idx")?));
                }
            }
            5123 => {
                let step = if stride == 0 { 2 } else { stride };
                for i in 0..count {
                    let off = i * step;
                    ensure!(off + 2 <= data.len(), "truncated u16 idx");
                    out.push(u32::from(u16::from_le_bytes(data[off..off + 2].try_into()?)));
                }
            }
            5125 => {
                let step = if stride == 0 { 4 } else { stride };
                for i in 0..count {
                    let off = i * step;
                    ensure!(off + 4 <= data.len(), "truncated u32 idx");
                    out.push(u32::from_le_bytes(data[off..off + 4].try_into()?));
                }
            }
            other => bail!("unsupported GLB index componentType {other}"),
        }
        Ok(out)
    }

    /// Extract combined [`TriMesh`] for `meshes[mesh_idx]` (in mesh-local glTF space).
    pub fn extract_mesh(&self, mesh_idx: usize) -> Result<TriMesh> {
        let mesh = self
            .json
            .get("meshes")
            .and_then(Value::as_array)
            .and_then(|a| a.get(mesh_idx))
            .with_context(|| format!("missing GLB mesh {mesh_idx}"))?;
        let prims = mesh
            .get("primitives")
            .and_then(Value::as_array)
            .context("mesh missing primitives")?;
        let mut out = TriMesh::default();
        for prim in prims {
            let mode = prim.get("mode").and_then(Value::as_u64).unwrap_or(4);
            if mode != 4 {
                continue;
            }
            let pos_idx = prim
                .pointer("/attributes/POSITION")
                .and_then(Value::as_u64)
                .context("primitive missing POSITION")? as usize;
            let base = out.positions.len() as u32;
            let pos = self.read_vec3_f32(pos_idx)?;
            let plen = pos.len() as u32;
            out.positions.extend(pos);
            if let Some(n_idx) = prim.pointer("/attributes/NORMAL").and_then(Value::as_u64) {
                out.normals.extend(self.read_vec3_f32(n_idx as usize)?);
            }
            let idxs = if let Some(ii) = prim.get("indices").and_then(Value::as_u64) {
                self.read_indices(ii as usize)?
            } else {
                (0..plen).collect()
            };
            for tri in idxs.as_chunks::<3>().0 {
                ensure!(
                    tri[0] < plen && tri[1] < plen && tri[2] < plen,
                    "GLB index out of range"
                );
                out.indices.push([base + tri[0], base + tri[1], base + tri[2]]);
            }
        }
        Ok(out)
    }
}

pub fn read_glb(path: &Path) -> Result<GlbInfo> {
    let bytes = fs::read(path).with_context(|| format!("read GLB {}", path.display()))?;
    ensure!(bytes.len() >= 12, "truncated GLB header");
    ensure!(&bytes[..4] == b"glTF", "invalid GLB magic");
    let version = u32::from_le_bytes(bytes[4..8].try_into()?);
    let total_len = u32::from_le_bytes(bytes[8..12].try_into()?);
    ensure!(version == 2, "expected GLB v2, got {version}");
    ensure!(
        total_len as usize == bytes.len(),
        "GLB length mismatch: header={total_len}, file={}",
        bytes.len()
    );
    let mut pos = 12usize;
    let mut json_val: Option<Value> = None;
    let mut bin = Vec::new();
    while pos < bytes.len() {
        ensure!(pos + 8 <= bytes.len(), "truncated GLB chunk header");
        let clen = u32::from_le_bytes(bytes[pos..pos + 4].try_into()?) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let start = pos + 8;
        let end = start.checked_add(clen).context("GLB chunk overflow")?;
        ensure!(end <= bytes.len(), "truncated GLB chunk");
        if ctype == b"JSON" {
            json_val = Some(serde_json::from_slice(&bytes[start..end]).context("GLB JSON chunk")?);
        } else if ctype == b"BIN\0" {
            bin = bytes[start..end].to_vec();
        }
        pos = end;
    }
    Ok(GlbInfo {
        version,
        total_len,
        json: json_val.context("GLB missing JSON chunk")?,
        bin,
    })
}

// ---------------------------------------------------------------------------
// FBX oracle (via independent `ufbx` crate)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct FbxInfo {
    pub node_names: Vec<String>,
    pub material_names: Vec<String>,
    pub mesh_count: usize,
    pub total_vertices: usize,
    pub total_faces: usize,
    pub total_triangles: usize,
    pub bone_count: usize,
    pub anim_stack_count: usize,
    pub all_finite: bool,
    pub bounds: Option<([f64; 3], [f64; 3])>,
}

pub fn read_fbx(path: &Path) -> Result<FbxInfo> {
    let bytes = fs::read(path).with_context(|| format!("read FBX {}", path.display()))?;
    let opts = ufbx::LoadOpts {
        index_error_handling: ufbx::IndexErrorHandling::AbortLoading,
        ..Default::default()
    };
    let scene = ufbx::load_memory(&bytes, opts)
        .map_err(|e| anyhow::anyhow!("ufbx failed on {}: {e:?}", path.display()))?;
    let node_names = scene
        .nodes
        .iter()
        .filter(|n| !n.is_root)
        .map(|n| n.element.name.to_string())
        .collect();
    let material_names = scene
        .materials
        .iter()
        .map(|m| m.element.name.to_string())
        .collect();
    let mut total_vertices = 0usize;
    let mut total_faces = 0usize;
    let mut total_triangles = 0usize;
    let mut all_finite = true;
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    let mut any_v = false;
    for mesh in &scene.meshes {
        total_vertices += mesh.num_vertices;
        total_faces += mesh.num_faces;
        total_triangles += mesh.num_triangles;
        for v in &mesh.vertices {
            if v.x.is_finite() && v.y.is_finite() && v.z.is_finite() {
                any_v = true;
                mn[0] = mn[0].min(v.x);
                mn[1] = mn[1].min(v.y);
                mn[2] = mn[2].min(v.z);
                mx[0] = mx[0].max(v.x);
                mx[1] = mx[1].max(v.y);
                mx[2] = mx[2].max(v.z);
            } else {
                all_finite = false;
            }
        }
    }
    Ok(FbxInfo {
        node_names,
        material_names,
        mesh_count: scene.meshes.len(),
        total_vertices,
        total_faces,
        total_triangles,
        bone_count: scene.bones.len(),
        anim_stack_count: scene.anim_stacks.len(),
        all_finite,
        bounds: any_v.then_some((mn, mx)),
    })
}

// ---------------------------------------------------------------------------
// OBJ & STL lightweight parsers
// ---------------------------------------------------------------------------

pub fn read_obj(path: &Path) -> Result<TriMesh> {
    let text = fs::read_to_string(path).with_context(|| format!("read OBJ {}", path.display()))?;
    let mut mesh = TriMesh::default();
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("v ") {
            let nums: Vec<f64> = rest
                .split_whitespace()
                .take(3)
                .map(str::parse)
                .collect::<std::result::Result<_, _>>()?;
            ensure!(nums.len() == 3, "bad OBJ vertex: {t}");
            mesh.positions.push([nums[0], nums[1], nums[2]]);
        } else if let Some(rest) = t.strip_prefix("vn ") {
            let nums: Vec<f64> = rest
                .split_whitespace()
                .take(3)
                .map(str::parse)
                .collect::<std::result::Result<_, _>>()?;
            ensure!(nums.len() == 3, "bad OBJ normal: {t}");
            mesh.normals.push([nums[0], nums[1], nums[2]]);
        } else if let Some(rest) = t.strip_prefix("f ") {
            let mut face = Vec::new();
            for tok in rest.split_whitespace() {
                let raw = tok.split('/').next().unwrap_or("");
                let idx: i64 = raw.parse().with_context(|| format!("bad OBJ face idx: {tok}"))?;
                let resolved = if idx > 0 {
                    (idx - 1) as usize
                } else {
                    (mesh.positions.len() as i64 + idx) as usize
                };
                ensure!(resolved < mesh.positions.len(), "OBJ face idx out of bounds");
                face.push(resolved as u32);
            }
            for i in 1..face.len().saturating_sub(1) {
                mesh.indices.push([face[0], face[i], face[i + 1]]);
            }
        }
    }
    Ok(mesh)
}

pub fn read_stl(path: &Path) -> Result<TriMesh> {
    let bytes = fs::read(path).with_context(|| format!("read STL {}", path.display()))?;
    // Check binary STL exact size first (even if header starts with "solid").
    if bytes.len() >= 84 {
        let tri_count = u32::from_le_bytes(bytes[80..84].try_into()?) as usize;
        if 84 + tri_count * 50 == bytes.len() {
            let mut mesh = TriMesh::default();
            for i in 0..tri_count {
                let off = 84 + i * 50;
                let base = mesh.positions.len() as u32;
                for v in 0..3 {
                    let vo = off + 12 + v * 12;
                    let x = f32::from_le_bytes(bytes[vo..vo + 4].try_into()?);
                    let y = f32::from_le_bytes(bytes[vo + 4..vo + 8].try_into()?);
                    let z = f32::from_le_bytes(bytes[vo + 8..vo + 12].try_into()?);
                    mesh.positions.push([f64::from(x), f64::from(y), f64::from(z)]);
                }
                mesh.indices.push([base, base + 1, base + 2]);
            }
            return Ok(mesh);
        }
    }
    let text = std::str::from_utf8(&bytes).context("invalid ASCII STL")?;
    let mut mesh = TriMesh::default();
    let mut cur = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.trim().strip_prefix("vertex ") {
            let nums: Vec<f64> = rest
                .split_whitespace()
                .take(3)
                .map(str::parse)
                .collect::<std::result::Result<_, _>>()?;
            ensure!(nums.len() == 3, "bad ASCII STL vertex");
            cur.push([nums[0], nums[1], nums[2]]);
            if cur.len() == 3 {
                let base = mesh.positions.len() as u32;
                mesh.positions.append(&mut cur);
                mesh.indices.push([base, base + 1, base + 2]);
            }
        }
    }
    Ok(mesh)
}

// ---------------------------------------------------------------------------
// BAMESH01 binary mesh buffer (44-byte LE header + FNV-1a checksum)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct BaMesh {
    pub verts: Vec<f32>,
    pub face_verts: Vec<i32>,
    pub face_sizes: Vec<i32>,
}

pub fn write_bamesh(path: &Path, verts: &[f32], face_verts: &[i32], face_sizes: &[i32]) -> Result<()> {
    ensure!(verts.len().is_multiple_of(3), "verts len must be multiple of 3");
    let mut hdr = Vec::with_capacity(36);
    hdr.extend_from_slice(b"BAMESH01");
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&((verts.len() / 3) as u64).to_le_bytes());
    hdr.extend_from_slice(&(face_sizes.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(face_verts.len() as u64).to_le_bytes());
    let mut payload = Vec::with_capacity(verts.len() * 4 + face_verts.len() * 4 + face_sizes.len() * 4);
    for &v in verts {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    for &i in face_verts {
        payload.extend_from_slice(&i.to_le_bytes());
    }
    for &s in face_sizes {
        payload.extend_from_slice(&s.to_le_bytes());
    }
    let csum = fnv1a64_update(fnv1a64(&hdr), &payload);
    let mut out = Vec::with_capacity(44 + payload.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&csum.to_le_bytes());
    out.extend_from_slice(&payload);
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(path, out)?;
    Ok(())
}

pub fn read_bamesh(path: &Path) -> Result<BaMesh> {
    let b = fs::read(path).with_context(|| format!("read BAMESH01 {}", path.display()))?;
    ensure!(b.len() >= 44 && &b[..8] == b"BAMESH01", "invalid BAMESH01 header");
    let ver = u32::from_le_bytes(b[8..12].try_into()?);
    ensure!(ver == 1, "unsupported BAMESH01 version {ver}");
    let vc = u64::from_le_bytes(b[12..20].try_into()?) as usize;
    let fc = u64::from_le_bytes(b[20..28].try_into()?) as usize;
    let fvc = u64::from_le_bytes(b[28..36].try_into()?) as usize;
    let want_csum = u64::from_le_bytes(b[36..44].try_into()?);
    let expected = 44usize
        .checked_add(vc.checked_mul(12).context("overflow")?)
        .and_then(|n| n.checked_add(fvc.checked_mul(4)?))
        .and_then(|n| n.checked_add(fc.checked_mul(4)?))
        .context("BAMESH01 size overflow")?;
    ensure!(b.len() == expected, "BAMESH01 length {} != {expected}", b.len());
    let got_csum = fnv1a64_update(fnv1a64(&b[..36]), &b[44..]);
    ensure!(got_csum == want_csum, "BAMESH01 checksum mismatch");
    let mut off = 44;
    let mut verts = Vec::with_capacity(vc * 3);
    for _ in 0..vc * 3 {
        verts.push(f32::from_le_bytes(b[off..off + 4].try_into()?));
        off += 4;
    }
    let mut face_verts = Vec::with_capacity(fvc);
    for _ in 0..fvc {
        face_verts.push(i32::from_le_bytes(b[off..off + 4].try_into()?));
        off += 4;
    }
    let mut face_sizes = Vec::with_capacity(fc);
    for _ in 0..fc {
        face_sizes.push(i32::from_le_bytes(b[off..off + 4].try_into()?));
        off += 4;
    }
    Ok(BaMesh {
        verts,
        face_verts,
        face_sizes,
    })
}

// ---------------------------------------------------------------------------
// WAV oracle (via `hound`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct WavInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub frames: usize,
    pub duration_secs: f64,
    pub peak: f64,
    pub rms: f64,
    pub nan_count: usize,
}

pub fn write_sine_wav(
    path: &Path,
    freq_hz: f64,
    sample_rate: u32,
    channels: u16,
    duration_secs: f64,
    amplitude: f64,
) -> Result<()> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    let spec = hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    let total_frames = (duration_secs * f64::from(sample_rate)).round() as usize;
    let amp = amplitude.clamp(0.0, 0.99) * f64::from(i16::MAX);
    for i in 0..total_frames {
        let t = (i as f64) / f64::from(sample_rate);
        let s = ((2.0 * std::f64::consts::PI * freq_hz * t).sin() * amp).round() as i16;
        for _ in 0..channels {
            writer.write_sample(s)?;
        }
    }
    writer.finalize()?;
    Ok(())
}

pub fn read_wav(path: &Path) -> Result<WavInfo> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("read WAV {}", path.display()))?;
    let spec = reader.spec();
    let mut count = 0usize;
    let mut peak = 0.0f64;
    let mut sq = 0.0f64;
    let mut nan_count = 0usize;
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for s in reader.samples::<f32>() {
                let v = f64::from(s?);
                if !v.is_finite() {
                    nan_count += 1;
                } else {
                    peak = peak.max(v.abs());
                    sq += v * v;
                }
                count += 1;
            }
        }
        hound::SampleFormat::Int => {
            let denom = (1u64 << (spec.bits_per_sample.saturating_sub(1))) as f64;
            for s in reader.samples::<i32>() {
                let v = f64::from(s?) / denom;
                peak = peak.max(v.abs());
                sq += v * v;
                count += 1;
            }
        }
    }
    let ch = usize::from(spec.channels.max(1));
    let frames = count / ch;
    let rms = if count > 0 {
        (sq / (count as f64)).sqrt()
    } else {
        0.0
    };
    Ok(WavInfo {
        sample_rate: spec.sample_rate,
        channels: spec.channels,
        bits_per_sample: spec.bits_per_sample,
        frames,
        duration_secs: (frames as f64) / f64::from(spec.sample_rate.max(1)),
        peak,
        rms,
        nan_count,
    })
}

// ---------------------------------------------------------------------------
// MP4 / ISO BMFF pure-Rust container oracle (no ffprobe required)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct Mp4Track {
    /// Handler fourcc: `"vide"`, `"soun"`, etc.
    pub handler: String,
    /// First sample-entry codec fourcc: `"avc1"`, `"mp4a"`, etc.
    pub codec: String,
    pub timescale: u32,
    pub duration_ticks: u64,
    pub duration_secs: f64,
    pub sample_count: u32,
    pub width: u32,
    pub height: u32,
    pub audio_channels: u16,
    pub audio_sample_rate: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Mp4Info {
    pub file_len: u64,
    pub major_brand: String,
    pub has_ftyp: bool,
    pub has_moov: bool,
    pub has_mdat: bool,
    pub mdat_bytes: u64,
    pub moov_before_mdat: bool,
    pub duration_secs: f64,
    pub tracks: Vec<Mp4Track>,
}

impl Mp4Info {
    #[must_use]
    pub fn video_track(&self) -> Option<&Mp4Track> {
        self.tracks.iter().find(|t| t.handler == "vide")
    }

    #[must_use]
    pub fn audio_track(&self) -> Option<&Mp4Track> {
        self.tracks.iter().find(|t| t.handler == "soun")
    }
}

type Mp4Box<'a> = ([u8; 4], usize, &'a [u8]);

fn iter_boxes(data: &[u8]) -> Result<Vec<Mp4Box<'_>>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size32 = u32::from_be_bytes(data[pos..pos + 4].try_into()?) as u64;
        let kind: [u8; 4] = data[pos + 4..pos + 8].try_into()?;
        let (hdr, total) = if size32 == 1 {
            ensure!(pos + 16 <= data.len(), "truncated MP4 largesize box");
            (16usize, u64::from_be_bytes(data[pos + 8..pos + 16].try_into()?))
        } else if size32 == 0 {
            (8usize, (data.len() - pos) as u64)
        } else {
            (8usize, size32)
        };
        ensure!(total >= hdr as u64, "invalid MP4 box size {total}");
        let end = pos
            .checked_add(usize::try_from(total)?)
            .context("MP4 box overflow")?;
        ensure!(end <= data.len(), "truncated MP4 box {:?} ({end} > {})", String::from_utf8_lossy(&kind), data.len());
        out.push((kind, pos, &data[pos + hdr..end]));
        pos = end;
    }
    Ok(out)
}

fn parse_trak(body: &[u8], file_len: u64) -> Result<Mp4Track> {
    let mut tr = Mp4Track::default();
    for (k, _, b) in iter_boxes(body)? {
        if &k == b"tkhd" && b.len() >= 84 {
            let ver = b[0];
            let wh_off = if ver == 1 { 88 } else { 76 };
            if b.len() >= wh_off + 8 {
                tr.width = u32::from_be_bytes(b[wh_off..wh_off + 4].try_into()?) >> 16;
                tr.height = u32::from_be_bytes(b[wh_off + 4..wh_off + 8].try_into()?) >> 16;
            }
        } else if &k == b"mdia" {
            for (mk, _, mb) in iter_boxes(b)? {
                match &mk {
                    b"mdhd" if mb.len() >= 20 => {
                        if mb[0] == 1 && mb.len() >= 32 {
                            tr.timescale = u32::from_be_bytes(mb[20..24].try_into()?);
                            tr.duration_ticks = u64::from_be_bytes(mb[24..32].try_into()?);
                        } else {
                            tr.timescale = u32::from_be_bytes(mb[12..16].try_into()?);
                            tr.duration_ticks =
                                u64::from(u32::from_be_bytes(mb[16..20].try_into()?));
                        }
                    }
                    b"hdlr" if mb.len() >= 12 => {
                        tr.handler = String::from_utf8_lossy(&mb[8..12]).into_owned();
                    }
                    b"minf" => {
                        for (nk, _, nb) in iter_boxes(mb)? {
                            if &nk == b"stbl" {
                                parse_stbl(nb, &mut tr, file_len)?;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if tr.timescale > 0 {
        tr.duration_secs = (tr.duration_ticks as f64) / f64::from(tr.timescale);
    }
    Ok(tr)
}

fn parse_stbl(body: &[u8], tr: &mut Mp4Track, file_len: u64) -> Result<()> {
    for (k, _, b) in iter_boxes(body)? {
        match &k {
            b"stsd" if b.len() >= 16 => {
                let entries = u32::from_be_bytes(b[4..8].try_into()?);
                if entries >= 1 {
                    let entry = &b[8..];
                    if entry.len() >= 8 {
                        tr.codec = String::from_utf8_lossy(&entry[4..8]).into_owned();
                        if tr.handler == "vide" && entry.len() >= 36 {
                            let w = u16::from_be_bytes(entry[32..34].try_into()?);
                            let h = u16::from_be_bytes(entry[34..36].try_into()?);
                            if w > 0 && h > 0 {
                                tr.width = u32::from(w);
                                tr.height = u32::from(h);
                            }
                        } else if tr.handler == "soun" && entry.len() >= 36 {
                            tr.audio_channels = u16::from_be_bytes(entry[24..26].try_into()?);
                            tr.audio_sample_rate =
                                u32::from_be_bytes(entry[32..36].try_into()?) >> 16;
                        }
                    }
                }
            }
            b"stsz" if b.len() >= 12 => {
                tr.sample_count = u32::from_be_bytes(b[8..12].try_into()?);
            }
            b"stco" if b.len() >= 8 => {
                let n = u32::from_be_bytes(b[4..8].try_into()?) as usize;
                ensure!(b.len() >= 8 + n * 4, "truncated stco");
                for i in 0..n {
                    let off = u64::from(u32::from_be_bytes(
                        b[8 + i * 4..12 + i * 4].try_into()?,
                    ));
                    ensure!(off < file_len, "stco offset {off} >= file_len {file_len}");
                }
            }
            b"co64" if b.len() >= 8 => {
                let n = u32::from_be_bytes(b[4..8].try_into()?) as usize;
                ensure!(b.len() >= 8 + n * 8, "truncated co64");
                for i in 0..n {
                    let off = u64::from_be_bytes(b[8 + i * 8..16 + i * 8].try_into()?);
                    ensure!(off < file_len, "co64 offset {off} >= file_len {file_len}");
                }
            }
            _ => {}
        }
    }
    Ok(())
}

pub fn read_mp4(path: &Path) -> Result<Mp4Info> {
    let bytes = fs::read(path).with_context(|| format!("read MP4 {}", path.display()))?;
    let file_len = bytes.len() as u64;
    let mut info = Mp4Info {
        file_len,
        ..Default::default()
    };
    let mut moov_pos = None;
    let mut mdat_pos = None;
    for (k, pos, b) in iter_boxes(&bytes)? {
        match &k {
            b"ftyp" => {
                info.has_ftyp = true;
                if b.len() >= 4 {
                    info.major_brand = String::from_utf8_lossy(&b[..4]).into_owned();
                }
            }
            b"mdat" => {
                info.has_mdat = true;
                info.mdat_bytes += b.len() as u64;
                mdat_pos.get_or_insert(pos);
            }
            b"moov" => {
                info.has_moov = true;
                moov_pos.get_or_insert(pos);
                for (mk, _, mb) in iter_boxes(b)? {
                    if &mk == b"mvhd" && mb.len() >= 20 {
                        let (ts, dur) = if mb[0] == 1 && mb.len() >= 32 {
                            (
                                u32::from_be_bytes(mb[20..24].try_into()?),
                                u64::from_be_bytes(mb[24..32].try_into()?),
                            )
                        } else {
                            (
                                u32::from_be_bytes(mb[12..16].try_into()?),
                                u64::from(u32::from_be_bytes(mb[16..20].try_into()?)),
                            )
                        };
                        if ts > 0 {
                            info.duration_secs = (dur as f64) / f64::from(ts);
                        }
                    } else if &mk == b"trak" {
                        info.tracks.push(parse_trak(mb, file_len)?);
                    }
                }
            }
            _ => {}
        }
    }
    info.moov_before_mdat = matches!((moov_pos, mdat_pos), (Some(a), Some(b)) if a < b);
    ensure!(info.has_ftyp && info.has_moov && info.has_mdat, "incomplete MP4 container: {info:?}");
    Ok(info)
}
