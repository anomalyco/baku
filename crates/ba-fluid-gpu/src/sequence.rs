//! Layered fluid sequences, shared by the standalone CLI and Blender.
//!
//! `sequence.json` is a sealed v9 index, published last. Liquid frames keep
//! the `.bfluid` layout; spray is indexed as a separate point-only `.bfluid`
//! stream (one 48-byte record per live droplet), or embedded inside the liquid
//! payload in `no_mesh` mode. Volumes are OpenVDB.
//! The regular grids use implicit topology rather than repeating every triangle,
//! UV position and normal. `.ba_mseq` = `TF01`, `WT01` or `SW01`, frame, width and height
//! (u32 LE), then four zlib-compressed, row-major f32 LE planes in one stream:
//! thickness, U/V flux, wet mask; or depth, X/Y momentum, bed elevation. The
//! index carries the world transform and physical settings. Playback uses the
//! same CPU tessellation as live extraction, with no GPU or solver initialization.

use crate::codec;
use crate::export::{self, BfluidFrame};
use crate::mesher::{
    BALLISTIC_SPHERE_TRIANGLES, BALLISTIC_SPHERE_VERTICES, BallisticSphere, FluidMesh,
    append_ballistic_spheres,
    infer_trailing_sphere_transform, split_trailing_ballistic_spheres,
};
use crate::session::FluidSession;
use crate::shallow_water::ShallowWaterConfig;
use crate::thin_film::ThinFilmConfig;
use crate::wetting::{self, Chart};
use crate::{CacheCompression, DomainTransform, FluidError, FluidResult, SolverMode};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use tempfile::NamedTempFile;
use zlib_rs::{Inflate, InflateFlush, Status};

pub const MANIFEST: &str = "sequence.json";
// V9 distinguishes cell momenta (SC02) from staggered face discharges (SC01).
const VERSION: u32 = 9;
const DROP_FIELDS: [&str; 3] = ["film_radius", "fog_radius", "wall_limit"];
pub const SCALAR_MAGIC: [u8; 4] = *b"BSAT";
pub const SCALAR_VERSION_V1: u32 = 1;
pub const SCALAR_VERSION_V2: u32 = 2;
pub const SCALAR_V1_HEADER_LEN: usize = 20;
pub const SCALAR_V2_HEADER_PREFIX_LEN: usize = 24;
pub const SCALAR_V2_CHECKSUM_LEN: usize = 32;
pub const SCALAR_V2_HEADER_LEN: usize = SCALAR_V2_HEADER_PREFIX_LEN + SCALAR_V2_CHECKSUM_LEN;
const MAX_SCALAR_COLUMNS: usize = 32;

const SCALAR_TAG_ALL_ZERO: u8 = 0;
const SCALAR_TAG_CONST_F32: u8 = 1;
const SCALAR_TAG_F32_SHUF_ZSTD: u8 = 2;
const SCALAR_TAG_SCALED_F16_SHUF_ZSTD: u8 = 3;

/// Local playback semi-axes for a filtered spray, film or bubble record.
/// Clamp stretch before computing width so a wall cannot shrink the
/// volume of an already filtered sphere (radius <= wall_limit).
pub fn droplet_axes(radius: f32, kind: f32, speed: f32, wall_limit: f32) -> [f32; 3] {
    let cap = wall_limit.max(0.);
    let radius = radius.min(cap);
    if kind != 0. || radius <= 0. {
        return [radius; 3];
    }
    let stretch = 1. + ((speed - 0.9).max(0.) * 0.8).min(3.5);
    let actual = stretch.min(cap / radius);
    let width = radius / actual.sqrt();
    [width, width, (radius * actual).min(cap)]
}

/// Liquid point attributes whose names are also part of the persisted
/// sidecar format. Aliases are accepted when reading existing takes.
const LIQUID_SCALARS: [&str; 16] = [
    "mix_color_r",
    "mix_color_g",
    "mix_color_b",
    "mix_absorption_r",
    "mix_absorption_g",
    "mix_absorption_b",
    "mix_roughness",
    "mix_ior",
    "mix_transmission",
    "mix_metallic",
    "mix_subsurface",
    "foam_density",
    "foam_edge",
    "foam_age",
    "foam",
    "edge_foam",
];

fn liquid_scalar_name(name: &str) -> Option<&'static str> {
    LIQUID_SCALARS
        .iter()
        .chain(&DROP_FIELDS)
        .copied()
        .find(|known| *known == name)
}

fn scalar_file(layer: Layer, frame: u32) -> String {
    if layer == Layer::Spray {
        return format!("spray_{frame:04}.scalars");
    }
    format!("frame_{frame:04}.scalars")
}

fn validate_scalar_columns(
    vertex_count: usize,
    scalars: &[(&'static str, Vec<f32>)],
) -> FluidResult<()> {
    if scalars.len() > MAX_SCALAR_COLUMNS {
        return Err(invalid("too many liquid scalar columns"));
    }
    let mut seen = BTreeMap::new();
    for (name, values) in scalars {
        if liquid_scalar_name(name).is_none() {
            return Err(invalid(format!("unknown liquid scalar '{name}'")));
        }
        if seen.insert(*name, ()).is_some() {
            return Err(invalid(format!("duplicate liquid scalar '{name}'")));
        }
        if values.len() != vertex_count {
            return Err(invalid(format!(
                "liquid scalar '{name}' has {} values for {vertex_count} vertices",
                values.len()
            )));
        }
        if !export::all_finite(values) {
            return Err(invalid(format!(
                "liquid scalar '{name}' contains a non-finite value"
            )));
        }
    }
    for (group, channels) in [
        ("mix_color", ["mix_color_r", "mix_color_g", "mix_color_b"]),
        (
            "mix_absorption",
            ["mix_absorption_r", "mix_absorption_g", "mix_absorption_b"],
        ),
    ] {
        let mut present = 0;
        for channel in channels {
            if scalars.iter().any(|(name, _)| *name == channel) {
                present += 1;
            }
        }
        if present != 0 && present != 3 {
            return Err(invalid(format!(
                "liquid scalar '{group}' needs r, g and b channels"
            )));
        }
    }
    Ok(())
}

/// Encode a scalar cache in the original v1 `BSAT` layout (raw little-endian
/// `f32` columns). Kept for compatibility with existing v1 takes.
pub fn encode_scalars_v1_bytes(
    frame: u32,
    vertex_count: usize,
    scalars: &[(&'static str, Vec<f32>)],
) -> FluidResult<Vec<u8>> {
    validate_scalar_columns(vertex_count, scalars)?;
    let vertices = u32::try_from(vertex_count)
        .map_err(|_| invalid("too many liquid vertices for scalar cache"))?;
    let columns =
        u32::try_from(scalars.len()).map_err(|_| invalid("too many liquid scalar columns"))?;
    let mut capacity = SCALAR_V1_HEADER_LEN;
    for (name, values) in scalars {
        let value_bytes = values
            .len()
            .checked_mul(4)
            .ok_or_else(|| invalid("liquid scalar value size overflow"))?;
        let column_bytes = 4usize
            .checked_add(name.len())
            .and_then(|n| n.checked_add(value_bytes))
            .ok_or_else(|| invalid("liquid scalar cache size overflow"))?;
        capacity = capacity
            .checked_add(column_bytes)
            .ok_or_else(|| invalid("liquid scalar cache size overflow"))?;
    }
    let mut out = codec::try_vec_with_capacity(capacity, "liquid scalar cache")?;
    out.extend_from_slice(&SCALAR_MAGIC);
    out.extend_from_slice(&SCALAR_VERSION_V1.to_le_bytes());
    out.extend_from_slice(&frame.to_le_bytes());
    out.extend_from_slice(&vertices.to_le_bytes());
    out.extend_from_slice(&columns.to_le_bytes());
    for (name, values) in scalars {
        let len =
            u32::try_from(name.len()).map_err(|_| invalid("liquid scalar name is too long"))?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        #[cfg(target_endian = "little")]
        out.extend_from_slice(bytemuck::cast_slice(values));
        #[cfg(target_endian = "big")]
        for &value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    debug_assert_eq!(out.len(), capacity);
    Ok(out)
}

struct ScalarColumnPlan {
    name: &'static str,
    tag: u8,
    param: f32,
    raw: Vec<u8>,
    chunked: bool,
    applied: Option<(usize, f32, Vec<u16>)>,
}

fn plan_scalar_columns(
    scalars: &[(&'static str, Vec<f32>)],
    compression: CacheCompression,
    collect_applied: bool,
) -> FluidResult<Vec<ScalarColumnPlan>> {
    let mut plans = codec::try_vec_with_capacity(scalars.len(), "liquid scalar columns")?;
    for (ci, (name, values)) in scalars.iter().enumerate() {
        let name: &'static str = name;
        let values = values.as_slice();
        let plan = if values.is_empty() || values.iter().all(|v| v.to_bits() == 0) {
            ScalarColumnPlan {
                name,
                tag: SCALAR_TAG_ALL_ZERO,
                param: 0.0,
                raw: Vec::new(),
                chunked: false,
                applied: None,
            }
        } else if values.iter().all(|v| v.to_bits() == values[0].to_bits()) {
            ScalarColumnPlan {
                name,
                tag: SCALAR_TAG_CONST_F32,
                param: values[0],
                raw: Vec::new(),
                chunked: false,
                applied: None,
            }
        } else {
            let scaled = if compression == CacheCompression::VisuallyLossless {
                let max_abs = values.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                if let Some(scale) = codec::scaled_f16_scale(max_abs) {
                    let toward_zero = DROP_FIELDS.contains(&name);
                    let mut bits = codec::try_vec_with_capacity(values.len(), "liquid scalar f16")?;
                    let mut all_ok = true;
                    for &v in values {
                        if let Some(b) = codec::quantize_scaled_f16(v, scale, toward_zero) {
                            bits.push(b);
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    all_ok.then_some((scale, bits))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((scale, bits)) = scaled {
                let raw = codec::encode_u16_xor_shuf(&bits);
                let applied = collect_applied.then_some((ci, scale, bits));
                ScalarColumnPlan {
                    name,
                    tag: SCALAR_TAG_SCALED_F16_SHUF_ZSTD,
                    param: scale,
                    raw,
                    chunked: true,
                    applied,
                }
            } else {
                ScalarColumnPlan {
                    name,
                    tag: SCALAR_TAG_F32_SHUF_ZSTD,
                    param: 0.0,
                    raw: codec::encode_f32_xor_shuf(values),
                    chunked: true,
                    applied: None,
                }
            }
        };
        plans.push(plan);
    }
    Ok(plans)
}

fn assemble_scalars_v2(
    frame: u32,
    vertex_count: usize,
    plans: &[ScalarColumnPlan],
) -> FluidResult<Vec<u8>> {
    let vertices = u32::try_from(vertex_count)
        .map_err(|_| invalid("too many liquid vertices for scalar cache"))?;
    let columns =
        u32::try_from(plans.len()).map_err(|_| invalid("too many liquid scalar columns"))?;
    let mut raws = codec::try_vec_with_capacity(plans.len(), "liquid scalar chunks")?;
    for plan in plans {
        if plan.chunked {
            raws.push(plan.raw.as_slice());
        }
    }
    let chunks = codec::encode_chunks_parallel(&raws);
    let mut total = SCALAR_V2_HEADER_LEN;
    let mut chunk_iter = chunks.iter();
    for plan in plans {
        let name_len = u32::try_from(plan.name.len())
            .map_err(|_| invalid("liquid scalar name is too long"))?;
        total = total
            .checked_add(4)
            .and_then(|n| n.checked_add(name_len as usize))
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| invalid("liquid scalar cache size overflow"))?;
        match plan.tag {
            SCALAR_TAG_ALL_ZERO => {}
            SCALAR_TAG_CONST_F32 | SCALAR_TAG_SCALED_F16_SHUF_ZSTD => {
                total = total
                    .checked_add(4)
                    .ok_or_else(|| invalid("liquid scalar cache size overflow"))?;
                if plan.tag == SCALAR_TAG_SCALED_F16_SHUF_ZSTD {
                    let (_, data) = chunk_iter
                        .next()
                        .ok_or_else(|| invalid("internal liquid scalar chunk count mismatch"))?;
                    total = total
                        .checked_add(1)
                        .and_then(|n| n.checked_add(8))
                        .and_then(|n| n.checked_add(data.len()))
                        .ok_or_else(|| invalid("liquid scalar cache size overflow"))?;
                }
            }
            SCALAR_TAG_F32_SHUF_ZSTD => {
                let (_, data) = chunk_iter
                    .next()
                    .ok_or_else(|| invalid("internal liquid scalar chunk count mismatch"))?;
                total = total
                    .checked_add(1)
                    .and_then(|n| n.checked_add(8))
                    .and_then(|n| n.checked_add(data.len()))
                    .ok_or_else(|| invalid("liquid scalar cache size overflow"))?;
            }
            other => return Err(invalid(format!("unknown liquid scalar tag {other}"))),
        }
    }
    let mut out = codec::try_vec_with_capacity(total, "liquid scalar cache")?;
    out.extend_from_slice(&SCALAR_MAGIC);
    out.extend_from_slice(&SCALAR_VERSION_V2.to_le_bytes());
    out.extend_from_slice(&frame.to_le_bytes());
    out.extend_from_slice(&vertices.to_le_bytes());
    out.extend_from_slice(&columns.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&[0u8; SCALAR_V2_CHECKSUM_LEN]);
    let mut chunk_iter = chunks.iter();
    for plan in plans {
        let name_len = u32::try_from(plan.name.len())
            .map_err(|_| invalid("liquid scalar name is too long"))?;
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(plan.name.as_bytes());
        out.push(plan.tag);
        match plan.tag {
            SCALAR_TAG_ALL_ZERO => {}
            SCALAR_TAG_CONST_F32 => out.extend_from_slice(&plan.param.to_le_bytes()),
            SCALAR_TAG_F32_SHUF_ZSTD => {
                let (codec_id, data) = chunk_iter
                    .next()
                    .ok_or_else(|| invalid("internal liquid scalar chunk count mismatch"))?;
                codec::write_encoded_chunk(&mut out, *codec_id, data);
            }
            SCALAR_TAG_SCALED_F16_SHUF_ZSTD => {
                out.extend_from_slice(&plan.param.to_le_bytes());
                let (codec_id, data) = chunk_iter
                    .next()
                    .ok_or_else(|| invalid("internal liquid scalar chunk count mismatch"))?;
                codec::write_encoded_chunk(&mut out, *codec_id, data);
            }
            other => return Err(invalid(format!("unknown liquid scalar tag {other}"))),
        }
    }
    debug_assert_eq!(out.len(), total);
    let checksum = codec::checksum_split(
        &out[..SCALAR_V2_HEADER_PREFIX_LEN],
        &out[SCALAR_V2_HEADER_LEN..],
    );
    out[SCALAR_V2_HEADER_PREFIX_LEN..SCALAR_V2_HEADER_LEN].copy_from_slice(&checksum);
    Ok(out)
}

/// Encode a scalar cache in the v2 `BSAT` layout using the requested
/// compression mode.
pub fn encode_scalars_v2_bytes(
    frame: u32,
    vertex_count: usize,
    scalars: &[(&'static str, Vec<f32>)],
    compression: CacheCompression,
) -> FluidResult<Vec<u8>> {
    validate_scalar_columns(vertex_count, scalars)?;
    let plans = plan_scalar_columns(scalars, compression, false)?;
    assemble_scalars_v2(frame, vertex_count, &plans)
}

/// Encode v2 `BSAT` and overwrite any scaled-`f16` quantized column in place
/// with the exact dequantized values so a live surface matches disk replay
/// bit-for-bit.
pub(crate) fn encode_scalars_v2_inplace(
    frame: u32,
    vertex_count: usize,
    scalars: &mut [(&'static str, Vec<f32>)],
    compression: CacheCompression,
) -> FluidResult<Vec<u8>> {
    validate_scalar_columns(vertex_count, scalars)?;
    let plans = plan_scalar_columns(scalars, compression, true)?;
    for plan in &plans {
        if let Some((index, scale, bits)) = &plan.applied {
            let values = &mut scalars[*index].1;
            for (i, &b) in bits.iter().enumerate() {
                values[i] = codec::dequantize_scaled_f16(b, *scale, "liquid scalar column", i)?;
            }
        }
    }
    assemble_scalars_v2(frame, vertex_count, &plans)
}

fn read_u32(bytes: &[u8], offset: &mut usize) -> FluidResult<u32> {
    let end = (*offset)
        .checked_add(4)
        .ok_or_else(|| invalid("liquid scalar offset overflow"))?;
    let slice = bytes
        .get(*offset..end)
        .ok_or_else(|| invalid("truncated liquid scalar cache"))?;
    *offset = end;
    Ok(u32::from_le_bytes(slice.try_into().unwrap()))
}

/// Read the common `BSAT` header, returning
/// `(version, frame, vertices, columns)`.
pub fn read_scalars_header(bytes: &[u8]) -> FluidResult<(u32, u32, usize, usize)> {
    if bytes.len() < SCALAR_V1_HEADER_LEN || &bytes[..4] != SCALAR_MAGIC.as_slice() {
        return Err(invalid("not a liquid scalar cache"));
    }
    let mut offset = 4;
    let version = read_u32(bytes, &mut offset)?;
    let stored_frame = read_u32(bytes, &mut offset)?;
    let vertices = read_u32(bytes, &mut offset)? as usize;
    let columns = read_u32(bytes, &mut offset)? as usize;
    match version {
        SCALAR_VERSION_V1 => {}
        SCALAR_VERSION_V2 => {
            if bytes.len() < SCALAR_V2_HEADER_LEN {
                return Err(invalid("truncated liquid scalar cache"));
            }
            let flags = read_u32(bytes, &mut offset)?;
            if flags != 0 {
                return Err(invalid(format!("unsupported liquid scalar flags {flags}")));
            }
        }
        other => {
            return Err(invalid(format!(
                "unsupported liquid scalar cache version {other}"
            )));
        }
    }
    if columns > MAX_SCALAR_COLUMNS {
        return Err(invalid("too many liquid scalar columns"));
    }
    Ok((version, stored_frame, vertices, columns))
}

fn read_scalar_column_name(
    bytes: &[u8],
    offset: &mut usize,
    seen: &mut BTreeMap<&'static str, ()>,
) -> FluidResult<&'static str> {
    let name_len = read_u32(bytes, offset)? as usize;
    let name_end = offset
        .checked_add(name_len)
        .ok_or_else(|| invalid("liquid scalar name length overflow"))?;
    let raw_name = bytes
        .get(*offset..name_end)
        .ok_or_else(|| invalid("truncated liquid scalar name"))?;
    *offset = name_end;
    let raw_name =
        std::str::from_utf8(raw_name).map_err(|_| invalid("liquid scalar name is not UTF-8"))?;
    let name = liquid_scalar_name(raw_name)
        .ok_or_else(|| invalid(format!("unknown liquid scalar '{raw_name}'")))?;
    if seen.insert(name, ()).is_some() {
        return Err(invalid(format!("duplicate liquid scalar '{name}'")));
    }
    Ok(name)
}

fn decode_scalars_v1(bytes: &[u8], vertices: usize, columns: usize) -> FluidResult<PointFields> {
    let mut offset = SCALAR_V1_HEADER_LEN;
    let mut scalars = codec::try_vec_with_capacity(columns, "liquid scalar columns")?;
    let mut seen = BTreeMap::new();
    for _ in 0..columns {
        let name = read_scalar_column_name(bytes, &mut offset, &mut seen)?;
        let value_bytes = vertices
            .checked_mul(4)
            .ok_or_else(|| invalid("liquid scalar value size overflow"))?;
        let value_end = offset
            .checked_add(value_bytes)
            .ok_or_else(|| invalid("liquid scalar value offset overflow"))?;
        let raw_values = bytes
            .get(offset..value_end)
            .ok_or_else(|| invalid("truncated liquid scalar values"))?;
        offset = value_end;
        let mut values = codec::try_vec_with_capacity(vertices, "liquid scalar values")?;
        for chunk in raw_values.as_chunks::<4>().0 {
            let value = f32::from_le_bytes(*chunk);
            if !value.is_finite() {
                return Err(invalid(format!(
                    "liquid scalar '{name}' contains a non-finite value"
                )));
            }
            values.push(value);
        }
        scalars.push((name, values));
    }
    if offset != bytes.len() {
        return Err(invalid("trailing bytes in liquid scalar cache"));
    }
    validate_scalar_columns(vertices, &scalars)?;
    Ok(scalars)
}

struct ParsedV2Column {
    name: &'static str,
    tag: u8,
    param: f32,
    chunk_idx: Option<usize>,
}

fn decode_scalars_v2(bytes: &[u8], vertices: usize, columns: usize) -> FluidResult<PointFields> {
    let checksum = codec::checksum_split(
        &bytes[..SCALAR_V2_HEADER_PREFIX_LEN],
        &bytes[SCALAR_V2_HEADER_LEN..],
    );
    if checksum.as_slice() != &bytes[SCALAR_V2_HEADER_PREFIX_LEN..SCALAR_V2_HEADER_LEN] {
        return Err(invalid("liquid scalar checksum mismatch"));
    }
    let mut offset = SCALAR_V2_HEADER_LEN;
    let mut seen = BTreeMap::new();
    let mut parsed = codec::try_vec_with_capacity(columns, "liquid scalar columns")?;
    let mut specs = codec::try_vec_with_capacity(columns, "liquid scalar chunks")?;
    for _ in 0..columns {
        let name = read_scalar_column_name(bytes, &mut offset, &mut seen)?;
        let tag = codec::read_u8(bytes, &mut offset, "liquid scalar column")?;
        let mut param = 0.0f32;
        let mut chunk_idx = None;
        match tag {
            SCALAR_TAG_ALL_ZERO => {}
            SCALAR_TAG_CONST_F32 => {
                let value = codec::read_f32_le(bytes, &mut offset, "liquid scalar column")?;
                if !value.is_finite() {
                    return Err(invalid(format!(
                        "liquid scalar '{name}' constant is not finite"
                    )));
                }
                param = value;
            }
            SCALAR_TAG_F32_SHUF_ZSTD => {
                let expected = vertices
                    .checked_mul(4)
                    .ok_or_else(|| invalid("liquid scalar value size overflow"))?;
                let (codec_id, stored) =
                    codec::read_chunk_slice(bytes, &mut offset, "liquid scalar chunk")?;
                chunk_idx = Some(specs.len());
                specs.push((codec_id, stored, expected, "liquid scalar chunk"));
            }
            SCALAR_TAG_SCALED_F16_SHUF_ZSTD => {
                let scale = codec::read_f32_le(bytes, &mut offset, "liquid scalar column")?;
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(invalid(format!(
                        "liquid scalar '{name}' has invalid f16 scale {scale}"
                    )));
                }
                let expected = vertices
                    .checked_mul(2)
                    .ok_or_else(|| invalid("liquid scalar value size overflow"))?;
                let (codec_id, stored) =
                    codec::read_chunk_slice(bytes, &mut offset, "liquid scalar chunk")?;
                chunk_idx = Some(specs.len());
                specs.push((codec_id, stored, expected, "liquid scalar chunk"));
                param = scale;
            }
            other => return Err(invalid(format!("unknown liquid scalar tag {other}"))),
        }
        parsed.push(ParsedV2Column {
            name,
            tag,
            param,
            chunk_idx,
        });
    }
    if offset != bytes.len() {
        return Err(invalid("trailing bytes in liquid scalar cache"));
    }
    let raws = codec::decode_chunks_parallel(&specs)?;
    let mut scalars = codec::try_vec_with_capacity(columns, "liquid scalar columns")?;
    for column in parsed {
        let values = match column.tag {
            SCALAR_TAG_ALL_ZERO => codec::try_vec_repeat(0.0f32, vertices, "liquid scalar values")?,
            SCALAR_TAG_CONST_F32 => {
                codec::try_vec_repeat(column.param, vertices, "liquid scalar values")?
            }
            SCALAR_TAG_F32_SHUF_ZSTD => {
                let idx = column
                    .chunk_idx
                    .ok_or_else(|| invalid("internal liquid scalar chunk index missing"))?;
                codec::decode_f32_xor_shuf(&raws[idx], vertices, "liquid scalar column")?
            }
            SCALAR_TAG_SCALED_F16_SHUF_ZSTD => {
                let idx = column
                    .chunk_idx
                    .ok_or_else(|| invalid("internal liquid scalar chunk index missing"))?;
                let bits =
                    codec::decode_u16_xor_shuf(&raws[idx], vertices, "liquid scalar column")?;
                let mut values = codec::try_vec_with_capacity(vertices, "liquid scalar values")?;
                for (i, b) in bits.into_iter().enumerate() {
                    values.push(codec::dequantize_scaled_f16(
                        b,
                        column.param,
                        "liquid scalar column",
                        i,
                    )?);
                }
                values
            }
            other => return Err(invalid(format!("unknown liquid scalar tag {other}"))),
        };
        scalars.push((column.name, values));
    }
    validate_scalar_columns(vertices, &scalars)?;
    Ok(scalars)
}

/// Decode a v1 or v2 `BSAT` scalar cache.
pub fn decode_scalars_bytes(
    bytes: &[u8],
    frame: u32,
    vertex_count: usize,
) -> FluidResult<PointFields> {
    let (version, stored_frame, vertices, columns) = read_scalars_header(bytes)?;
    if stored_frame != frame {
        return Err(invalid(format!(
            "wrong liquid scalar frame {stored_frame}, expected {frame}"
        )));
    }
    if vertices != vertex_count {
        return Err(invalid(format!(
            "liquid scalar cache has {vertices} vertices, mesh has {vertex_count}"
        )));
    }
    match version {
        SCALAR_VERSION_V1 => decode_scalars_v1(bytes, vertices, columns),
        SCALAR_VERSION_V2 => decode_scalars_v2(bytes, vertices, columns),
        other => Err(invalid(format!(
            "unsupported liquid scalar cache version {other}"
        ))),
    }
}

fn decode_scalars(
    bytes: &[u8],
    frame: u32,
    vertex_count: usize,
) -> FluidResult<Vec<(&'static str, Vec<f32>)>> {
    decode_scalars_bytes(bytes, frame, vertex_count)
}

pub type PointFields = Vec<(&'static str, Vec<f32>)>;

/// A playable surface, with the layer's scalar POINT attributes in vertex order.
#[derive(Debug, Default)]
pub struct Surface {
    pub mesh: FluidMesh,
    pub scalars: PointFields,
}

/// A liquid frame split into its Marching Cubes surface mesh and unexpanded
/// parametric ballistic spheres (for native `POINTCLOUD` rendering).
#[derive(Debug, Default)]
pub struct LiquidParts {
    /// Marching Cubes surface mesh and its per-vertex scalar columns.
    pub surface: Surface,
    /// Unexpanded world-space ballistic primary-water spheres.
    pub spheres: Vec<BallisticSphere>,
    /// Per-sphere scalar columns (each of length `spheres.len()`).
    pub sphere_scalars: PointFields,
    /// Rigid domain transform stored in the `.bfluid` frame.
    pub transform: DomainTransform,
}

/// Precomputed unit-sphere template (42 vertices, 80 triangles, 8 meridians x 6 rings)
/// matching Blender's 2-subdivision IcoSphere budget while placing the six cardinal
/// poles at indices 0..6 (`+Z, -Z, +X, -X, +Y, -Y`).
struct DropletTemplate {
    verts: [[f32; 3]; Surface::DROPLET_VERTICES],
    faces: [[u32; 3]; Surface::DROPLET_TRIANGLES],
}

fn droplet_template() -> &'static DropletTemplate {
    use std::f32::consts::{PI, TAU};
    use std::sync::OnceLock;
    static TEMPLATE: OnceLock<DropletTemplate> = OnceLock::new();
    TEMPLATE.get_or_init(|| {
        const SEGS: usize = 8;
        const RINGS: usize = 6; // 5 interior latitude rings + 2 poles -> 42 verts, 80 tris
        let mut verts = [[0.0_f32; 3]; Surface::DROPLET_VERTICES];
        // Cardinal poles first so vertices 0..6 are +Z, -Z, +X, -X, +Y, -Y.
        verts[0] = [0.0, 0.0, 1.0];
        verts[1] = [0.0, 0.0, -1.0];
        verts[2] = [1.0, 0.0, 0.0];
        verts[3] = [-1.0, 0.0, 0.0];
        verts[4] = [0.0, 1.0, 0.0];
        verts[5] = [0.0, -1.0, 0.0];

        // Map (ring 1..=5, seg 0..8) -> vertex index in 0..42.
        // Equator is ring 3 (theta = pi/2): segs 0, 4, 2, 6 map to indices 2, 3, 4, 5.
        let mut ring_idx = [[0u32; SEGS]; RINGS + 1];
        let mut next = 6usize;
        for (r, ring) in ring_idx.iter_mut().enumerate().take(RINGS).skip(1) {
            let theta = PI * (r as f32) / (RINGS as f32);
            let sin_t = theta.sin();
            let cos_t = theta.cos();
            for (s, slot) in ring.iter_mut().enumerate() {
                if r == RINGS / 2 {
                    match s {
                        0 => {
                            *slot = 2;
                            continue;
                        }
                        2 => {
                            *slot = 4;
                            continue;
                        }
                        4 => {
                            *slot = 3;
                            continue;
                        }
                        6 => {
                            *slot = 5;
                            continue;
                        }
                        _ => {}
                    }
                }
                let phi = TAU * (s as f32) / (SEGS as f32);
                verts[next] = [sin_t * phi.cos(), sin_t * phi.sin(), cos_t];
                *slot = next as u32;
                next += 1;
            }
        }
        debug_assert_eq!(next, Surface::DROPLET_VERTICES);

        let mut faces = [[0u32; 3]; Surface::DROPLET_TRIANGLES];
        let mut f = 0usize;
        // North pole cap (ring 0 -> ring 1): outward winding [0, r1[s], r1[s+1]].
        for s in 0..SEGS {
            let s1 = (s + 1) % SEGS;
            faces[f] = [0, ring_idx[1][s], ring_idx[1][s1]];
            f += 1;
        }
        // Interior latitude bands (rings 1..RINGS-1).
        for r in 1..(RINGS - 1) {
            for s in 0..SEGS {
                let s1 = (s + 1) % SEGS;
                let a = ring_idx[r][s];
                let b = ring_idx[r + 1][s];
                let c = ring_idx[r + 1][s1];
                let d = ring_idx[r][s1];
                faces[f] = [a, b, c];
                f += 1;
                faces[f] = [a, c, d];
                f += 1;
            }
        }
        // South pole cap (ring RINGS-1 -> south pole 1): outward winding [r_last[s], 1, r_last[s+1]].
        for s in 0..SEGS {
            let s1 = (s + 1) % SEGS;
            faces[f] = [ring_idx[RINGS - 1][s], 1, ring_idx[RINGS - 1][s1]];
            f += 1;
        }
        debug_assert_eq!(f, Surface::DROPLET_TRIANGLES);
        DropletTemplate { verts, faces }
    })
}

impl Surface {
    /// Vertex count per tessellated smooth ellipsoidal spray droplet.
    pub const DROPLET_VERTICES: usize = 42;
    /// Triangle count per tessellated smooth ellipsoidal spray droplet (matches
    /// Blender's 2-subdivision IcoSphere budget).
    pub const DROPLET_TRIANGLES: usize = 80;

    /// Build a 1-point-per-droplet point cloud surface (0 triangles) carrying
    /// every whitewater particle's position, velocity and scalar attributes.
    pub fn spray_points(points: &[crate::GpuWhitewater]) -> FluidResult<Self> {
        let mut mesh = FluidMesh::default();
        let mut scalars = vec![
            ("radius", Vec::with_capacity(points.len())),
            ("age", Vec::with_capacity(points.len())),
            ("lifetime", Vec::with_capacity(points.len())),
            ("kind", Vec::with_capacity(points.len())),
            ("slot", Vec::with_capacity(points.len())),
        ];
        mesh.positions.reserve(points.len());
        mesh.velocities.reserve(points.len());
        for w in points {
            if w.meta[0] <= 0.0 || w.pos_life[3] <= 0.0 || w.pos_life[3] > w.meta[1] + 1e-5 {
                return Err(invalid("invalid spray radius or lifetime"));
            }
            let [x, y, z, life] = w.pos_life;
            let [vx, vy, vz, kind] = w.vel_kind;
            mesh.positions.push([x, y, z]);
            mesh.velocities.push([vx, vy, vz]);
            let values = [w.meta[0], w.meta[1] - life, w.meta[1], kind, w.meta[3]];
            for ((_, column), value) in scalars.iter_mut().zip(values) {
                column.push(value);
            }
        }
        Ok(Self { mesh, scalars })
    }

    /// Tessellate each spray droplet into a smooth, volume-preserving 80-triangle
    /// ellipsoid using `droplet_axes`. Fast airborne spray (`kind == 0`) stretches
    /// along its velocity vector while narrowing transversely to preserve exact
    /// sphere volume (`a * b * c == r^3`); foam (`kind == 1`) and air bubbles
    /// (`kind == 2`) remain spherical.
    pub fn droplets(points: &[crate::GpuWhitewater], _fps: f32) -> FluidResult<Self> {
        Self::droplets_with_limits(points, None, None)
    }

    /// Like [`Self::droplets`], applying per-particle `film_radius` and
    /// `wall_limit` clamps when available.
    pub fn droplets_with_limits(
        points: &[crate::GpuWhitewater],
        film_radii: Option<&[f32]>,
        wall_limits: Option<&[f32]>,
    ) -> FluidResult<Self> {
        let tpl = droplet_template();
        let mut mesh = FluidMesh::default();
        let mut scalars = vec![
            (
                "radius",
                Vec::with_capacity(points.len() * Self::DROPLET_VERTICES),
            ),
            (
                "age",
                Vec::with_capacity(points.len() * Self::DROPLET_VERTICES),
            ),
            (
                "lifetime",
                Vec::with_capacity(points.len() * Self::DROPLET_VERTICES),
            ),
            (
                "kind",
                Vec::with_capacity(points.len() * Self::DROPLET_VERTICES),
            ),
            (
                "slot",
                Vec::with_capacity(points.len() * Self::DROPLET_VERTICES),
            ),
        ];
        mesh.positions
            .reserve(points.len() * Self::DROPLET_VERTICES);
        mesh.normals.reserve(points.len() * Self::DROPLET_VERTICES);
        mesh.velocities
            .reserve(points.len() * Self::DROPLET_VERTICES);
        mesh.indices
            .reserve(points.len() * Self::DROPLET_TRIANGLES * 3);
        for (idx, w) in points.iter().enumerate() {
            if w.meta[0] <= 0.0 || w.pos_life[3] <= 0.0 || w.pos_life[3] > w.meta[1] + 1e-5 {
                return Err(invalid("invalid spray radius or lifetime"));
            }
            let [x, y, z, life] = w.pos_life;
            let [vx, vy, vz, kind] = w.vel_kind;
            let radius = if kind == 1.0 {
                film_radii
                    .and_then(|col| col.get(idx).copied())
                    .filter(|&r| r > 0.0)
                    .unwrap_or(w.meta[0])
            } else {
                w.meta[0]
            };
            let cap = wall_limits
                .and_then(|col| col.get(idx).copied())
                .unwrap_or(f32::MAX);
            let velocity = glam::Vec3::new(vx, vy, vz);
            let speed = velocity.length();
            let direction = velocity.try_normalize().unwrap_or(glam::Vec3::Z);
            let [ax, ay, az] = droplet_axes(radius, kind, speed, cap);
            let helper = if direction.z.abs() < 0.9 {
                glam::Vec3::Z
            } else {
                glam::Vec3::X
            };
            let across = direction.cross(helper).normalize();
            let side = direction.cross(across);
            let center = glam::Vec3::new(x, y, z);
            let base = mesh.positions.len() as u32;
            let inv_ax = if ax > 1e-12 { 1.0 / ax } else { 0.0 };
            let inv_ay = if ay > 1e-12 { 1.0 / ay } else { 0.0 };
            let inv_az = if az > 1e-12 { 1.0 / az } else { 0.0 };
            for &[ux, uy, uz] in &tpl.verts {
                let offset = across * (ux * ax) + side * (uy * ay) + direction * (uz * az);
                mesh.positions.push((center + offset).to_array());
                let raw_n =
                    across * (ux * inv_ax) + side * (uy * inv_ay) + direction * (uz * inv_az);
                let unit_n = raw_n
                    .try_normalize()
                    .unwrap_or_else(|| (across * ux + side * uy + direction * uz).normalize());
                mesh.normals.push(unit_n.to_array());
                mesh.velocities.push([vx, vy, vz]);
            }
            for face in tpl.faces {
                mesh.indices.extend(face.map(|corner| base + corner));
            }
            let values = [w.meta[0], w.meta[1] - life, w.meta[1], kind, w.meta[3]];
            for ((_, column), value) in scalars.iter_mut().zip(values) {
                column.extend(std::iter::repeat_n(value, Self::DROPLET_VERTICES));
            }
        }
        Ok(Self { mesh, scalars })
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layer {
    Liquid,
    Spray,
    Wetting,
    ThinFilm,
    ShallowWater,
    Vdb,
}

impl Layer {
    pub fn name(self) -> &'static str {
        match self {
            Self::Liquid => "liquid",
            Self::Spray => "spray",
            Self::Wetting => "wetting",
            Self::ThinFilm => "thin_film",
            Self::ShallowWater => "shallow_water",
            Self::Vdb => "vdb",
        }
    }

    pub fn file(self, frame: u32) -> String {
        match self {
            Self::Liquid => format!("frame_{frame:04}.bfluid"),
            Self::Spray => format!("spray_{frame:04}.bfluid"),
            Self::Wetting | Self::ThinFilm | Self::ShallowWater => {
                format!("{}_{frame:04}.ba_mseq", self.name())
            }
            Self::Vdb => format!("frame_{frame:04}.vdb"),
        }
    }

    pub fn attributes(self) -> &'static [&'static str] {
        match self {
            Self::Liquid => &["custom_normal", "velocity"],
            Self::Spray => &["velocity", "radius", "age", "lifetime", "kind", "slot"],
            Self::Wetting => &[
                "custom_normal",
                "velocity",
                "thickness",
                "wet_mask",
                "receiver",
            ],
            Self::ThinFilm => &["custom_normal", "velocity", "thickness", "wet_mask"],
            Self::ShallowWater => &[
                "custom_normal",
                "velocity",
                "height",
                "thickness",
                "wet_mask",
                "foam",
            ],
            Self::Vdb => &[],
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Sidecar {
    Obj,
    Ply,
}

/// `stride` samples the output, never the solver time step. A sample holds
/// until the next one or the inclusive end of the requested range.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Output {
    pub layers: Option<Vec<Layer>>,
    pub preroll: u32,
    pub stride: u32,
    pub include_velocity: bool,
    pub no_mesh: bool,
    pub sidecar: Option<Sidecar>,
    #[serde(default, skip_serializing_if = "CacheCompression::is_default")]
    pub compression: CacheCompression,
}

impl Default for Output {
    fn default() -> Self {
        Self {
            layers: None,
            preroll: 0,
            stride: 1,
            include_velocity: true,
            no_mesh: false,
            sidecar: None,
            compression: CacheCompression::VisuallyLossless,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ScalarCache {
    bytes: usize,
    blake3: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Sample {
    pub frame: u32,
    pub vertices: usize,
    pub triangles: usize,
    pub bytes: usize,
    blake3: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    sidecar: Option<(usize, String)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scalars: Option<ScalarCache>,
}

impl Sample {
    /// Only indexed companion files are part of a portable sample.
    pub fn scalar_filename(&self, layer: Layer) -> Option<String> {
        self.scalars
            .as_ref()
            .map(|_| scalar_file(layer, self.frame))
    }
}

/// Scene binding at bake time. Importers choose their own target rather than
/// letting a file name an object to be overwritten.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct Binding {
    pub output_object: String,
    pub keyed: bool,
    pub materials: BTreeMap<Layer, String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Sequence {
    version: u32,
    pub recipe: String,
    pub frame_start: u32,
    pub frame_end: u32,
    pub output: Output,
    pub fps: f32,
    pub resolution: [u32; 3],
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    thin_film: Option<ThinFilmConfig>,
    shallow_water: Option<ShallowWaterConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binding: Option<Binding>,
    /// Optical archetype, independent of a caller's material datablock names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look: Option<String>,
    /// Freeze optical overrides so a seek or import cannot silently revert
    /// to whichever version of the preset is installed on this machine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optics: Option<crate::materials::BeerLambertLiquidShader>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_material: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    receivers: Vec<Chart>,
    /// Surface component mixing is active for this solve.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mixed: bool,
    /// Per-phase scattering is enabled by a phase subsurface override.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub phase_sss: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    embedded_ballistic: bool,
    /// Frozen foam generator settings when foam is enabled under whitewater.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foam: Option<crate::FoamConfig>,
    pub layers: BTreeMap<Layer, Vec<Sample>>,
}

#[derive(Serialize, Deserialize)]
struct Index<T> {
    sequence: T,
    blake3: String,
}

fn invalid(message: impl Into<String>) -> FluidError {
    FluidError::InvalidGeometry(message.into())
}

fn digest(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

fn encode(value: &impl Serialize) -> FluidResult<Vec<u8>> {
    serde_json::to_vec(value).map_err(|e| invalid(e.to_string()))
}

fn publish(dir: &Path, name: &str, bytes: &[u8]) -> FluidResult<()> {
    let mut tmp = NamedTempFile::new_in(dir)?;
    tmp.write_all(bytes)?;
    tmp.persist(dir.join(name)).map_err(|e| e.error)?;
    Ok(())
}

// Cache filenames are derived from layer + frame, never taken from a manifest.
// In particular a cache under a script root cannot point out of it via symlinks.
fn read(dir: &Path, name: &str, limit: usize) -> FluidResult<Vec<u8>> {
    let path = dir.join(name);
    let meta = path
        .symlink_metadata()
        .map_err(|e| invalid(format!("{}: {e}", path.display())))?;
    if !meta.is_file() || meta.len() > limit as u64 {
        return Err(invalid(format!(
            "invalid or oversized cache file: {}",
            path.display()
        )));
    }
    Ok(fs::read(path)?)
}

fn bfluid_options(
    session: &FluidSession,
    compression: CacheCompression,
) -> export::BfluidWriteOptions {
    let (ww_drop_time, ww_radius_step, ww_lifetime_cap) = session.whitewater_cache_hints();
    let pos_step = session
        .surface_voxel_size()
        .filter(|&dx| dx.is_finite() && dx > 0.0)
        .map(|dx| dx / 1024.0);
    export::BfluidWriteOptions {
        compression,
        pos_step,
        transform: session.domain_transform(),
        ww_drop_time,
        ww_radius_step,
        ww_lifetime_cap,
    }
}

fn drop_fields_start(fields: &PointFields) -> FluidResult<usize> {
    let start = fields
        .len()
        .checked_sub(DROP_FIELDS.len())
        .ok_or_else(|| invalid("missing optical fields"))?;
    if !fields[start..].iter().map(|v| v.0).eq(DROP_FIELDS) {
        return Err(invalid("missing optical fields"));
    }
    Ok(start)
}

fn expand_sphere_scalars(
    scalars: &mut PointFields,
    mc_verts: usize,
    sphere_count: usize,
) -> FluidResult<()> {
    let compact = mc_verts
        .checked_add(sphere_count)
        .ok_or_else(|| invalid("liquid scalar count overflow"))?;
    let expanded_len = sphere_count
        .checked_mul(BALLISTIC_SPHERE_VERTICES)
        .and_then(|n| mc_verts.checked_add(n))
        .ok_or_else(|| invalid("liquid scalar count overflow"))?;
    for (_, values) in scalars.iter_mut() {
        if values.len() != compact {
            return Err(invalid(format!(
                "liquid scalar cache has {} entries, expected {compact}",
                values.len()
            )));
        }
        let mut expanded = codec::try_vec_with_capacity(expanded_len, "liquid scalar values")?;
        expanded.extend_from_slice(&values[..mc_verts]);
        for &value in &values[mc_verts..compact] {
            expanded.extend(std::iter::repeat_n(value, BALLISTIC_SPHERE_VERTICES));
        }
        *values = expanded;
    }
    Ok(())
}

fn decode_drop_scalars(
    bytes: &[u8],
    frame: u32,
    drops: usize,
) -> FluidResult<(PointFields, usize)> {
    let (_, _, stored, _) = read_scalars_header(bytes)?;
    if stored != drops
        && drops.checked_mul(6) != Some(stored)
        && drops.checked_mul(Surface::DROPLET_VERTICES) != Some(stored)
    {
        return Err(invalid(format!(
            "spray scalar cache has {stored} entries for {drops} drops"
        )));
    }
    Ok((decode_scalars_bytes(bytes, frame, stored)?, stored))
}

fn decode_liquid_scalars(
    bytes: &[u8],
    frame: u32,
    mc_verts: usize,
    sphere_count: usize,
    expand: bool,
) -> FluidResult<(PointFields, usize)> {
    let (_, _, stored, _) = read_scalars_header(bytes)?;
    let compact = mc_verts
        .checked_add(sphere_count)
        .ok_or_else(|| invalid("liquid scalar count overflow"))?;
    let expanded = sphere_count
        .checked_mul(BALLISTIC_SPHERE_VERTICES)
        .and_then(|n| mc_verts.checked_add(n))
        .ok_or_else(|| invalid("liquid scalar count overflow"))?;
    if stored != compact && stored != expanded {
        return Err(invalid(format!(
            "liquid scalar cache has {stored} vertices, expected {compact} or {expanded}"
        )));
    }
    let mut cols = decode_scalars_bytes(bytes, frame, stored)?;
    if expand && stored == compact && sphere_count > 0 {
        expand_sphere_scalars(&mut cols, mc_verts, sphere_count)?;
    }
    Ok((cols, stored))
}

struct RecordExtra {
    preencoded_scalars: Option<Vec<u8>>,
    topology_override: Option<(usize, usize)>,
}

impl Sequence {
    /// Resolve the selected layers and fingerprint the effective recipe, including
    /// explicit emitter windows, before the first GPU step.
    pub fn new(session: &FluidSession, start: u32, end: u32, output: Output) -> FluidResult<Self> {
        let domain = session
            .domain()
            .ok_or_else(|| FluidError::InvalidState("missing fluid domain".into()))?;
        let film = session.film_config();
        let water = session.water_config();
        let palette = crate::phase::Palette::new(domain, session.liquid_emitters())?;
        let mixed = palette.mixed();
        let foam = domain.liquid.uses_foam().then_some(domain.liquid.foam);
        if output
            .layers
            .as_ref()
            .is_some_and(|layers| layers.contains(&Layer::Wetting))
        {
            session.receiver_charts()?;
        }
        let receivers = if session.sheet_only() {
            &[][..]
        } else {
            session.receiver_charts()?
        };
        let mut layers = BTreeMap::new();
        for (layer, enabled) in [
            (
                Layer::Liquid,
                domain.mode != SolverMode::Gas && !session.sheet_only(),
            ),
            (
                Layer::Spray,
                domain.mode != SolverMode::Gas
                    && !session.sheet_only()
                    && domain.liquid.uses_whitewater()
                    && !output.no_mesh,
            ),
            (Layer::Wetting, !receivers.is_empty() && !output.no_mesh),
            (Layer::ThinFilm, film.is_some() && !output.no_mesh),
            (Layer::ShallowWater, water.is_some() && !output.no_mesh),
            (Layer::Vdb, domain.mode != SolverMode::Liquid),
        ] {
            if let Some(selected) = &output.layers {
                if !selected.contains(&layer) {
                    continue;
                }
                if !enabled || (output.no_mesh && layer != Layer::Vdb) {
                    return Err(FluidError::InvalidConfig(format!(
                        "layer '{}' is unavailable for this solve",
                        layer.name()
                    )));
                }
            } else if !enabled {
                continue;
            }
            layers.insert(layer, Vec::new());
        }
        if layers.is_empty()
            || output
                .layers
                .as_ref()
                .is_some_and(|l| l.len() != layers.len())
        {
            return Err(FluidError::InvalidConfig(
                "layers must be nonempty and unique".into(),
            ));
        }
        // Emitters/colliders may contain detailed meshes. Hash their description
        // incrementally rather than materializing another copy in the manifest.
        let mut recipe = blake3::Hasher::new();
        serde_json::to_writer(
            &mut recipe,
            &(
                VERSION,
                domain,
                session.liquid_emitters(),
                session.gas_emitters(),
                session.obstacles(),
                receivers,
                film,
                water,
                start,
                end,
                &output,
                mixed,
                foam,
            ),
        )
        .map_err(|e| invalid(e.to_string()))?;
        // V9 originally filled terrain pools with the ripple depth. The same
        // serialized inputs now mean head minus bed, even with explicit transport.
        if water.is_some_and(|w| {
            w.capillary
                .as_ref()
                .is_some_and(|c| c.head_filled_pool(&w.bed))
        }) || film
            .and_then(|f| f.capillary.as_ref())
            .is_some_and(|c| c.head_filled_pool(&[]))
        {
            recipe.update(b"terrain-pool:head-minus-bed:v1");
        }
        let optics = (domain.mode != SolverMode::Gas)
            .then(|| crate::LiquidRecipe::from_domain(domain).optics);
        let cache_only = output.no_mesh;
        let seq = Self {
            version: VERSION,
            recipe: recipe.finalize().to_hex().to_string(),
            frame_start: start,
            frame_end: end,
            output,
            fps: domain.fps,
            resolution: domain.resolution,
            domain_min: domain.domain_min,
            domain_max: domain.domain_max,
            thin_film: film.cloned(),
            shallow_water: water.cloned(),
            binding: None,
            look: optics.as_ref().map(|o| o.name.clone()),
            optics,
            auto_material: Some(true),
            receivers: receivers.to_vec(),
            mixed,
            phase_sss: palette.phase_sss,
            embedded_ballistic: domain.liquid.uses_whitewater() && foam.is_none() && cache_only,
            foam,
            layers,
        };
        seq.steps()?;
        Ok(seq)
    }

    pub fn fine_foam(&self) -> bool {
        true
    }

    pub fn filtered_drops(&self) -> bool {
        self.foam.is_some()
    }

    fn drop_track(&self, layer: Layer) -> bool {
        self.filtered_drops()
            && (layer == Layer::Spray || (layer == Layer::Liquid && self.output.no_mesh))
    }
    fn scalar_track(&self) -> bool {
        !self.output.no_mesh && (self.mixed || self.foam.is_some())
    }
    /// Strided sequences hold the last authored sample between keys.
    pub fn sample_time(&self, frame: u32) -> f32 {
        let offset = frame.saturating_sub(self.frame_start);
        (offset - offset % self.output.stride) as f32 / self.fps.max(1e-5)
    }

    pub fn attributes(&self, layer: Layer) -> Vec<&'static str> {
        let mut attrs = layer.attributes().to_vec();
        if layer == Layer::Spray && self.drop_track(layer) {
            attrs.extend(DROP_FIELDS);
        }
        if layer == Layer::Liquid {
            if self.mixed {
                if self.phase_sss {
                    attrs.push("mix_subsurface");
                }
                attrs.extend([
                    "mix_color",
                    "mix_absorption",
                    "mix_roughness",
                    "mix_ior",
                    "mix_transmission",
                    "mix_metallic",
                ]);
            }
            if self.foam.is_some() {
                attrs.extend(["foam_density", "foam_edge", "foam_age", "foam", "edge_foam"]);
            }
        }
        if !matches!(layer, Layer::Vdb | Layer::Spray) {
            attrs.extend(["flow_a", "flow_b", "flow_mix", "ripple"]);
            if layer != Layer::Liquid && !attrs.contains(&"foam") {
                attrs.push("foam");
            }
        }
        if (layer == Layer::ThinFilm
            && self
                .thin_film
                .as_ref()
                .is_some_and(|c| c.capillary.is_some()))
            || (layer == Layer::ShallowWater
                && self
                    .shallow_water
                    .as_ref()
                    .is_some_and(|c| c.capillary.is_some()))
        {
            attrs.extend(["capillary", "bed"]);
        }
        attrs
    }

    pub fn steps(&self) -> FluidResult<u32> {
        if self.output.stride == 0 {
            return Err(FluidError::InvalidConfig("stride must be positive".into()));
        }
        self.frame_end
            .checked_sub(self.frame_start)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_add(self.output.preroll))
            .ok_or_else(|| {
                FluidError::InvalidConfig("invalid frame range including preroll".into())
            })
    }

    /// Convert zero-based solver time to a requested scene sample, if any.
    pub fn frame_at(&self, step: u32) -> Option<u32> {
        let offset = step.checked_sub(self.output.preroll)?;
        let frame = self.frame_start.checked_add(offset)?;
        (frame <= self.frame_end && offset.is_multiple_of(self.output.stride)).then_some(frame)
    }

    /// Capture a selected layer once. `None` for the directory extracts a live
    /// mesh without serializing it. Gas has no Blender mesh.
    pub fn capture(
        &mut self,
        session: &mut FluidSession,
        layer: Layer,
        frame: u32,
        dir: Option<&Path>,
    ) -> FluidResult<Option<Surface>> {
        self.capture_with_options(session, layer, frame, dir, true)
    }

    /// Capture with optional spray tessellation. Passing `false` returns a
    /// 1-point-per-droplet spray surface while still recording the full
    /// tessellated topology metadata.
    pub fn capture_with_options(
        &mut self,
        session: &mut FluidSession,
        layer: Layer,
        frame: u32,
        dir: Option<&Path>,
        tessellate_spray: bool,
    ) -> FluidResult<Option<Surface>> {
        if !self.layers.contains_key(&layer) {
            return Err(FluidError::InvalidConfig(format!(
                "unselected layer {}",
                layer.name()
            )));
        }
        let mut embedded_fields: Option<Surface> = None;
        let mut extra = RecordExtra {
            preencoded_scalars: None,
            topology_override: None,
        };
        let (surface, bytes) = match layer {
            Layer::Liquid => {
                if self.output.no_mesh {
                    if dir.is_some() {
                        let (points, fields) = if self.drop_track(layer) {
                            session.optical_drops()?
                        } else {
                            (session.read_whitewater()?, vec![])
                        };
                        let drop_count = points.len();
                        let opts = bfluid_options(session, self.output.compression);
                        let bytes = export::write_bfluid_v2_bytes(
                            &BfluidFrame {
                                frame,
                                mesh: FluidMesh::default(),
                                whitewater: points,
                            },
                            &[],
                            &opts,
                        )?;
                        if self.drop_track(layer) {
                            let start = drop_fields_start(&fields)?;
                            let encoded = encode_scalars_v2_bytes(
                                frame,
                                drop_count,
                                &fields[start..],
                                self.output.compression,
                            )?;
                            extra.preencoded_scalars = Some(encoded);
                            extra.topology_override = Some((0, 0));
                            embedded_fields = Some(Surface {
                                mesh: FluidMesh::default(),
                                scalars: fields,
                            });
                        }
                        (Some(Surface::default()), bytes)
                    } else {
                        (Some(Surface::default()), vec![])
                    }
                } else {
                    let mut parts = session
                        .extract_ordered_mesh_parts(self.output.sidecar == Some(Sidecar::Obj))?;
                    if parts.mesh.vertex_overflow || parts.mesh.triangle_overflow {
                        return Err(FluidError::InvalidConfig(format!(
                            "MC_OUTPUT_TRUNCATED F{frame}: increase meshing.max_vertices and meshing.max_triangles before publishing"
                        )));
                    }
                    let transform = session.domain_transform();
                    if parts.mesh.optimize_for_cache()?.is_some() {
                        parts.mesh.recompute_normals_for_transform(&transform);
                    }
                    let mc_verts = parts.mesh.vertex_count();
                    let sphere_count = parts.ballistic_spheres.len();
                    let mut scalars = if sphere_count == 0 {
                        let positions = if parts.mesh.is_empty() {
                            &[][..]
                        } else {
                            parts.mesh.positions.as_slice()
                        };
                        session.surface_attributes_at(positions)?
                    } else {
                        let total = mc_verts
                            .checked_add(sphere_count)
                            .ok_or_else(|| invalid("liquid attribute query overflow"))?;
                        let mut query =
                            codec::try_vec_with_capacity(total, "liquid attribute query")?;
                        query.extend_from_slice(&parts.mesh.positions);
                        query.extend(parts.ballistic_spheres.iter().map(|s| s.centre));
                        session.surface_attributes_at(&query)?
                    };
                    let mut bytes = Vec::new();
                    if dir.is_some() {
                        let opts = bfluid_options(session, self.output.compression);
                        let cache = BfluidFrame {
                            frame,
                            mesh: parts.mesh,
                            whitewater: vec![],
                        };
                        bytes =
                            export::write_bfluid_v2_bytes(&cache, &parts.ballistic_spheres, &opts)?;
                        parts.mesh = cache.mesh;
                        if self.scalar_track() {
                            let compact = mc_verts
                                .checked_add(sphere_count)
                                .ok_or_else(|| invalid("liquid scalar count overflow"))?;
                            extra.preencoded_scalars = Some(encode_scalars_v2_inplace(
                                frame,
                                compact,
                                &mut scalars,
                                self.output.compression,
                            )?);
                        }
                    }
                    append_ballistic_spheres(
                        &mut parts.mesh,
                        &parts.ballistic_spheres,
                        &transform,
                    )?;
                    if sphere_count > 0 && !scalars.is_empty() {
                        expand_sphere_scalars(&mut scalars, mc_verts, sphere_count)?;
                    }
                    (
                        Some(Surface {
                            mesh: parts.mesh,
                            scalars,
                        }),
                        bytes,
                    )
                }
            }
            Layer::Spray => {
                let (mut points, mut fields) = if self.drop_track(layer) {
                    session.optical_drops()?
                } else {
                    (session.read_whitewater()?, vec![])
                };
                let drop_count = points.len();
                let sample_vertices = drop_count
                    .checked_mul(Surface::DROPLET_VERTICES)
                    .ok_or_else(|| invalid("spray topology count overflow"))?;
                let sample_triangles = drop_count
                    .checked_mul(Surface::DROPLET_TRIANGLES)
                    .ok_or_else(|| invalid("spray topology count overflow"))?;
                let bytes = if dir.is_some() {
                    let opts = bfluid_options(session, self.output.compression);
                    if self.drop_track(layer) {
                        let start = drop_fields_start(&fields)?;
                        extra.preencoded_scalars = Some(encode_scalars_v2_inplace(
                            frame,
                            drop_count,
                            &mut fields[start..],
                            self.output.compression,
                        )?);
                    }
                    let mut cache = BfluidFrame {
                        frame,
                        whitewater: points,
                        ..Default::default()
                    };
                    let bytes = export::write_bfluid_v2_bytes(&cache, &[], &opts)?;
                    export::apply_whitewater_scalar_quantization(&mut cache.whitewater, &opts);
                    points = cache.whitewater;
                    bytes
                } else {
                    Vec::new()
                };
                let need_mesh =
                    tessellate_spray || (dir.is_some() && self.output.sidecar.is_some());
                let surface = if need_mesh {
                    let mut surface = {
                        let film_radii = fields
                            .iter()
                            .find(|(k, _)| *k == "film_radius")
                            .map(|(_, v)| v.as_slice());
                        let wall_limits = fields
                            .iter()
                            .find(|(k, _)| *k == "wall_limit")
                            .map(|(_, v)| v.as_slice());
                        Surface::droplets_with_limits(&points, film_radii, wall_limits)?
                    };
                    for (_, values) in &mut fields {
                        if values.len() == drop_count {
                            *values = values
                                .iter()
                                .flat_map(|&value| {
                                    std::iter::repeat_n(value, Surface::DROPLET_VERTICES)
                                })
                                .collect::<Vec<_>>();
                        }
                    }
                    surface.scalars.extend(fields);
                    surface
                } else {
                    let mut surface = Surface::spray_points(&points)?;
                    surface.scalars.extend(fields);
                    surface
                };
                extra.topology_override = Some((sample_vertices, sample_triangles));
                (Some(surface), bytes)
            }
            Layer::ThinFilm | Layer::ShallowWater | Layer::Wetting => {
                let cells = if layer == Layer::Wetting {
                    session.wetting_state()?
                } else {
                    session.render_fields(layer == Layer::ThinFilm)?
                };
                let surface = self.grid_surface(layer, frame, &cells)?;
                let bytes = if dir.is_some() {
                    encode_grid(self.header(layer, frame)?, &cells)?
                } else {
                    vec![]
                };
                (Some(surface), bytes)
            }
            Layer::Vdb => {
                let bytes = if dir.is_some() {
                    session.export_vdb_bytes(self.output.include_velocity)?
                } else {
                    vec![]
                };
                (None, bytes)
            }
        };
        if let Some(dir) = dir {
            self.record_encoded(
                dir,
                layer,
                frame,
                embedded_fields.as_ref().or(surface.as_ref()),
                &bytes,
                extra,
            )?;
        }
        Ok(surface)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn record(
        &mut self,
        dir: &Path,
        layer: Layer,
        frame: u32,
        surface: Option<&Surface>,
        bytes: &[u8],
    ) -> FluidResult<()> {
        self.record_encoded(
            dir,
            layer,
            frame,
            surface,
            bytes,
            RecordExtra {
                preencoded_scalars: None,
                topology_override: None,
            },
        )
    }

    fn record_encoded(
        &mut self,
        dir: &Path,
        layer: Layer,
        frame: u32,
        surface: Option<&Surface>,
        bytes: &[u8],
        extra: RecordExtra,
    ) -> FluidResult<()> {
        let RecordExtra {
            preencoded_scalars,
            topology_override,
        } = extra;
        let name = layer.file(frame);
        let scalar_cache = if self.drop_track(layer) {
            let fields = &surface
                .ok_or_else(|| invalid("missing spray surface"))?
                .scalars;
            let start = drop_fields_start(fields)?;
            let encoded = match preencoded_scalars {
                Some(encoded) => encoded,
                None => encode_scalars_v2_bytes(
                    frame,
                    fields[start].1.len(),
                    &fields[start..],
                    self.output.compression,
                )?,
            };
            Some((scalar_file(layer, frame), encoded))
        } else if layer == Layer::Liquid && self.scalar_track() {
            let surface = surface.ok_or_else(|| invalid("missing liquid surface"))?;
            let encoded = match preencoded_scalars {
                Some(encoded) => encoded,
                None => encode_scalars_v2_bytes(
                    frame,
                    surface.mesh.vertex_count(),
                    &surface.scalars,
                    self.output.compression,
                )?,
            };
            Some((scalar_file(layer, frame), encoded))
        } else {
            None
        };
        publish(dir, &name, bytes)?;
        let scalars = if let Some((scalar_name, encoded)) = scalar_cache {
            publish(dir, &scalar_name, &encoded)?;
            Some(ScalarCache {
                bytes: encoded.len(),
                blake3: digest(&encoded),
            })
        } else {
            None
        };
        let sidecar = if let (Some(kind), Some(surface)) = (self.output.sidecar, surface) {
            let temp = NamedTempFile::new_in(dir)?;
            let len = match kind {
                Sidecar::Obj => export::write_obj_file(temp.path(), &surface.mesh)?,
                Sidecar::Ply => {
                    export::write_ply_columns(temp.path(), &surface.mesh, &surface.scalars)?
                }
            };
            let hash = digest(&fs::read(temp.path())?);
            temp.persist(dir.join(&name).with_extension(kind.extension()))
                .map_err(|e| e.error)?;
            Some((len, hash))
        } else {
            None
        };
        let (vertices, triangles) = topology_override.unwrap_or_else(|| {
            (
                surface.map_or(0, |s| s.mesh.vertex_count()),
                surface.map_or(0, |s| s.mesh.triangle_count()),
            )
        });
        self.layers
            .get_mut(&layer)
            .ok_or_else(|| invalid("unselected layer"))?
            .push(Sample {
                frame,
                vertices,
                triangles,
                bytes: bytes.len(),
                blake3: digest(bytes),
                sidecar,
                scalars,
            });
        Ok(())
    }

    fn header(&self, layer: Layer, frame: u32) -> FluidResult<[u32; 4]> {
        let (magic, [x, y]) = match layer {
            Layer::Wetting => (*b"WT01", [wetting::validate(&self.receivers)? as u32, 1]),
            Layer::ThinFilm => (
                *b"TF01",
                self.thin_film
                    .as_ref()
                    .ok_or_else(|| invalid("missing thin_film grid"))?
                    .resolution,
            ),
            Layer::ShallowWater => (
                *b"SW01",
                self.shallow_water
                    .as_ref()
                    .ok_or_else(|| invalid("missing shallow_water grid"))?
                    .resolution,
            ),
            _ => return Err(invalid("not a grid layer")),
        };
        // A capillary sample has two sets of four float planes: mobile
        // state, then wave displacement/rate, foam and the physical bed.
        let second = match layer {
            Layer::ThinFilm => self.thin_film.as_ref().unwrap().capillary.is_some(),
            Layer::ShallowWater => self.shallow_water.as_ref().unwrap().capillary.is_some(),
            _ => false,
        };
        let tag = if second {
            if layer == Layer::ThinFilm {
                *b"TC01"
            } else if !self.shallow_water.as_ref().unwrap().staggered() {
                *b"SC02"
            } else {
                *b"SC01"
            }
        } else {
            magic
        };
        Ok([
            u32::from_le_bytes(tag),
            frame,
            x,
            if second { 2 * y } else { y },
        ])
    }

    fn grid_surface(&self, layer: Layer, frame: u32, cells: &[[f32; 4]]) -> FluidResult<Surface> {
        self.surface_from_grid(layer, self.header(layer, frame)?, cells)
    }

    fn surface_from_grid(
        &self,
        layer: Layer,
        [tag, frame, x, y]: [u32; 4],
        cells: &[[f32; 4]],
    ) -> FluidResult<Surface> {
        if cells.len() != x as usize * y as usize || !export::all_finite(cells.as_flattened()) {
            return Err(invalid("bad grid cell count or non-finite fluid state"));
        }
        let surface = match layer {
            Layer::Wetting => wetting::surface(
                &self.receivers,
                cells,
                frame - self.frame_start + self.output.preroll + 1,
                1.0 / self.fps,
            )?,
            Layer::ThinFilm => self.thin_film.as_ref().unwrap().surface(cells, 1e-6, 1.0),
            Layer::ShallowWater => {
                let water = self.shallow_water.as_ref().unwrap();
                let staggered = tag == u32::from_le_bytes(*b"SC01");
                let mut surface =
                    if water.capillary.is_none() && cells.iter().any(|s| s[0] <= 1e-7) {
                        // A dry, non-capillary shore needs cut-cell contouring and
                        // the film's smooth thickness/wetness channels. Build that
                        // same surface here so the auxiliary scalars it produces
                        // are retained instead of truncating to height and foam.
                        let patch = ThinFilmConfig {
                            origin: [
                                water.origin_xy[0],
                                water.origin_xy[1],
                                water.surface_z - water.base_depth_m,
                            ],
                            tangent_u: [1., 0., 0.],
                            tangent_v: [0., 1., 0.],
                            width_m: water.size_xy[0],
                            height_m: water.size_xy[1],
                            resolution: water.resolution,
                            ..Default::default()
                        };
                        let mut expanded = cells.to_vec();
                        expanded.extend(
                            cells.iter().enumerate().map(|(i, _)| {
                                [0., 0., 0., water.bed.get(i).copied().unwrap_or(0.)]
                            }),
                        );
                        let mut surface = crate::capillary::surface(
                            &patch,
                            &expanded,
                            1e-7,
                            1.,
                            Some((water.base_depth_m, staggered)),
                        );
                        surface
                            .scalars
                            .retain(|(name, _)| !matches!(*name, "capillary" | "bed"));
                        surface
                    } else {
                        water.decode_surface(cells, staggered)
                    };
                if !surface.scalars.iter().any(|(name, _)| *name == "thickness")
                    && surface.mesh.vertex_count() == cells.len()
                {
                    let thickness: Vec<f32> = cells.iter().map(|cell| cell[0].max(0.0)).collect();
                    let wet: Vec<f32> = cells
                        .iter()
                        .map(|cell| (cell[0] * 3500.).clamp(0.0, 1.0))
                        .collect();
                    surface.scalars.push(("thickness", thickness));
                    surface.scalars.push(("wet_mask", wet));
                }
                surface
            }
            _ => unreachable!(),
        };
        export::validate_mesh(&surface.mesh)?;
        Ok(surface)
    }

    fn validate(&self) -> FluidResult<()> {
        if self.version != VERSION {
            return Err(invalid(format!(
                "unsupported fluid sequence version {} (expected {VERSION})",
                self.version
            )));
        }
        if self.layers.is_empty() {
            return Err(invalid("empty fluid sequence"));
        }
        if let Some(cfg) = &self.foam {
            cfg.validate()?;
        }
        self.steps()?;
        if let Some(look) = &self.optics {
            look.validate()?;
        }
        if self.layers.contains_key(&Layer::Wetting)
            && (wetting::validate(&self.receivers)? == 0
                || !self.fps.is_finite()
                || self.fps <= 0.0)
        {
            return Err(invalid("missing receiver atlas or invalid fps"));
        }
        if let Some(cfg) = &self.thin_film {
            cfg.validate()?;
        }
        if let Some(cfg) = &self.shallow_water {
            cfg.validate()?;
        }
        let count = (self.frame_end - self.frame_start) / self.output.stride + 1;
        for (layer, samples) in &self.layers {
            if samples.len() != count as usize
                || samples
                    .iter()
                    .enumerate()
                    .any(|(i, s)| s.frame != self.frame_start + i as u32 * self.output.stride)
            {
                return Err(invalid(format!(
                    "incomplete {} track: expected {count} samples",
                    layer.name()
                )));
            }
            for sample in samples {
                if let Some(cache) = &sample.scalars
                    && (cache.bytes < 20 || cache.blake3.len() != 64)
                {
                    return Err(invalid(format!(
                        "invalid liquid scalar cache metadata for frame {}",
                        sample.frame
                    )));
                }
            }
            if (self.scalar_track() && *layer == Layer::Liquid || self.drop_track(*layer))
                && samples.iter().any(|sample| sample.scalars.is_none())
            {
                return Err(invalid("missing liquid scalar track"));
            }
        }
        Ok(())
    }

    pub fn seal(&self, dir: &Path) -> FluidResult<()> {
        self.validate()?;
        let index = Index {
            sequence: self,
            blake3: digest(&encode(self)?),
        };
        publish(dir, MANIFEST, &encode(&index)?)
    }

    pub fn open(dir: &Path) -> FluidResult<Self> {
        // A wetting skin carries its refined mesh.
        let bytes = read(dir, MANIFEST, 256 << 20)?;
        let index: Index<Sequence> =
            serde_json::from_slice(&bytes).map_err(|e| invalid(format!("{MANIFEST}: {e}")))?;
        if digest(&encode(&index.sequence)?) != index.blake3 {
            return Err(invalid("fluid sequence manifest checksum mismatch"));
        }
        index.sequence.validate()?;
        Ok(index.sequence)
    }

    fn checked_bytes(dir: &Path, layer: Layer, sample: &Sample) -> FluidResult<Vec<u8>> {
        let name = layer.file(sample.frame);
        let bytes = read(dir, &name, sample.bytes)?;
        if bytes.len() != sample.bytes || digest(&bytes) != sample.blake3 {
            return Err(invalid(format!("fluid frame {name} checksum mismatch")));
        }
        Ok(bytes)
    }

    fn checked_scalar_bytes(
        &self,
        dir: &Path,
        layer: Layer,
        sample: &Sample,
    ) -> FluidResult<Option<Vec<u8>>> {
        let required = self.scalar_track() && layer == Layer::Liquid || self.drop_track(layer);
        let Some(cache) = &sample.scalars else {
            if required {
                return Err(invalid(format!(
                    "missing liquid scalar cache for frame {}",
                    sample.frame
                )));
            }
            return Ok(None);
        };
        let name = scalar_file(layer, sample.frame);
        let bytes = read(dir, &name, cache.bytes)?;
        if bytes.len() != cache.bytes || digest(&bytes) != cache.blake3 {
            return Err(invalid(format!("liquid scalar {name} checksum mismatch")));
        }
        Ok(Some(bytes))
    }

    /// Before skipping a bake or binding a whole sequence, check every file.
    /// A coupled solve may keep volumes in a different directory from meshes.
    pub fn verify(&self, dir: &Path, vdb_dir: Option<&Path>) -> FluidResult<()> {
        for (&layer, samples) in &self.layers {
            let root = if layer == Layer::Vdb {
                vdb_dir.unwrap_or(dir)
            } else {
                dir
            };
            for sample in samples {
                let data = Self::checked_bytes(root, layer, sample)?;
                if let Some(bytes) = self.checked_scalar_bytes(root, layer, sample)? {
                    if self.drop_track(layer) {
                        let hdr = export::read_bfluid_header(&data)?;
                        decode_drop_scalars(&bytes, sample.frame, hdr.whitewater_count)?;
                    } else if layer == Layer::Liquid {
                        let hdr = export::read_bfluid_header(&data)?;
                        decode_liquid_scalars(
                            &bytes,
                            sample.frame,
                            hdr.mc_vertices,
                            hdr.sphere_count,
                            false,
                        )?;
                    } else {
                        decode_scalars(&bytes, sample.frame, sample.vertices)?;
                    }
                }
                if let (Some((size, hash)), Some(kind)) = (&sample.sidecar, self.output.sidecar) {
                    let name = layer.file(sample.frame);
                    let path = Path::new(&name).with_extension(kind.extension());
                    let bytes = read(root, &path.to_string_lossy(), *size)?;
                    if bytes.len() != *size || digest(&bytes) != *hash {
                        return Err(invalid(format!("{} checksum mismatch", path.display())));
                    }
                }
            }
        }
        Ok(())
    }

    /// In `no_mesh` mode without a separate spray track, droplets are stored
    /// inside the liquid `.bfluid` payload. Load still authenticates and decodes
    /// the payload.
    pub fn embedded_spray(&self) -> bool {
        self.layers.contains_key(&Layer::Liquid)
            && !self.layers.contains_key(&Layer::Spray)
            && self.output.no_mesh
            && (self.foam.is_some() || self.embedded_ballistic)
    }

    /// Seek without stepping the solver. An explicitly empty sample is a real
    /// frame; a missing or damaged one must never fall back to another surface.
    pub fn load(&self, dir: &Path, layer: Layer, frame: u32) -> FluidResult<Surface> {
        if !(self.frame_start..=self.frame_end).contains(&frame) || layer == Layer::Vdb {
            return Err(invalid(format!(
                "not a playable {} frame: {frame}",
                layer.name()
            )));
        }
        let idx = ((frame - self.frame_start) / self.output.stride) as usize;
        let embedded = layer == Layer::Spray && self.embedded_spray();
        let source = if embedded { Layer::Liquid } else { layer };
        let sample = self
            .layers
            .get(&source)
            .and_then(|track| track.get(idx))
            .ok_or_else(|| invalid(format!("no {} frame {frame}", layer.name())))?;
        let bytes = Self::checked_bytes(dir, source, sample)?;
        let surface = if matches!(layer, Layer::Liquid | Layer::Spray) {
            let parts = export::read_bfluid_parts_bytes(&bytes)?;
            if parts.frame != sample.frame {
                return Err(invalid(format!("wrong liquid frame {}", parts.frame)));
            }
            if layer == Layer::Spray {
                let drops_n = parts.whitewater.len();
                let extra_scalars = if self.drop_track(source) {
                    if let Some(data) = self.checked_scalar_bytes(dir, source, sample)? {
                        Some(decode_drop_scalars(&data, sample.frame, drops_n)?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let stride = if let Some((_, count)) = &extra_scalars
                    && drops_n > 0
                {
                    count / drops_n
                } else {
                    1
                };
                let per_drop = |name: &str| -> Option<Vec<f32>> {
                    extra_scalars.as_ref().and_then(|(cols, _)| {
                        cols.iter().find(|(k, _)| *k == name).map(|(_, vals)| {
                            if stride <= 1 {
                                vals.clone()
                            } else {
                                vals.iter().step_by(stride).copied().collect()
                            }
                        })
                    })
                };
                let film_radii = per_drop("film_radius");
                let wall_limits = per_drop("wall_limit");
                let mut drops = Surface::droplets_with_limits(
                    &parts.whitewater,
                    film_radii.as_deref(),
                    wall_limits.as_deref(),
                )?;
                if let Some((mut scalars, count)) = extra_scalars {
                    if drops_n.checked_mul(Surface::DROPLET_VERTICES) != Some(count) {
                        if drops_n > 0 && count == drops_n {
                            for (_, values) in &mut scalars {
                                *values = values
                                    .iter()
                                    .flat_map(|&value| {
                                        std::iter::repeat_n(value, Surface::DROPLET_VERTICES)
                                    })
                                    .collect();
                            }
                        } else if drops_n > 0 && drops_n.checked_mul(6) == Some(count) {
                            for (_, values) in &mut scalars {
                                *values = values
                                    .iter()
                                    .step_by(6)
                                    .flat_map(|&value| {
                                        std::iter::repeat_n(value, Surface::DROPLET_VERTICES)
                                    })
                                    .collect();
                            }
                        }
                    }
                    drops.scalars.extend(scalars);
                }
                drops
            } else if self.output.no_mesh {
                Surface::default()
            } else {
                let mc_verts = parts.mesh.vertex_count();
                let sphere_count = parts.ballistic_spheres.len();
                let scalars = match self.checked_scalar_bytes(dir, Layer::Liquid, sample)? {
                    Some(sbytes) => {
                        decode_liquid_scalars(&sbytes, sample.frame, mc_verts, sphere_count, true)?
                            .0
                    }
                    None => vec![],
                };
                let cache = parts.into_frame()?;
                Surface {
                    mesh: cache.mesh,
                    scalars,
                }
            }
        } else {
            let mut header = self.header(layer, sample.frame)?;
            // The authenticated sample, not today's solver default, determines
            // V9 capillary transport. Keep all other header checks exact.
            if matches!(&header[0].to_le_bytes(), b"SC01" | b"SC02")
                && let Some(tag @ (b"SC01" | b"SC02")) = bytes.first_chunk::<4>()
            {
                header[0] = u32::from_le_bytes(*tag);
            }
            let cells = decode_grid(header, &bytes)?;
            self.surface_from_grid(layer, header, &cells)?
        };
        let upgraded_spray = layer == Layer::Spray
            && surface
                .mesh
                .vertex_count()
                .is_multiple_of(Surface::DROPLET_VERTICES)
            && {
                let drops = surface.mesh.vertex_count() / Surface::DROPLET_VERTICES;
                (sample.vertices == drops && sample.triangles == 0)
                    || (drops.checked_mul(6) == Some(sample.vertices)
                        && drops.checked_mul(8) == Some(sample.triangles))
            };
        if !embedded
            && !upgraded_spray
            && (surface.mesh.vertex_count(), surface.mesh.triangle_count())
                != (sample.vertices, sample.triangles)
        {
            return Err(invalid(format!(
                "wrong topology in {} frame {frame}",
                layer.name()
            )));
        }
        Ok(surface)
    }

    /// Load a liquid frame split into its Marching Cubes surface mesh and
    /// unexpanded parametric ballistic spheres (for native `POINTCLOUD`
    /// rendering). Mesh-only callers should continue using [`Self::load`].
    pub fn load_liquid_parts(&self, dir: &Path, frame: u32) -> FluidResult<LiquidParts> {
        if !(self.frame_start..=self.frame_end).contains(&frame) {
            return Err(invalid(format!("not a playable liquid frame: {frame}")));
        }
        let idx = ((frame - self.frame_start) / self.output.stride) as usize;
        let sample = self
            .layers
            .get(&Layer::Liquid)
            .and_then(|track| track.get(idx))
            .ok_or_else(|| invalid(format!("no liquid frame {frame}")))?;
        let bytes = Self::checked_bytes(dir, Layer::Liquid, sample)?;
        let parts = export::read_bfluid_parts_bytes(&bytes)?;
        if parts.frame != sample.frame {
            return Err(invalid(format!("wrong liquid frame {}", parts.frame)));
        }
        if self.output.no_mesh {
            if (sample.vertices, sample.triangles) != (0, 0) {
                return Err(invalid(format!("wrong topology in liquid frame {frame}")));
            }
            return Ok(LiquidParts {
                transform: parts.transform,
                ..Default::default()
            });
        }
        let mc_verts = parts.mesh.vertex_count();
        let mc_tris = parts.mesh.triangle_count();
        let sphere_count = parts.ballistic_spheres.len();
        let expanded_verts = sphere_count
            .checked_mul(BALLISTIC_SPHERE_VERTICES)
            .and_then(|n| mc_verts.checked_add(n))
            .ok_or_else(|| invalid("liquid vertex count overflow"))?;
        let expanded_tris = sphere_count
            .checked_mul(BALLISTIC_SPHERE_TRIANGLES)
            .and_then(|n| mc_tris.checked_add(n))
            .ok_or_else(|| invalid("liquid triangle count overflow"))?;
        if (expanded_verts, expanded_tris) != (sample.vertices, sample.triangles) {
            return Err(invalid(format!("wrong topology in liquid frame {frame}")));
        }
        let (mc_scalars, sphere_scalars) =
            match self.checked_scalar_bytes(dir, Layer::Liquid, sample)? {
                Some(sbytes) => {
                    let (mut cols, stored) = decode_liquid_scalars(
                        &sbytes,
                        sample.frame,
                        mc_verts,
                        sphere_count,
                        false,
                    )?;
                    if sphere_count == 0 {
                        (cols, Vec::new())
                    } else {
                        if stored == expanded_verts {
                            collapse_sphere_scalars(
                                &mut cols,
                                mc_verts,
                                sphere_count,
                                CacheCompression::VisuallyLossless,
                            )?;
                        }
                        let mut tail = Vec::with_capacity(cols.len());
                        for (name, values) in &mut cols {
                            let sphere_vals = values.split_off(mc_verts);
                            tail.push((*name, sphere_vals));
                        }
                        (cols, tail)
                    }
                }
                None => (Vec::new(), Vec::new()),
            };
        Ok(LiquidParts {
            surface: Surface {
                mesh: parts.mesh,
                scalars: mc_scalars,
            },
            spheres: parts.ballistic_spheres,
            sphere_scalars,
            transform: parts.transform,
        })
    }

    /// Load a spray frame as raw 1-point-per-droplet cloud geometry (0 faces)
    /// for native `POINTCLOUD` spray proxies.
    pub fn load_spray_points(&self, dir: &Path, frame: u32) -> FluidResult<Surface> {
        if !(self.frame_start..=self.frame_end).contains(&frame) {
            return Err(invalid(format!("not a playable spray frame: {frame}")));
        }
        let idx = ((frame - self.frame_start) / self.output.stride) as usize;
        let embedded = self.embedded_spray();
        let source = if embedded {
            Layer::Liquid
        } else {
            Layer::Spray
        };
        let sample = self
            .layers
            .get(&source)
            .and_then(|track| track.get(idx))
            .ok_or_else(|| invalid(format!("no spray frame {frame}")))?;
        let bytes = Self::checked_bytes(dir, source, sample)?;
        let parts = export::read_bfluid_parts_bytes(&bytes)?;
        if parts.frame != sample.frame {
            return Err(invalid(format!("wrong liquid frame {}", parts.frame)));
        }
        let mut cloud = Surface::spray_points(&parts.whitewater)?;
        if self.drop_track(source)
            && let Some(data) = self.checked_scalar_bytes(dir, source, sample)?
        {
            let drops = parts.whitewater.len();
            let (mut scalars, count) = decode_drop_scalars(&data, sample.frame, drops)?;
            if drops > 0 && count > drops {
                let stride = count / drops;
                for (_, values) in &mut scalars {
                    *values = values.iter().step_by(stride).copied().collect();
                }
            }
            cloud.scalars.extend(scalars);
        }
        Ok(cloud)
    }

    /// File count and bytes, excluding the index but including optional sidecars.
    pub fn file_totals(&self) -> (usize, usize) {
        self.layers
            .values()
            .flatten()
            .fold((0, 0), |(files, bytes), sample| {
                let extra = sample.sidecar.as_ref().map_or(0, |s| s.0)
                    + sample.scalars.as_ref().map_or(0, |s| s.bytes);
                (
                    files
                        + 1
                        + usize::from(sample.sidecar.is_some())
                        + usize::from(sample.scalars.is_some()),
                    bytes + sample.bytes + extra,
                )
            })
    }

    /// Bounded receipts, even for long bakes. Per-frame counts and hashes stay on disk.
    pub fn summary(&self) -> Value {
        let mut layers = json!({});
        for (&layer, samples) in &self.layers {
            let data_bytes: u64 = samples
                .iter()
                .fold(0u64, |a, s| a.saturating_add(s.bytes as u64));
            let scalar_bytes: u64 = samples.iter().fold(0u64, |a, s| {
                a.saturating_add(s.scalars.as_ref().map_or(0, |c| c.bytes as u64))
            });
            let sidecar_bytes: u64 = samples.iter().fold(0u64, |a, s| {
                a.saturating_add(s.sidecar.as_ref().map_or(0, |c| c.0 as u64))
            });
            let bytes = data_bytes
                .saturating_add(scalar_bytes)
                .saturating_add(sidecar_bytes);
            layers[layer.name()] = json!({
                "frames": samples.len(),
                "bytes": bytes,
                "data_bytes": data_bytes,
                "scalar_bytes": scalar_bytes,
                "first": samples.first().map(|s| layer.file(s.frame)),
                "attributes": self.attributes(layer),
                "nonempty": samples.iter().filter(|s| s.vertices > 0 || layer == Layer::Vdb).count(),
            });
            if sidecar_bytes > 0 {
                layers[layer.name()]["sidecar_bytes"] = json!(sidecar_bytes);
            }
            if layer == Layer::Wetting {
                layers[layer.name()]["receivers"] = json!(self.receivers.len());
                layers[layer.name()]["texels"] =
                    json!(self.receivers.iter().map(Chart::cells).sum::<usize>());
            }
        }
        layers
    }
}

/// Options for repacking an existing on-disk sequence in place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepackOptions {
    pub compression: CacheCompression,
    /// Explicit position quantization step in metres. When `None`, computed
    /// as `(voxel_size / surface_scale) / 1024.0` from the manifest bounds.
    pub pos_step: Option<f32>,
    /// Surface scale used when deriving `pos_step` (defaults to `2`).
    pub surface_scale: Option<u32>,
    /// Optional domain transform (for oriented v1 takes whose manifest does
    /// not store a transform). When `None`, inferred from trailing ballistic
    /// spheres if present, else identity.
    pub transform: Option<DomainTransform>,
    /// Reorder MC vertices/triangles for cache locality before encoding
    /// (remapping any companion `.scalars` columns with the exact same
    /// permutation). Defaults to `true`.
    pub reorder_mesh: bool,
}

impl Default for RepackOptions {
    fn default() -> Self {
        Self {
            compression: CacheCompression::VisuallyLossless,
            pos_step: None,
            surface_scale: None,
            transform: None,
            reorder_mesh: true,
        }
    }
}

/// Summary of one in-place sequence repack.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RepackReport {
    pub frames_repacked: usize,
    pub scalar_files_repacked: usize,
    pub spheres_extracted: usize,
    pub bytes_before: u64,
    pub bytes_after: u64,
}

/// Returns `true` when a `BFLD` v2 header carries any lossy quantization flag.
/// When `from_visually_lossless` is true, also treats compact whitewater scalar
/// flags as potentially lossy (the lossless writer emits them only when
/// bit-exact, whereas a visually lossless writer may round them).
fn bfluid_v2_is_quantized(flags: u32, from_visually_lossless: bool) -> bool {
    const LOSSY_FLAGS: u32 = export::BFLUID_V2_FLAG_POS_QUANTIZED
        | export::BFLUID_V2_FLAG_NORMALS_OCT16
        | export::BFLUID_V2_FLAG_NORMAL_OVERRIDES
        | export::BFLUID_V2_FLAG_VEL_F16
        | export::BFLUID_V2_FLAG_SPHERES_QUANTIZED
        | export::BFLUID_V2_FLAG_WW_POS_QUANTIZED
        | export::BFLUID_V2_FLAG_WW_VEL_F16;
    const AMBIGUOUS_WW_FLAGS: u32 = export::BFLUID_V2_FLAG_WW_RADIUS_U16
        | export::BFLUID_V2_FLAG_WW_LIFETIME_F16
        | export::BFLUID_V2_FLAG_WW_DERIVE_LIFE;
    let mask = if from_visually_lossless {
        LOSSY_FLAGS | AMBIGUOUS_WW_FLAGS
    } else {
        LOSSY_FLAGS
    };
    flags & mask != 0
}

/// Returns `true` if a `BSAT` v2 payload uses any `ScaledF16ShufZstd` column.
fn bsat_v2_has_scaled_f16(bytes: &[u8]) -> FluidResult<bool> {
    let (version, _, _, columns) = read_scalars_header(bytes)?;
    if version != SCALAR_VERSION_V2 {
        return Ok(false);
    }
    let mut offset = SCALAR_V2_HEADER_LEN;
    for _ in 0..columns {
        let name_len = codec::read_u32_le(bytes, &mut offset, "BSAT v2 column name")? as usize;
        let _ = codec::read_bytes(bytes, &mut offset, name_len, "BSAT v2 column name")?;
        let tag = codec::read_u8(bytes, &mut offset, "BSAT v2 column tag")?;
        match tag {
            SCALAR_TAG_ALL_ZERO => {}
            SCALAR_TAG_CONST_F32 => {
                let _ = codec::read_f32_le(bytes, &mut offset, "BSAT v2 const")?;
            }
            SCALAR_TAG_F32_SHUF_ZSTD => {
                let _ = codec::read_chunk_slice(bytes, &mut offset, "BSAT v2 f32 chunk")?;
            }
            SCALAR_TAG_SCALED_F16_SHUF_ZSTD => return Ok(true),
            other => return Err(invalid(format!("unknown liquid scalar encoding tag {other}"))),
        }
    }
    Ok(false)
}

/// Swap a set of already-written files from `stage` into `dir`, backing up each
/// overwritten destination in `backup` and rolling back every completed rename
/// if any step fails. If rollback itself fails, `backup` is preserved on disk
/// via `TempDir::keep` and its path is reported so originals are never lost.
fn commit_staged_files(dir: &Path, stage: &Path, names: &[String]) -> FluidResult<()> {
    let backup = tempfile::tempdir_in(dir)?;
    let mut moved: Vec<(&str, bool)> = Vec::with_capacity(names.len());
    let finish_failure = |backup: tempfile::TempDir,
                          moved: &[(&str, bool)],
                          pending_restore: Option<&str>,
                          cause: std::io::Error|
     -> FluidError {
        let mut restore_errors = Vec::new();
        if let Some(name) = pending_restore
            && let Err(err) = fs::rename(backup.path().join(name), dir.join(name))
        {
            restore_errors.push(format!("{name}: {err}"));
        }
        for &(name, had_orig) in moved.iter().rev() {
            let dst = dir.join(name);
            let res = if had_orig {
                fs::rename(backup.path().join(name), &dst)
            } else {
                fs::remove_file(&dst)
            };
            if let Err(err) = res {
                restore_errors.push(format!("{name}: {err}"));
            }
        }
        if restore_errors.is_empty() {
            cause.into()
        } else {
            let kept = backup.keep();
            FluidError::Io(std::io::Error::other(format!(
                "repack commit failed ({cause}) and rollback failed for [{}]; original files preserved in {}",
                restore_errors.join(", "),
                kept.display()
            )))
        }
    };
    for name in names {
        let src = stage.join(name);
        let dst = dir.join(name);
        let bak = backup.path().join(name);
        let had_orig = match fs::symlink_metadata(&dst) {
            Ok(_) => true,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
            Err(err) => return Err(finish_failure(backup, &moved, None, err)),
        };
        if had_orig && let Err(err) = fs::rename(&dst, &bak) {
            return Err(finish_failure(backup, &moved, None, err));
        }
        if let Err(err) = fs::rename(&src, &dst) {
            return Err(finish_failure(
                backup,
                &moved,
                had_orig.then_some(name.as_str()),
                err,
            ));
        }
        moved.push((name.as_str(), had_orig));
    }
    Ok(())
}

/// Repack a v1 `BFLD`/`BSAT` sequence directory in place as v2.
///
/// Every replacement payload and the resealed manifest are staged inside a
/// temporary sibling directory on the same filesystem before swapping files
/// into place with backup/rollback, so an encode error or out-of-space write
/// leaves the original sequence intact. Samples that are already v2 under the
/// requested compression mode are left untouched (idempotent).
pub fn repack_sequence_dir(dir: &Path, options: &RepackOptions) -> FluidResult<RepackReport> {
    if let Some(step) = options.pos_step
        && (!step.is_finite() || step <= 0.0)
    {
        return Err(invalid("repack pos_step must be finite and positive"));
    }
    if let Some(transform) = &options.transform {
        transform.validate()?;
    }
    if options.surface_scale == Some(0) {
        return Err(invalid("repack surface_scale must be positive"));
    }
    let mut seq = Sequence::open(dir)?;
    let voxel_size = (0..3).fold(0.0f32, |acc, axis| {
        let extent = seq.domain_max[axis] - seq.domain_min[axis];
        let cell = extent / seq.resolution[axis].max(1) as f32;
        acc.max(cell)
    });
    let pos_step = options.pos_step.or_else(|| {
        let scale = options.surface_scale.unwrap_or(2).max(1) as f32;
        let step = (voxel_size / scale) / 1024.0;
        (step.is_finite() && step > 0.0).then_some(step)
    });
    let same_compression = seq.output.compression == options.compression;
    for layer in [Layer::Liquid, Layer::Spray] {
        if let Some(samples) = seq.layers.get(&layer) {
            for sample in samples {
                let data = Sequence::checked_bytes(dir, layer, sample)?;
                let hdr = export::read_bfluid_header(&data)?;
                if hdr.frame != sample.frame {
                    return Err(invalid(format!(
                        "wrong {} frame {} in sample frame {}",
                        layer.name(),
                        hdr.frame,
                        sample.frame
                    )));
                }
                let from_vl = seq.output.compression == CacheCompression::VisuallyLossless;
                if options.compression == CacheCompression::Lossless
                    && hdr.version == export::BFLUID_VERSION_V2
                    && bfluid_v2_is_quantized(hdr.flags, from_vl)
                {
                    return Err(invalid(format!(
                        "cannot losslessly repack already-quantized {} frame {}",
                        layer.name(),
                        sample.frame
                    )));
                }
                let sbytes = seq.checked_scalar_bytes(dir, layer, sample)?;
                if options.compression == CacheCompression::Lossless
                    && let Some(sb) = &sbytes
                    && bsat_v2_has_scaled_f16(sb)?
                {
                    return Err(invalid(format!(
                        "cannot losslessly repack already-quantized {} scalars for frame {}",
                        layer.name(),
                        sample.frame
                    )));
                }
            }
        }
    }
    let stage = tempfile::tempdir_in(dir)?;
    let mut staged_names: Vec<String> = Vec::new();
    let mut report = RepackReport::default();
    for layer in [Layer::Liquid, Layer::Spray] {
        let Some(mut track) = seq.layers.remove(&layer) else {
            continue;
        };
        for sample in &mut track {
            let data = Sequence::checked_bytes(dir, layer, sample)?;
            let sdata = seq.checked_scalar_bytes(dir, layer, sample)?;
            let orig_b_len = data.len();
            let orig_s_len = sdata.as_ref().map_or(0, Vec::len);
            report.bytes_before = report
                .bytes_before
                .saturating_add(orig_b_len as u64)
                .saturating_add(orig_s_len as u64);

            let hdr = export::read_bfluid_header(&data)?;
            let shdr = sdata
                .as_ref()
                .map(|sb| read_scalars_header(sb))
                .transpose()?;
            let is_liquid_mesh = layer == Layer::Liquid && !seq.output.no_mesh;
            let keep_bfluid = same_compression && hdr.version == export::BFLUID_VERSION_V2;
            let scalars_already_v2 = match shdr {
                None => true,
                Some((ver, _, _, _)) => ver == SCALAR_VERSION_V2,
            };
            if keep_bfluid && scalars_already_v2 {
                report.bytes_after = report
                    .bytes_after
                    .saturating_add(orig_b_len as u64)
                    .saturating_add(orig_s_len as u64);
                continue;
            }

            let (new_bfluid, new_scalars): (Option<Vec<u8>>, Option<Vec<u8>>) = if is_liquid_mesh {
                if keep_bfluid {
                    // Mixed-version sample: keep the existing v2 BFLD bytes
                    // and vertex order untouched; upgrade only the scalar file.
                    let sb = sdata.as_deref().expect("checked above");
                    let mc_v = hdr.mc_vertices;
                    let sc = hdr.sphere_count;
                    let (mut cols, stored) =
                        decode_liquid_scalars(sb, sample.frame, mc_v, sc, false)?;
                    let expanded_len = sc
                        .checked_mul(BALLISTIC_SPHERE_VERTICES)
                        .and_then(|n| mc_v.checked_add(n))
                        .ok_or_else(|| invalid("liquid scalar count overflow"))?;
                    if sc > 0 && !cols.is_empty() && stored == expanded_len {
                        collapse_sphere_scalars(&mut cols, mc_v, sc, options.compression)?;
                    }
                    let target_n = match cols.first() {
                        Some((_, vals)) => vals.len(),
                        None => mc_v
                            .checked_add(sc)
                            .ok_or_else(|| invalid("liquid scalar count overflow"))?,
                    };
                    (
                        None,
                        Some(encode_scalars_v2_bytes(
                            sample.frame,
                            target_n,
                            &cols,
                            options.compression,
                        )?),
                    )
                } else {
                    let mut parts = export::read_bfluid_parts_bytes(&data)?;
                    // Preserve the stored transform for existing v2 payloads so
                    // compact ballistic spheres are never silently rotated.
                    let transform = if parts.version == export::BFLUID_VERSION_V2 {
                        parts.transform
                    } else {
                        match options.transform {
                            Some(transform) => transform,
                            None => infer_trailing_sphere_transform(&parts.mesh)
                                .unwrap_or_else(DomainTransform::identity),
                        }
                    };
                    let (mut cols, mut was_expanded) = match &sdata {
                        Some(sb) => {
                            let mc = parts.mesh.vertex_count();
                            let sc = parts.ballistic_spheres.len();
                            let (cols, stored) =
                                decode_liquid_scalars(sb, sample.frame, mc, sc, false)?;
                            let expanded_len = sc
                                .checked_mul(BALLISTIC_SPHERE_VERTICES)
                                .and_then(|n| mc.checked_add(n))
                                .ok_or_else(|| invalid("liquid scalar count overflow"))?;
                            (cols, stored == expanded_len)
                        }
                        None => (Vec::new(), false),
                    };
                    if parts.ballistic_spheres.is_empty() {
                        let (mc_v, mc_i, spheres) = split_trailing_ballistic_spheres(
                            &parts.mesh,
                            &transform,
                            options.compression == CacheCompression::Lossless,
                        );
                        if !spheres.is_empty() {
                            parts.mesh.positions.truncate(mc_v);
                            parts.mesh.normals.truncate(mc_v);
                            parts.mesh.velocities.truncate(mc_v);
                            parts.mesh.indices.truncate(mc_i);
                            report.spheres_extracted += spheres.len();
                            parts.ballistic_spheres = spheres;
                            was_expanded = true;
                        }
                    }
                    let mc_v = parts.mesh.vertex_count();
                    let sc = parts.ballistic_spheres.len();
                    // Keep original vertex order when an indexed OBJ/PLY sidecar
                    // exists so the sidecar stays aligned with the BFLD/BSAT pair.
                    let can_reorder = options.reorder_mesh && sample.sidecar.is_none();
                    if can_reorder && let Some(remap) = parts.mesh.optimize_for_cache()? {
                        for (_, vals) in &mut cols {
                            if vals.len() < mc_v {
                                return Err(invalid(
                                    "liquid scalar cache shorter than MC vertex count",
                                ));
                            }
                            let mut new_head = codec::try_vec_repeat(
                                0.0f32,
                                mc_v,
                                "liquid scalar reorder buffer",
                            )?;
                            for (old, &new_idx) in remap.iter().enumerate() {
                                let value = *vals.get(old).ok_or_else(|| {
                                    invalid("mesh reorder remap exceeds scalar cache")
                                })?;
                                let slot = new_head.get_mut(new_idx as usize).ok_or_else(|| {
                                    invalid("mesh reorder remap index exceeds scalar cache")
                                })?;
                                *slot = value;
                            }
                            vals[..mc_v].copy_from_slice(&new_head);
                        }
                    }
                    if sc > 0 && !cols.is_empty() && was_expanded {
                        collapse_sphere_scalars(&mut cols, mc_v, sc, options.compression)?;
                    }
                    let opts = export::BfluidWriteOptions {
                        compression: options.compression,
                        pos_step,
                        transform,
                        ..Default::default()
                    };
                    let cache_frame = BfluidFrame {
                        frame: sample.frame,
                        mesh: parts.mesh,
                        whitewater: parts.whitewater,
                    };
                    let encoded_bfluid = export::write_bfluid_v2_bytes(
                        &cache_frame,
                        &parts.ballistic_spheres,
                        &opts,
                    )?;
                    let encoded_scalars = if sdata.is_some() {
                        let target_n = match cols.first() {
                            Some((_, vals)) => vals.len(),
                            None => mc_v
                                .checked_add(sc)
                                .ok_or_else(|| invalid("liquid scalar count overflow"))?,
                        };
                        Some(encode_scalars_v2_bytes(
                            sample.frame,
                            target_n,
                            &cols,
                            options.compression,
                        )?)
                    } else {
                        None
                    };
                    (Some(encoded_bfluid), encoded_scalars)
                }
            } else {
                let drops = hdr.whitewater_count;
                let encoded_bfluid = if keep_bfluid {
                    None
                } else {
                    let parts = export::read_bfluid_parts_bytes(&data)?;
                    let transform = if parts.version == export::BFLUID_VERSION_V2 {
                        parts.transform
                    } else {
                        options.transform.unwrap_or(parts.transform)
                    };
                    let opts = export::BfluidWriteOptions {
                        compression: options.compression,
                        pos_step,
                        transform,
                        ..Default::default()
                    };
                    let mesh = if layer == Layer::Spray {
                        FluidMesh::default()
                    } else {
                        parts.mesh
                    };
                    let cache_frame = BfluidFrame {
                        frame: sample.frame,
                        mesh,
                        whitewater: parts.whitewater,
                    };
                    Some(export::write_bfluid_v2_bytes(&cache_frame, &[], &opts)?)
                };
                let encoded_scalars = if let Some(sb) = &sdata
                    && !(same_compression && scalars_already_v2)
                {
                    let (mut cols, stored) = decode_drop_scalars(sb, sample.frame, drops)?;
                    if drops > 0 && stored > drops {
                        let stride = stored / drops;
                        let can_collapse = cols.iter().all(|(_, vals)| {
                            vals.chunks_exact(stride).all(|chunk| {
                                chunk.iter().all(|v| v.to_bits() == chunk[0].to_bits())
                            })
                        });
                        if can_collapse {
                            for (_, vals) in &mut cols {
                                *vals = vals.iter().step_by(stride).copied().collect();
                            }
                        }
                    }
                    let target_n = cols.first().map_or(drops, |(_, vals)| vals.len());
                    Some(encode_scalars_v2_bytes(
                        sample.frame,
                        target_n,
                        &cols,
                        options.compression,
                    )?)
                } else {
                    None
                };
                (encoded_bfluid, encoded_scalars)
            };

            let after_b_len = if let Some(encoded) = new_bfluid {
                let name = layer.file(sample.frame);
                let len = encoded.len();
                fs::write(stage.path().join(&name), &encoded)?;
                staged_names.push(name);
                sample.bytes = len;
                sample.blake3 = digest(&encoded);
                report.frames_repacked += 1;
                len
            } else {
                orig_b_len
            };
            let after_s_len = if let Some(encoded) = new_scalars {
                let name = scalar_file(layer, sample.frame);
                let len = encoded.len();
                fs::write(stage.path().join(&name), &encoded)?;
                staged_names.push(name);
                sample.scalars = Some(ScalarCache {
                    bytes: len,
                    blake3: digest(&encoded),
                });
                report.scalar_files_repacked += 1;
                len
            } else {
                orig_s_len
            };
            report.bytes_after = report
                .bytes_after
                .saturating_add(after_b_len as u64)
                .saturating_add(after_s_len as u64);
        }
        seq.layers.insert(layer, track);
    }
    let manifest_changed = !same_compression;
    if !same_compression {
        seq.output.compression = options.compression;
        let mut hasher = blake3::Hasher::new();
        hasher.update(seq.recipe.as_bytes());
        hasher.update(b":repack-compression:");
        hasher.update(match options.compression {
            CacheCompression::VisuallyLossless => b"visually_lossless",
            CacheCompression::Lossless => b"lossless",
        });
        seq.recipe = hasher.finalize().to_hex().to_string();
    }
    if !staged_names.is_empty() || manifest_changed {
        seq.seal(stage.path())?;
        staged_names.push(MANIFEST.to_owned());
        commit_staged_files(dir, stage.path(), &staged_names)?;
    }
    Ok(report)
}

fn collapse_sphere_scalars(
    cols: &mut PointFields,
    mc_v: usize,
    sc: usize,
    compression: CacheCompression,
) -> FluidResult<()> {
    let tail_span = sc
        .checked_mul(BALLISTIC_SPHERE_VERTICES)
        .ok_or_else(|| invalid("liquid scalar count overflow"))?;
    let tail_end = mc_v
        .checked_add(tail_span)
        .ok_or_else(|| invalid("liquid scalar count overflow"))?;
    let lossless = compression == CacheCompression::Lossless;
    let all_identical = cols.iter().all(|(_, vals)| {
        vals.len() >= tail_end
            && vals[mc_v..tail_end]
                .as_chunks::<BALLISTIC_SPHERE_VERTICES>()
                .0
                .iter()
                .take(sc)
                .all(|chunk| chunk.iter().all(|v| v.to_bits() == chunk[0].to_bits()))
    });
    if !lossless || all_identical {
        for (_, vals) in cols {
            if vals.len() < tail_end {
                return Err(invalid(
                    "liquid scalar cache shorter than ballistic sphere expansion",
                ));
            }
            let mut collapsed = codec::try_vec_with_capacity(sc, "collapsed ballistic scalars")?;
            for chunk in vals[mc_v..tail_end]
                .as_chunks::<BALLISTIC_SPHERE_VERTICES>()
                .0
                .iter()
                .take(sc)
            {
                let value = if chunk.iter().all(|v| v.to_bits() == chunk[0].to_bits()) {
                    chunk[0]
                } else {
                    (chunk.iter().map(|&v| f64::from(v)).sum::<f64>()
                        / BALLISTIC_SPHERE_VERTICES as f64) as f32
                };
                collapsed.push(value);
            }
            for (dst, &value) in vals[mc_v..mc_v + sc].iter_mut().zip(&collapsed) {
                *dst = value;
            }
            vals.truncate(mc_v + sc);
        }
    }
    Ok(())
}

impl Sidecar {
    fn extension(self) -> &'static str {
        match self {
            Self::Obj => "obj",
            Self::Ply => "ply",
        }
    }
}

fn encode_grid(header: [u32; 4], cells: &[[f32; 4]]) -> FluidResult<Vec<u8>> {
    // Like components compress together; the thickness and wet mask are
    // contiguous float maps rather than interleaved particle records.
    let mut planes = Vec::with_capacity(4 * cells.len());
    for lane in 0..4 {
        planes.extend(cells.iter().map(|c| c[lane].to_bits().to_le()));
    }
    let src = bytemuck::cast_slice(&planes);
    let mut bytes = vec![0; 16 + zlib_rs::compress_bound(src.len())];
    bytes[..16].copy_from_slice(bytemuck::bytes_of(&header.map(u32::to_le)));
    let config = zlib_rs::DeflateConfig {
        level: 3,
        ..Default::default()
    };
    let (compressed, status) = zlib_rs::compress_slice(&mut bytes[16..], src, config);
    if status != zlib_rs::ReturnCode::Ok {
        return Err(invalid(format!("grid compression failed: {status:?}")));
    }
    let len = 16 + compressed.len();
    bytes.truncate(len);
    Ok(bytes)
}

fn decode_grid(header: [u32; 4], bytes: &[u8]) -> FluidResult<Vec<[f32; 4]>> {
    if bytes.len() < 16
        || !header
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .eq(bytes[..16].iter().copied())
    {
        return Err(invalid("wrong grid layer, version, dimensions or frame"));
    }
    // Dimensions are validated by the layer config before decompression.
    let count = header[2] as usize * header[3] as usize;
    let mut planes = vec![0u32; 4 * count];
    let mut decoder = Inflate::new(true, 15);
    let status = decoder
        .decompress(
            &bytes[16..],
            bytemuck::cast_slice_mut(&mut planes),
            InflateFlush::Finish,
        )
        .map_err(|e| invalid(format!("invalid grid data: {e:?}")))?;
    if status != Status::StreamEnd
        || decoder.total_in() != (bytes.len() - 16) as u64
        || decoder.total_out() != count as u64 * 16
    {
        return Err(invalid("truncated or oversized grid"));
    }
    Ok((0..count)
        .map(|i| std::array::from_fn(|lane| f32::from_bits(u32::from_le(planes[lane * count + i]))))
        .collect())
}

/// Tiny deterministic farm fixture using the real cache writers, without a GPU.
#[cfg(feature = "test-hooks")]
pub fn write_test_take(dir: &Path) -> FluidResult<()> {
    use crate::{
        DomainConfig, GpuWhitewater,
        wetting::{Face, Receiver},
    };
    let mut session = FluidSession::new();
    let mut domain = DomainConfig::default();
    domain.liquid.whitewater.enabled = true;
    domain.liquid.foam.enabled = true;
    session.init_domain(domain)?;
    session.add_obstacle(
        serde_json::from_value(json!({
            "id":"wall","shape":{"Box":{"center":[0.,0.,1.],"half_extents":[0.5,0.1,0.8]}},
            "linear_velocity":[0,0,0],"angular_velocity":[0,0,0],"enabled":true,"sticky":true
        }))
        .unwrap(),
    )?;
    session.set_receivers(&[Receiver {
        collider: "wall".into(),
        face: Face::PositiveY,
        resolution: [8; 2],
    }])?;
    session.attach_thin_film(ThinFilmConfig {
        resolution: [8; 2],
        ..Default::default()
    })?;
    session.attach_shallow_water(ShallowWaterConfig {
        resolution: [8; 2],
        ..Default::default()
    })?;
    let mut seq = Sequence::new(
        &session,
        1,
        4,
        Output {
            stride: 2,
            ..Default::default()
        },
    )?;
    for frame in [1, 3] {
        let x = frame as f32;
        let mesh = FluidMesh {
            positions: vec![[x, 0., 0.], [0., 1., 0.], [0., 0., 0.]],
            normals: vec![[0., 0., 1.]; 3],
            velocities: vec![[0.; 3]; 3],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        let liquid = BfluidFrame {
            frame,
            mesh,
            ..Default::default()
        };
        let bytes = export::write_bfluid_bytes(&liquid)?;
        let surface = Surface {
            mesh: liquid.mesh,
            scalars: vec![("foam_density", vec![x / 4.; 3])],
        };
        seq.record(dir, Layer::Liquid, frame, Some(&surface), &bytes)?;
        let spray = BfluidFrame {
            frame,
            whitewater: vec![GpuWhitewater {
                pos_life: [x, 0., 0., 1.],
                vel_kind: [0., 1., 0., 1.],
                meta: [0.01, 2., 0., 7.],
            }],
            ..Default::default()
        };
        let mut drops = Surface::droplets(&spray.whitewater, seq.fps)?;
        let spray_vertices = drops.mesh.vertex_count();
        drops
            .scalars
            .extend(DROP_FIELDS.map(|name| (name, vec![0.02; spray_vertices])));
        seq.record(
            dir,
            Layer::Spray,
            frame,
            Some(&drops),
            &export::write_bfluid_bytes(&spray)?,
        )?;
        for layer in [Layer::Wetting, Layer::ThinFilm, Layer::ShallowWater] {
            let cells = [[0.01 * x, 0., 0., 0.1]; 64];
            let surface = seq.grid_surface(layer, frame, &cells)?;
            let bytes = encode_grid(seq.header(layer, frame)?, &cells)?;
            seq.record(dir, layer, frame, Some(&surface), &bytes)?;
        }
    }
    seq.seal(dir)
}

#[cfg(test)]
mod tests {
    #[test]
    fn explicit_pool_depth_uses_cell_momenta_before_and_after_bed_transfer() {
        use crate::capillary::{CapillaryConfig, Pool};
        let cfg = ShallowWaterConfig {
            resolution: [8, 8],
            bed: vec![0.1; 64],
            capillary: Some(CapillaryConfig {
                pool: Some(Pool {
                    center: [0.; 2],
                    radii: [1.; 2],
                    depth_m: None,
                }),
                depth_m: 0.0015,
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut transferred = cfg.clone();
        transferred.capillary.as_mut().unwrap().bed = std::mem::take(&mut transferred.bed);
        for cfg in [cfg, transferred] {
            let mut session = fixture();
            session.attach_shallow_water(cfg.clone()).unwrap();
            let layer = Layer::ShallowWater;
            let seq = Sequence::new(
                &session,
                1,
                1,
                Output {
                    layers: Some(vec![layer]),
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(seq.header(layer, 1).unwrap()[0].to_le_bytes(), *b"SC02");
            let mut cells = [[0.; 4]; 128];
            cells[..64].fill([0.0015, 0.0015, 0., 0.]);
            cells[1][1] = -0.0015;
            assert_eq!(cfg.velocity(&cells, 1), [-1., 0.]);
            assert_eq!(
                cfg.surface(&cells).mesh.velocities,
                seq.grid_surface(layer, 1, &cells).unwrap().mesh.velocities
            );
        }
    }

    #[test]
    fn v9_terrain_pool_seeks_stored_sc02_but_distinguishes_new_fills() {
        use crate::capillary::{CapillaryConfig, Pool};
        let layer = Layer::ShallowWater;
        let take = |local_depth_m| {
            let mut session = fixture();
            session
                .attach_shallow_water(ShallowWaterConfig {
                    resolution: [8, 8],
                    bed: vec![0.; 64],
                    base_depth_m: 0.002,
                    capillary: Some(CapillaryConfig {
                        pool: Some(Pool {
                            center: [0.; 2],
                            radii: [1.; 2],
                            depth_m: None,
                        }),
                        local_depth_m,
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .unwrap();
            Sequence::new(
                &session,
                1,
                1,
                Output {
                    layers: Some(vec![layer]),
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let mut head = take(None);
        let film = take(Some(0.0018));
        assert_ne!(head.recipe, film.recipe);
        assert_eq!(head.header(layer, 1).unwrap()[0].to_le_bytes(), *b"SC01");
        // v0.7.3 stored cell momenta even when local_depth_m was absent.
        // Alternating momenta would cancel if decoded as face discharges.
        let mut cells = [[0.; 4]; 128];
        for (i, c) in cells[..64].iter_mut().enumerate() {
            *c = [0.002, if i % 2 == 0 { 0.002 } else { -0.002 }, 0., 0.];
        }
        let stored = film.header(layer, 1).unwrap();
        assert_eq!(stored[0].to_le_bytes(), *b"SC02");
        let expected = film.grid_surface(layer, 1, &cells).unwrap();
        let dir = tempfile::tempdir().unwrap();
        head.record(
            dir.path(),
            layer,
            1,
            Some(&expected),
            &encode_grid(stored, &cells).unwrap(),
        )
        .unwrap();
        head.seal(dir.path()).unwrap();
        let loaded = Sequence::open(dir.path())
            .unwrap()
            .load(dir.path(), layer, 1)
            .unwrap();
        assert_eq!(loaded.mesh.velocities, expected.mesh.velocities);
    }

    use super::*;
    use crate::DomainConfig;
    use std::collections::HashMap;

    fn fixture() -> FluidSession {
        let mut session = FluidSession::new();
        session.init_domain(DomainConfig::default()).unwrap();
        session
            .attach_thin_film(ThinFilmConfig {
                resolution: [8, 8],
                ..Default::default()
            })
            .unwrap();
        session
            .attach_shallow_water(ShallowWaterConfig {
                resolution: [8, 8],
                ..Default::default()
            })
            .unwrap();
        session
    }

    #[test]
    fn film_closes_dry_rims_even_at_diagonal_contacts() {
        let cfg = ThinFilmConfig {
            resolution: [8, 8],
            ..Default::default()
        };
        let mut cells = [[0.0; 4]; 64];
        for (u, v) in [(0, 0), (2, 2), (4, 4), (4, 5), (5, 4)] {
            cells[u + 8 * v] = [0.0005, 0.0, -0.0001, 0.7];
        }
        let Surface { mesh, scalars } = cfg.surface(&cells, 1e-6, 1.0);
        assert!(mesh.triangle_count() > 40);
        assert!(scalars[0].1.contains(&0.0005));
        assert!(scalars[1].1.contains(&0.7));
        assert!(scalars.iter().all(|(_, v)| v.len() == mesh.vertex_count()));
        let mut edges = HashMap::new();
        for &[a, b, c] in mesh.indices.as_chunks::<3>().0 {
            for (p, q) in [(a, b), (b, c), (c, a)] {
                assert_ne!(mesh.positions[p as usize], mesh.positions[q as usize]);
                *edges.entry((p, q)).or_insert(0) += 1;
            }
        }
        for (&(a, b), &count) in &edges {
            assert_eq!(count, 1);
            assert_eq!(edges.get(&(b, a)), Some(&1));
        }
        assert!(
            mesh.normals
                .iter()
                .all(|n| (n.iter().map(|c| c * c).sum::<f32>() - 1.0).abs() < 1e-5)
        );
    }

    #[test]
    fn rejects_unsupported_versions_and_enforces_grid_topology() {
        let session = fixture();
        let mut seq = Sequence::new(
            &session,
            1,
            1,
            Output {
                layers: Some(vec![Layer::ThinFilm]),
                ..Output::default()
            },
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let mut cells = [[0.; 4]; 64];
        cells[27] = [0.0006, 0., 0., 1.];
        let surface = seq.grid_surface(Layer::ThinFilm, 1, &cells).unwrap();
        let bytes = encode_grid(seq.header(Layer::ThinFilm, 1).unwrap(), &cells).unwrap();
        seq.record(dir.path(), Layer::ThinFilm, 1, Some(&surface), &bytes)
            .unwrap();
        for bad in [0, 1, 2, 3, 4, 5, 6, 7, 8, VERSION + 1] {
            seq.version = bad;
            assert!(seq.seal(dir.path()).is_err(), "seal accepted version {bad}");
            let index = Index {
                sequence: &seq,
                blake3: digest(&encode(&seq).unwrap()),
            };
            publish(dir.path(), MANIFEST, &encode(&index).unwrap()).unwrap();
            let err = Sequence::open(dir.path()).unwrap_err().to_string();
            assert!(
                err.contains("unsupported fluid sequence version"),
                "unexpected error for version {bad}: {err}"
            );
        }
        seq.version = VERSION;
        seq.seal(dir.path()).unwrap();
        let loaded = Sequence::open(dir.path())
            .unwrap()
            .load(dir.path(), Layer::ThinFilm, 1)
            .unwrap();
        assert_eq!(loaded.mesh.open_boundary_stats(), (0, 0));
        // Manifests must enforce topology counts as well as the payload digest.
        let sample = &mut seq.layers.get_mut(&Layer::ThinFilm).unwrap()[0];
        sample.vertices = 18;
        sample.triangles = 32;
        seq.seal(dir.path()).unwrap();
        assert!(
            Sequence::open(dir.path())
                .unwrap()
                .load(dir.path(), Layer::ThinFilm, 1)
                .is_err()
        );
    }

    #[test]
    fn checked_grids_seek_holds_empties_and_deformed_waves_without_a_gpu() {
        let session = fixture();
        let output = Output {
            layers: Some(vec![Layer::ThinFilm, Layer::ShallowWater]),
            preroll: 3,
            stride: 2,
            ..Default::default()
        };
        let mut seq = Sequence::new(&session, 12, 17, output).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let frames: Vec<_> = (0..seq.steps().unwrap())
            .filter_map(|step| seq.frame_at(step))
            .collect();
        assert_eq!(frames, [12, 14, 16]);
        for frame in frames {
            let mut film = [[0.0; 4]; 64];
            if frame != 14 {
                film[frame as usize] = [0.001, 0.0, -0.0002, 0.9];
            }
            let mut waves = [[0.45, 0.0, 0.0, -0.45]; 64];
            waves[frame as usize][0] += 0.02;
            for (layer, cells) in [(Layer::ThinFilm, film), (Layer::ShallowWater, waves)] {
                let header = seq.header(layer, frame).unwrap();
                let bytes = encode_grid(header, &cells).unwrap();
                assert!(decode_grid(header, &bytes[..bytes.len() - 1]).is_err());
                assert!(decode_grid(seq.header(layer, frame + 1).unwrap(), &bytes).is_err());
                assert_eq!(decode_grid(header, &bytes).unwrap(), cells);
                let surface = seq.grid_surface(layer, frame, &cells).unwrap();
                seq.record(root, layer, frame, Some(&surface), &bytes)
                    .unwrap();
            }
        }
        seq.seal(root).unwrap();
        let reopened = Sequence::open(root).unwrap();
        reopened.verify(root, None).unwrap();
        let film = |f| reopened.load(root, Layer::ThinFilm, f).unwrap().mesh;
        assert_ne!(film(17).positions, film(12).positions);
        assert_eq!(film(12).positions, film(13).positions);
        assert!(film(15).is_empty());
        let wave = reopened.load(root, Layer::ShallowWater, 16).unwrap();
        assert_eq!(wave.mesh.vertex_count(), 64);
        assert!(wave.mesh.positions[16][2] > 0.01);
        assert!(wave.scalars[1].1[16] > 0.4);
        assert!(wave.mesh.normals[17][0] > 0.0);
        assert!(reopened.load(root, Layer::Liquid, 12).is_err());
        assert!(reopened.load(root, Layer::ThinFilm, 18).is_err());
        let path = root.join(Layer::ThinFilm.file(14));
        let mut bytes = fs::read(&path).unwrap();
        bytes[16] ^= 1;
        fs::write(&path, bytes).unwrap();
        assert!(reopened.verify(root, None).is_err());
        fs::remove_file(path).unwrap();
        assert!(
            reopened
                .load(root, Layer::ThinFilm, 15)
                .unwrap_err()
                .to_string()
                .contains("0014")
        );
    }

    #[test]
    fn a_partial_take_or_changed_recipe_cannot_be_reused() {
        let mut session = FluidSession::new();
        session.init_domain(DomainConfig::default()).unwrap();
        let mut seq = Sequence::new(&session, 1, 2, Output::default()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for frame in [1, 2] {
            assert!(seq.seal(root).is_err());
            let data = export::write_bfluid_bytes(&BfluidFrame {
                frame,
                ..Default::default()
            })
            .unwrap();
            for layer in [Layer::Liquid, Layer::Spray] {
                seq.record(root, layer, frame, Some(&Surface::default()), &data)
                    .unwrap();
            }
        }
        seq.seal(root).unwrap();
        let old = Sequence::open(root).unwrap();
        old.verify(root, None).unwrap();
        assert!(old.load(root, Layer::Liquid, 1).unwrap().mesh.is_empty());
        session
            .init_domain(DomainConfig {
                fps: 40.0,
                ..Default::default()
            })
            .unwrap();
        assert_ne!(
            old.recipe,
            Sequence::new(&session, 1, 2, Output::default())
                .unwrap()
                .recipe
        );
        let mut index: Value =
            serde_json::from_slice(&fs::read(root.join(MANIFEST)).unwrap()).unwrap();
        index["sequence"]["fps"] = json!(40);
        fs::write(root.join(MANIFEST), index.to_string()).unwrap();
        assert!(Sequence::open(root).is_err());
    }

    #[test]
    fn invalid_output_selection_fails_before_stepping() {
        let session = fixture();
        for output in [
            Output {
                layers: Some(vec![Layer::Vdb]),
                ..Default::default()
            },
            Output {
                layers: Some(vec![Layer::ThinFilm; 2]),
                ..Default::default()
            },
            Output {
                layers: Some(vec![]),
                ..Default::default()
            },
            Output {
                stride: 0,
                ..Default::default()
            },
            Output {
                preroll: u32::MAX,
                ..Default::default()
            },
        ] {
            assert!(Sequence::new(&session, 1, 3, output).is_err());
        }
    }
    #[test]
    fn wall_clipped_spray_keeps_volume() {
        let [x, y, z] = droplet_axes(1., 0., 6., 2.);
        assert_eq!(z, 2.);
        assert_eq!(x, y);
        assert!((x * y * z - 1.).abs() <= f32::EPSILON);
        assert_eq!(droplet_axes(1., 0., 6., 0.), [0.; 3]);
        assert_eq!(droplet_axes(1., 0., 6., 0.5), [0.5; 3]);
        for kind in [1., 2.] {
            assert_eq!(droplet_axes(1., kind, 6., 2.), [1.; 3]);
        }
    }

    #[test]
    fn smooth_droplets_are_closed_manifold_and_volume_preserving() {
        let r = 0.02_f32;
        let sphere = crate::GpuWhitewater {
            pos_life: [0.0, 0.0, 0.0, 0.5],
            vel_kind: [0.0, 0.0, 0.0, 0.0],
            meta: [r, 1.0, 0.0, 0.0],
        };
        let fast_air = crate::GpuWhitewater {
            pos_life: [0.0, 0.0, 0.0, 0.5],
            vel_kind: [0.0, 0.0, 8.0, 0.0],
            meta: [r, 1.0, 0.0, 0.0],
        };
        let fast_foam = crate::GpuWhitewater {
            pos_life: [0.0, 0.0, 0.0, 0.5],
            vel_kind: [0.0, 0.0, 8.0, 1.0],
            meta: [r, 1.0, 0.0, 0.0],
        };
        let fast_bubble = crate::GpuWhitewater {
            pos_life: [0.0, 0.0, 0.0, 0.5],
            vel_kind: [0.0, 0.0, 8.0, 2.0],
            meta: [r, 1.0, 0.0, 0.0],
        };

        let s_sphere = Surface::droplets(&[sphere], 24.0).unwrap();
        let s_air = Surface::droplets(&[fast_air], 24.0).unwrap();
        let s_foam = Surface::droplets(&[fast_foam], 24.0).unwrap();
        let s_bubble = Surface::droplets(&[fast_bubble], 24.0).unwrap();

        for surf in [&s_sphere, &s_air, &s_foam, &s_bubble] {
            assert_eq!(surf.mesh.vertex_count(), Surface::DROPLET_VERTICES);
            assert_eq!(surf.mesh.triangle_count(), Surface::DROPLET_TRIANGLES);
            assert_eq!(surf.mesh.normals.len(), Surface::DROPLET_VERTICES);
            // Watertight manifold: every directed half-edge has an opposite twin.
            let mut edges = std::collections::HashMap::<(u32, u32), usize>::new();
            for tri in surf.mesh.indices.as_chunks::<3>().0 {
                for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                    *edges.entry((a, b)).or_default() += 1;
                }
            }
            for (&(a, b), &count) in &edges {
                assert_eq!(count, 1, "non-manifold edge ({a}, {b})");
                assert_eq!(edges.get(&(b, a)), Some(&1), "open boundary ({a}, {b})");
            }
        }

        // Volume conservation: stretched airborne ellipsoid keeps the exact
        // discrete volume of the unstretched sphere (unlike 8-tri octahedra).
        let vol_sphere = s_sphere.mesh.signed_volume();
        let vol_air = s_air.mesh.signed_volume();
        let vol_foam = s_foam.mesh.signed_volume();
        let vol_bubble = s_bubble.mesh.signed_volume();
        assert!(vol_sphere > 0.0, "outward winding required: {vol_sphere}");
        assert!(
            ((vol_air / vol_sphere) - 1.0).abs() < 1e-4,
            "airborne ellipsoid must conserve volume: {vol_air} vs {vol_sphere}"
        );
        assert!(
            ((vol_foam / vol_sphere) - 1.0).abs() < 1e-4,
            "foam must remain spherical: {vol_foam} vs {vol_sphere}"
        );
        assert!(
            ((vol_bubble / vol_sphere) - 1.0).abs() < 1e-4,
            "bubble must remain spherical: {vol_bubble} vs {vol_sphere}"
        );
        // Airborne stretches along Z and narrows along X; foam & bubble stay spherical.
        let dist = |p: &[f32; 3], q: &[f32; 3]| {
            ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
        };
        let air_along = dist(&s_air.mesh.positions[0], &s_air.mesh.positions[1]);
        let air_across = dist(&s_air.mesh.positions[2], &s_air.mesh.positions[3]);
        assert!(air_along > air_across * 2.0, "{air_along} vs {air_across}");
        assert!(
            air_across < 2.0 * r,
            "transverse axis must narrow: {air_across}"
        );
        let foam_along = dist(&s_foam.mesh.positions[0], &s_foam.mesh.positions[1]);
        let foam_across = dist(&s_foam.mesh.positions[2], &s_foam.mesh.positions[3]);
        assert!((foam_along - foam_across).abs() < 1e-6);
    }

    #[test]
    fn legacy_loose_vertex_spray_loads_visible_droplets_and_spray_points() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let mut session = FluidSession::new();
        session.init_domain(DomainConfig::default()).unwrap();
        let mut seq = Sequence::new(
            &session,
            1,
            1,
            Output {
                layers: Some(vec![Layer::Liquid, Layer::Spray]),
                ..Default::default()
            },
        )
        .unwrap();
        let drops = vec![
            crate::GpuWhitewater {
                pos_life: [0.1, 0.2, 0.3, 0.5],
                vel_kind: [1.0, 0.0, 2.0, 0.0],
                meta: [0.015, 1.0, 0.0, 0.0],
            },
            crate::GpuWhitewater {
                pos_life: [-0.2, 0.1, 0.4, 0.8],
                vel_kind: [0.0, 0.5, 0.0, 1.0],
                meta: [0.012, 1.0, 0.0, 0.0],
            },
        ];
        let liquid_bytes = export::write_bfluid_bytes(&BfluidFrame {
            frame: 1,
            ..Default::default()
        })
        .unwrap();
        seq.record(
            root,
            Layer::Liquid,
            1,
            Some(&Surface::default()),
            &liquid_bytes,
        )
        .unwrap();
        // Record a legacy loose-vertex (1 vert/drop, 0 tris) spray sample.
        let legacy_points = Surface::spray_points(&drops).unwrap();
        let spray_bytes = export::write_bfluid_bytes(&BfluidFrame {
            frame: 1,
            whitewater: drops.clone(),
            ..Default::default()
        })
        .unwrap();
        seq.record(root, Layer::Spray, 1, Some(&legacy_points), &spray_bytes)
            .unwrap();
        seq.seal(root).unwrap();

        let opened = Sequence::open(root).unwrap();
        let loaded = opened.load(root, Layer::Spray, 1).unwrap();
        assert_eq!(
            loaded.mesh.vertex_count(),
            drops.len() * Surface::DROPLET_VERTICES
        );
        assert_eq!(
            loaded.mesh.triangle_count(),
            drops.len() * Surface::DROPLET_TRIANGLES
        );

        let cloud = opened.load_spray_points(root, 1).unwrap();
        assert_eq!(cloud.mesh.vertex_count(), drops.len());
        assert_eq!(cloud.mesh.triangle_count(), 0);
        assert_eq!(cloud.mesh.positions[0], [0.1, 0.2, 0.3]);
        assert_eq!(cloud.mesh.positions[1], [-0.2, 0.1, 0.4]);
    }

    #[test]
    fn bsat_v2_encodes_all_tags_and_rejects_corruption() {
        let frame = 7u32;
        let vc = 64usize;
        let zeros = vec![0.0f32; vc];
        let consts = vec![0.25f32; vc];
        let mut tiny = vec![0.0f32; vc];
        tiny[1] = f32::from_bits(1);
        tiny[2] = -f32::from_bits(3);
        let film: Vec<f32> = (0..vc).map(|i| 0.01 + i as f32 * 1.1e-4).collect();
        let scalars = vec![
            ("foam", zeros),
            ("mix_roughness", consts),
            ("mix_ior", tiny.clone()),
            ("film_radius", film.clone()),
        ];
        let bytes =
            encode_scalars_v2_bytes(frame, vc, &scalars, CacheCompression::VisuallyLossless)
                .unwrap();
        let (version, stored_frame, vertices, columns) = read_scalars_header(&bytes).unwrap();
        assert_eq!(
            (version, stored_frame, vertices, columns),
            (SCALAR_VERSION_V2, frame, vc, 4)
        );
        let mut offset = SCALAR_V2_HEADER_LEN;
        let mut tags = Vec::new();
        for _ in 0..columns {
            let name_len =
                u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            offset += 4 + name_len;
            let tag = bytes[offset];
            offset += 1;
            tags.push(tag);
            match tag {
                SCALAR_TAG_ALL_ZERO => {}
                SCALAR_TAG_CONST_F32 => offset += 4,
                SCALAR_TAG_F32_SHUF_ZSTD | SCALAR_TAG_SCALED_F16_SHUF_ZSTD => {
                    if tag == SCALAR_TAG_SCALED_F16_SHUF_ZSTD {
                        offset += 4;
                    }
                    offset += 1;
                    let len =
                        u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap()) as usize;
                    offset += 8 + len;
                }
                other => panic!("unexpected scalar tag {other}"),
            }
        }
        assert_eq!(offset, bytes.len());
        assert_eq!(
            tags,
            vec![
                SCALAR_TAG_ALL_ZERO,
                SCALAR_TAG_CONST_F32,
                SCALAR_TAG_F32_SHUF_ZSTD,
                SCALAR_TAG_SCALED_F16_SHUF_ZSTD,
            ]
        );
        let decoded = decode_scalars_bytes(&bytes, frame, vc).unwrap();
        assert!(decoded[0].1.iter().all(|v| v.to_bits() == 0));
        assert!(
            decoded[1]
                .1
                .iter()
                .all(|v| v.to_bits() == 0.25f32.to_bits())
        );
        for (a, b) in decoded[2].1.iter().zip(&tiny) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (i, (d, orig)) in decoded[3].1.iter().zip(&film).enumerate() {
            assert!(d.is_finite());
            assert!(d.abs() <= orig.abs(), "i={i} {d} > {orig}");
            assert!((d - orig).abs() <= orig.abs() * 5e-3, "i={i} {d} vs {orig}");
        }
        let mut live = scalars.clone();
        let inplace =
            encode_scalars_v2_inplace(frame, vc, &mut live, CacheCompression::VisuallyLossless)
                .unwrap();
        assert_eq!(inplace, bytes);
        for ((_, a), (_, b)) in live.iter().zip(&decoded) {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        let lossless =
            encode_scalars_v2_bytes(frame, vc, &scalars, CacheCompression::Lossless).unwrap();
        let dec_lossless = decode_scalars_bytes(&lossless, frame, vc).unwrap();
        for ((_, a), (_, b)) in scalars.iter().zip(&dec_lossless) {
            for (x, y) in a.iter().zip(b) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        let mut bad = bytes.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        let err = decode_scalars_bytes(&bad, frame, vc).unwrap_err();
        assert!(
            matches!(err, FluidError::InvalidGeometry(ref m) if m.contains("checksum")),
            "{err:?}"
        );
        let first_tag = SCALAR_V2_HEADER_LEN + 4 + 4;
        assert_eq!(bytes[first_tag], SCALAR_TAG_ALL_ZERO);
        let mut bad_tag = bytes.clone();
        bad_tag[first_tag] = 99;
        let checksum = codec::checksum_split(&bad_tag[..24], &bad_tag[56..]);
        bad_tag[24..56].copy_from_slice(&checksum);
        let err = decode_scalars_bytes(&bad_tag, frame, vc).unwrap_err();
        assert!(
            matches!(err, FluidError::InvalidGeometry(ref m) if m.contains("tag")),
            "{err:?}"
        );
        let mut bad_flags = bytes.clone();
        bad_flags[20] = 1;
        assert!(matches!(
            read_scalars_header(&bad_flags),
            Err(FluidError::InvalidGeometry(_))
        ));
    }

    #[test]
    fn bsat_v1_reader_accepts_legacy_and_rejects_trailing_bytes() {
        let frame = 3u32;
        let vc = 8usize;
        let vals = vec![0.0, -0.0, 1.0, -2.5, f32::MIN_POSITIVE, 7.0, 8.0, 9.0];
        let scalars = vec![("foam_density", vals.clone())];
        let v1 = encode_scalars_v1_bytes(frame, vc, &scalars).unwrap();
        let (version, stored_frame, vertices, columns) = read_scalars_header(&v1).unwrap();
        assert_eq!(
            (version, stored_frame, vertices, columns),
            (1, frame, vc, 1)
        );
        let decoded = decode_scalars_bytes(&v1, frame, vc).unwrap();
        for (a, b) in decoded[0].1.iter().zip(&vals) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let mut trailing = v1;
        trailing.push(0);
        assert!(decode_scalars_bytes(&trailing, frame, vc).is_err());
    }

    #[test]
    fn spray_scalar_cache_accepts_one_six_and_full_vertex_counts() {
        let frame = 5u32;
        let base = [0.01f32, 0.02, 0.03];
        let drops = base.len();
        for stride in [1usize, 6, Surface::DROPLET_VERTICES] {
            let fields: PointFields = DROP_FIELDS
                .iter()
                .map(|&name| {
                    (
                        name,
                        base.iter()
                            .flat_map(|&v| std::iter::repeat_n(v, stride))
                            .collect(),
                    )
                })
                .collect();
            let stored_len = drops * stride;
            let encoded = encode_scalars_v2_bytes(
                frame,
                stored_len,
                &fields,
                CacheCompression::VisuallyLossless,
            )
            .unwrap();
            let (decoded, stored) = decode_drop_scalars(&encoded, frame, drops).unwrap();
            assert_eq!(stored, stored_len);
            assert_eq!(decoded.len(), DROP_FIELDS.len());
            for (_, vals) in &decoded {
                assert_eq!(vals.len(), stored_len);
            }
        }
        let v1_fields: PointFields = DROP_FIELDS
            .iter()
            .map(|&name| {
                (
                    name,
                    base.iter()
                        .flat_map(|&v| std::iter::repeat_n(v, Surface::DROPLET_VERTICES))
                        .collect(),
                )
            })
            .collect();
        let v1 =
            encode_scalars_v1_bytes(frame, drops * Surface::DROPLET_VERTICES, &v1_fields).unwrap();
        let (_, stored) = decode_drop_scalars(&v1, frame, drops).unwrap();
        assert_eq!(stored, drops * Surface::DROPLET_VERTICES);
        let wrong_len = drops + 1;
        let wrong_fields: PointFields = DROP_FIELDS
            .iter()
            .map(|&name| (name, vec![0.1f32; wrong_len]))
            .collect();
        let wrong = encode_scalars_v2_bytes(
            frame,
            wrong_len,
            &wrong_fields,
            CacheCompression::VisuallyLossless,
        )
        .unwrap();
        let err = decode_drop_scalars(&wrong, frame, drops).unwrap_err();
        assert!(
            matches!(err, FluidError::InvalidGeometry(ref m) if m.contains("spray scalar cache has")),
            "{err:?}"
        );
    }

    #[test]
    fn liquid_scalar_cache_expands_ballistic_sphere_tail() {
        let frame = 2u32;
        let mc = 5usize;
        let sc = 2usize;
        let compact = mc + sc;
        let cols: PointFields = vec![
            (
                "foam_density",
                (0..compact).map(|i| i as f32 * 0.25).collect(),
            ),
            (
                "mix_ior",
                (0..compact).map(|i| 1.0 + i as f32 * 0.01).collect(),
            ),
        ];
        let names: Vec<&str> = cols.iter().map(|(name, _)| *name).collect();
        let encoded =
            encode_scalars_v2_bytes(frame, compact, &cols, CacheCompression::Lossless).unwrap();
        let (expanded, stored) = decode_liquid_scalars(&encoded, frame, mc, sc, true).unwrap();
        assert_eq!(stored, compact);
        for ((name, expanded_vals), (_, orig)) in expanded.iter().zip(&cols) {
            assert!(names.contains(name));
            assert_eq!(expanded_vals.len(), mc + sc * BALLISTIC_SPHERE_VERTICES);
            assert_eq!(&expanded_vals[..mc], &orig[..mc]);
            for s in 0..sc {
                let start = mc + s * BALLISTIC_SPHERE_VERTICES;
                assert!(
                    expanded_vals[start..start + BALLISTIC_SPHERE_VERTICES]
                        .iter()
                        .all(|&v| v.to_bits() == orig[mc + s].to_bits())
                );
            }
        }
        let (compact_dec, stored) = decode_liquid_scalars(&encoded, frame, mc, sc, false).unwrap();
        assert_eq!(stored, compact);
        assert!(compact_dec.iter().all(|(_, v)| v.len() == compact));
        let expanded_len = mc + sc * BALLISTIC_SPHERE_VERTICES;
        let encoded_expanded =
            encode_scalars_v2_bytes(frame, expanded_len, &expanded, CacheCompression::Lossless)
                .unwrap();
        let (from_expanded, stored) =
            decode_liquid_scalars(&encoded_expanded, frame, mc, sc, true).unwrap();
        assert_eq!(stored, expanded_len);
        for ((_, a), (_, b)) in from_expanded.iter().zip(&expanded) {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        let wrong_len = compact + 1;
        let wrong = encode_scalars_v2_bytes(
            frame,
            wrong_len,
            &[("foam_density", vec![0.0f32; wrong_len])],
            CacheCompression::Lossless,
        )
        .unwrap();
        let err = decode_liquid_scalars(&wrong, frame, mc, sc, false).unwrap_err();
        assert!(
            matches!(err, FluidError::InvalidGeometry(ref m) if m.contains("liquid scalar cache has")),
            "{err:?}"
        );
    }

    #[test]
    fn summary_scalar_bytes_match_file_totals() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let mut session = FluidSession::new();
        let mut domain = DomainConfig::default();
        domain.liquid.whitewater.enabled = true;
        domain.liquid.foam.enabled = true;
        session.init_domain(domain).unwrap();
        let mut seq = Sequence::new(
            &session,
            1,
            1,
            Output {
                layers: Some(vec![Layer::Liquid]),
                ..Default::default()
            },
        )
        .unwrap();
        let frame = 1u32;
        let mesh = FluidMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            velocities: vec![[0.0; 3]; 3],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        let bfluid = export::write_bfluid_v2_bytes(
            &BfluidFrame {
                frame,
                mesh: mesh.clone(),
                whitewater: Vec::new(),
            },
            &[],
            &export::BfluidWriteOptions::default(),
        )
        .unwrap();
        let surface = Surface {
            mesh,
            scalars: vec![
                ("foam_density", vec![0.1, 0.2, 0.3]),
                ("mix_ior", vec![1.33, 1.34, 1.35]),
            ],
        };
        seq.record(root, Layer::Liquid, frame, Some(&surface), &bfluid)
            .unwrap();
        let (files, total) = seq.file_totals();
        assert_eq!(files, 2);
        let summary = seq.summary();
        let liquid = &summary["liquid"];
        assert_eq!(liquid["frames"].as_u64().unwrap(), 1);
        assert_eq!(
            liquid["data_bytes"].as_u64().unwrap() as usize,
            bfluid.len()
        );
        let scalar_bytes = fs::metadata(root.join(scalar_file(Layer::Liquid, frame)))
            .unwrap()
            .len() as usize;
        assert_eq!(
            liquid["scalar_bytes"].as_u64().unwrap() as usize,
            scalar_bytes
        );
        assert_eq!(liquid["bytes"].as_u64().unwrap() as usize, total);
        assert_eq!(
            liquid["bytes"].as_u64().unwrap() as usize,
            bfluid.len() + scalar_bytes
        );
        assert!(liquid.get("sidecar_bytes").is_none());
    }

    fn write_v1_take(root: &std::path::Path) {
        let mut session = FluidSession::new();
        let mut domain = DomainConfig::default();
        domain.liquid.whitewater.enabled = true;
        domain.liquid.foam.enabled = true;
        session.init_domain(domain).unwrap();
        let mut seq = Sequence::new(
            &session,
            1,
            1,
            Output {
                layers: Some(vec![Layer::Liquid, Layer::Spray]),
                ..Default::default()
            },
        )
        .unwrap();
        let frame = 1u32;
        let mut mesh = FluidMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            velocities: vec![[0.0; 3]; 3],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        let sphere = crate::mesher::BallisticSphere {
            centre: [1.0, 2.0, 3.0],
            radius: 0.5,
            velocity: [0.5, -1.0, 2.0],
        };
        append_ballistic_spheres(&mut mesh, &[sphere], &DomainTransform::identity()).unwrap();
        let vertex_count = mesh.vertex_count();
        assert_eq!(vertex_count, 3 + BALLISTIC_SPHERE_VERTICES);
        let foam: Vec<f32> = [0.1f32, 0.2, 0.3]
            .into_iter()
            .chain(std::iter::repeat_n(0.5f32, BALLISTIC_SPHERE_VERTICES))
            .collect();
        let ior: Vec<f32> = [1.3f32, 1.4, 1.5]
            .into_iter()
            .chain(std::iter::repeat_n(1.6f32, BALLISTIC_SPHERE_VERTICES))
            .collect();
        let bfluid_v1 = export::write_bfluid_v1_bytes(&BfluidFrame {
            frame,
            mesh: mesh.clone(),
            whitewater: Vec::new(),
        })
        .unwrap();
        assert_eq!(
            export::read_bfluid_header(&bfluid_v1).unwrap().version,
            export::BFLUID_VERSION_V1
        );
        let liquid_surface = Surface {
            mesh,
            scalars: vec![("foam_density", foam), ("mix_ior", ior)],
        };
        seq.record(
            root,
            Layer::Liquid,
            frame,
            Some(&liquid_surface),
            &bfluid_v1,
        )
        .unwrap();
        let v1_scalars =
            encode_scalars_v1_bytes(frame, vertex_count, &liquid_surface.scalars).unwrap();
        publish(root, &scalar_file(Layer::Liquid, frame), &v1_scalars).unwrap();
        if let Some(sample) = seq.layers.get_mut(&Layer::Liquid).unwrap().first_mut() {
            sample.scalars = Some(ScalarCache {
                bytes: v1_scalars.len(),
                blake3: digest(&v1_scalars),
            });
        }
        let drops = vec![
            crate::GpuWhitewater {
                pos_life: [0.1, 0.2, 0.3, 0.5],
                vel_kind: [0.0, 0.0, 1.0, 0.0],
                meta: [0.01, 1.0, 0.0, 3.0],
            },
            crate::GpuWhitewater {
                pos_life: [-0.2, 0.1, 0.4, 0.8],
                vel_kind: [0.0, 0.5, 0.0, 1.0],
                meta: [0.012, 1.0, 0.0, 4.0],
            },
        ];
        let mut spray_surface = Surface::droplets(&drops, 24.0).unwrap();
        for (name, values) in [
            ("film_radius", [0.02f32, 0.015]),
            ("fog_radius", [0.025f32, 0.02]),
            ("wall_limit", [0.03f32, 0.035]),
        ] {
            spray_surface.scalars.push((
                name,
                values
                    .iter()
                    .flat_map(|&v| std::iter::repeat_n(v, Surface::DROPLET_VERTICES))
                    .collect(),
            ));
        }
        let spray_v1 = export::write_bfluid_v1_bytes(&BfluidFrame {
            frame,
            whitewater: drops,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            export::read_bfluid_header(&spray_v1).unwrap().version,
            export::BFLUID_VERSION_V1
        );
        let field_start = spray_surface.scalars.len() - DROP_FIELDS.len();
        let spray_v1_scalars = encode_scalars_v1_bytes(
            frame,
            spray_surface.mesh.vertex_count(),
            &spray_surface.scalars[field_start..],
        )
        .unwrap();
        seq.record(root, Layer::Spray, frame, Some(&spray_surface), &spray_v1)
            .unwrap();
        publish(root, &scalar_file(Layer::Spray, frame), &spray_v1_scalars).unwrap();
        if let Some(sample) = seq.layers.get_mut(&Layer::Spray).unwrap().first_mut() {
            sample.scalars = Some(ScalarCache {
                bytes: spray_v1_scalars.len(),
                blake3: digest(&spray_v1_scalars),
            });
        }
        seq.seal(root).unwrap();
    }

    #[test]
    fn repack_upgrades_v1_to_v2_and_is_idempotent() {
        for compression in [
            CacheCompression::Lossless,
            CacheCompression::VisuallyLossless,
        ] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            write_v1_take(root);
            let before = Sequence::open(root).unwrap();
            let before_liquid = before.load(root, Layer::Liquid, 1).unwrap();
            let before_spray = before.load(root, Layer::Spray, 1).unwrap();
            assert_eq!(
                before_liquid.mesh.vertex_count(),
                3 + BALLISTIC_SPHERE_VERTICES
            );
            assert_eq!(
                before_spray.mesh.vertex_count(),
                2 * Surface::DROPLET_VERTICES
            );
            let options = RepackOptions {
                compression,
                ..Default::default()
            };
            let report = repack_sequence_dir(root, &options).unwrap();
            assert_eq!(report.frames_repacked, 2);
            assert_eq!(report.scalar_files_repacked, 2);
            assert_eq!(report.spheres_extracted, 1);
            assert!(report.bytes_before > 0 && report.bytes_after > 0);
            let after = Sequence::open(root).unwrap();
            after.verify(root, None).unwrap();
            for layer in [Layer::Liquid, Layer::Spray] {
                let header =
                    export::read_bfluid_header(&fs::read(root.join(layer.file(1))).unwrap())
                        .unwrap();
                assert_eq!(header.version, export::BFLUID_VERSION_V2);
                let scalars = fs::read(root.join(scalar_file(layer, 1))).unwrap();
                assert_eq!(read_scalars_header(&scalars).unwrap().0, SCALAR_VERSION_V2);
            }
            let liquid = after.load(root, Layer::Liquid, 1).unwrap();
            let spray = after.load(root, Layer::Spray, 1).unwrap();
            assert_eq!(
                liquid.mesh.vertex_count(),
                before_liquid.mesh.vertex_count()
            );
            assert_eq!(
                liquid.mesh.triangle_count(),
                before_liquid.mesh.triangle_count()
            );
            assert_eq!(spray.mesh.vertex_count(), before_spray.mesh.vertex_count());
            assert_eq!(
                spray.mesh.triangle_count(),
                before_spray.mesh.triangle_count()
            );
            let foam = liquid
                .scalars
                .iter()
                .find(|(name, _)| *name == "foam_density")
                .unwrap();
            assert_eq!(foam.1.len(), 3 + BALLISTIC_SPHERE_VERTICES);
            let before_foam = before_liquid
                .scalars
                .iter()
                .find(|(name, _)| *name == "foam_density")
                .unwrap();
            if compression == CacheCompression::Lossless {
                let mut before_pos = before_liquid.mesh.positions.clone();
                before_pos.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let mut after_pos = liquid.mesh.positions.clone();
                after_pos.sort_by(|a, b| a.partial_cmp(b).unwrap());
                assert_eq!(before_pos, after_pos);
                for (pos, value) in liquid.mesh.positions.iter().zip(&foam.1) {
                    let idx = before_liquid
                        .mesh
                        .positions
                        .iter()
                        .position(|p| p == pos)
                        .unwrap();
                    assert_eq!(value.to_bits(), before_foam.1[idx].to_bits());
                }
            } else {
                assert!(
                    liquid
                        .mesh
                        .positions
                        .iter()
                        .all(|p| p.iter().all(|c| c.is_finite()))
                );
            }
            let before_film = before_spray
                .scalars
                .iter()
                .find(|(name, _)| *name == "film_radius")
                .unwrap();
            let after_film = spray
                .scalars
                .iter()
                .find(|(name, _)| *name == "film_radius")
                .unwrap();
            assert_eq!(after_film.1.len(), 2 * Surface::DROPLET_VERTICES);
            for (decoded, orig) in after_film.1.iter().zip(&before_film.1) {
                assert!(*decoded > 0.0 && *decoded <= *orig + 1e-7);
                if compression == CacheCompression::Lossless {
                    assert_eq!(decoded.to_bits(), orig.to_bits());
                } else {
                    assert!((*decoded - *orig).abs() <= orig.abs() * 5e-3 + 1e-7);
                }
            }
            let report2 = repack_sequence_dir(root, &options).unwrap();
            assert_eq!(report2.frames_repacked, 0);
            assert_eq!(report2.scalar_files_repacked, 0);
            assert_eq!(report2.spheres_extracted, 0);
            assert_eq!(report2.bytes_before, report.bytes_after);
            assert_eq!(report2.bytes_after, report.bytes_after);
            let after2 = Sequence::open(root).unwrap();
            after2.verify(root, None).unwrap();
            let liquid2 = after2.load(root, Layer::Liquid, 1).unwrap();
            assert_eq!(liquid2.mesh.positions, liquid.mesh.positions);
            assert_eq!(liquid2.scalars, liquid.scalars);
            let spray2 = after2.load(root, Layer::Spray, 1).unwrap();
            assert_eq!(spray2.mesh.positions, spray.mesh.positions);
            assert_eq!(spray2.scalars, spray.scalars);
        }
    }
}
