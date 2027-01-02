#![cfg(unix)]

//! T16 — physics_fluid black-box Tear suite (zero internal crate imports).
//!
//! GPU-free coverage: `ba fluid presets` contract + PBT, CLI/RPC validation,
//! `bake.physics` FLUID validation, Blood `s.liquid`/`s.vdb_smoke` validation,
//! synthetic BFLD/sequence.json/.ba_mseq/BFLUID01 codecs, `s.sequence` replay
//! validation, and `.blend` `BASIMSRC` persistence of synthetic `BFLUID01`.
//! GPU coverage (`#[ignore = "gpu"]`): tiny CLI solves, live Blood liquids
//! (`s.liquid`, `s.blood_jet`), BFLUID01 cache write/reuse/corruption, live
//! `render.sequence` distinct frames, collider containment, synthetic sequence
//! playback, and `s.vdb_smoke`/`save_vdb`.

use ba_tear_bb::oracles::{file_sha256, image_diff, read_image};
use ba_tear_bb::{
    CmdOut, Daemon, DaemonOpts, ErrorCode, Sandbox, SandboxOpts, bb_property, require_gpu,
};
use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use tear_pbt::prelude::*;

// ---------------------------------------------------------------------------
// Small CLI / file helpers
// ---------------------------------------------------------------------------

fn pstr(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn ba_ok(sb: &Sandbox, args: &[&str], prop: &str) -> Value {
    let out = sb
        .ba(args)
        .unwrap_or_else(|e| panic!("{prop}: spawn ba {args:?}: {e:#}"));
    out.assert_ok(prop);
    out.result()
        .unwrap_or_else(|e| panic!("{prop}: parse stdout JSON: {e}\n{}", out.summary()))
}

fn err_message(out: &CmdOut) -> String {
    out.err_json()
        .ok()
        .and_then(|v| v.get("error")?.get("message")?.as_str().map(str::to_owned))
        .unwrap_or_else(|| out.stderr.trim().to_owned())
}

fn error_envelope(out: &CmdOut, prop: &str) -> Value {
    out.assert_err(prop);
    let v = out
        .err_json()
        .unwrap_or_else(|e| panic!("{prop}: stderr is not JSON: {e}\n{}", out.summary()));
    assert_eq!(v["ok"], json!(false), "{prop}: error envelope: {v}");
    assert!(
        v.pointer("/error/code").and_then(Value::as_str).is_some(),
        "{prop}: missing error.code: {v}"
    );
    assert!(
        v.pointer("/error/message")
            .and_then(Value::as_str)
            .is_some_and(|m| !m.trim().is_empty()),
        "{prop}: missing error.message: {v}"
    );
    v
}

fn fnum(v: &Value, what: &str) -> f64 {
    v.as_f64()
        .unwrap_or_else(|| panic!("{what}: expected finite number, got {v}"))
}

fn tree_listing(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path.clone());
            }
            out.push(
                path.strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .into_owned(),
            );
        }
    }
    out.sort();
    out
}

fn find_named(root: &Path, prefix: &str, suffix: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if let Some(name) = path.file_name().and_then(|n| n.to_str())
                && name.starts_with(prefix)
                && name.ends_with(suffix)
            {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    let raw: [u8; 4] = bytes
        .get(off..off + 4)
        .ok_or_else(|| format!("truncated u32 at {off}"))?
        .try_into()
        .map_err(|_| "u32 conversion".to_owned())?;
    Ok(u32::from_le_bytes(raw))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64, String> {
    let raw: [u8; 8] = bytes
        .get(off..off + 8)
        .ok_or_else(|| format!("truncated u64 at {off}"))?
        .try_into()
        .map_err(|_| "u64 conversion".to_owned())?;
    Ok(u64::from_le_bytes(raw))
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_le_bytes());
}

// ---------------------------------------------------------------------------
// Independent BFLD v1/v2 (.bfluid) codec
// ---------------------------------------------------------------------------

const BFLD_HEADER_LEN: usize = 24;
const BFLD_V2_PREFIX_LEN: usize = 64;
const BFLD_V2_HEADER_LEN: usize = 96;
const BFLD_V2_FLAG_POS_QUANTIZED: u32 = 1 << 0;
const BFLD_V2_FLAG_RECOMPUTE_NORMALS: u32 = 1 << 1;
const BFLD_V2_FLAG_NORMALS_OCT16: u32 = 1 << 2;
const BFLD_V2_FLAG_VEL_F16: u32 = 1 << 3;
const BFLD_V2_FLAG_INDEX_ROTATIONS: u32 = 1 << 4;
const BFLD_V2_FLAG_SPHERES_QUANTIZED: u32 = 1 << 5;
const BFLD_V2_FLAG_WW_POS_QUANTIZED: u32 = 1 << 6;
const BFLD_V2_FLAG_WW_VEL_F16: u32 = 1 << 7;
const BFLD_V2_FLAG_WW_RADIUS_U16: u32 = 1 << 8;
const BFLD_V2_FLAG_WW_LIFETIME_F16: u32 = 1 << 9;
const BFLD_V2_FLAG_WW_DERIVE_LIFE: u32 = 1 << 10;
const BFLD_V2_FLAG_WW_SLOT_U32_DELTA: u32 = 1 << 11;
const BFLD_V2_FLAG_NORMAL_OVERRIDES: u32 = 1 << 12;
const BFLD_V2_KNOWN_FLAGS: u32 = (1 << 13) - 1;
const BFLD_V2_MC_VERTEX_FLAGS: u32 = BFLD_V2_FLAG_POS_QUANTIZED
    | BFLD_V2_FLAG_RECOMPUTE_NORMALS
    | BFLD_V2_FLAG_NORMALS_OCT16
    | BFLD_V2_FLAG_NORMAL_OVERRIDES
    | BFLD_V2_FLAG_VEL_F16;
const BFLD_V2_WW_FLAGS: u32 = BFLD_V2_FLAG_WW_POS_QUANTIZED
    | BFLD_V2_FLAG_WW_VEL_F16
    | BFLD_V2_FLAG_WW_RADIUS_U16
    | BFLD_V2_FLAG_WW_LIFETIME_F16
    | BFLD_V2_FLAG_WW_DERIVE_LIFE
    | BFLD_V2_FLAG_WW_SLOT_U32_DELTA;
const BFLD_V2_WW_LIFETIME_CAP_SENTINEL: u16 = 0xFFFF;
const BFLD_SPHERE_VERTS: usize = 42;
const BFLD_SPHERE_TRIS: usize = 80;

fn bfld_v2_f32_plane(vals: &[f32]) -> Vec<u8> {
    let n = vals.len();
    let mut out = vec![0u8; n * 4];
    let mut prev = 0u32;
    for (i, &v) in vals.iter().enumerate() {
        let bits = v.to_bits();
        let x = bits ^ prev;
        prev = bits;
        out[i] = (x & 0xFF) as u8;
        out[n + i] = ((x >> 8) & 0xFF) as u8;
        out[n * 2 + i] = ((x >> 16) & 0xFF) as u8;
        out[n * 3 + i] = ((x >> 24) & 0xFF) as u8;
    }
    out
}

fn bfld_v2_push_chunk(out: &mut Vec<u8>, raw: &[u8]) {
    out.push(0);
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    out.extend_from_slice(raw);
}

fn encode_bfluid(frame: u32, positions: &[[f32; 3]], indices: &[u32]) -> Vec<u8> {
    let n = positions.len();
    let m = indices.len();
    assert!(m % 3 == 0, "BFLD v2 index count must be a multiple of 3");
    let mut out = Vec::new();
    out.extend_from_slice(b"BFLD");
    push_u32(&mut out, 2);
    push_u32(&mut out, frame);
    push_u32(&mut out, n as u32);
    push_u32(&mut out, m as u32);
    push_u32(&mut out, 0);
    push_u32(&mut out, 0);
    push_u32(&mut out, 0);
    for v in [0.0f32, 0.0, 0.0] {
        push_f32(&mut out, v);
    }
    for v in [0.0f32, 0.0, 0.0, 1.0] {
        push_f32(&mut out, v);
    }
    push_u32(&mut out, 0);
    assert_eq!(out.len(), BFLD_V2_PREFIX_LEN);
    out.extend_from_slice(&[0u8; 32]);
    assert_eq!(out.len(), BFLD_V2_HEADER_LEN);
    for axis in 0..3 {
        let vals: Vec<f32> = positions.iter().map(|p| p[axis]).collect();
        let raw = bfld_v2_f32_plane(&vals);
        bfld_v2_push_chunk(&mut out, &raw);
    }
    for axis in 0..3 {
        let vals: Vec<f32> = vec![if axis == 2 { 1.0 } else { 0.0 }; n];
        let raw = bfld_v2_f32_plane(&vals);
        bfld_v2_push_chunk(&mut out, &raw);
    }
    for axis in 0..3 {
        let vals: Vec<f32> = vec![if axis == 2 { -0.25 } else { 0.0 }; n];
        let raw = bfld_v2_f32_plane(&vals);
        bfld_v2_push_chunk(&mut out, &raw);
    }
    if m > 0 {
        assert_eq!(indices, &[0u32, 1, 2][..], "synthetic BFLD fixture encodes one triangle");
        let mut meshopt = vec![0xE0u8, 0xFEu8, 0x00u8];
        meshopt.extend_from_slice(&[0u8; 16]);
        assert_eq!(meshopt.len(), 19);
        out.extend_from_slice(&(meshopt.len() as u64).to_le_bytes());
        bfld_v2_push_chunk(&mut out, &meshopt);
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(&out[..BFLD_V2_PREFIX_LEN]);
    hasher.update(&out[BFLD_V2_HEADER_LEN..]);
    let digest = hasher.finalize();
    out[BFLD_V2_PREFIX_LEN..BFLD_V2_HEADER_LEN].copy_from_slice(digest.as_bytes());
    out
}

struct DecodedBfluid {
    frame: u32,
    positions: Vec<[f32; 3]>,
    indices: Vec<u32>,
    whitewater_kinds: Vec<f32>,
}

fn f32_words(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err("float column not word aligned".into());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn vec3_column(bytes: &[u8]) -> Result<Vec<[f32; 3]>, String> {
    let words = f32_words(bytes)?;
    if !words.len().is_multiple_of(3) {
        return Err("vec3 column length not a multiple of 3".into());
    }
    Ok(words
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| [c[0], c[1], c[2]])
        .collect())
}

fn take_f32_le(bytes: &[u8], off: &mut usize) -> Result<f32, String> {
    let v = f32::from_bits(read_u32_le(bytes, *off)?);
    *off += 4;
    Ok(v)
}

fn read_bfld_chunk(
    bytes: &[u8],
    off: &mut usize,
    expected_len: usize,
    label: &str,
) -> Result<Vec<u8>, String> {
    let codec = *bytes
        .get(*off)
        .ok_or_else(|| format!("{label}: truncated chunk codec"))?;
    *off += 1;
    let stored_len = usize::try_from(read_u64_le(bytes, *off)?)
        .map_err(|_| format!("{label}: chunk length overflow"))?;
    *off += 8;
    let end = off
        .checked_add(stored_len)
        .ok_or_else(|| format!("{label}: chunk offset overflow"))?;
    let stored = bytes
        .get(*off..end)
        .ok_or_else(|| format!("{label}: truncated chunk payload"))?;
    *off = end;
    match codec {
        0 => {
            if stored.len() != expected_len {
                return Err(format!(
                    "{label}: raw chunk len {} != expected {expected_len}",
                    stored.len()
                ));
            }
            Ok(stored.to_vec())
        }
        1 => {
            let mut dec = ruzstd::decoding::StreamingDecoder::new(stored)
                .map_err(|e| format!("{label}: zstd init: {e}"))?;
            let mut out = Vec::new();
            let mut scratch = [0u8; 64 * 1024];
            loop {
                let got = dec
                    .read(&mut scratch)
                    .map_err(|e| format!("{label}: zstd read: {e}"))?;
                if got == 0 {
                    break;
                }
                if out.len().saturating_add(got) > expected_len {
                    return Err(format!("{label}: zstd output exceeds {expected_len} bytes"));
                }
                out.extend_from_slice(&scratch[..got]);
            }
            if out.len() != expected_len {
                return Err(format!(
                    "{label}: zstd output len {} != expected {expected_len}",
                    out.len()
                ));
            }
            Ok(out)
        }
        other => Err(format!("{label}: unknown chunk codec {other}")),
    }
}

fn unzigzag_u16(v: u16) -> i16 {
    ((v >> 1) as i16) ^ (-((v & 1) as i16))
}

fn unzigzag_u32(v: u32) -> i32 {
    ((v >> 1) as i32) ^ (-((v & 1) as i32))
}

fn unshuffle_u16(src: &[u8], n: usize) -> Vec<u16> {
    let (p0, p1) = src.split_at(n);
    (0..n).map(|i| u16::from_le_bytes([p0[i], p1[i]])).collect()
}

fn decode_u16_xor_shuf(src: &[u8], n: usize) -> Vec<u16> {
    let (p0, p1) = src.split_at(n);
    let mut prev = 0u16;
    (0..n)
        .map(|i| {
            prev ^= u16::from_le_bytes([p0[i], p1[i]]);
            prev
        })
        .collect()
}

fn decode_i16_delta_shuf(src: &[u8], n: usize) -> Vec<i16> {
    let (p0, p1) = src.split_at(n);
    let mut prev = 0i16;
    (0..n)
        .map(|i| {
            prev = prev.wrapping_add(unzigzag_u16(u16::from_le_bytes([p0[i], p1[i]])));
            prev
        })
        .collect()
}

fn decode_i32_delta_shuf(src: &[u8], n: usize) -> Vec<i32> {
    let (p0, rest) = src.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, p3) = rest.split_at(n);
    let mut prev = 0i32;
    (0..n)
        .map(|i| {
            let zz = u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
            prev = prev.wrapping_add(unzigzag_u32(zz));
            prev
        })
        .collect()
}

fn decode_u32_delta_shuf(src: &[u8], n: usize) -> Vec<u32> {
    let (p0, rest) = src.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, p3) = rest.split_at(n);
    let mut prev = 0u32;
    (0..n)
        .map(|i| {
            let zz = u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
            prev = prev.wrapping_add(unzigzag_u32(zz) as u32);
            prev
        })
        .collect()
}

fn decode_f32_xor_shuf(src: &[u8], n: usize, label: &str) -> Result<Vec<f32>, String> {
    let (p0, rest) = src.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, p3) = rest.split_at(n);
    let mut prev = 0u32;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        prev ^= u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
        let v = f32::from_bits(prev);
        if !v.is_finite() {
            return Err(format!("{label}: non-finite f32 at {i}"));
        }
        out.push(v);
    }
    Ok(out)
}

fn f16_to_f32_finite(bits: u16, label: &str, idx: usize) -> Result<f32, String> {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    if exp == 0x1f {
        return Err(format!("{label}: non-finite f16 at {idx}"));
    }
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while m & 0x0400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    Ok(f32::from_bits(f32_bits))
}

fn decode_f16_xor_shuf(src: &[u8], n: usize, label: &str) -> Result<Vec<f32>, String> {
    decode_u16_xor_shuf(src, n)
        .into_iter()
        .enumerate()
        .map(|(i, b)| f16_to_f32_finite(b, label, i))
        .collect()
}

fn read_quant_meta(bytes: &[u8], off: &mut usize, label: &str) -> Result<([f32; 3], f32), String> {
    let origin = [
        take_f32_le(bytes, off)?,
        take_f32_le(bytes, off)?,
        take_f32_le(bytes, off)?,
    ];
    let step = take_f32_le(bytes, off)?;
    if origin.iter().any(|v| !v.is_finite()) || !step.is_finite() || step <= 0.0 {
        return Err(format!("{label}: invalid quantization metadata"));
    }
    Ok((origin, step))
}

fn decode_quant_axis(
    src: &[u8],
    n: usize,
    origin: f32,
    step: f32,
    label: &str,
) -> Result<Vec<f32>, String> {
    let o = f64::from(origin);
    let s = f64::from(step);
    decode_i32_delta_shuf(src, n)
        .into_iter()
        .enumerate()
        .map(|(i, q)| {
            let v = (o + f64::from(q) * s) as f32;
            if v.is_finite() {
                Ok(v)
            } else {
                Err(format!("{label}: non-finite quantized value at {i}"))
            }
        })
        .collect()
}

fn decode_meshopt_index_buffer(
    buffer: &[u8],
    index_count: usize,
    vertex_count: usize,
) -> Result<Vec<u32>, String> {
    if !index_count.is_multiple_of(3) {
        return Err("meshopt index count not multiple of 3".into());
    }
    let tri_count = index_count / 3;
    let mut vertex_bits = 1u32;
    while vertex_bits < 32 && (vertex_count as u64) > (1u64 << vertex_bits) {
        vertex_bits += 1;
    }
    let vertex_groups = (vertex_bits + 1).div_ceil(7) as usize;
    let min_len = tri_count.checked_add(17).ok_or("meshopt min len overflow")?;
    let bound = tri_count
        .checked_mul(2 + 3 * vertex_groups)
        .and_then(|v| v.checked_add(17))
        .ok_or("meshopt bound overflow")?;
    if buffer.len() < min_len || buffer.len() > bound {
        return Err(format!(
            "meshopt len {} outside [{min_len}, {bound}]",
            buffer.len()
        ));
    }
    if (buffer[0] & 0xf0) != 0xe0 || (buffer[0] & 0x0f) > 1 {
        return Err(format!("invalid meshopt index header {:#x}", buffer[0]));
    }
    let version = buffer[0] & 0x0f;
    let fecmax = if version >= 1 { 13u8 } else { 15u8 };
    let mut edge_fifo = [[!0u32; 2]; 16];
    let mut vert_fifo = [!0u32; 16];
    let mut edge_off = 0usize;
    let mut vert_off = 0usize;
    let mut next = 0u32;
    let mut last = 0u32;
    let code_end = 1 + tri_count;
    let mut data = code_end;
    let data_safe_end = buffer.len() - 16;
    let codeaux_table = &buffer[data_safe_end..];

    let push_edge = |fifo: &mut [[u32; 2]; 16], a: u32, b: u32, off: &mut usize| {
        fifo[*off] = [a, b];
        *off = (*off + 1) & 15;
    };
    let push_vert = |fifo: &mut [u32; 16], v: u32, off: &mut usize, cond: bool| {
        fifo[*off] = v;
        *off = (*off + usize::from(cond)) & 15;
    };
    let decode_idx = |buf: &[u8], pos: &mut usize, prev: u32| -> u32 {
        let lead = buf[*pos];
        *pos += 1;
        let v = if lead < 128 {
            u32::from(lead)
        } else {
            let mut acc = u32::from(lead & 127);
            let mut shift = 7u32;
            for _ in 0..4 {
                let g = buf[*pos];
                *pos += 1;
                acc |= u32::from(g & 127).wrapping_shl(shift);
                shift += 7;
                if g < 128 {
                    break;
                }
            }
            acc
        };
        let d = (v >> 1) ^ (-((v & 1) as i32)) as u32;
        prev.wrapping_add(d)
    };

    let mut out = Vec::with_capacity(index_count);
    for &codetri in &buffer[1..code_end] {
        if codetri < 0xf0 {
            let fe = usize::from(codetri >> 4);
            let [a, b] = edge_fifo[edge_off.wrapping_sub(1 + fe) & 15];
            let fec = codetri & 15;
            let c = if fec < fecmax {
                let cf = vert_fifo[vert_off.wrapping_sub(1 + usize::from(fec)) & 15];
                let fec0 = fec == 0;
                let c = if fec0 { next } else { cf };
                next = next.wrapping_add(u32::from(fec0));
                push_vert(&mut vert_fifo, c, &mut vert_off, fec0);
                c
            } else {
                if data > data_safe_end {
                    return Err("truncated meshopt index stream".into());
                }
                let c = if fec != 15 {
                    last.wrapping_add((i32::from(fec) * 2 - 27) as u32)
                } else {
                    decode_idx(buffer, &mut data, last)
                };
                last = c;
                push_vert(&mut vert_fifo, c, &mut vert_off, true);
                c
            };
            push_edge(&mut edge_fifo, c, b, &mut edge_off);
            push_edge(&mut edge_fifo, a, c, &mut edge_off);
            out.extend_from_slice(&[a, b, c]);
        } else if codetri < 0xfe {
            let codeaux = codeaux_table[usize::from(codetri & 15)];
            let feb = usize::from(codeaux >> 4);
            let fec = usize::from(codeaux & 15);
            let a = next;
            next = next.wrapping_add(1);
            let feb0 = feb == 0;
            let b = if feb0 {
                next
            } else {
                vert_fifo[vert_off.wrapping_sub(feb) & 15]
            };
            next = next.wrapping_add(u32::from(feb0));
            let fec0 = fec == 0;
            let c = if fec0 {
                next
            } else {
                vert_fifo[vert_off.wrapping_sub(fec) & 15]
            };
            next = next.wrapping_add(u32::from(fec0));
            out.extend_from_slice(&[a, b, c]);
            push_vert(&mut vert_fifo, a, &mut vert_off, true);
            push_vert(&mut vert_fifo, b, &mut vert_off, feb0);
            push_vert(&mut vert_fifo, c, &mut vert_off, fec0);
            push_edge(&mut edge_fifo, b, a, &mut edge_off);
            push_edge(&mut edge_fifo, c, b, &mut edge_off);
            push_edge(&mut edge_fifo, a, c, &mut edge_off);
        } else {
            if data > data_safe_end {
                return Err("truncated meshopt index stream".into());
            }
            let codeaux = buffer[data];
            data += 1;
            let fea = if codetri == 0xfe { 0usize } else { 15usize };
            let feb = usize::from(codeaux >> 4);
            let fec = usize::from(codeaux & 15);
            if codeaux == 0 {
                next = 0;
            }
            let mut take_next = || {
                let v = next;
                next = next.wrapping_add(1);
                v
            };
            let mut a = if fea == 0 { take_next() } else { 0 };
            let mut b = if feb == 0 {
                take_next()
            } else {
                vert_fifo[vert_off.wrapping_sub(feb) & 15]
            };
            let mut c = if fec == 0 {
                take_next()
            } else {
                vert_fifo[vert_off.wrapping_sub(fec) & 15]
            };
            if fea == 15 {
                a = decode_idx(buffer, &mut data, last);
                last = a;
            }
            if feb == 15 {
                b = decode_idx(buffer, &mut data, last);
                last = b;
            }
            if fec == 15 {
                c = decode_idx(buffer, &mut data, last);
                last = c;
            }
            out.extend_from_slice(&[a, b, c]);
            push_vert(&mut vert_fifo, a, &mut vert_off, true);
            push_vert(&mut vert_fifo, b, &mut vert_off, feb == 0 || feb == 15);
            push_vert(&mut vert_fifo, c, &mut vert_off, fec == 0 || fec == 15);
            push_edge(&mut edge_fifo, b, a, &mut edge_off);
            push_edge(&mut edge_fifo, c, b, &mut edge_off);
            push_edge(&mut edge_fifo, a, c, &mut edge_off);
        }
    }
    if data != data_safe_end {
        return Err("meshopt index stream trailing/short bytes".into());
    }
    Ok(out)
}

fn bfld_unit_icosphere_42() -> (Vec<glam::Vec3>, Vec<u32>) {
    let t = (1.0 + 5_f32.sqrt()) * 0.5;
    let mut normals = Vec::with_capacity(BFLD_SPHERE_VERTS);
    for a in [-1.0f32, 1.0] {
        for b in [-t, t] {
            normals.extend([
                glam::Vec3::new(0.0, a, b).normalize(),
                glam::Vec3::new(b, 0.0, a).normalize(),
                glam::Vec3::new(a, b, 0.0).normalize(),
            ]);
        }
    }
    let mut mid = [[0u32; 12]; 12];
    for i in 0..12 {
        for j in 0..i {
            if normals[i].dot(normals[j]) > 0.0 {
                mid[i][j] = normals.len() as u32;
                normals.push((normals[i] + normals[j]).normalize());
            }
        }
    }
    let mut indices = Vec::with_capacity(BFLD_SPHERE_TRIS * 3);
    for i in 0..12 {
        for j in 0..i {
            for k in 0..j {
                let (a, b, c) = (mid[i][j], mid[j][k], mid[i][k]);
                if a == 0 || b == 0 || c == 0 {
                    continue;
                }
                for [p, q, r] in [
                    [i as u32, a, c],
                    [j as u32, b, a],
                    [k as u32, c, b],
                    [a, b, c],
                ] {
                    let vol = normals[p as usize]
                        .dot(normals[q as usize].cross(normals[r as usize]));
                    indices.extend(if vol > 0.0 { [p, q, r] } else { [p, r, q] });
                }
            }
        }
    }
    (normals, indices)
}

fn decode_bfluid_v2(bytes: &[u8]) -> Result<DecodedBfluid, String> {
    if bytes.len() < BFLD_V2_HEADER_LEN {
        return Err("truncated BFLD v2 header".into());
    }
    let frame = read_u32_le(bytes, 8)?;
    let n_u32 = read_u32_le(bytes, 12)?;
    let m_u32 = read_u32_le(bytes, 16)?;
    let w_u32 = read_u32_le(bytes, 20)?;
    let s_u32 = read_u32_le(bytes, 24)?;
    let flags = read_u32_le(bytes, 28)?;
    if flags & !BFLD_V2_KNOWN_FLAGS != 0 {
        return Err(format!("unknown BFLD v2 flags {flags:#x}"));
    }
    if flags & BFLD_V2_FLAG_RECOMPUTE_NORMALS != 0 && flags & BFLD_V2_FLAG_NORMALS_OCT16 != 0 {
        return Err("BFLD v2 sets both recompute and oct16 normals".into());
    }
    if flags & BFLD_V2_FLAG_NORMAL_OVERRIDES != 0 && flags & BFLD_V2_FLAG_RECOMPUTE_NORMALS == 0 {
        return Err("BFLD v2 sets normal overrides without recompute normals".into());
    }
    if n_u32 == 0 && flags & BFLD_V2_MC_VERTEX_FLAGS != 0 {
        return Err("BFLD v2 sets vertex flags with 0 vertices".into());
    }
    if m_u32 == 0 && flags & BFLD_V2_FLAG_INDEX_ROTATIONS != 0 {
        return Err("BFLD v2 sets index rotation flag with 0 indices".into());
    }
    if s_u32 == 0 && flags & BFLD_V2_FLAG_SPHERES_QUANTIZED != 0 {
        return Err("BFLD v2 sets sphere quant flag with 0 spheres".into());
    }
    if w_u32 == 0 && flags & BFLD_V2_WW_FLAGS != 0 {
        return Err("BFLD v2 sets whitewater flags with 0 particles".into());
    }
    let mut tf_off = 32usize;
    let tf_origin = [
        take_f32_le(bytes, &mut tf_off)?,
        take_f32_le(bytes, &mut tf_off)?,
        take_f32_le(bytes, &mut tf_off)?,
    ];
    let tf_rot = [
        take_f32_le(bytes, &mut tf_off)?,
        take_f32_le(bytes, &mut tf_off)?,
        take_f32_le(bytes, &mut tf_off)?,
        take_f32_le(bytes, &mut tf_off)?,
    ];
    if tf_origin.iter().any(|v| !v.is_finite()) || tf_rot.iter().any(|v| !v.is_finite()) {
        return Err("non-finite BFLD v2 transform".into());
    }
    let qnorm = tf_rot.iter().map(|v| v * v).sum::<f32>().sqrt();
    if (qnorm - 1.0).abs() > 1e-3 {
        return Err(format!("non-unit BFLD v2 rotation quaternion (norm={qnorm})"));
    }
    if read_u32_le(bytes, 60)? != 0 {
        return Err("nonzero BFLD v2 reserved field".into());
    }
    if !m_u32.is_multiple_of(3) {
        return Err("BFLD v2 index count is not a multiple of 3".into());
    }
    if m_u32 > 0 && n_u32 == 0 {
        return Err("BFLD v2 has indices with 0 vertices".into());
    }
    s_u32
        .checked_mul(BFLD_SPHERE_VERTS as u32)
        .and_then(|extra| n_u32.checked_add(extra))
        .ok_or("BFLD v2 expanded vertex count overflow")?;
    let (n, m, w, s) = (n_u32 as usize, m_u32 as usize, w_u32 as usize, s_u32 as usize);
    s.checked_mul(BFLD_SPHERE_TRIS * 3)
        .and_then(|extra| m.checked_add(extra))
        .ok_or("BFLD v2 expanded index count overflow")?;

    let mut hasher = blake3::Hasher::new();
    hasher.update(&bytes[..BFLD_V2_PREFIX_LEN]);
    hasher.update(&bytes[BFLD_V2_HEADER_LEN..]);
    if hasher.finalize().as_bytes() != &bytes[BFLD_V2_PREFIX_LEN..BFLD_V2_HEADER_LEN] {
        return Err(format!("BFLD v2 frame {frame} BLAKE3 checksum mismatch"));
    }

    let mut off = BFLD_V2_HEADER_LEN;
    let col = |count: usize, stride: usize| count.checked_mul(stride).ok_or("column size overflow");

    let mut positions = Vec::new();
    if n > 0 {
        let (x, y, z) = if flags & BFLD_V2_FLAG_POS_QUANTIZED != 0 {
            let (origin, step) = read_quant_meta(bytes, &mut off, "mc pos")?;
            let rx = read_bfld_chunk(bytes, &mut off, col(n, 4)?, "mc pos x")?;
            let ry = read_bfld_chunk(bytes, &mut off, col(n, 4)?, "mc pos y")?;
            let rz = read_bfld_chunk(bytes, &mut off, col(n, 4)?, "mc pos z")?;
            (
                decode_quant_axis(&rx, n, origin[0], step, "mc pos x")?,
                decode_quant_axis(&ry, n, origin[1], step, "mc pos y")?,
                decode_quant_axis(&rz, n, origin[2], step, "mc pos z")?,
            )
        } else {
            let rx = read_bfld_chunk(bytes, &mut off, col(n, 4)?, "mc pos x")?;
            let ry = read_bfld_chunk(bytes, &mut off, col(n, 4)?, "mc pos y")?;
            let rz = read_bfld_chunk(bytes, &mut off, col(n, 4)?, "mc pos z")?;
            (
                decode_f32_xor_shuf(&rx, n, "mc pos x")?,
                decode_f32_xor_shuf(&ry, n, "mc pos y")?,
                decode_f32_xor_shuf(&rz, n, "mc pos z")?,
            )
        };
        positions = (0..n).map(|i| [x[i], y[i], z[i]]).collect();

        let recompute = flags & BFLD_V2_FLAG_RECOMPUTE_NORMALS != 0;
        if recompute && flags & BFLD_V2_FLAG_NORMAL_OVERRIDES != 0 {
            let count = read_u32_le(bytes, off)? as usize;
            off += 4;
            if count == 0 || count > n {
                return Err(format!("invalid BFLD v2 normal override count {count}"));
            }
            let ridx = read_bfld_chunk(bytes, &mut off, col(count, 4)?, "normal override idx")?;
            let rox = read_bfld_chunk(bytes, &mut off, col(count, 2)?, "normal override x")?;
            let roy = read_bfld_chunk(bytes, &mut off, col(count, 2)?, "normal override y")?;
            let idxs = decode_u32_delta_shuf(&ridx, count);
            let _ = decode_i16_delta_shuf(&rox, count);
            let _ = decode_i16_delta_shuf(&roy, count);
            let mut prev: Option<u32> = None;
            for &idx in &idxs {
                if idx as usize >= n || prev.is_some_and(|p| idx <= p) {
                    return Err(format!("invalid BFLD v2 normal override index {idx}"));
                }
                prev = Some(idx);
            }
        } else if !recompute {
            if flags & BFLD_V2_FLAG_NORMALS_OCT16 != 0 {
                let rox = read_bfld_chunk(bytes, &mut off, col(n, 2)?, "mc norm x")?;
                let roy = read_bfld_chunk(bytes, &mut off, col(n, 2)?, "mc norm y")?;
                let _ = decode_i16_delta_shuf(&rox, n);
                let _ = decode_i16_delta_shuf(&roy, n);
            } else {
                for label in ["mc norm x", "mc norm y", "mc norm z"] {
                    let raw = read_bfld_chunk(bytes, &mut off, col(n, 4)?, label)?;
                    let _ = decode_f32_xor_shuf(&raw, n, label)?;
                }
            }
        }

        let vel_f16 = flags & BFLD_V2_FLAG_VEL_F16 != 0;
        for label in ["mc vel x", "mc vel y", "mc vel z"] {
            let raw = read_bfld_chunk(bytes, &mut off, col(n, if vel_f16 { 2 } else { 4 })?, label)?;
            if vel_f16 {
                let _ = decode_f16_xor_shuf(&raw, n, label)?;
            } else {
                let _ = decode_f32_xor_shuf(&raw, n, label)?;
            }
        }
    }

    let mut indices = Vec::new();
    if m > 0 {
        let meshopt_len = usize::try_from(read_u64_le(bytes, off)?)
            .map_err(|_| "meshopt length overflow".to_owned())?;
        off += 8;
        let raw = read_bfld_chunk(bytes, &mut off, meshopt_len, "mc indices")?;
        let mut decoded = decode_meshopt_index_buffer(&raw, m, n)?;
        if flags & BFLD_V2_FLAG_INDEX_ROTATIONS != 0 {
            let tri_count = m / 3;
            let rots = read_bfld_chunk(bytes, &mut off, tri_count.div_ceil(4), "index rotations")?;
            let rem = tri_count % 4;
            if rem != 0 && rots.last().is_some_and(|&b| b & !((1u8 << (rem * 2)) - 1) != 0) {
                return Err("nonzero BFLD v2 index rotation padding".into());
            }
            for t in 0..tri_count {
                let rot = (rots[t >> 2] >> ((t & 3) * 2)) & 3;
                let base = t * 3;
                let [d0, d1, d2] = [decoded[base], decoded[base + 1], decoded[base + 2]];
                match rot {
                    0 => {}
                    1 => decoded[base..base + 3].copy_from_slice(&[d1, d2, d0]),
                    2 => decoded[base..base + 3].copy_from_slice(&[d2, d0, d1]),
                    _ => return Err(format!("invalid BFLD v2 index rotation 3 at tri {t}")),
                }
            }
        }
        for &idx in &decoded {
            if idx as usize >= n {
                return Err(format!("BFLD v2 index {idx} out of range {n}"));
            }
        }
        indices = decoded;
    }

    if s > 0 {
        let (cx, cy, cz, radii) = if flags & BFLD_V2_FLAG_SPHERES_QUANTIZED != 0 {
            let (origin, step) = read_quant_meta(bytes, &mut off, "sphere centres")?;
            let radius_scale = take_f32_le(bytes, &mut off)?;
            if !radius_scale.is_finite() || radius_scale <= 0.0 {
                return Err("invalid BFLD v2 sphere radius_scale".into());
            }
            let rcx = read_bfld_chunk(bytes, &mut off, col(s, 4)?, "sphere cx")?;
            let rcy = read_bfld_chunk(bytes, &mut off, col(s, 4)?, "sphere cy")?;
            let rcz = read_bfld_chunk(bytes, &mut off, col(s, 4)?, "sphere cz")?;
            let rr = read_bfld_chunk(bytes, &mut off, col(s, 2)?, "sphere r")?;
            for label in ["sphere vx", "sphere vy", "sphere vz"] {
                let rv = read_bfld_chunk(bytes, &mut off, col(s, 2)?, label)?;
                let _ = decode_f16_xor_shuf(&rv, s, label)?;
            }
            let radii = decode_u16_xor_shuf(&rr, s)
                .into_iter()
                .enumerate()
                .map(|(i, b)| {
                    let h = f16_to_f32_finite(b, "sphere r", i)?;
                    let r = (f64::from(h) * f64::from(radius_scale)) as f32;
                    if r.is_finite() && r >= 0.0 {
                        Ok(r)
                    } else {
                        Err(format!("invalid BFLD v2 sphere radius {r} at {i}"))
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            (
                decode_quant_axis(&rcx, s, origin[0], step, "sphere cx")?,
                decode_quant_axis(&rcy, s, origin[1], step, "sphere cy")?,
                decode_quant_axis(&rcz, s, origin[2], step, "sphere cz")?,
                radii,
            )
        } else {
            let rcx = read_bfld_chunk(bytes, &mut off, col(s, 4)?, "sphere cx")?;
            let rcy = read_bfld_chunk(bytes, &mut off, col(s, 4)?, "sphere cy")?;
            let rcz = read_bfld_chunk(bytes, &mut off, col(s, 4)?, "sphere cz")?;
            let rr = read_bfld_chunk(bytes, &mut off, col(s, 4)?, "sphere r")?;
            for label in ["sphere vx", "sphere vy", "sphere vz"] {
                let rv = read_bfld_chunk(bytes, &mut off, col(s, 4)?, label)?;
                let _ = decode_f32_xor_shuf(&rv, s, label)?;
            }
            let radii = decode_f32_xor_shuf(&rr, s, "sphere r")?;
            if radii.iter().any(|&r| r < 0.0) {
                return Err("negative BFLD v2 sphere radius".into());
            }
            (
                decode_f32_xor_shuf(&rcx, s, "sphere cx")?,
                decode_f32_xor_shuf(&rcy, s, "sphere cy")?,
                decode_f32_xor_shuf(&rcz, s, "sphere cz")?,
                radii,
            )
        };
        let (unit_dirs, unit_idx) = bfld_unit_icosphere_42();
        let quat = glam::Quat::from_xyzw(tf_rot[0], tf_rot[1], tf_rot[2], tf_rot[3]).normalize();
        let dirs: Vec<glam::Vec3> = unit_dirs.into_iter().map(|d| quat * d).collect();
        positions.reserve(s * BFLD_SPHERE_VERTS);
        indices.reserve(s * BFLD_SPHERE_TRIS * 3);
        for i in 0..s {
            let base = positions.len() as u32;
            let centre = glam::Vec3::new(cx[i], cy[i], cz[i]);
            let radius = radii[i];
            for &d in &dirs {
                let p = (centre + d * radius).to_array();
                if !p.iter().all(|c| c.is_finite()) {
                    return Err(format!("non-finite expanded BFLD v2 sphere vertex at {i}"));
                }
                positions.push(p);
            }
            for &idx in &unit_idx {
                indices.push(base + idx);
            }
        }
    }

    let mut whitewater_kinds = Vec::with_capacity(w);
    if w > 0 {
        if flags & BFLD_V2_FLAG_WW_POS_QUANTIZED != 0 {
            let (origin, step) = read_quant_meta(bytes, &mut off, "ww pos")?;
            for (axis, label) in ["ww pos x", "ww pos y", "ww pos z"].into_iter().enumerate() {
                let raw = read_bfld_chunk(bytes, &mut off, col(w, 4)?, label)?;
                let _ = decode_quant_axis(&raw, w, origin[axis], step, label)?;
            }
        } else {
            for label in ["ww pos x", "ww pos y", "ww pos z"] {
                let raw = read_bfld_chunk(bytes, &mut off, col(w, 4)?, label)?;
                let _ = decode_f32_xor_shuf(&raw, w, label)?;
            }
        }
        let ww_vel_f16 = flags & BFLD_V2_FLAG_WW_VEL_F16 != 0;
        for label in ["ww vel x", "ww vel y", "ww vel z"] {
            let raw = read_bfld_chunk(
                bytes,
                &mut off,
                col(w, if ww_vel_f16 { 2 } else { 4 })?,
                label,
            )?;
            if ww_vel_f16 {
                let _ = decode_f16_xor_shuf(&raw, w, label)?;
            } else {
                let _ = decode_f32_xor_shuf(&raw, w, label)?;
            }
        }
        let kinds = read_bfld_chunk(bytes, &mut off, w, "ww kinds")?;
        for &k in &kinds {
            if k > 2 {
                return Err(format!("invalid whitewater kind {k}"));
            }
            whitewater_kinds.push(f32::from(k));
        }
        if flags & BFLD_V2_FLAG_WW_RADIUS_U16 != 0 {
            let step = take_f32_le(bytes, &mut off)?;
            if !step.is_finite() || step <= 0.0 {
                return Err("invalid BFLD v2 whitewater radius_step".into());
            }
            let raw = read_bfld_chunk(bytes, &mut off, col(w, 2)?, "ww radii")?;
            for code in unshuffle_u16(&raw, w) {
                if !(f32::from(code) * step).is_finite() {
                    return Err("non-finite BFLD v2 whitewater radius".into());
                }
            }
        } else {
            let raw = read_bfld_chunk(bytes, &mut off, col(w, 4)?, "ww radii")?;
            let _ = decode_f32_xor_shuf(&raw, w, "ww radii")?;
        }
        let lifetimes = if flags & BFLD_V2_FLAG_WW_LIFETIME_F16 != 0 {
            let cap = take_f32_le(bytes, &mut off)?;
            if !cap.is_finite() {
                return Err("non-finite BFLD v2 whitewater lifetime_cap".into());
            }
            let raw = read_bfld_chunk(bytes, &mut off, col(w, 2)?, "ww lifetimes")?;
            unshuffle_u16(&raw, w)
                .into_iter()
                .enumerate()
                .map(|(i, code)| {
                    if code == BFLD_V2_WW_LIFETIME_CAP_SENTINEL {
                        Ok(cap)
                    } else {
                        f16_to_f32_finite(code, "ww lifetimes", i)
                    }
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            let raw = read_bfld_chunk(bytes, &mut off, col(w, 4)?, "ww lifetimes")?;
            decode_f32_xor_shuf(&raw, w, "ww lifetimes")?
        };
        let raw_birth = read_bfld_chunk(bytes, &mut off, col(w, 4)?, "ww birth")?;
        let birth = decode_f32_xor_shuf(&raw_birth, w, "ww birth")?;
        if flags & BFLD_V2_FLAG_WW_DERIVE_LIFE != 0 {
            let drop_time = take_f32_le(bytes, &mut off)?;
            if !drop_time.is_finite() {
                return Err("non-finite BFLD v2 whitewater drop_time".into());
            }
            for (lt, b) in lifetimes.iter().zip(&birth) {
                if !(lt - (drop_time - b).max(0.0)).is_finite() {
                    return Err("non-finite BFLD v2 derived whitewater life".into());
                }
            }
        } else {
            let raw_life = read_bfld_chunk(bytes, &mut off, col(w, 4)?, "ww life")?;
            let _ = decode_f32_xor_shuf(&raw_life, w, "ww life")?;
        }
        let raw_slots = read_bfld_chunk(bytes, &mut off, col(w, 4)?, "ww slots")?;
        if flags & BFLD_V2_FLAG_WW_SLOT_U32_DELTA != 0 {
            let _ = decode_u32_delta_shuf(&raw_slots, w);
        } else {
            let _ = decode_f32_xor_shuf(&raw_slots, w, "ww slots")?;
        }
    }

    if off != bytes.len() {
        return Err(format!(
            "BFLD v2 trailing bytes: ended at {off}, len {}",
            bytes.len()
        ));
    }
    Ok(DecodedBfluid {
        frame,
        positions,
        indices,
        whitewater_kinds,
    })
}

fn decode_bfluid(bytes: &[u8]) -> Result<DecodedBfluid, String> {
    if bytes.len() < BFLD_HEADER_LEN || &bytes[..4] != b"BFLD" {
        return Err("bad BFLD magic or truncated header".into());
    }
    let version = read_u32_le(bytes, 4)?;
    if version == 2 {
        return decode_bfluid_v2(bytes);
    }
    if version != 1 {
        return Err(format!("unsupported BFLD version {version}"));
    }
    let frame = read_u32_le(bytes, 8)?;
    let n = read_u32_le(bytes, 12)? as usize;
    let m = read_u32_le(bytes, 16)? as usize;
    let w = read_u32_le(bytes, 20)? as usize;
    if !m.is_multiple_of(3) {
        return Err("BFLD index count is not a multiple of 3".into());
    }
    let expected = BFLD_HEADER_LEN
        .checked_add(n.checked_mul(36).ok_or("vertex overflow")?)
        .and_then(|v| v.checked_add(m.checked_mul(4).ok_or("index overflow").ok()?))
        .and_then(|v| v.checked_add(w.checked_mul(48)?))
        .ok_or("BFLD payload overflow")?;
    if bytes.len() != expected {
        return Err(format!(
            "BFLD length {} != expected {expected} for {n}v/{m}i/{w}w",
            bytes.len()
        ));
    }
    let mut off = BFLD_HEADER_LEN;
    let positions = vec3_column(&bytes[off..off + n * 12])?;
    off += n * 12;
    let normals = vec3_column(&bytes[off..off + n * 12])?;
    off += n * 12;
    let velocities = vec3_column(&bytes[off..off + n * 12])?;
    off += n * 12;
    let idx_bytes = &bytes[off..off + m * 4];
    let indices: Vec<u32> = idx_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    off += m * 4;
    for column in [&positions, &normals, &velocities] {
        for v in column {
            if !v.iter().all(|c| c.is_finite()) {
                return Err("non-finite BFLD vertex".into());
            }
        }
    }
    for idx in &indices {
        if *idx as usize >= n {
            return Err(format!("BFLD index {idx} out of range {n}"));
        }
    }
    let mut whitewater_kinds = Vec::with_capacity(w);
    for chunk in bytes[off..].as_chunks::<48>().0 {
        let record = f32_words(chunk)?;
        if !record.iter().all(|c| c.is_finite()) {
            return Err("non-finite BFLD whitewater record".into());
        }
        let kind = record[7];
        if !(0.0..=2.0).contains(&kind) || kind.fract() != 0.0 {
            return Err(format!("invalid whitewater kind {kind}"));
        }
        whitewater_kinds.push(kind);
    }
    Ok(DecodedBfluid {
        frame,
        positions,
        indices,
        whitewater_kinds,
    })
}

// ---------------------------------------------------------------------------
// Independent .ba_mseq grid cache codec (WT01/TF01/SW01 + zlib planes)
// ---------------------------------------------------------------------------

fn encode_mseq(tag: &[u8; 4], frame: u32, width: u32, height: u32, cells: &[[f32; 4]]) -> Vec<u8> {
    assert_eq!(cells.len(), (width * height) as usize);
    let mut planes = Vec::with_capacity(cells.len() * 16);
    for lane in 0..4 {
        for cell in cells {
            planes.extend_from_slice(&cell[lane].to_bits().to_le_bytes());
        }
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(3));
    enc.write_all(&planes).expect("compress planes");
    let compressed = enc.finish().expect("finish zlib");
    let mut out = Vec::with_capacity(16 + compressed.len());
    out.extend_from_slice(tag);
    push_u32(&mut out, frame);
    push_u32(&mut out, width);
    push_u32(&mut out, height);
    out.extend_from_slice(&compressed);
    out
}

type DecodedMseq = (Vec<u8>, u32, u32, u32, Vec<[f32; 4]>);

fn decode_mseq(bytes: &[u8]) -> Result<DecodedMseq, String> {
    if bytes.len() < 16 {
        return Err("truncated .ba_mseq header".into());
    }
    let tag = bytes[..4].to_vec();
    let frame = read_u32_le(bytes, 4)?;
    let width = read_u32_le(bytes, 8)?;
    let height = read_u32_le(bytes, 12)?;
    let count = (width as usize)
        .checked_mul(height as usize)
        .ok_or("grid dimensions overflow")?;
    let mut dec = ZlibDecoder::new(&bytes[16..]);
    let mut raw = Vec::new();
    dec.read_to_end(&mut raw)
        .map_err(|e| format!("invalid zlib stream: {e}"))?;
    if raw.len() != count * 16 {
        return Err(format!(
            "grid plane bytes {} != expected {}",
            raw.len(),
            count * 16
        ));
    }
    let words = f32_words(&raw)?;
    if !words.iter().all(|v| v.is_finite()) {
        return Err("non-finite grid cell".into());
    }
    let mut cells = vec![[0.0f32; 4]; count];
    for (lane, plane) in (0..4).map(|lane| (lane, &words[lane * count..(lane + 1) * count])) {
        for (cell, value) in cells.iter_mut().zip(plane) {
            cell[lane] = *value;
        }
    }
    Ok((tag, frame, width, height, cells))
}

// ---------------------------------------------------------------------------
// Independent sequence.json v9 wire model (canonical field order for blake3)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
enum LayerWire {
    Liquid,
    Spray,
    Wetting,
    ThinFilm,
    ShallowWater,
    Vdb,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct OutputWire {
    layers: Option<Vec<LayerWire>>,
    preroll: u32,
    stride: u32,
    include_velocity: bool,
    no_mesh: bool,
    sidecar: Option<()>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SampleWire {
    frame: u32,
    vertices: usize,
    triangles: usize,
    bytes: usize,
    blake3: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ThinFilmWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    capillary: Option<()>,
    resolution: [u32; 2],
    origin: [f32; 3],
    tangent_u: [f32; 3],
    tangent_v: [f32; 3],
    width_m: f32,
    height_m: f32,
    density: f32,
    viscosity: f32,
    surface_tension: f32,
    slip_length: f32,
    contact_angle_deg: f32,
    hysteresis_pa: f32,
    yield_stress: f32,
    heterogeneity: f32,
    gravity: [f32; 3],
    absorption_rate: f32,
    capture_band_m: f32,
    open_bottom: bool,
    substeps_per_frame: u32,
}

fn thin_film_wire() -> ThinFilmWire {
    ThinFilmWire {
        capillary: None,
        resolution: [8, 8],
        origin: [0.0, 0.0, 0.0],
        tangent_u: [1.0, 0.0, 0.0],
        tangent_v: [0.0, 1.0, 0.0],
        width_m: 1.5,
        height_m: 1.0,
        density: 1060.0,
        viscosity: 0.045,
        surface_tension: 0.058,
        slip_length: 0.00004,
        contact_angle_deg: 28.0,
        hysteresis_pa: 2.2,
        yield_stress: 1.2,
        heterogeneity: 0.45,
        gravity: [0.0, 0.0, -9.81],
        absorption_rate: 0.0,
        capture_band_m: 0.045,
        open_bottom: false,
        substeps_per_frame: 16,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SequenceWire {
    version: u32,
    recipe: String,
    frame_start: u32,
    frame_end: u32,
    output: OutputWire,
    fps: f32,
    resolution: [u32; 3],
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    thin_film: Option<ThinFilmWire>,
    shallow_water: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    binding: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    look: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    optics: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    auto_material: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    receivers: Vec<Value>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    mixed: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    phase_sss: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    embedded_ballistic: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    foam: Option<Value>,
    layers: BTreeMap<LayerWire, Vec<SampleWire>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ManifestWire {
    sequence: SequenceWire,
    blake3: String,
}

fn digest_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

fn write_manifest(dir: &Path, seq: &SequenceWire) -> Result<(), String> {
    let bytes = serde_json::to_vec(seq).map_err(|e| e.to_string())?;
    let envelope = ManifestWire {
        sequence: seq.clone(),
        blake3: digest_hex(&bytes),
    };
    fs::write(
        dir.join("sequence.json"),
        serde_json::to_vec(&envelope).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
}

fn read_manifest(dir: &Path) -> Result<ManifestWire, String> {
    let bytes = fs::read(dir.join("sequence.json")).map_err(|e| e.to_string())?;
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}

fn reseal_manifest(dir: &Path, seq: &SequenceWire) -> Result<(), String> {
    write_manifest(dir, seq)
}

/// Flaw kinds used by the synthetic take writer/model.
const FLAW_NONE: u8 = 0;
const FLAW_BAD_CHECKSUM: u8 = 1;
const FLAW_TRUNCATED: u8 = 2;
const FLAW_BAD_VERSION: u8 = 3;
const FLAW_INCOMPLETE_TRACK: u8 = 4;
const FLAW_ONLY_VDB: u8 = 5;
const FLAW_STRIDE_BUG: u8 = 6;

fn write_take(
    dir: &Path,
    start: u32,
    frames: u32,
    stride: u32,
    with_mseq: bool,
    flaw: u8,
) -> Result<(), String> {
    if dir.exists() {
        fs::remove_dir_all(dir).map_err(|e| e.to_string())?;
    }
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let end = start + frames.saturating_sub(1);
    let stride = stride.max(1);
    let mut sample_frames: Vec<u32> = (start..=end).step_by(stride as usize).collect();
    if flaw == FLAW_STRIDE_BUG && stride > 1 {
        sample_frames = (start..=end).collect();
    }
    if sample_frames.is_empty() {
        return Err("empty frame range".into());
    }
    let mut liquid_samples = Vec::new();
    let mut film_samples = Vec::new();
    for &frame in &sample_frames {
        let shift = (frame - start) as f32 * 0.35;
        let tri = [
            [-0.8 + shift, -0.55, 0.35],
            [0.2 + shift, -0.55, 0.35],
            [-0.3 + shift, 0.55, 0.65],
        ];
        let bfluid = encode_bfluid(frame, &tri, &[0, 1, 2]);
        fs::write(dir.join(format!("frame_{frame:04}.bfluid")), &bfluid)
            .map_err(|e| e.to_string())?;
        liquid_samples.push(SampleWire {
            frame,
            vertices: 3,
            triangles: 1,
            bytes: bfluid.len(),
            blake3: digest_hex(&bfluid),
        });
        if with_mseq {
            let cells = vec![[0.0f32, 0.0, 0.0, 0.0]; 64];
            let mseq = encode_mseq(b"TF01", frame, 8, 8, &cells);
            fs::write(dir.join(format!("thin_film_{frame:04}.ba_mseq")), &mseq)
                .map_err(|e| e.to_string())?;
            film_samples.push(SampleWire {
                frame,
                vertices: 0,
                triangles: 0,
                bytes: mseq.len(),
                blake3: digest_hex(&mseq),
            });
        }
    }
    let mut layers = BTreeMap::new();
    layers.insert(LayerWire::Liquid, liquid_samples);
    if with_mseq {
        layers.insert(LayerWire::ThinFilm, film_samples);
    }
    let mut seq = SequenceWire {
        version: 9,
        recipe: digest_hex(b"t16-synthetic-recipe"),
        frame_start: start,
        frame_end: end,
        output: OutputWire {
            layers: None,
            preroll: 0,
            stride,
            include_velocity: true,
            no_mesh: false,
            sidecar: None,
        },
        fps: 24.0,
        resolution: [16, 16, 16],
        domain_min: [-1.0, -1.0, 0.0],
        domain_max: [1.0, 1.0, 2.0],
        thin_film: with_mseq.then(thin_film_wire),
        shallow_water: None,
        binding: None,
        look: Some("water".into()),
        optics: None,
        auto_material: Some(true),
        receivers: Vec::new(),
        mixed: false,
        phase_sss: false,
        embedded_ballistic: false,
        foam: None,
        layers,
    };
    match flaw {
        FLAW_NONE | FLAW_STRIDE_BUG => {}
        FLAW_BAD_CHECKSUM => {
            write_manifest(dir, &seq)?;
            let mut envelope = read_manifest(dir)?;
            let first = envelope.blake3.remove(0);
            let replacement = if first == '0' { '1' } else { '0' };
            envelope.blake3.insert(0, replacement);
            fs::write(
                dir.join("sequence.json"),
                serde_json::to_vec(&envelope).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            return Ok(());
        }
        FLAW_TRUNCATED => {
            write_manifest(dir, &seq)?;
            let bytes = fs::read(dir.join("sequence.json")).map_err(|e| e.to_string())?;
            fs::write(dir.join("sequence.json"), &bytes[..bytes.len().min(12)])
                .map_err(|e| e.to_string())?;
            return Ok(());
        }
        FLAW_BAD_VERSION => {
            seq.version = 8;
        }
        FLAW_INCOMPLETE_TRACK => {
            if let Some(track) = seq.layers.get_mut(&LayerWire::Liquid) {
                track.pop();
            }
        }
        FLAW_ONLY_VDB => {
            let mut layers = BTreeMap::new();
            let vdb_frames: Vec<SampleWire> = sample_frames
                .iter()
                .map(|&frame| SampleWire {
                    frame,
                    vertices: 0,
                    triangles: 0,
                    bytes: 0,
                    blake3: digest_hex(b""),
                })
                .collect();
            layers.insert(LayerWire::Vdb, vdb_frames);
            seq.layers = layers;
            seq.thin_film = None;
        }
        _ => {}
    }
    write_manifest(dir, &seq)
}

// ---------------------------------------------------------------------------
// Independent BFLUID01 (48-byte header) codec
// ---------------------------------------------------------------------------

const BFLUID01_HEADER_LEN: usize = 48;
const BFLUID01_VERT_CHUNK: usize = 16384;

fn push_quant_vec3(out: &mut Vec<u8>, vals: &[[f32; 3]]) {
    push_u32(out, vals.len() as u32);
    for chunk in vals.chunks(BFLUID01_VERT_CHUNK) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for v in chunk {
            for ((l, h), value) in lo.iter_mut().zip(hi.iter_mut()).zip(v) {
                *l = (*l).min(*value);
                *h = (*h).max(*value);
            }
        }
        for &value in &lo {
            push_f32(out, value);
        }
        for &value in &hi {
            push_f32(out, value);
        }
        for (a, (&l, &h)) in lo.iter().zip(hi.iter()).enumerate() {
            let span = h - l;
            let inv = if span > 0.0 { 65535.0 / span } else { 0.0 };
            for v in chunk {
                let q = (((v[a] - l) * inv).clamp(0.0, 65535.0)).round() as u16;
                out.extend_from_slice(&q.to_le_bytes());
            }
        }
    }
}

fn encode_mesh_payload(out: &mut Vec<u8>, positions: &[[f32; 3]], indices: &[u32]) {
    out.push(0);
    push_u32(out, 1);
    out.extend_from_slice(&0.0f64.to_bits().to_le_bytes());
    push_quant_vec3(out, positions);
    push_u32(out, positions.len() as u32);
    for _ in positions {
        out.extend_from_slice(&0i16.to_le_bytes());
        out.extend_from_slice(&0i16.to_le_bytes());
    }
    let zeros = vec![[0.0f32; 3]; positions.len()];
    push_quant_vec3(out, &zeros);
    push_u32(out, indices.len() as u32);
    let mut prev = 0i64;
    let mut zigzag = Vec::with_capacity(indices.len());
    for &idx in indices {
        let delta = i64::from(idx) - prev;
        prev = i64::from(idx);
        let d32 = delta as i32;
        zigzag.push(((d32 << 1) ^ (d32 >> 31)) as u32);
    }
    for lane in 0..4 {
        for value in &zigzag {
            out.push((value >> (lane * 8)) as u8);
        }
    }
}

fn encode_bfluid01(frame: u32, positions: &[[f32; 3]], indices: &[u32]) -> Vec<u8> {
    let mut raw = Vec::new();
    raw.push(0u8);
    encode_mesh_payload(&mut raw, positions, indices);
    let digest = blake3::hash(&raw);
    let mut out = Vec::with_capacity(BFLUID01_HEADER_LEN + raw.len());
    out.extend_from_slice(b"BFLUID01");
    push_u32(&mut out, 1);
    push_u32(&mut out, 1);
    push_u32(&mut out, frame);
    push_u32(&mut out, 0);
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    out.extend_from_slice(&digest.as_bytes()[..16]);
    out.extend_from_slice(&raw);
    out
}

struct DecodedBfluid01 {
    frame: u32,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
    has_spray: bool,
    has_wetting: bool,
}

fn take_bytes<'a>(data: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], String> {
    let end = pos.checked_add(n).ok_or("BFLUID01 offset overflow")?;
    let slice = data
        .get(*pos..end)
        .ok_or_else(|| "truncated BFLUID01 payload".to_owned())?;
    *pos = end;
    Ok(slice)
}

fn raw_u32(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let b = take_bytes(data, pos, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn raw_f32(data: &[u8], pos: &mut usize) -> Result<f32, String> {
    Ok(f32::from_bits(raw_u32(data, pos)?))
}

fn raw_f64(data: &[u8], pos: &mut usize) -> Result<f64, String> {
    let b = take_bytes(data, pos, 8)?;
    let mut a = [0u8; 8];
    a.copy_from_slice(b);
    Ok(f64::from_bits(u64::from_le_bytes(a)))
}

fn read_quant_vec3(data: &[u8], pos: &mut usize) -> Result<Vec<[f32; 3]>, String> {
    let count = raw_u32(data, pos)? as usize;
    if count > 20_000_000 {
        return Err("implausible BFLUID01 vertex count".into());
    }
    let mut out = Vec::with_capacity(count);
    let mut remaining = count;
    while remaining > 0 {
        let n = remaining.min(BFLUID01_VERT_CHUNK);
        let lo = [
            raw_f32(data, pos)?,
            raw_f32(data, pos)?,
            raw_f32(data, pos)?,
        ];
        let hi = [
            raw_f32(data, pos)?,
            raw_f32(data, pos)?,
            raw_f32(data, pos)?,
        ];
        for (&l, &h) in lo.iter().zip(hi.iter()) {
            if !l.is_finite() || !h.is_finite() || l > h {
                return Err("invalid BFLUID01 chunk bounds".into());
            }
        }
        let span = [
            (hi[0] - lo[0]) / 65535.0,
            (hi[1] - lo[1]) / 65535.0,
            (hi[2] - lo[2]) / 65535.0,
        ];
        let base = out.len();
        out.resize(base + n, [0.0; 3]);
        for (a, (&l, &s)) in lo.iter().zip(span.iter()).enumerate() {
            let bytes = take_bytes(data, pos, n * 2)?;
            for (i, pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
                let q = u16::from_le_bytes(*pair);
                out[base + i][a] = l + f32::from(q) * s;
            }
        }
        remaining -= n;
    }
    Ok(out)
}

type DecodedMeshPayload = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>);

fn decode_mesh_payload(data: &[u8], pos: &mut usize) -> Result<DecodedMeshPayload, String> {
    let _flags = take_bytes(data, pos, 1)?[0];
    let _active = raw_u32(data, pos)?;
    let _extract = raw_f64(data, pos)?;
    let positions = read_quant_vec3(data, pos)?;
    let n_count = raw_u32(data, pos)? as usize;
    if n_count != positions.len() {
        return Err(format!(
            "BFLUID01 normal count {n_count} != vertex count {}",
            positions.len()
        ));
    }
    let n_bytes = take_bytes(data, pos, n_count * 4)?;
    let mut normals = Vec::with_capacity(n_count);
    for pair in n_bytes.as_chunks::<4>().0 {
        let qx = i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32767.0;
        let qy = i16::from_le_bytes([pair[2], pair[3]]) as f32 / 32767.0;
        let z = 1.0 - qx.abs() - qy.abs();
        let t = (-z).max(0.0);
        let nx = qx + if qx >= 0.0 { -t } else { t };
        let ny = qy + if qy >= 0.0 { -t } else { t };
        let len = (nx * nx + ny * ny + z * z).sqrt();
        if !len.is_finite() || len <= 1e-20 {
            return Err("invalid BFLUID01 normal".into());
        }
        normals.push([nx / len, ny / len, z / len]);
    }
    let velocities = read_quant_vec3(data, pos)?;
    if velocities.len() != positions.len() {
        return Err("BFLUID01 velocity count mismatch".into());
    }
    let i_count = raw_u32(data, pos)? as usize;
    let i_bytes = take_bytes(data, pos, i_count * 4)?;
    let mut indices = Vec::with_capacity(i_count);
    let mut prev = 0i64;
    for (i, &lane0) in i_bytes[..i_count].iter().enumerate() {
        let encoded = u32::from_le_bytes([
            lane0,
            i_bytes[i_count + i],
            i_bytes[2 * i_count + i],
            i_bytes[3 * i_count + i],
        ]);
        let d32 = ((encoded >> 1) as i32) ^ (-((encoded & 1) as i32));
        prev += i64::from(d32);
        let idx = u32::try_from(prev).map_err(|_| "corrupt BFLUID01 index".to_owned())?;
        if idx as usize >= positions.len() {
            return Err("BFLUID01 index out of range".into());
        }
        indices.push(idx);
    }
    Ok((positions, normals, indices))
}

fn decode_bfluid01(bytes: &[u8], expected_frame: u32) -> Result<DecodedBfluid01, String> {
    if bytes.len() < BFLUID01_HEADER_LEN || &bytes[..8] != b"BFLUID01" {
        return Err("truncated BFLUID01 header or bad magic".into());
    }
    let version = read_u32_le(bytes, 8)?;
    if version != 1 {
        return Err(format!("unsupported BFLUID01 version {version}"));
    }
    let flags = read_u32_le(bytes, 12)?;
    if flags & !3 != 0 || flags & 1 == 0 {
        return Err(format!("unsupported BFLUID01 flags {flags}"));
    }
    let frame = read_u32_le(bytes, 16)?;
    if frame != expected_frame {
        return Err(format!(
            "cached BFLUID01 frame {frame} != expected {expected_frame}"
        ));
    }
    let raw_len =
        usize::try_from(read_u64_le(bytes, 24)?).map_err(|_| "raw length overflow".to_owned())?;
    let payload = &bytes[BFLUID01_HEADER_LEN..];
    let digest = blake3::hash(payload);
    if digest.as_bytes()[..16] != bytes[32..48] {
        return Err("BFLUID01 checksum mismatch".into());
    }
    let raw = if flags & 2 != 0 {
        let mut dec = ruzstd::decoding::StreamingDecoder::new(payload)
            .map_err(|e| format!("invalid BFLUID01 zstd stream: {e}"))?;
        let mut buf = vec![0u8; raw_len];
        dec.read_exact(&mut buf)
            .map_err(|e| format!("truncated BFLUID01 zstd stream: {e}"))?;
        let mut extra = [0u8; 1];
        if dec
            .read(&mut extra)
            .map_err(|e| format!("corrupt BFLUID01 zstd stream: {e}"))?
            != 0
        {
            return Err("trailing BFLUID01 zstd bytes".into());
        }
        buf
    } else {
        if payload.len() != raw_len {
            return Err("BFLUID01 raw length mismatch".into());
        }
        payload.to_vec()
    };
    let mut pos = 0usize;
    let presence = take_bytes(&raw, &mut pos, 1)?[0];
    let (positions, normals, indices) = decode_mesh_payload(&raw, &mut pos)?;
    let has_spray = presence & 1 != 0;
    let has_wetting = presence & 2 != 0;
    if has_spray {
        let _ = decode_mesh_payload(&raw, &mut pos)?;
    }
    if has_wetting {
        let _ = decode_mesh_payload(&raw, &mut pos)?;
        let mask_count = raw_u32(&raw, &mut pos)? as usize;
        let _ = take_bytes(&raw, &mut pos, mask_count * 2)?;
    }
    if pos != raw.len() {
        return Err("trailing bytes in BFLUID01 payload".into());
    }
    if !positions
        .iter()
        .chain(&normals)
        .all(|v| v.iter().all(|c| c.is_finite()))
    {
        return Err("non-finite BFLUID01 geometry".into());
    }
    Ok(DecodedBfluid01 {
        frame,
        positions,
        normals,
        indices,
        has_spray,
        has_wetting,
    })
}

// ---------------------------------------------------------------------------
// Independent BASIMSRC v1 parser (found inside saved .blend ID property bytes)
// ---------------------------------------------------------------------------

struct SimLiquid {
    index: u32,
    cache_dir: String,
    fps: f32,
    body: String,
    spray: String,
    pool: String,
}

struct SimSources {
    snow_count: usize,
    liquids: Vec<SimLiquid>,
}

fn read_len_str(bytes: &[u8], pos: &mut usize) -> Option<String> {
    let len = read_u32_le(bytes, *pos).ok()? as usize;
    let start = pos.checked_add(4)?;
    let end = start.checked_add(len)?;
    let s = std::str::from_utf8(bytes.get(start..end)?).ok()?.to_owned();
    *pos = end;
    Some(s)
}

fn parse_basimsrc(blob: &[u8]) -> Option<SimSources> {
    let magic = b"BASIMSRC";
    let mut start = None;
    for (i, window) in blob.windows(magic.len()).enumerate() {
        if window == magic {
            start = Some(i);
            break;
        }
    }
    let mut pos = start? + 8;
    if read_u32_le(blob, pos).ok()? != 1 {
        return None;
    }
    pos += 4;
    let snow_count = read_u32_le(blob, pos).ok()? as usize;
    pos += 4;
    for _ in 0..snow_count {
        let _index = read_u32_le(blob, pos).ok()?;
        pos += 4;
        let _dir = read_len_str(blob, &mut pos)?;
        pos += 4;
        pos += 4;
        let flags = read_u32_le(blob, pos).ok()?;
        pos += 4;
        pos += 8;
        for _ in 0..3 {
            let _ = read_len_str(blob, &mut pos)?;
        }
        if flags & 2 != 0 {
            let targets = read_u32_le(blob, pos).ok()? as usize;
            pos += 4;
            for _ in 0..targets {
                pos += 4;
                let _ = read_len_str(blob, &mut pos)?;
                pos += 8;
            }
        }
    }
    let liquid_count = read_u32_le(blob, pos).ok()? as usize;
    pos += 4;
    let mut liquids = Vec::with_capacity(liquid_count);
    for _ in 0..liquid_count {
        let index = read_u32_le(blob, pos).ok()?;
        pos += 4;
        let cache_dir = read_len_str(blob, &mut pos)?;
        let fps = f32::from_bits(read_u32_le(blob, pos).ok()?);
        pos += 4;
        let body = read_len_str(blob, &mut pos)?;
        let spray = read_len_str(blob, &mut pos)?;
        let pool = read_len_str(blob, &mut pos)?;
        liquids.push(SimLiquid {
            index,
            cache_dir,
            fps,
            body,
            spray,
            pool,
        });
    }
    Some(SimSources {
        snow_count,
        liquids,
    })
}

// ---------------------------------------------------------------------------
// P-BB-16-1 — presets contract, help, argument errors, no cache writes
// ---------------------------------------------------------------------------

fn validate_presets(prop: &str, presets: &Value) {
    assert_eq!(
        presets["schema_version"],
        json!(1),
        "{prop}: schema_version"
    );
    assert_eq!(presets["crate"], json!("ba-fluid-gpu"), "{prop}: crate");
    let modes = presets["modes"].as_array().expect("modes");
    assert_eq!(modes.len(), 3, "{prop}: three solver modes");
    for mode in ["liquid", "gas", "coupled"] {
        assert!(
            modes.iter().any(|m| m.as_str() == Some(mode)),
            "{prop}: missing mode {mode}: {modes:?}"
        );
    }
    let playable = presets["playable_layers"]
        .as_array()
        .expect("playable_layers");
    for layer in ["liquid", "spray", "thin_film", "shallow_water", "wetting"] {
        assert!(
            playable.iter().any(|v| v.as_str() == Some(layer)),
            "{prop}: missing playable layer {layer}"
        );
    }
    let liquids = presets["liquid_presets"]
        .as_array()
        .expect("liquid_presets");
    assert_eq!(liquids.len(), 10, "{prop}: ten liquid presets");
    let names = [
        "water",
        "blood",
        "thick_blood",
        "slime",
        "goo",
        "honey",
        "oil",
        "milk",
        "mercury",
        "custom",
    ];
    for name in names {
        let entry = liquids
            .iter()
            .find(|e| e["preset"] == json!(name))
            .unwrap_or_else(|| panic!("{prop}: missing liquid preset {name}"));
        let cfg = &entry["config"];
        let rho = fnum(&cfg["rest_density"], &format!("{prop}:{name}:rest_density"));
        let mu = fnum(&cfg["viscosity"], &format!("{prop}:{name}:viscosity"));
        let sigma = fnum(
            &cfg["surface_tension"],
            &format!("{prop}:{name}:surface_tension"),
        );
        assert!(
            rho > 0.0 && rho.is_finite(),
            "{prop}: {name} rest_density {rho}"
        );
        assert!(mu > 0.0 && mu.is_finite(), "{prop}: {name} viscosity {mu}");
        assert!(
            sigma > 0.0 && sigma.is_finite(),
            "{prop}: {name} surface_tension {sigma}"
        );
        let optics = &entry["optics"];
        let ior = fnum(&optics["ior"], &format!("{prop}:{name}:ior"));
        assert!((1.0..=2.5).contains(&ior), "{prop}: {name} ior {ior}");
        assert!(fnum(&optics["roughness"], "roughness") >= 0.0);
        let base = optics["base_color"].as_array().expect("base_color");
        assert_eq!(base.len(), 4, "{prop}: {name} base_color length");
        let absorption = fnum(&optics["volume_absorption_density"], "absorption");
        assert!(absorption >= 0.0 && absorption.is_finite());
    }
    let blood = liquids
        .iter()
        .find(|e| e["preset"] == json!("blood"))
        .unwrap();
    let water = liquids
        .iter()
        .find(|e| e["preset"] == json!("water"))
        .unwrap();
    assert!(
        fnum(&blood["config"]["rest_density"], "blood rho")
            > fnum(&water["config"]["rest_density"], "water rho"),
        "{prop}: blood must be denser than water"
    );
    assert!(
        fnum(&blood["config"]["viscosity"], "blood mu")
            > fnum(&water["config"]["viscosity"], "water mu"),
        "{prop}: blood must be more viscous than water"
    );
    assert!(
        fnum(
            &blood["optics"]["volume_absorption_density"],
            "blood absorption"
        ) > fnum(
            &water["optics"]["volume_absorption_density"],
            "water absorption"
        ),
        "{prop}: blood absorption must exceed water"
    );
    assert!(
        fnum(&blood["config"]["surface_tension"], "blood sigma")
            < fnum(&water["config"]["surface_tension"], "water sigma"),
        "{prop}: blood surface tension must be below water"
    );
    assert_eq!(
        blood["aliases"],
        json!(["arterial_blood"]),
        "{prop}: blood alias"
    );
    let goo = liquids
        .iter()
        .find(|e| e["preset"] == json!("goo"))
        .unwrap();
    assert_eq!(goo["aliases"], json!(["ooze"]), "{prop}: goo alias");
    let gas = presets["gas_presets"].as_array().expect("gas_presets");
    assert_eq!(gas.len(), 5, "{prop}: five gas presets");
    let gas_cfg = |name: &str| -> Value {
        gas.iter()
            .find(|e| e["preset"] == json!(name))
            .unwrap_or_else(|| panic!("{prop}: missing gas preset {name}"))["config"]
            .clone()
    };
    let smoke = gas_cfg("smoke");
    for key in ["burn_rate", "heat_release_k", "soot_rate", "expansion_rate"] {
        assert_eq!(
            fnum(&smoke[key], key),
            0.0,
            "{prop}: smoke {key} must stay zero"
        );
    }
    for name in ["fire", "explosion"] {
        let cfg = gas_cfg(name);
        assert!(
            fnum(&cfg["burn_rate"], name) > 0.0,
            "{prop}: {name} must burn"
        );
        assert!(
            fnum(&cfg["heat_release_k"], name) > 0.0,
            "{prop}: {name} heat"
        );
        assert!(fnum(&cfg["soot_rate"], name) > 0.0, "{prop}: {name} soot");
        assert!(
            fnum(&cfg["expansion_rate"], name) > 0.0,
            "{prop}: {name} expansion"
        );
    }
    let fire = gas_cfg("fire");
    let explosion = gas_cfg("explosion");
    let steam = gas_cfg("steam");
    assert!(
        fnum(&explosion["heat_release_k"], "explosion") > fnum(&fire["heat_release_k"], "fire"),
        "{prop}: explosion must release more heat than fire"
    );
    assert!(
        fnum(&steam["temp_cooling"], "steam") > fnum(&smoke["temp_cooling"], "smoke"),
        "{prop}: steam cools faster than smoke"
    );
    let adhesion = presets["adhesion_presets"]
        .as_array()
        .expect("adhesion_presets");
    assert_eq!(adhesion.len(), 5, "{prop}: five adhesion presets");
    assert!(
        adhesion
            .iter()
            .any(|e| e["preset"] == json!("arterial_blood")),
        "{prop}: adhesion arterial_blood"
    );
    let scenarios = presets["scenarios"].as_array().expect("scenarios");
    assert_eq!(scenarios.len(), 6, "{prop}: six scenario presets");
    for name in [
        "wall_splat_rivulets",
        "lake_splash",
        "swamp_plunge",
        "blood_spray",
        "fireball",
        "smoke_plume",
    ] {
        let entry = scenarios
            .iter()
            .find(|e| e["scenario"] == json!(name))
            .unwrap_or_else(|| panic!("{prop}: missing scenario {name}"));
        assert!(
            entry["solver_stack"]
                .as_str()
                .is_some_and(|s| !s.trim().is_empty()),
            "{prop}: scenario {name} solver_stack missing"
        );
    }
    assert!(
        presets["shaders"].as_array().is_some_and(|s| !s.is_empty()),
        "{prop}: shader manifest required"
    );
}

/// P-BB-16-1: `ba fluid presets` structured JSON invariants, help exits, argument errors and no GPU/cache writes.
#[test]
fn p_bb_16_1_fluid_presets_contract_and_cli_errors() {
    let sb = Sandbox::new("t16-presets").unwrap();
    let prop = "P-BB-16-1";
    let cache_before = tree_listing(&sb.cache_home);
    let presets = ba_ok(&sb, &["fluid", "presets", "--json"], prop);
    validate_presets(prop, &presets);
    let plain = ba_ok(&sb, &["fluid", "presets"], prop);
    assert_eq!(
        plain, presets,
        "{prop}: --json must not change the preset table"
    );

    for sub in [&["fluid", "--help"][..], &["fluid", "solve", "--help"][..]] {
        let out = sb.ba(sub).unwrap();
        out.assert_exit(prop, 0);
        let text = format!("{} {}", out.stdout, out.stderr);
        for verb in ["presets", "solve", "bench"] {
            assert!(text.contains(verb), "{prop}: help {sub:?} lacks {verb}");
        }
    }

    // P-BB-16-1: help must advertise the real 4M default particle budget, not a stale value.
    let fluid_help = sb.ba(&["fluid", "--help"]).unwrap();
    fluid_help.assert_exit(prop, 0);
    let default_re = regex_lite::Regex::new(r"Defaults: solve[^\n]*\b(\d+) particles").unwrap();
    let default_particles = default_re
        .captures(&fluid_help.stdout)
        .and_then(|caps| caps.get(1))
        .and_then(|m| m.as_str().parse::<u64>().ok())
        .unwrap_or_else(|| {
            panic!(
                "{prop}: ba fluid --help stdout lacks a parsable 'Defaults: solve ... <N> particles' line\n{}",
                fluid_help.summary()
            )
        });
    assert_eq!(
        default_particles, 4_000_000u64,
        "{prop}: ba fluid --help must advertise DEFAULT_PARTICLES=4000000\n{}",
        fluid_help.summary()
    );

    for args in [
        &["fluid", "presets", "extra"][..],
        &["fluid", "presets", "--verbose"][..],
        &["fluid", "nope"][..],
        &["fluid"][..],
        &["fluid", "bench", "--scene", "adhesion"][..],
        &["fluid", "bench", "--scene", "rain"][..],
    ] {
        let out = sb.ba(args).unwrap();
        assert_eq!(
            out.code,
            Some(2),
            "{prop}: {args:?} must exit 2\n{}",
            out.summary()
        );
        let envelope = error_envelope(&out, prop);
        let code = envelope["error"]["code"].as_str().unwrap_or("");
        assert!(
            matches!(code, "PARSE_ERROR" | "VALIDATION_ERROR"),
            "{prop}: {args:?} code {code}\n{}",
            out.summary()
        );
    }
    assert_eq!(
        tree_listing(&sb.cache_home),
        cache_before,
        "{prop}: presets/help must not write into the cache directory"
    );
}

// ---------------------------------------------------------------------------
// P-BB-16-2 — CLI validation matrix, RPC unknown commands, FLUID bake validation
// ---------------------------------------------------------------------------

/// P-BB-16-2: invalid `ba fluid solve` argv fails closed before creating output directories, and daemon fluid RPCs/`bake.physics` validate structurally.
#[test]
fn p_bb_16_2_fluid_cli_validation_matrix_and_rpc_contract() {
    let sb = Sandbox::new("t16-cli-val").unwrap();
    let prop = "P-BB-16-2";
    let nonempty = sb.path("nonempty");
    fs::create_dir_all(&nonempty).unwrap();
    fs::write(nonempty.join("keep.txt"), b"x").unwrap();
    let nonempty_s = pstr(&nonempty);
    let out_root = sb.path("never_created");

    let cases: Vec<Vec<String>> = vec![
        vec!["fluid".into(), "solve".into(), "--unknown".into()],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--scene".into(),
            "blood".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "nope".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--preset".into(),
            "ketchup".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "fireball".into(),
            "--preset".into(),
            "water".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--res".into(),
            "4".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--res".into(),
            "513".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--res".into(),
            "16x0x16".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--frames".into(),
            "0".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--particles".into(),
            "0".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--format".into(),
            "vdb".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "fireball".into(),
            "--format".into(),
            "bfluid".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--format".into(),
            "ply".into(),
            "--no-mesh".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "fireball".into(),
            "--thin-film".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--layers".into(),
            "liquid,waves".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--layers".into(),
            "liquid,liquid".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--layers".into(),
            "vdb".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--receivers".into(),
            "some".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--surface-scale".into(),
            "3".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--preset".into(),
            "water".into(),
            "--recipe".into(),
            r#"{"preset":"blood"}"#.into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--recipe".into(),
            "null".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "lake_splash".into(),
            "--res".into(),
            "48".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "blood".into(),
            "--frame-start".into(),
            "4294967295".into(),
            "--frames".into(),
            "2".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "rain".into(),
            "--rain".into(),
            r#"{"drops":32}"#.into(),
            "--stride".into(),
            "2".into(),
        ],
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "rain".into(),
            "--out-dir".into(),
            nonempty_s.clone(),
            "--rain".into(),
            r#"{"drops":32}"#.into(),
        ],
    ];
    for (i, args) in cases.iter().enumerate() {
        let out_dir = out_root.join(format!("case_{i}"));
        let mut full = args.clone();
        if !args.iter().any(|a| a == "--out-dir") {
            // The rain case already carries its own out dir.
            full.extend(["--out-dir".into(), pstr(&out_dir)]);
        }
        let refs: Vec<&str> = full.iter().map(String::as_str).collect();
        let out = sb.ba(&refs).unwrap();
        assert_eq!(
            out.code,
            Some(2),
            "{prop}: case {i} {full:?} must fail with exit 2\n{}",
            out.summary()
        );
        let envelope = error_envelope(&out, prop);
        let code = envelope["error"]["code"].as_str().unwrap_or("");
        assert!(
            matches!(code, "PARSE_ERROR" | "VALIDATION_ERROR"),
            "{prop}: case {i} code {code}\n{}",
            out.summary()
        );
        let msg = err_message(&out).to_lowercase();
        assert!(!msg.is_empty(), "{prop}: case {i} empty error message");
        if i == 24 {
            assert!(
                msg.contains("directory") || msg.contains("empty"),
                "{prop}: non-empty rain out dir message: {msg}"
            );
        }
        assert!(
            !out_dir.exists(),
            "{prop}: invalid case {i} created --out-dir {}",
            out_dir.display()
        );
    }
    assert!(
        nonempty.join("keep.txt").is_file(),
        "{prop}: non-empty dir must stay intact"
    );

    // Daemon RPC surface: fluid.* are not registered commands (UNKNOWN_COMMAND),
    // and bake.physics(kind:FLUID) rejects malformed gpu_fluid before GPU work.
    let daemon = Daemon::start_in(&sb, DaemonOpts::direct("t16val").gpu(false)).unwrap();
    let mut client = daemon.client().unwrap();
    for cmd in [
        "fluid.solve",
        "fluid.presets",
        "fluid.import_sequence",
        "fluid.load_sequence_frame",
    ] {
        let body = client
            .err(prop, cmd, json!({}), ErrorCode::UnknownCommand)
            .unwrap();
        assert!(!body.message.trim().is_empty(), "{prop}: {cmd} message");
    }
    let body = client
        .err(
            prop,
            "bake.physics",
            json!({
                "kind": "FLUID",
                "solver": "GPU",
                "frame_start": 1,
                "frame_end": 1,
                "gpu_fluid": {"nope": true, "resolution": [4, 4, 4]},
            }),
            ErrorCode::ValidationError,
        )
        .unwrap();
    let errors = body
        .details
        .as_ref()
        .and_then(|d| d.get("errors"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    assert!(
        !errors.is_empty(),
        "{prop}: bake.physics details.errors empty: {body:?}"
    );
    let joined = errors
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .join("; ");
    assert!(
        joined.contains("nope") && joined.contains("resolution"),
        "{prop}: expected both errors joined, got {joined}"
    );
    let mut daemon = daemon;
    daemon.finish().expect("M-ALL-3: clean daemon teardown");
}

// ---------------------------------------------------------------------------
// P-BB-16-3 — Blood fluid/smoke validation and GPU-free s.vdb_smoke
// ---------------------------------------------------------------------------

const LIQUID_SCRIPT_TEMPLATE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.liquid(baku.Fluid {
        look: __LOOK__,
        min: [-0.3, -0.3, 0.0],
        max: [0.3, 0.3, 0.6],
        grid: [__GRID__, __GRID__, __GRID__],
        fps: 24.0f32,
        origin: [0.0, 0.0, 0.2],
        velocity: [0.0, 0.0, 1.0],
        radius: __RADIUS__,
        first: 0u32,
        last: 1u32,
        particles_per_cell: 2u32,
        max_particles: 2000u32,
        max_whitewater: 128u32,
        couple_snow: false,
    })?
}
"#;

fn liquid_script(look: &str, grid: u32, radius: f32) -> String {
    LIQUID_SCRIPT_TEMPLATE
        .replace("__LOOK__", look)
        .replace("__GRID__", &grid.to_string())
        .replace("__RADIUS__", &format!("{radius:?}f32"))
}

/// P-BB-16-3: invalid Blood liquid/smoke registrations fail at SCRIPT_ERROR before GPU, while a valid tiny `s.vdb_smoke` registers GPU-free.
#[test]
fn p_bb_16_3_blood_fluid_smoke_validation_gpu_free() {
    let sb = Sandbox::new("t16-blood-val").unwrap();
    let prop = "P-BB-16-3";

    let bad_liquid = [
        (
            liquid_script(r#"baku.LiquidLook { preset: "ketchup" }"#, 16, 0.04),
            "preset",
        ),
        (liquid_script("baku.liquid(.Water)", 4, 0.04), "resolution"),
        (liquid_script("baku.liquid(.Water)", 16, 0.0), "emitter"),
    ];
    for (script, needle) in bad_liquid {
        let out = sb.run_blood("val", &script, &["--reset"]).unwrap();
        out.assert_err(prop);
        assert_eq!(
            out.err_code().as_deref(),
            Some("SCRIPT_ERROR"),
            "{prop}: expected SCRIPT_ERROR\n{}",
            out.summary()
        );
        let msg = format!("{} {}", out.stderr, out.stdout).to_lowercase();
        assert!(
            msg.contains(needle),
            "{prop}: expected '{needle}' in error, got:\n{}",
            out.summary()
        );
    }

    let smoke_script = |body: &str| {
        format!(
            r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let _ = s.vdb_smoke(baku.VdbSmoke {{ {body} }})?
}}
"#
        )
    };
    let bad_smoke = [
        (
            smoke_script(
                "grid: [16u32,16u32,16u32], first: 0u32, last: 1u32, density_scale: -1.0f32",
            ),
            "optics",
        ),
        (
            smoke_script("grid: [16u32,16u32,16u32], first: 0u32, last: 1u32, anisotropy: 2.0f32"),
            "optics",
        ),
        (
            smoke_script("grid: [4u32,4u32,4u32], first: 0u32, last: 1u32"),
            "resolution",
        ),
    ];
    for (script, needle) in bad_smoke {
        let out = sb.run_blood("val", &script, &["--reset"]).unwrap();
        out.assert_err(prop);
        assert_eq!(
            out.err_code().as_deref(),
            Some("SCRIPT_ERROR"),
            "{prop}: smoke expected SCRIPT_ERROR\n{}",
            out.summary()
        );
        let msg = format!("{} {}", out.stderr, out.stdout).to_lowercase();
        assert!(
            msg.contains(needle),
            "{prop}: smoke expected '{needle}', got:\n{}",
            out.summary()
        );
    }

    // Valid tiny registration: FluidSession::new/init_domain only, no wgpu acquire.
    let valid = smoke_script(
        "min: [-0.2,-0.2,0.0], max: [0.2,0.2,0.4], grid: [16u32,16u32,16u32], first: 0u32, last: 1u32, density: 0.5f32, temperature_k: 600.0f32",
    );
    let out = sb.run_blood("val", &valid, &["--reset"]).unwrap();
    out.assert_ok(prop);
}

// ---------------------------------------------------------------------------
// P-BB-16-4 — synthetic sequence.json / BFLD / .ba_mseq replay and corruption
// ---------------------------------------------------------------------------

const SEQUENCE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let take = baku.arg_str("take", "")
    let start = baku.arg_u32("start", 1u32)
    s.frame(start)?
    s.sequence(take, .None)?
}
"#;

fn run_sequence_script(sb: &Sandbox, session: &str, take: &Path, start: u32) -> CmdOut {
    let start_s = start.to_string();
    sb.run_blood_args(
        session,
        SEQUENCE_BLOOD,
        &["--reset"],
        &[("take", &pstr(take)), ("start", &start_s)],
    )
    .expect("spawn ba run s.sequence")
}

/// P-BB-16-4: independent BFLD/sequence.json/.ba_mseq generation, replay acceptance and corruption rejection.
#[test]
fn p_bb_16_4_synthetic_sequence_and_ba_mseq_contract() {
    let sb = Sandbox::new("t16-seq").unwrap();
    let prop = "P-BB-16-4";
    let dir = sb.path("take_valid");
    write_take(&dir, 1, 3, 1, true, FLAW_NONE).unwrap();

    // Independent codec round-trips over the exact generated cache files.
    let bfluid = fs::read(dir.join("frame_0001.bfluid")).unwrap();
    let decoded = decode_bfluid(&bfluid).expect("valid BFLD");
    assert_eq!(decoded.frame, 1, "{prop}: BFLD frame");
    assert_eq!(
        (decoded.positions.len(), decoded.indices.len()),
        (3, 3),
        "{prop}: BFLD topology"
    );
    assert_eq!(decoded.indices, vec![0, 1, 2], "{prop}: BFLD indices");
    let mseq = fs::read(dir.join("thin_film_0001.ba_mseq")).unwrap();
    let (tag, frame, w, h, cells) = decode_mseq(&mseq).expect("valid ba_mseq");
    assert_eq!(tag, b"TF01".to_vec(), "{prop}: thin_film tag");
    assert_eq!(
        (frame, w, h, cells.len()),
        (1, 8, 8, 64),
        "{prop}: ba_mseq header"
    );
    let manifest = read_manifest(&dir).unwrap();
    let canonical = serde_json::to_vec(&manifest.sequence).unwrap();
    assert_eq!(
        manifest.blake3,
        digest_hex(&canonical),
        "{prop}: manifest blake3"
    );
    assert_eq!(
        manifest.sequence.layers.keys().copied().collect::<Vec<_>>(),
        vec![LayerWire::Liquid, LayerWire::ThinFilm],
        "{prop}: layer order"
    );

    let out = run_sequence_script(&sb, "seq", &dir, 1);
    out.assert_ok(prop);

    // Corruption matrix: every malformed take must reject at s.sequence with SCRIPT_ERROR.
    let flaws = [
        (FLAW_BAD_CHECKSUM, "checksum"),
        (FLAW_TRUNCATED, "sequence.json"),
        (FLAW_BAD_VERSION, "version"),
        (FLAW_INCOMPLETE_TRACK, "incomplete"),
        (FLAW_ONLY_VDB, "liquid or spray"),
    ];
    for (flaw, needle) in flaws {
        let bad = sb.path(format!("take_flaw_{flaw}"));
        write_take(&bad, 1, 3, 1, true, flaw).unwrap();
        let out = run_sequence_script(&sb, "seq", &bad, 1);
        out.assert_err(prop);
        assert_eq!(
            out.err_code().as_deref(),
            Some("SCRIPT_ERROR"),
            "{prop}: flaw {flaw} expected SCRIPT_ERROR\n{}",
            out.summary()
        );
        let msg = format!("{} {}", out.stderr, out.stdout).to_lowercase();
        assert!(
            msg.contains(needle),
            "{prop}: flaw {flaw} expected '{needle}' in:\n{}",
            out.summary()
        );
    }
}

// ---------------------------------------------------------------------------
// P-BB-16-5 — .blend BASIMSRC persistence of synthetic BFLUID01 cache
// ---------------------------------------------------------------------------

const LIQUID_SAVE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.frame_range(1i32, 2i32)?
    s.render_engine("CYCLES")?
    s.sky(0.02, 0.02, 0.02)?
    let _ = s.light(baku.point(400.0, 0.1).at(1.5, -2.0, 2.0))?
    let _ = s.liquid(baku.Fluid {
        look: baku.liquid(.Water),
        min: [-0.3, -0.3, 0.0],
        max: [0.3, 0.3, 0.6],
        grid: [16u32, 16u32, 16u32],
        fps: 24.0f32,
        origin: [0.0, 0.0, 0.2],
        velocity: [0.0, 0.0, 1.0],
        radius: 0.04,
        first: 0u32,
        last: 1u32,
        particles_per_cell: 2u32,
        max_particles: 2000u32,
        max_whitewater: 128u32,
        couple_snow: false,
    })?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(50.0).at(0.0, -1.7, 0.45).look_at(0.0, 0.0, 0.3) })?
    s.save_blend_ex("take.blend", baku.SaveBlendOptions { relative_remap: true, autopack: false, compress: false, copy: false })?
}
"#;

/// P-BB-16-5: saving a Blood live liquid persists BASIMSRC with a cache directory; synthetic BFLUID01 frames dropped there decode and survive explicit-cache or auto-cache relocation rules.
#[test]
fn p_bb_16_5_basimsrc_and_synthetic_bfluid01_persistence() {
    let sb = Sandbox::new("t16-sim-persist").unwrap();
    let prop = "P-BB-16-5";
    let out = sb.run_blood("persist", LIQUID_SAVE_SCRIPT, &[]).unwrap();
    out.assert_ok(prop);
    let blend_path = sb.path("take.blend");
    let blend = fs::read(&blend_path).unwrap_or_else(|e| panic!("{prop}: read blend: {e}"));
    let parsed = parse_basimsrc(&blend)
        .unwrap_or_else(|| panic!("{prop}: saved blend has no parsable BASIMSRC"));
    assert_eq!(parsed.snow_count, 0, "{prop}: unexpected snow sources");
    assert_eq!(
        parsed.liquids.len(),
        1,
        "{prop}: one persisted liquid source"
    );
    let liquid = &parsed.liquids[0];
    assert_eq!(liquid.index, 0, "{prop}: liquid index");
    assert!(
        (liquid.fps - 24.0).abs() < 1e-4,
        "{prop}: fps {}",
        liquid.fps
    );
    assert!(
        liquid.cache_dir.contains("blendcache_take")
            && liquid.cache_dir.contains("snow")
            && liquid.cache_dir.contains("liquid"),
        "{prop}: auto cache not relocated under blendcache: {}",
        liquid.cache_dir
    );
    assert!(!liquid.body.is_empty() && !liquid.spray.is_empty() && !liquid.pool.is_empty());
    let liquid_dir = PathBuf::from(&liquid.cache_dir);
    for frame in [0u32, 1, 2] {
        let shift = frame as f32 * 0.2;
        let tri = [
            [-0.4 + shift, -0.3, 0.3],
            [0.4 + shift, -0.3, 0.3],
            [0.0 + shift, 0.4, 0.5],
        ];
        let blob = encode_bfluid01(frame, &tri, &[0, 1, 2]);
        let path = liquid_dir.join(format!("fluid_{frame:06}.bfluid"));
        fs::create_dir_all(&liquid_dir).unwrap();
        fs::write(&path, &blob).unwrap();
        let decoded = decode_bfluid01(&fs::read(&path).unwrap(), frame).unwrap();
        assert_eq!(
            decoded.frame, frame,
            "{prop}: synthetic BFLUID01 frame {frame}"
        );
        assert_eq!(decoded.positions.len(), 3, "{prop}: synthetic positions");
        assert_eq!(decoded.indices, vec![0, 1, 2], "{prop}: synthetic indices");
        assert!(!decoded.has_spray && !decoded.has_wetting);
    }

    // Explicit cache dir stays untouched by save (not relocated under blendcache).
    let explicit = sb.path("explicit_liquid_cache");
    let sb2 = Sandbox::with_opts(
        "t16-sim-explicit",
        SandboxOpts {
            extra_env: vec![("BAKU_LIQUID_CACHE_DIR".into(), pstr(&explicit))],
            ..Default::default()
        },
    )
    .unwrap();
    let out = sb2.run_blood("persist", LIQUID_SAVE_SCRIPT, &[]).unwrap();
    out.assert_ok(prop);
    let blend2 = fs::read(sb2.path("take.blend")).unwrap();
    let parsed2 = parse_basimsrc(&blend2).expect("BASIMSRC explicit");
    assert_eq!(parsed2.liquids.len(), 1, "{prop}: explicit liquid source");
    let explicit_s = pstr(&explicit);
    assert!(
        parsed2.liquids[0]
            .cache_dir
            .starts_with(explicit_s.as_str()),
        "{prop}: explicit cache dir must be preserved, got {}",
        parsed2.liquids[0].cache_dir
    );
    let explicit_liquid = PathBuf::from(&parsed2.liquids[0].cache_dir);
    let blob = encode_bfluid01(
        1,
        &[[0.0, 0.0, 0.3], [0.4, 0.0, 0.3], [0.2, 0.3, 0.5]],
        &[0, 1, 2],
    );
    fs::create_dir_all(&explicit_liquid).unwrap();
    fs::write(explicit_liquid.join("fluid_000001.bfluid"), &blob).unwrap();
    assert!(
        decode_bfluid01(&blob, 1).is_ok(),
        "{prop}: explicit synthetic BFLUID01 must decode"
    );
}

// ---------------------------------------------------------------------------
// Shrinkable PBTs (GPU-free)
// ---------------------------------------------------------------------------

/// P-BB-16-1b: preset table queries over generated liquid/gas/scenario selections and malformed CLI args.
#[test]
fn p_bb_16_1_presets_selection_property() {
    let sb = Sandbox::new("t16-prop-presets").unwrap();
    let prop = "P-BB-16-1";
    let liquid_names = [
        "water",
        "blood",
        "thick_blood",
        "slime",
        "goo",
        "honey",
        "oil",
        "milk",
        "mercury",
        "custom",
    ];
    let scenario_names = [
        "wall_splat_rivulets",
        "lake_splash",
        "swamp_plunge",
        "blood_spray",
        "fireball",
        "smoke_plume",
    ];
    bb_property(
        prop,
        6,
        gens::tuple((gens::u8_range(0..=9), gens::u8_range(0..=5), gens::bool())),
        |_cx, (liq_idx, scene_idx, style_json)| {
            let args: &[&str] = if style_json {
                &["fluid", "presets", "--json"]
            } else {
                &["fluid", "presets"]
            };
            let presets = ba_ok(&sb, args, prop);
            let liquid_name = liquid_names[(liq_idx % 10) as usize];
            let entry = presets["liquid_presets"]
                .as_array()
                .and_then(|arr| arr.iter().find(|e| e["preset"] == json!(liquid_name)))
                .unwrap_or_else(|| panic!("{prop}: missing liquid {liquid_name}"));
            let rho = fnum(&entry["config"]["rest_density"], "prop rho");
            let ior = fnum(&entry["optics"]["ior"], "prop ior");
            prop_assert!(
                rho > 0.0 && rho.is_finite(),
                "{prop}: {liquid_name} rho {rho}"
            );
            prop_assert!(
                (1.0..=2.5).contains(&ior),
                "{prop}: {liquid_name} ior {ior}"
            );
            let scenario = scenario_names[(scene_idx % 6) as usize];
            let s = presets["scenarios"]
                .as_array()
                .and_then(|arr| arr.iter().find(|e| e["scenario"] == json!(scenario)))
                .unwrap_or_else(|| panic!("{prop}: missing scenario {scenario}"));
            prop_assert!(
                s["solver_stack"].as_str().is_some_and(|v| !v.is_empty()),
                "{prop}: {scenario} missing solver_stack"
            );
        },
    )
    .check();
}

/// P-BB-16-2b: generated invalid solver argv combinations always exit 2 with structured JSON and never create `--out-dir`.
#[test]
fn p_bb_16_2_fluid_cli_reject_property() {
    let sb = Sandbox::new("t16-prop-cli").unwrap();
    let prop = "P-BB-16-2";
    let mut counter = 0u32;
    bb_property(
        prop,
        6,
        gens::tuple((
            gens::u8_range(0..=7),
            gens::i32_range(-4..=600),
            gens::bool(),
        )),
        |_cx, (kind, res, alternate)| {
            counter += 1;
            let out_dir = sb.path(format!("prop_out_{counter}_{alternate}"));
            let scene = if kind == 2 || kind == 6 {
                "fireball"
            } else {
                "blood"
            };
            let mut args: Vec<String> = vec![
                "fluid".into(),
                "solve".into(),
                "--scene".into(),
                scene.into(),
                "--out-dir".into(),
                pstr(&out_dir),
                "--res".into(),
                res.to_string(),
            ];
            match kind {
                0 => args.extend(["--frames".into(), "0".into()]),
                1 => args.extend(["--format".into(), "vdb".into()]),
                2 => args.extend(["--format".into(), "bfluid".into()]),
                3 => args.extend(["--layers".into(), "liquid,liquid".into()]),
                4 => args.extend(["--surface-scale".into(), "3".into()]),
                5 => args.extend(["--receivers".into(), "bogus".into()]),
                6 => args.extend(["--thin-film".into()]),
                _ => args.extend(["--unknown-flag".into()]),
            }
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let out = sb.ba(&refs).unwrap();
            prop_assert_eq!(out.code, Some(2), "{prop}: {args:?}\n{}\n", out.summary());
            let envelope = error_envelope(&out, prop);
            let code = envelope["error"]["code"].as_str().unwrap_or("");
            prop_assert!(
                matches!(code, "PARSE_ERROR" | "VALIDATION_ERROR"),
                "{prop}: code {code} for {args:?}"
            );
            prop_assert!(
                !err_message(&out).trim().is_empty(),
                "{prop}: empty message"
            );
            prop_assert!(!out_dir.exists(), "{prop}: invalid argv created out dir");
        },
    )
    .check();
}

/// P-BB-16-4b: generated synthetic take ranges/strides/flaws match the replay model (ok iff valid manifest).
#[test]
fn p_bb_16_4_synthetic_sequence_property() {
    let sb = Sandbox::new("t16-prop-seq").unwrap();
    let prop = "P-BB-16-4";
    let mut counter = 0u32;
    bb_property(
        prop,
        6,
        gens::tuple((
            gens::u32_range(1..=4),
            gens::u32_range(1..=3),
            gens::u32_range(1..=3),
            gens::u8_range(0..=6),
            gens::bool(),
        )),
        |_cx, (start, frames, stride, flaw, with_mseq)| {
            counter += 1;
            let dir = sb.path(format!("prop_take_{counter}"));
            write_take(&dir, start, frames, stride, with_mseq, flaw).expect("write take");
            let out = run_sequence_script(&sb, "pseq", &dir, start);
            let expect_ok = flaw == FLAW_NONE
                || (flaw == FLAW_STRIDE_BUG && (stride <= 1 || frames <= 1));
            if expect_ok {
                prop_assert!(
                    out.success(),
                    "{prop}: valid take start={start} frames={frames} stride={stride} mseq={with_mseq} rejected:\n{}",
                    out.summary()
                );
            } else {
                prop_assert!(!out.success(), "{prop}: flaw {flaw} take accepted");
                prop_assert_eq!(
                    out.err_code().as_deref(),
                    Some("SCRIPT_ERROR"),
                    "{prop}: flaw {flaw} should be SCRIPT_ERROR\n{}",
                    out.summary()
                );
                prop_assert!(
                    !format!("{} {}", out.stderr, out.stdout).trim().is_empty(),
                    "{prop}: empty failure output"
                );
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// GPU tests (tiny grids/particles; never the 4M default)
// ---------------------------------------------------------------------------

const LIQUID_LIVE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    s.sky(0.02, 0.02, 0.02)?
    let _ = s.light(baku.point(500.0, 0.1).at(1.5, -2.0, 2.0))?
    let _ = s.liquid(baku.Fluid {
        look: baku.liquid(.Water),
        min: [-0.3, -0.3, 0.0],
        max: [0.3, 0.3, 0.6],
        grid: [24u32, 24u32, 24u32],
        fps: 24.0f32,
        origin: [0.0, 0.0, 0.2],
        velocity: [0.0, 0.0, 1.5],
        radius: 0.08,
        first: 0u32,
        last: 1u32,
        particles_per_cell: 4u32,
        max_particles: 4000u32,
        max_whitewater: 256u32,
        couple_snow: false,
    })?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(50.0).at(0.0, -1.3, 0.42).look_at(0.0, 0.0, 0.3) })?
}
"#;

const BLOOD_JET_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    s.sky(0.02, 0.02, 0.02)?
    let _ = s.light(baku.point(500.0, 0.1).at(1.5, -2.0, 2.0))?
    let floor = baku.FluidCollider.box([0.0, 0.0, -0.08], [1.0, 1.0, 0.08], true)
    let wall = baku.FluidCollider.box([0.18, 0.0, 0.5], [0.05, 0.75, 0.55], true)
    let jet = baku.Fluid {
        look: baku.liquid(.ArterialBlood),
        min: [-0.6, -0.6, 0.0],
        max: [0.8, 0.6, 1.0],
        grid: [24u32, 24u32, 24u32],
        fps: 24.0f32,
        origin: [0.0, 0.0, 0.25],
        velocity: [4.0, 0.0, 1.0],
        radius: 0.07,
        first: 0u32,
        last: 1u32,
        particles_per_cell: 4u32,
        max_particles: 4000u32,
        max_whitewater: 256u32,
        colliders: [floor, wall],
        couple_snow: false,
    }
    s.blood_jet(jet)?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(50.0).at(0.0, -1.5, 0.5).look_at(0.1, 0.0, 0.35) })?
}
"#;

fn render_sequence_workbench(
    sb: &Sandbox,
    session: &str,
    out_dir: &Path,
    frames: &[u32],
    prop: &str,
) -> CmdOut {
    let out = sb
        .ba_json(
            session,
            "render.sequence",
            &json!({
                "out_dir": pstr(out_dir),
                "frames": frames,
                "engine": "BLENDER_WORKBENCH",
                "device": "CPU",
                "width": 32,
                "height": 32,
                "samples": 1,
                "denoise": false,
                "detail": true,
            }),
        )
        .unwrap();
    if out.success() {
        out.assert_ok(prop);
    }
    out
}

fn render_frame_workbench(
    sb: &Sandbox,
    session: &str,
    frame: u32,
    png: &Path,
    prop: &str,
) -> CmdOut {
    let out = sb
        .ba_json(
            session,
            "render.frame",
            &json!({
                "frame": frame,
                "preset": "workbench",
                "device": "CPU",
                "width": 32,
                "height": 32,
                "path": pstr(png),
                "attach": "none",
            }),
        )
        .unwrap();
    if out.success() {
        out.assert_ok(prop);
    }
    out
}

fn saved_liquid_cache_dir(
    sb: &Sandbox,
    session: &str,
    blend_name: &str,
    prop: &str,
) -> PathBuf {
    let blend = sb.path(blend_name);
    sb.ba_json(session, "session.save", &json!({"path": pstr(&blend)}))
        .unwrap()
        .assert_ok(prop);
    let bytes = fs::read(&blend).unwrap();
    let parsed = parse_basimsrc(&bytes)
        .unwrap_or_else(|| panic!("{prop}: saved blend has no parsable BASIMSRC"));
    assert_eq!(parsed.liquids.len(), 1, "{prop}: persisted liquid source");
    PathBuf::from(&parsed.liquids[0].cache_dir)
}

fn bfluid_file_for(files: &[PathBuf], frame: u32) -> PathBuf {
    let suffix = format!("fluid_{frame:06}.bfluid");
    files
        .iter()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(suffix.as_str()))
        .unwrap_or_else(|| panic!("missing {suffix} in {files:?}"))
        .clone()
}

fn scene_object_names(sb: &Sandbox, session: &str, prop: &str) -> Vec<String> {
    let out = sb
        .ba_json(session, "scene.inspect", &json!({"detail": true}))
        .unwrap_or_else(|e| panic!("{prop}: spawn scene.inspect: {e:#}"));
    out.assert_ok(prop);
    let detail = out
        .result()
        .unwrap_or_else(|e| panic!("{prop}: parse scene.inspect: {e}\n{}", out.summary()));
    let mut names: Vec<String> = detail["objects"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: scene.inspect has no objects array: {detail}"))
        .iter()
        .filter_map(|row| row["name"].as_str().map(str::to_owned))
        .collect();
    names.sort();
    names
}

fn run_sequence_at(sb: &Sandbox, session: &str, take: &Path, frame: u32) -> CmdOut {
    let frame_s = frame.to_string();
    sb.run_blood_args(
        session,
        SEQUENCE_BLOOD,
        &[],
        &[("take", &pstr(take)), ("start", &frame_s)],
    )
    .expect("spawn ba run s.sequence")
}

fn assert_overlay_invalid_state(out: &CmdOut, prop: &str, what: &str) {
    let envelope = error_envelope(out, prop);
    assert_eq!(
        out.code,
        Some(5),
        "{prop}: {what}: INVALID_STATE must exit 5\n{}",
        out.summary()
    );
    assert_eq!(
        envelope["error"]["code"].as_str(),
        Some("INVALID_STATE"),
        "{prop}: {what}: expected INVALID_STATE, not INTERNAL_ERROR: {envelope}"
    );
    assert_eq!(
        envelope["error"]["retryable"],
        json!(false),
        "{prop}: {what}: INVALID_STATE must not be retryable: {envelope}"
    );
}

/// P-BB-16-14: corrupt .bfluid frames and out-of-range sequence frames fail Blood overlay materialization as non-retryable INVALID_STATE (exit 5) and roll the scene back.
#[test]
fn p_bb_16_14_fluid_overlay_errors_are_invalid_state_not_internal() {
    let sb = Sandbox::new("t16-overlay-err").unwrap();
    let prop = "P-BB-16-14";

    // Positive control: a valid synthetic take materializes a fluid overlay object GPU-free.
    let ok_dir = sb.path("take_ok");
    write_take(&ok_dir, 1, 2, 1, true, FLAW_NONE).unwrap();
    let ok_before = scene_object_names(&sb, "ok", prop);
    run_sequence_at(&sb, "ok", &ok_dir, 1).assert_ok(prop);
    let ok_after = scene_object_names(&sb, "ok", prop);
    assert!(
        ok_after.iter().any(|name| !ok_before.contains(name)),
        "{prop}: valid take did not materialize a fluid overlay object: before={ok_before:?} after={ok_after:?}"
    );

    // Corrupt .bfluid payloads with a re-signed manifest so s.sequence succeeds and
    // overlay materialization is the failing step.
    for kind in ["bad_magic", "truncated"] {
        let dir = sb.path(format!("take_{kind}"));
        write_take(&dir, 1, 2, 1, true, FLAW_NONE).unwrap();
        let frame_path = dir.join("frame_0001.bfluid");
        let mut bfluid = fs::read(&frame_path).unwrap();
        match kind {
            "bad_magic" => bfluid[..4].copy_from_slice(b"BAD!"),
            _ => bfluid.truncate(12),
        }
        fs::write(&frame_path, &bfluid).unwrap();
        let mut manifest = read_manifest(&dir).unwrap();
        let liquid = manifest
            .sequence
            .layers
            .get_mut(&LayerWire::Liquid)
            .and_then(|track| track.first_mut())
            .unwrap_or_else(|| panic!("{prop}: {kind}: synthetic liquid track missing"));
        liquid.blake3 = digest_hex(&bfluid);
        liquid.bytes = bfluid.len();
        reseal_manifest(&dir, &manifest.sequence).unwrap();

        let session = format!("corrupt_{kind}");
        let before = scene_object_names(&sb, &session, prop);
        assert!(
            before.iter().all(|name| !name.starts_with("Fluid.")),
            "{prop}: {kind}: unexpected pre-run Fluid object: {before:?}"
        );
        let out = run_sequence_at(&sb, &session, &dir, 1);
        assert_overlay_invalid_state(&out, prop, kind);
        let after = scene_object_names(&sb, &session, prop);
        assert_eq!(
            after, before,
            "{prop}: {kind}: failed overlay materialization mutated the scene"
        );
        assert!(
            after.iter().all(|name| !name.starts_with("Fluid.")),
            "{prop}: {kind}: failed overlay materialization left a Fluid object: {after:?}"
        );
    }

    // Scene frame outside the manifest's cached 1..=2 range must fail materialization too.
    let range_dir = sb.path("take_range");
    write_take(&range_dir, 1, 2, 1, true, FLAW_NONE).unwrap();
    let before = scene_object_names(&sb, "out_of_range", prop);
    let out = run_sequence_at(&sb, "out_of_range", &range_dir, 99);
    assert_overlay_invalid_state(&out, prop, "out_of_range");
    let after = scene_object_names(&sb, "out_of_range", prop);
    assert_eq!(
        after, before,
        "{prop}: out_of_range: failed overlay materialization mutated the scene"
    );
    assert!(
        after.iter().all(|name| !name.starts_with("Fluid.")),
        "{prop}: out_of_range: failed overlay materialization left a Fluid object: {after:?}"
    );
}

/// P-BB-16-8: tiny CLI `ba fluid solve --scene blood` writes a valid v1 sequence, verified BFLD frames, finite bounds, valid indices and frame-to-frame motion.
#[test]
#[ignore = "gpu"]
fn gpu_fluid_cli_solve_tiny_blood_bfluid_sequence() {
    require_gpu("P-BB-16-8");
    let sb = Sandbox::new_gpu("t16-gpu-cli").unwrap();
    let prop = "P-BB-16-8";
    let out_dir = sb.path("cli_blood_take");
    let out = sb
        .ba(&[
            "fluid",
            "solve",
            "--scene",
            "blood",
            "--res",
            "16",
            "--allow-coarse",
            "--particles",
            "8000",
            "--frames",
            "3",
            "--layers",
            "liquid",
            "--receivers",
            "none",
            "--surface-scale",
            "1",
            "--out-dir",
            &pstr(&out_dir),
            "--json",
        ])
        .unwrap();
    out.assert_ok(prop);
    let receipt = out.result().unwrap();
    assert_eq!(receipt["ok"], json!(true), "{prop}: ok");
    assert_eq!(receipt["scene"], json!("blood"), "{prop}: scene");
    assert_eq!(
        receipt["export"]["format"],
        json!("bfluid"),
        "{prop}: format"
    );
    assert_eq!(
        receipt["export"]["frame_start"],
        json!(1),
        "{prop}: frame_start"
    );
    assert_eq!(
        receipt["export"]["frame_end"],
        json!(3),
        "{prop}: frame_end"
    );
    assert_eq!(
        receipt["export"]["layers"]["liquid"]["frames"],
        json!(3),
        "{prop}: liquid frames"
    );
    assert_eq!(receipt["export"]["stride"], json!(1), "{prop}: stride");

    let manifest = read_manifest(&out_dir).unwrap();
    // Extract the exact serialized `"sequence":{...}` object bytes from sequence.json
    // (preserving struct field order of nested `optics`/`foam` maps) and verify blake3.
    let raw_manifest = fs::read_to_string(out_dir.join("sequence.json")).unwrap();
    let seq_start = raw_manifest.find("\"sequence\":").unwrap() + "\"sequence\":".len();
    let seq_tail = raw_manifest[seq_start..].trim_start();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    let mut seq_end = 0usize;
    for (idx, ch) in seq_tail.char_indices() {
        if in_str {
            if esc { esc = false; } else if ch == '\\' { esc = true; } else if ch == '"' { in_str = false; }
        } else if ch == '"' {
            in_str = true;
        } else if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth == 0 { seq_end = idx + 1; break; }
        }
    }
    assert!(seq_end > 0, "{prop}: could not locate sequence object");
    assert_eq!(
        manifest.blake3,
        digest_hex(&seq_tail.as_bytes()[..seq_end]),
        "{prop}: manifest blake3"
    );
    assert_eq!(manifest.sequence.version, 9, "{prop}: sequence version");
    assert_eq!(manifest.sequence.frame_start, 1, "{prop}: manifest start");
    assert_eq!(manifest.sequence.frame_end, 3, "{prop}: manifest end");
    let samples = manifest
        .sequence
        .layers
        .get(&LayerWire::Liquid)
        .expect("liquid track");
    assert_eq!(samples.len(), 3, "{prop}: liquid sample count");
    let mut previous: Option<Vec<[f32; 3]>> = None;
    let mut moved = false;
    let mut nonempty = 0usize;
    for sample in samples {
        let file = out_dir.join(format!("frame_{:04}.bfluid", sample.frame));
        let bytes = fs::read(&file).unwrap();
        assert_eq!(
            bytes.len(),
            sample.bytes,
            "{prop}: sample {} size",
            sample.frame
        );
        assert_eq!(
            digest_hex(&bytes),
            sample.blake3,
            "{prop}: sample {} blake3",
            sample.frame
        );
        let frame =
            decode_bfluid(&bytes).unwrap_or_else(|e| panic!("{prop}: {}: {e}", file.display()));
        assert_eq!(frame.frame, sample.frame, "{prop}: BFLD frame number");
        assert_eq!(frame.positions.len(), sample.vertices, "{prop}: vertices");
        assert_eq!(
            frame.indices.len(),
            sample.triangles * 3,
            "{prop}: triangles"
        );
        assert!(
            frame
                .whitewater_kinds
                .iter()
                .all(|k| (0.0..=2.0).contains(k)),
            "{prop}: invalid whitewater kind in frame {}",
            sample.frame
        );
        for p in &frame.positions {
            for (axis, coord) in p.iter().enumerate() {
                let lo = manifest.sequence.domain_min[axis] - 0.25;
                let hi = manifest.sequence.domain_max[axis] + 0.25;
                assert!(
                    (lo..=hi).contains(coord),
                    "{prop}: axis {axis} bound {lo}..={hi} violated by {p:?}"
                );
            }
        }
        if !frame.positions.is_empty() {
            nonempty += 1;
            if let Some(prev) = &previous
                && prev != &frame.positions
            {
                moved = true;
            }
            previous = Some(frame.positions);
        }
    }
    assert!(nonempty > 0, "{prop}: all liquid frames empty");
    assert!(moved, "{prop}: liquid surface must move across frames");
}

/// P-BB-16-9: live Blood `s.liquid` (Water) render.sequence writes BFLUID01 cache frames, renders distinct non-frozen frames, reuses the cache, and rejects corrupt checksums.
#[test]
#[ignore = "gpu"]
fn gpu_blood_liquid_live_cache_render_sequence_distinct() {
    require_gpu("P-BB-16-9");
    let sb = Sandbox::new_gpu("t16-gpu-live").unwrap();
    let prop = "P-BB-16-9";
    let run = sb
        .run_blood("live", LIQUID_LIVE_SCRIPT, &["--no-qa"])
        .unwrap();
    run.assert_ok(prop);

    let out1 = sb.path("seq1");
    let res = render_sequence_workbench(&sb, "live", &out1, &[1, 2], prop);
    res.assert_ok(prop);
    let frames = res.result().unwrap();
    assert_eq!(
        frames["frames_rendered"],
        json!(2),
        "{prop}: frames_rendered"
    );
    let png1 = out1.join("frame_0001.png");
    let png2 = out1.join("frame_0002.png");
    assert!(png1.is_file() && png2.is_file(), "{prop}: sequence PNGs");

    let cache_files = find_named(&sb.root, "fluid_", ".bfluid");
    assert!(
        cache_files.len() >= 2,
        "{prop}: BFLUID01 frames missing: {cache_files:?}"
    );
    let f1 = bfluid_file_for(&cache_files, 1);
    let f2 = bfluid_file_for(&cache_files, 2);
    let f1_bytes = fs::read(&f1).unwrap();
    let f2_bytes = fs::read(&f2).unwrap();
    let mut max_z = 0.0f32;
    for (frame, path) in [(1u32, &f1), (2u32, &f2)] {
        let bytes = fs::read(path).unwrap();
        let decoded = decode_bfluid01(&bytes, frame)
            .unwrap_or_else(|e| panic!("{prop}: {}: {e}", path.display()));
        assert_eq!(decoded.frame, frame, "{prop}: BFLUID01 frame");
        assert!(
            !decoded.positions.is_empty(),
            "{prop}: frame {frame} has no liquid mesh"
        );
        assert!(
            !decoded.indices.is_empty(),
            "{prop}: frame {frame} has no triangles"
        );
        for p in &decoded.positions {
            assert!(
                p.iter().all(|c| c.is_finite()),
                "{prop}: non-finite liquid vertex"
            );
            max_z = max_z.max(p[2]);
        }
    }
    assert!(max_z > 0.0, "{prop}: liquid never above domain floor");

    let img1 = read_image(&png1).unwrap();
    let img2 = read_image(&png2).unwrap();
    let diff = image_diff(&img1, &img2).unwrap();
    assert!(
        diff.changed_frac > 0.001 || diff.mae > 0.05,
        "{prop}: live liquid frames are frozen (mae {}, changed {})",
        diff.mae,
        diff.changed_frac
    );

    // Re-render reuses cache and is deterministic.
    let out2 = sb.path("seq2");
    render_sequence_workbench(&sb, "live", &out2, &[1, 2], prop).assert_ok(prop);
    assert_eq!(
        file_sha256(&out1.join("frame_0001.png")).unwrap(),
        file_sha256(&out2.join("frame_0001.png")).unwrap(),
        "{prop}: repeated render frame 1 must match"
    );
    assert_eq!(
        file_sha256(&out1.join("frame_0002.png")).unwrap(),
        file_sha256(&out2.join("frame_0002.png")).unwrap(),
        "{prop}: repeated render frame 2 must match"
    );
    assert_eq!(
        fs::read(&f1).unwrap(),
        f1_bytes,
        "{prop}: frame 1 cache was rewritten"
    );
    assert_eq!(
        fs::read(&f2).unwrap(),
        f2_bytes,
        "{prop}: frame 2 cache was rewritten"
    );

    // A valid synthetic BFLUID01 with magic intact on a fresh daemon session is
    // decoded as-is (not overwritten/solved).
    let synth = encode_bfluid01(
        2,
        &[[0.05, 0.0, 0.3], [0.25, 0.0, 0.3], [0.15, 0.2, 0.45]],
        &[0, 1, 2],
    );
    sb.run_blood("live_synth", LIQUID_LIVE_SCRIPT, &["--no-qa"])
        .unwrap()
        .assert_ok(prop);
    let synth_dir = saved_liquid_cache_dir(&sb, "live_synth", "saved_live_synth.blend", prop);
    fs::create_dir_all(&synth_dir).unwrap();
    let synth_f2 = synth_dir.join("fluid_000002.bfluid");
    fs::write(&synth_f2, &synth).unwrap();
    let out3 = sb.path("seq3");
    render_sequence_workbench(&sb, "live_synth", &out3, &[1, 2], prop).assert_ok(prop);
    assert_eq!(
        fs::read(&synth_f2).unwrap(),
        synth,
        "{prop}: cached valid BFLUID01 was rewritten"
    );

    // Corrupt the payload (magic intact) in the fresh session's own cache dir ->
    // decode must fail loudly, never render a frozen or stale frame.
    let mut bad = synth.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0x5a;
    sb.run_blood("live_bad", LIQUID_LIVE_SCRIPT, &["--no-qa"])
        .unwrap()
        .assert_ok(prop);
    let bad_dir = saved_liquid_cache_dir(&sb, "live_bad", "saved_live_bad.blend", prop);
    fs::create_dir_all(&bad_dir).unwrap();
    fs::write(bad_dir.join("fluid_000002.bfluid"), &bad).unwrap();
    let out4 = sb.path("seq4");
    let failed = render_sequence_workbench(&sb, "live_bad", &out4, &[1, 2], prop);
    failed.assert_err(prop);
    let msg = format!("{} {}", failed.stderr, failed.stdout).to_lowercase();
    assert!(
        msg.contains("bfluid01") || msg.contains("checksum"),
        "{prop}: corrupt BFLUID01 error should explain checksum, got:\n{}",
        failed.summary()
    );
    assert!(
        !out4.join("frame_0002.png").exists(),
        "{prop}: corrupt cache render must not write frames"
    );
}

/// P-BB-16-10: Blood `s.blood_jet` ArterialBlood with floor+wall colliders writes finite BFLUID01 frames, stays inside bounds/outside colliders, and moves.
#[test]
#[ignore = "gpu"]
fn gpu_blood_jet_collider_containment_zero_nan() {
    require_gpu("P-BB-16-10");
    let sb = Sandbox::new_gpu("t16-gpu-jet").unwrap();
    let prop = "P-BB-16-10";
    sb.run_blood("jet", BLOOD_JET_SCRIPT, &["--no-qa"])
        .unwrap()
        .assert_ok(prop);
    let out_dir = sb.path("jet_seq");
    render_sequence_workbench(&sb, "jet", &out_dir, &[1, 2], prop).assert_ok(prop);

    let files = find_named(&sb.root, "fluid_", ".bfluid");
    assert!(
        files.len() >= 2,
        "{prop}: expected BFLUID01 frames, found {files:?}"
    );
    let mut previous: Option<Vec<[f32; 3]>> = None;
    let mut moved = false;
    for frame in [1u32, 2] {
        let path = bfluid_file_for(&files, frame);
        let decoded = decode_bfluid01(&fs::read(&path).unwrap(), frame)
            .unwrap_or_else(|e| panic!("{prop}: {}: {e}", path.display()));
        assert!(!decoded.positions.is_empty(), "{prop}: frame {frame} empty");
        assert!(
            decoded
                .positions
                .iter()
                .chain(&decoded.normals)
                .all(|v| v.iter().all(|c| c.is_finite())),
            "{prop}: frame {frame} has NaN/Inf"
        );
        for p in &decoded.positions {
            assert!(
                (-0.7..=0.9).contains(&p[0])
                    && (-0.7..=0.7).contains(&p[1])
                    && (-0.06..=1.1).contains(&p[2]),
                "{prop}: liquid escaped domain bounds: {p:?}"
            );
            // Floor top is z=0; allow a small meshing epsilon.
            assert!(p[2] >= -0.06, "{prop}: liquid penetrated floor: {p:?}");
            // Wall interior occupies x in [0.13,0.23], z in [-0.05,1.05], |y|<=0.75.
            assert!(
                p[0] <= 0.21,
                "{prop}: liquid passed through wall collider: {p:?}"
            );
            let deep_in_wall =
                p[0] > 0.19 && p[0] < 0.23 && p[1].abs() < 0.70 && p[2] > 0.0 && p[2] < 1.0;
            assert!(
                !deep_in_wall,
                "{prop}: liquid penetrated wall collider: {p:?}"
            );
        }
        if let Some(prev) = &previous
            && prev != &decoded.positions
        {
            moved = true;
        }
        previous = Some(decoded.positions);
    }
    assert!(moved, "{prop}: blood jet did not move across frames");
}

/// P-BB-16-11: live liquid session.save relocates its auto cache under blendcache, a fresh reopened session renders identical frames without the original cache, and a corrupt BFLUID01 fails.
#[test]
#[ignore = "gpu"]
fn gpu_blood_liquid_save_reopen_self_contained_parity() {
    require_gpu("P-BB-16-11");
    let sb = Sandbox::new_gpu("t16-gpu-save").unwrap();
    let prop = "P-BB-16-11";
    sb.run_blood("live", LIQUID_LIVE_SCRIPT, &["--no-qa"])
        .unwrap()
        .assert_ok(prop);
    let out1 = sb.path("before");
    render_sequence_workbench(&sb, "live", &out1, &[1, 2], prop).assert_ok(prop);
    let before1 = file_sha256(&out1.join("frame_0001.png")).unwrap();
    let before2 = file_sha256(&out1.join("frame_0002.png")).unwrap();

    let blend = sb.path("saved_live.blend");
    let saved = sb
        .ba_json("live", "session.save", &json!({"path": pstr(&blend)}))
        .unwrap();
    saved.assert_ok(prop);
    let blend_bytes = fs::read(&blend).unwrap();
    let parsed = parse_basimsrc(&blend_bytes).expect("saved blend BASIMSRC");
    assert_eq!(parsed.liquids.len(), 1, "{prop}: persisted liquid source");
    let relocated = PathBuf::from(&parsed.liquids[0].cache_dir);
    assert!(
        relocated.starts_with(sb.path("blendcache_saved_live")),
        "{prop}: auto cache must relocate under blendcache_saved_live, got {}",
        relocated.display()
    );
    assert!(
        relocated.join("fluid_000001.bfluid").is_file(),
        "{prop}: frame 1 copied on save"
    );
    assert!(
        relocated.join("fluid_000002.bfluid").is_file(),
        "{prop}: frame 2 copied on save"
    );
    for frame in [1u32, 2] {
        let blob = fs::read(relocated.join(format!("fluid_{frame:06}.bfluid"))).unwrap();
        decode_bfluid01(&blob, frame).expect("relocated BFLUID01 decodes");
    }

    // Remove the original auto cache files outside blendcache, reopen in a fresh session,
    // and render the same frames from the self-contained relocated cache.
    for path in find_named(&sb.home, "fluid_", ".bfluid") {
        let _ = fs::remove_file(path);
    }
    let opened = sb
        .ba_json("reopen", "session.open", &json!({"path": pstr(&blend)}))
        .unwrap();
    opened.assert_ok(prop);
    let out2 = sb.path("after");
    render_sequence_workbench(&sb, "reopen", &out2, &[1, 2], prop).assert_ok(prop);
    for frame in ["frame_0001.png", "frame_0002.png"] {
        let before = read_image(&out1.join(frame)).unwrap();
        let after = read_image(&out2.join(frame)).unwrap();
        let diff = image_diff(&before, &after).unwrap();
        assert!(
            diff.mae < 2.0 && diff.changed_frac < 0.02,
            "{prop}: reopened {frame} render parity (mae {}, changed {})",
            diff.mae,
            diff.changed_frac
        );
    }
    assert_ne!(before1, before2, "{prop}: live frames must not be frozen");

    // Corrupting the relocated BFLUID01 frame must fail loudly on a fresh reopen.
    let frame2 = relocated.join("fluid_000002.bfluid");
    let mut blob = fs::read(&frame2).unwrap();
    let last = blob.len() - 1;
    blob[last] ^= 0xff;
    fs::write(&frame2, &blob).unwrap();
    sb.ba_json("reopen_bad", "session.open", &json!({"path": pstr(&blend)}))
        .unwrap()
        .assert_ok(prop);
    let out3 = sb.path("corrupt");
    let failed = render_sequence_workbench(&sb, "reopen_bad", &out3, &[1, 2], prop);
    failed.assert_err(prop);
    let msg = format!("{} {}", failed.stderr, failed.stdout).to_lowercase();
    assert!(
        msg.contains("bfluid01") || msg.contains("checksum") || msg.contains("fluid"),
        "{prop}: corrupt reopened cache error:\n{}",
        failed.summary()
    );
}

/// P-BB-16-12: synthetic sequence.json with moving BFLD liquid + `.ba_mseq` thin_film plays distinct frames via single-frame render, while corrupt/truncated BFLD fails and multi-frame replay is refused.
#[test]
#[ignore = "gpu"]
fn gpu_fluid_synthetic_sequence_playback_and_corrupt_cache() {
    require_gpu("P-BB-16-12");
    let sb = Sandbox::new_gpu("t16-gpu-seq").unwrap();
    let prop = "P-BB-16-12";
    let dir = sb.path("synthetic_take");
    write_take(&dir, 1, 2, 1, true, FLAW_NONE).unwrap();
    let script = format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.frame_range(1i32, 2i32)?
    s.sky(0.02, 0.02, 0.02)?
    let _ = s.light(baku.point(500.0, 0.1).at(1.5, -2.0, 2.0))?
    s.sequence("{}", .None)?
    s.shot(baku.Shot {{ frame: 1u32, name: "Main", camera: baku.camera(42.0).at(0.0, -2.5, 0.45).look_at(0.0, 0.0, 0.35) }})?
}}
"#,
        pstr(&dir).replace('\\', "\\\\").replace('"', "\\\"")
    );
    sb.run_blood("sseq", &script, &["--no-qa"])
        .unwrap()
        .assert_ok(prop);

    // Multi-frame render.sequence refuses replayed fluid overlays instead of freezing.
    let refused = render_sequence_workbench(&sb, "sseq", &sb.path("refused"), &[1, 2], prop);
    refused.assert_err(prop);
    assert_eq!(
        refused.err_code().as_deref(),
        Some("INVALID_STATE"),
        "{prop}: replayed overlay multi-frame render must be INVALID_STATE\n{}",
        refused.summary()
    );

    let png1 = sb.path("vf1.png");
    let png2 = sb.path("vf2.png");
    render_frame_workbench(&sb, "sseq", 1, &png1, prop).assert_ok(prop);
    render_frame_workbench(&sb, "sseq", 2, &png2, prop).assert_ok(prop);
    let img1 = read_image(&png1).unwrap();
    let img2 = read_image(&png2).unwrap();
    let diff = image_diff(&img1, &img2).unwrap();
    assert!(
        diff.changed_frac > 0.001 || diff.mae > 0.05,
        "{prop}: synthetic sequence frames identical (mae {}, changed {})",
        diff.mae,
        diff.changed_frac
    );

    // The generated thin_film grid cache is a valid TF01 .ba_mseq with zlib planes.
    let mseq = fs::read(dir.join("thin_film_0001.ba_mseq")).unwrap();
    let (tag, mframe, mw, mh, cells) = decode_mseq(&mseq).expect("thin_film .ba_mseq");
    assert_eq!(tag, b"TF01".to_vec(), "{prop}: thin_film .ba_mseq tag");
    assert_eq!(
        (mframe, mw, mh, cells.len()),
        (1, 8, 8, 64),
        "{prop}: .ba_mseq header"
    );

    // Corrupt and re-sign the BFLD liquid frame; runtime playback must fail.
    let bfluid_path = dir.join("frame_0001.bfluid");
    let mut bfluid = fs::read(&bfluid_path).unwrap();
    bfluid[..4].copy_from_slice(b"BAD!");
    fs::write(&bfluid_path, &bfluid).unwrap();
    let mut manifest = read_manifest(&dir).unwrap();
    if let Some(track) = manifest.sequence.layers.get_mut(&LayerWire::Liquid)
        && let Some(sample) = track.first_mut()
    {
        sample.blake3 = digest_hex(&bfluid);
        sample.bytes = bfluid.len();
    }
    reseal_manifest(&dir, &manifest.sequence).unwrap();
    // Reload the scene script so a fresh session observes the current manifest/files.
    let run2 = sb.run_blood("sseq2", &script, &["--no-qa"]).unwrap();
    let failed2 = if run2.success() {
        let bad_png2 = sb.path("bad_bfluid.png");
        render_frame_workbench(&sb, "sseq2", 1, &bad_png2, prop)
    } else {
        run2
    };
    failed2.assert_err(prop);
    let msg2 = format!("{} {}", failed2.stderr, failed2.stdout).to_lowercase();
    assert!(
        msg2.contains("bfluid") || msg2.contains("magic") || msg2.contains("fld"),
        "{prop}: corrupt BFLD error:\n{}",
        failed2.summary()
    );

    // Truncated BFLD frame with re-signed manifest must also fail cleanly.
    write_take(&dir, 1, 2, 1, true, FLAW_NONE).unwrap();
    let mut bfluid = fs::read(&bfluid_path).unwrap();
    bfluid.truncate(12);
    fs::write(&bfluid_path, &bfluid).unwrap();
    let mut manifest = read_manifest(&dir).unwrap();
    if let Some(track) = manifest.sequence.layers.get_mut(&LayerWire::Liquid)
        && let Some(sample) = track.first_mut()
    {
        sample.blake3 = digest_hex(&bfluid);
        sample.bytes = bfluid.len();
    }
    reseal_manifest(&dir, &manifest.sequence).unwrap();
    let run3 = sb.run_blood("sseq3", &script, &["--no-qa"]).unwrap();
    let failed3 = if run3.success() {
        render_frame_workbench(&sb, "sseq3", 1, &sb.path("bad_trunc.png"), prop)
    } else {
        run3
    };
    failed3.assert_err(prop);
    let msg3 = format!("{} {}", failed3.stderr, failed3.stdout).to_lowercase();
    assert!(
        msg3.contains("bfluid") || msg3.contains("truncated") || msg3.contains("magic"),
        "{prop}: truncated BFLD error:\n{}",
        failed3.summary()
    );
}

/// P-BB-16-13: tiny GPU `s.vdb_smoke` + `Smoke.save_vdb` writes OpenVDB 224 files that differ across frames.
#[test]
#[ignore = "gpu"]
fn gpu_fluid_vdb_smoke_save_vdb_frames() {
    require_gpu("P-BB-16-13");
    let sb = Sandbox::new_gpu("t16-gpu-vdb").unwrap();
    let prop = "P-BB-16-13";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let fog = s.vdb_smoke(baku.VdbSmoke {
        min: [-0.3, -0.3, 0.0],
        max: [0.3, 0.3, 0.6],
        grid: [16u32, 16u32, 16u32],
        fps: 24.0f32,
        center: [0.0, 0.0, 0.18],
        radius: 0.08,
        first: 0u32,
        last: 2u32,
        density: 0.8f32,
        temperature_k: 650.0f32,
        speed: 1.0f32,
        emission_rate: 1.0f32,
        threshold: 0.001f32,
    })?
    fog.save_vdb("smoke_f1.vdb", 1u32)?
    fog.save_vdb("smoke_f2.vdb", 2u32)?
}
"#;
    let out = sb
        .run_blood_file(
            "vdb",
            &sb.write_file("smoke.blood", script).unwrap(),
            &["--no-qa"],
        )
        .unwrap();
    out.assert_ok(prop);
    let f1 = fs::read(sb.path("smoke_f1.vdb")).unwrap();
    let f2 = fs::read(sb.path("smoke_f2.vdb")).unwrap();
    for (name, bytes) in [("f1", &f1), ("f2", &f2)] {
        assert!(
            bytes.len() > 1024,
            "{prop}: {name} VDB too small ({} bytes)",
            bytes.len()
        );
        assert_eq!(
            &bytes[..4],
            b" BDV".as_slice(),
            "{prop}: {name} OpenVDB magic"
        );
        assert_eq!(
            read_u32_le(bytes, 8).unwrap(),
            224,
            "{prop}: {name} OpenVDB 224 version"
        );
        let text = String::from_utf8_lossy(bytes);
        for grid in ["density", "temperature", "flame"] {
            assert!(text.contains(grid), "{prop}: {name} missing grid {grid}");
        }
    }
    assert_ne!(f1, f2, "{prop}: smoke frames must differ in time");

    // Frame outside the solver range or an unwritable path fails cleanly.
    let bad = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let fog = s.vdb_smoke(baku.VdbSmoke {
        min: [-0.2,-0.2,0.0], max: [0.2,0.2,0.4], grid: [16u32,16u32,16u32],
        first: 0u32, last: 1u32,
    })?
    fog.save_vdb("bad/out.vdb", 1u32)?
}
"#;
    let failed = sb.run_blood("vdb_bad", bad, &[]).unwrap();
    failed.assert_err(prop);
    assert_eq!(
        failed.err_code().as_deref(),
        Some("SCRIPT_ERROR"),
        "{prop}: bad VDB path must be SCRIPT_ERROR\n{}",
        failed.summary()
    );
}
// ---------------------------------------------------------------------------
// P-BB-16-15..16 — SOTA fluid Blood API and GPU tilted sparse render
// ---------------------------------------------------------------------------

const SOTA_FLUID_VALIDATION_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.liquid(baku.Fluid {
        look: baku.liquid(.ArterialBlood),
        min: [0.0, 0.0, 0.0],
        max: [160.0, 32.0, 64.0],
        grid: [640u32, 128u32, 256u32],
        fps: 24.0f32,
        origin: [45.0, 16.0, 32.0],
        velocity: [0.0, 0.0, 0.0],
        radius: 0.0,
        first: 0u32,
        last: 1u32,
        particles_per_cell: 4u32,
        max_particles: 4096u32,
        max_whitewater: 0u32,
        couple_snow: false,
        prefills: [baku.FluidEmitter.box([45.0, 15.0, 31.0], [46.0, 16.0, 32.0])],
        rotation: .Some { value: [0.0, 0.5235988, 0.0] },
        boundaries: .Some { value: baku.BA_FLUID_WALLS_ALL },
        sparse: .Some { value: baku.FluidSparse {} },
        window: .Some { value: baku.FluidWindow {} },
        nested: .Some { value: baku.FluidNested {} },
    })?
}
"#;

/// P-BB-16-15: GPU-free Blood `s.liquid` registration compiles and validates
/// the SOTA rotated, sparse, moving-window, nested-domain and boundary API fields.
#[test]
fn p_bb_16_15_sota_fluid_blood_api_gpu_free() {
    let sb = Sandbox::new("t16-sota-val").unwrap();
    let prop = "P-BB-16-15";
    let out = sb
        .run_blood("sota_val", SOTA_FLUID_VALIDATION_SCRIPT, &["--reset"])
        .unwrap();
    out.assert_ok(prop);
}

const SOTA_FLUID_GPU_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    s.sky(0.02, 0.02, 0.02)?
    let _ = s.light(baku.point(500.0, 0.1).at(4.0, 1.0, 6.0))?
    let _ = s.liquid(baku.Fluid {
        look: baku.liquid(.ArterialBlood),
        min: [0.0, 0.0, 0.0],
        max: [12.0, 8.0, 8.0],
        grid: [48u32, 32u32, 32u32],
        fps: 24.0f32,
        emitters: [
            baku.FluidEmitter.sphere([3.732, 4.0, 2.464], 1.4).with_velocity([3.464, 0.0, -2.0]),
        ],
        radius: 0.0,
        particles_per_cell: 8u32,
        max_particles: 16000u32,
        max_whitewater: 128u32,
        couple_snow: false,
        rotation: .Some { value: [0.0, 0.5235988, 0.0] },
        sparse: .Some { value: baku.FluidSparse {} },
    })?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(45.0).at(6.2, 1.0, 4.6).look_at(3.85, 4.0, 2.35) })?
}
"#;

/// P-BB-16-16: tilted sparse fluid renders a
/// small non-blank workbench frame through `ba run` + `render.frame`.
#[test]
#[ignore = "gpu"]
fn gpu_fluid_sota_tilted_sparse() {
    require_gpu("P-BB-16-16");
    let sb = Sandbox::new_gpu("t16-gpu-sota").unwrap();
    let prop = "P-BB-16-16";
    let run = sb
        .run_blood("sota", SOTA_FLUID_GPU_SCRIPT, &["--reset", "--no-qa"])
        .unwrap();
    run.assert_ok(prop);
    let png = sb.path("sota_frame.png");
    render_frame_workbench(&sb, "sota", 1, &png, prop).assert_ok(prop);
    assert!(png.is_file(), "{prop}: missing rendered PNG");
    let img = read_image(&png).unwrap();
    assert_eq!((img.width, img.height), (32, 32), "{prop}: PNG dims");
    assert!(
        img.mean_luma > 0.5 && img.luma_stddev > 0.5 && img.non_black_frac > 0.05,
        "{prop}: SOTA fluid render is blank (luma={}, stddev={}, nonblack={})",
        img.mean_luma,
        img.luma_stddev,
        img.non_black_frac
    );
}
