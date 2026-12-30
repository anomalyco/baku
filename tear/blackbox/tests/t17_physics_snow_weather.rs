//! T17: physics_snow_weather — black-box Tear PBT suite.
//!
//! GPU-free: rain presets/validation, snow/bake validation and GPU-off refusal,
//! synthetic BSNOW002 cache load/import/dedup/corruption, `bake.snow` CPU map
//! baking (EXR/PNG + oracle), and snow look/material setup.
//! GPU: `gpu_*` tests (tiny domains, safe on 6 GB) cover snow cover/volume
//! solve, layered packed+powder covers, footprint/wading and moving-carrier
//! cling, tiny snow-liquid coupling, cache/session save/reopen/render parity,
//! and rain RN02/RN03 cache kinematics/weather records.
#![cfg(unix)]
#![allow(clippy::needless_range_loop)]

use ba_tear_bb::oracles::{image_diff, read_exr, read_image};
use ba_tear_bb::{CmdOut, Sandbox, assert_no_legacy_ba_code, bb_property, require_gpu};
use flate2::read::ZlibDecoder;
use serde_json::{Value, json};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use tear_pbt::prelude::*;

// ---------------------------------------------------------------------------
// CLI helpers
// ---------------------------------------------------------------------------

fn cmd_ok(out: &CmdOut, prop: &str) -> Value {
    out.assert_ok(prop);
    out.result()
        .unwrap_or_else(|e| panic!("{prop}: parse stdout JSON: {e}\n{}", out.summary()))
}

fn cmd_err_message(out: &CmdOut) -> String {
    out.err_json()
        .ok()
        .and_then(|v| {
            v.get("error")?
                .get("message")?
                .as_str()
                .map(str::to_owned)
        })
        .unwrap_or_default()
}

fn num_close(value: &Value, want: f64, tol: f64, what: &str) {
    let got = value
        .as_f64()
        .unwrap_or_else(|| panic!("{what}: expected number, got {value}"));
    assert!(
        (got - want).abs() <= tol,
        "{what}: got {got}, want {want} (tol {tol})"
    );
}

fn arr_close(value: &Value, want: &[f64], tol: f64, what: &str) {
    let arr = value
        .as_array()
        .unwrap_or_else(|| panic!("{what}: expected array, got {value}"));
    assert_eq!(arr.len(), want.len(), "{what}: length");
    for (i, w) in want.iter().enumerate() {
        num_close(&arr[i], *w, tol, what);
    }
}

fn work_str(sb: &Sandbox, rel: &str) -> String {
    sb.path(rel).to_string_lossy().into_owned()
}

fn run_fluid(sb: &Sandbox, args: &[String]) -> CmdOut {
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    sb.ba(&refs).expect("spawn ba fluid")
}

fn snow_files_in(dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.starts_with("snow_") && name.ends_with(".bsnow")
        })
        .count()
}

fn find_bsnow(root: &Path, frame: u32) -> Option<PathBuf> {
    let want = format!("snow_{frame:06}.bsnow");
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.file_name().and_then(|n| n.to_str()) == Some(want.as_str()) {
                return Some(path);
            }
        }
    }
    None
}

fn count_bchk(dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(dir.join("chunks")) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".bchk"))
        .count()
}

fn write_scene_script(sb: &Sandbox, session: &str, code: &str, prop: &str) {
    let out = sb.run_blood(session, code, &[]).expect("spawn ba run");
    out.assert_ok(prop);
}

// ---------------------------------------------------------------------------
// Synthetic BSNOW001 / BSNOW002 fixture codec (independent of Baku crates)
// ---------------------------------------------------------------------------

const PAD_BYTE: u8 = 0xa5;

fn align16(value: usize) -> usize {
    (value + 15) & !15
}

fn put_u16(out: &mut [u8], off: usize, value: u16) {
    out[off..off + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(out: &mut [u8], off: usize, value: u32) {
    out[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_f32(out: &mut [u8], off: usize, value: f32) {
    put_u32(out, off, value.to_bits());
}

fn put_u64(out: &mut [u8], off: usize, value: u64) {
    out[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

fn get_u16(bytes: &[u8], off: usize) -> Result<u16, String> {
    let raw = bytes
        .get(off..off + 2)
        .ok_or_else(|| format!("truncated u16 at {off}"))?;
    Ok(u16::from_le_bytes([raw[0], raw[1]]))
}

fn get_u32(bytes: &[u8], off: usize) -> Result<u32, String> {
    let raw = bytes
        .get(off..off + 4)
        .ok_or_else(|| format!("truncated u32 at {off}"))?;
    Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
}

fn get_u64(bytes: &[u8], off: usize) -> Result<u64, String> {
    let raw = bytes
        .get(off..off + 8)
        .ok_or_else(|| format!("truncated u64 at {off}"))?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(raw);
    Ok(u64::from_le_bytes(arr))
}

fn get_f32(bytes: &[u8], off: usize) -> Result<f32, String> {
    Ok(f32::from_bits(get_u32(bytes, off)?))
}

fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 31) as u16) << 15;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7fffff;
    if exp == 0 {
        return sign;
    }
    if exp == 0xff {
        return sign | 0x7bff;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7bff;
    }
    if e <= 0 {
        let shift = 14 - e;
        if shift > 24 {
            return sign;
        }
        let m = mantissa | 0x800000;
        let mut h = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (h & 1) != 0) {
            h += 1;
        }
        return sign | h;
    }
    let mut h_exp = e as u16;
    let mut h_mant = (mantissa >> 13) as u16;
    let rem = mantissa & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7bff;
            }
        }
    }
    sign | (h_exp << 10) | h_mant
}

fn f16_to_f32(half: u16) -> f32 {
    let sign = ((half & 0x8000) as u32) << 16;
    let exp = ((half >> 10) & 0x1f) as u32;
    let mantissa = (half & 0x3ff) as u32;
    if exp == 0 {
        if mantissa == 0 {
            return f32::from_bits(sign);
        }
        let k = 31 - mantissa.leading_zeros();
        let bits = sign | ((103 + k) << 23) | ((mantissa << (23 - k)) & 0x7fffff);
        return f32::from_bits(bits);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f800000 | (mantissa << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mantissa << 13))
}

fn oct_encode(normal: [f32; 3]) -> [i16; 2] {
    let max = normal[0].abs().max(normal[1].abs()).max(normal[2].abs());
    let n = if max > 0.0 && max.is_finite() {
        let scaled = [
            normal[0] / max,
            normal[1] / max,
            normal[2] / max,
        ];
        let len = (scaled[0] * scaled[0] + scaled[1] * scaled[1] + scaled[2] * scaled[2]).sqrt();
        [scaled[0] / len, scaled[1] / len, scaled[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    };
    let l1 = n[0].abs() + n[1].abs() + n[2].abs();
    let mut x = n[0] / l1;
    let mut y = n[1] / l1;
    if n[2] < 0.0 {
        let ox = x;
        let oy = y;
        x = (1.0 - oy.abs()) * if ox < 0.0 { -1.0 } else { 1.0 };
        y = (1.0 - ox.abs()) * if oy < 0.0 { -1.0 } else { 1.0 };
    }
    let qx = (x * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
    let qy = (y * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
    [qx, qy]
}

fn oct_decode(qx: i16, qy: i16) -> [f32; 3] {
    let mut x = f32::from(qx) / 32767.0;
    let mut y = f32::from(qy) / 32767.0;
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        let ox = x;
        let oy = y;
        x = (1.0 - oy.abs()) * if ox < 0.0 { -1.0 } else { 1.0 };
        y = (1.0 - ox.abs()) * if oy < 0.0 { -1.0 } else { 1.0 };
    }
    norm3([x, y, z])
}

fn norm3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-20 && len.is_finite() {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn hex32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[derive(Clone)]
struct FixMesh {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
    surface: Vec<[f32; 4]>,
    velocities: Vec<[f32; 3]>,
    stain: Vec<[f32; 4]>,
    glaze: Vec<f32>,
}

#[derive(Clone)]
struct FixAir {
    position: [f32; 3],
    radius: f32,
    velocity: [f32; 3],
    kind: u8,
    mass: f32,
    age: f32,
    id: u32,
    seed: u32,
}

#[derive(Clone)]
struct FixCling {
    position: [f32; 3],
    radius: f32,
    velocity: [f32; 3],
    collider_index: u32,
    tri_index: u32,
    bary_u: f32,
    bary_v: f32,
    normal_offset: f32,
    pack: f32,
    wet: f32,
    random: f32,
    id: u32,
}

#[derive(Clone)]
struct FixFrame {
    frame: u32,
    mesh: FixMesh,
    air: Vec<FixAir>,
    contacts: Vec<(u32, Vec<[f32; 6]>)>,
    cling: Vec<FixCling>,
    force_raw_indices: bool,
}

fn quad_mesh(z: f32, extras: bool) -> FixMesh {
    let positions = vec![
        [-1.0, -1.0, z],
        [1.0, -1.0, z],
        [1.0, 1.0, z],
        [-1.0, 1.0, z],
    ];
    let normals = vec![[0.0, 0.0, 1.0]; 4];
    let surface = vec![
        [0.2, 0.1, 0.3, 0.9],
        [0.4, 0.2, 0.5, 0.8],
        [0.6, 0.3, 0.7, 0.7],
        [0.8, 0.4, 0.9, 0.6],
    ];
    let stain = if extras {
        vec![[0.8, 0.2, 0.1, 0.6]; 4]
    } else {
        Vec::new()
    };
    let glaze = if extras {
        vec![0.15, 0.3, 0.45, 0.6]
    } else {
        Vec::new()
    };
    FixMesh {
        positions,
        normals,
        indices: vec![0, 1, 2, 0, 2, 3],
        surface,
        velocities: vec![[0.0, 0.0, 0.0]; 4],
        stain,
        glaze,
    }
}

fn grid_mesh(
    center_z: f32,
    damped_normal: bool,
    surface: [f32; 4],
    stain: Option<[f32; 4]>,
    glaze: Option<f32>,
) -> FixMesh {
    let coords = [-1.0f32, 0.0, 1.0];
    let mut positions = Vec::with_capacity(9);
    let mut normals = Vec::with_capacity(9);
    for iy in 0..3 {
        for ix in 0..3 {
            let z = if ix == 1 && iy == 1 { center_z } else if center_z < 0.99 && ix == 2 && iy == 0 { 1.05 } else { 1.0 };
            positions.push([coords[ix], coords[iy], z]);
            if damped_normal && ix == 1 && iy == 1 {
                normals.push(norm3([0.2, 0.0, 0.98]));
            } else {
                normals.push([0.0, 0.0, 1.0]);
            }
        }
    }
    let mut indices = Vec::with_capacity(24);
    for iy in 0..2usize {
        for ix in 0..2usize {
            let a = (ix + iy * 3) as u32;
            let b = a + 1;
            let d = a + 3;
            let c = d + 1;
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    FixMesh {
        positions,
        normals,
        indices,
        surface: vec![surface; 9],
        velocities: vec![[0.0, 0.0, 0.0]; 9],
        stain: stain.map(|s| vec![s; 9]).unwrap_or_default(),
        glaze: glaze.map(|g| vec![g; 9]).unwrap_or_default(),
    }
}

fn sample_frame(frame: u32) -> FixFrame {
    FixFrame {
        frame,
        mesh: quad_mesh(0.25, true),
        air: vec![FixAir {
            position: [0.1, -0.2, 1.4],
            radius: 0.04,
            velocity: [0.1, 0.0, -2.5],
            kind: 0,
            mass: 0.002,
            age: 0.4,
            id: 7,
            seed: 42,
        }],
        contacts: vec![(
            0,
            vec![
                [0.5, 0.25, 0.8, 0.2, 0.1, 0.6],
                [0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
        )],
        cling: vec![FixCling {
            position: [0.0, 0.0, 0.3],
            radius: 0.01,
            velocity: [0.0, 0.0, 0.0],
            collider_index: 0,
            tri_index: 0,
            bary_u: 0.2,
            bary_v: 0.3,
            normal_offset: 0.005,
            pack: 0.6,
            wet: 0.1,
            random: 0.7,
            id: 9,
        }],
        force_raw_indices: false,
    }
}

fn encode_bsnow001(f: &FixFrame) -> Vec<u8> {
    let mesh = &f.mesh;
    let v = mesh.positions.len();
    let idx = mesh.indices.len();
    let air = f.air.len();
    assert_eq!(mesh.normals.len(), v);
    assert_eq!(mesh.surface.len(), v);
    assert_eq!(mesh.velocities.len(), v);
    assert!(idx.is_multiple_of(3));
    let has_stain = !mesh.stain.is_empty();
    let has_glaze = !mesh.glaze.is_empty();
    let has_contacts = !f.contacts.is_empty();
    let has_cling = !f.cling.is_empty();
    if has_stain {
        assert_eq!(mesh.stain.len(), v);
    }
    if has_glaze {
        assert_eq!(mesh.glaze.len(), v);
    }

    let mut index_bases = Vec::new();
    let mut packed = idx > 0 && !f.force_raw_indices;
    if idx > 0 {
        for chunk in mesh.indices.chunks(256) {
            let mut lo = u32::MAX;
            let mut hi = 0u32;
            for &value in chunk {
                assert!((value as usize) < v);
                lo = lo.min(value);
                hi = hi.max(value);
            }
            if hi - lo > u32::from(u16::MAX) {
                packed = false;
            }
            index_bases.push(lo);
        }
    }
    let raw_indices_len = idx * 4;
    let packed_indices_len = idx.div_ceil(256) * 4 + idx * 2;
    let packed = packed && packed_indices_len < raw_indices_len;
    let chunk_count = if v == 0 { 0 } else { v.div_ceil(16384) };
    let index_chunks = if idx == 0 { 0 } else { idx.div_ceil(256) };
    let positions = 128usize;
    let positions_len = chunk_count * 24 + v * 6;
    let normals_len = v * 4;
    let surface_len = v * 4;
    let velocities_len = v * 6;
    let indices_len = if packed {
        index_chunks * 4 + idx * 2
    } else {
        idx * 4
    };
    let air_len = air * 39;
    let normals = align16(positions + positions_len);
    let surface = align16(normals + normals_len);
    let velocities = align16(surface + surface_len);
    let indices = align16(velocities + velocities_len);
    let air_off = align16(indices + indices_len);
    let air_end = air_off + air_len;
    let (stain_off, _stain_len, stain_end) = if has_stain {
        let off = align16(air_end);
        (off, v * 4, off + v * 4)
    } else {
        (air_end, 0, air_end)
    };
    let (glaze_off, _glaze_len, total_len) = if has_glaze {
        let off = align16(stain_end);
        (off, v, off + v)
    } else {
        (stain_end, 0, stain_end)
    };
    let mut end_len = total_len;
    if has_contacts {
        end_len = align16(end_len) + 4;
        for (_, verts) in &f.contacts {
            end_len += 8 + verts.len() * 24;
        }
    }
    if has_cling {
        end_len = align16(end_len) + 4 + f.cling.len() * 64;
    }
    let mut bytes = vec![PAD_BYTE; end_len];

    let mut global_min = [0.0f32; 3];
    let mut global_max = [0.0f32; 3];
    if v > 0 {
        global_min = [f32::INFINITY; 3];
        global_max = [f32::NEG_INFINITY; 3];
        for p in &mesh.positions {
            for axis in 0..3 {
                global_min[axis] = global_min[axis].min(p[axis]);
                global_max[axis] = global_max[axis].max(p[axis]);
            }
        }
    }

    let mut cursor = positions;
    for chunk in 0..chunk_count {
        let start = chunk * 16384;
        let end = (start + 16384).min(v);
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in &mesh.positions[start..end] {
            for axis in 0..3 {
                lo[axis] = lo[axis].min(p[axis]);
                hi[axis] = hi[axis].max(p[axis]);
            }
        }
        let mut extent = [0.0f32; 3];
        for axis in 0..3 {
            extent[axis] = hi[axis] - lo[axis];
            put_f32(&mut bytes, cursor + axis * 4, lo[axis]);
            put_f32(&mut bytes, cursor + 12 + axis * 4, hi[axis]);
        }
        let scale = [
            if extent[0] > 0.0 { 65535.0 / extent[0] } else { 0.0 },
            if extent[1] > 0.0 { 65535.0 / extent[1] } else { 0.0 },
            if extent[2] > 0.0 { 65535.0 / extent[2] } else { 0.0 },
        ];
        for (i, p) in mesh.positions[start..end].iter().enumerate() {
            for axis in 0..3 {
                let q = if extent[axis] > 0.0 {
                    ((p[axis] - lo[axis]) * scale[axis]).round().clamp(0.0, 65535.0) as u16
                } else {
                    0
                };
                put_u16(&mut bytes, cursor + 24 + i * 6 + axis * 2, q);
            }
        }
        cursor += 24 + (end - start) * 6;
    }

    for (i, normal) in mesh.normals.iter().enumerate() {
        let [qx, qy] = oct_encode(*normal);
        put_u16(&mut bytes, normals + i * 4, qx as u16);
        put_u16(&mut bytes, normals + i * 4 + 2, qy as u16);
    }
    for (i, surf) in mesh.surface.iter().enumerate() {
        for ch in 0..4 {
            bytes[surface + i * 4 + ch] = (surf[ch].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    for (i, vel) in mesh.velocities.iter().enumerate() {
        for axis in 0..3 {
            put_u16(&mut bytes, velocities + i * 6 + axis * 2, f32_to_f16(vel[axis]));
        }
    }
    if idx > 0 {
        if packed {
            let mut off = indices;
            for (ci, chunk) in mesh.indices.chunks(256).enumerate() {
                let base = index_bases[ci];
                put_u32(&mut bytes, off, base);
                for (i, &value) in chunk.iter().enumerate() {
                    put_u16(&mut bytes, off + 4 + i * 2, (value - base) as u16);
                }
                off += 4 + chunk.len() * 2;
            }
        } else {
            for (i, &value) in mesh.indices.iter().enumerate() {
                put_u32(&mut bytes, indices + i * 4, value);
            }
        }
    }
    for (i, record) in f.air.iter().enumerate() {
        let base = air_off + i * 39;
        for axis in 0..3 {
            put_f32(&mut bytes, base + axis * 4, record.position[axis]);
        }
        put_u16(&mut bytes, base + 12, f32_to_f16(record.radius));
        for axis in 0..3 {
            put_u16(&mut bytes, base + 14 + axis * 2, f32_to_f16(record.velocity[axis]));
        }
        let quat = (3u32 << 30) | (512 << 20) | (512 << 10) | 512;
        put_u32(&mut bytes, base + 20, quat);
        bytes[base + 24] = record.kind;
        put_f32(&mut bytes, base + 25, record.mass);
        put_u16(&mut bytes, base + 29, f32_to_f16(record.age));
        put_u32(&mut bytes, base + 31, record.id);
        put_u32(&mut bytes, base + 35, record.seed);
    }
    if has_stain {
        for (i, stain) in mesh.stain.iter().enumerate() {
            for ch in 0..4 {
                bytes[stain_off + i * 4 + ch] = (stain[ch].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    if has_glaze {
        for (i, &value) in mesh.glaze.iter().enumerate() {
            bytes[glaze_off + i] = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    let mut end = total_len;
    if has_contacts {
        let start = align16(end);
        put_u32(&mut bytes, start, f.contacts.len() as u32);
        end = start + 4;
        for (collider, verts) in &f.contacts {
            put_u32(&mut bytes, end, *collider);
            put_u32(&mut bytes, end + 4, verts.len() as u32);
            end += 8;
            for v in verts {
                put_f32(&mut bytes, end, v[0]);
                put_f32(&mut bytes, end + 4, v[1]);
                put_f32(&mut bytes, end + 8, v[2]);
                put_f32(&mut bytes, end + 12, v[3]);
                put_f32(&mut bytes, end + 16, v[4]);
                put_f32(&mut bytes, end + 20, v[5]);
                end += 24;
            }
        }
    }
    if has_cling {
        let start = align16(end);
        put_u32(&mut bytes, start, f.cling.len() as u32);
        end = start + 4;
        for point in &f.cling {
            for axis in 0..3 {
                put_f32(&mut bytes, end + axis * 4, point.position[axis]);
            }
            put_f32(&mut bytes, end + 12, point.radius);
            for axis in 0..3 {
                put_f32(&mut bytes, end + 16 + axis * 4, point.velocity[axis]);
            }
            put_u32(&mut bytes, end + 28, point.collider_index);
            put_u32(&mut bytes, end + 32, point.tri_index);
            put_f32(&mut bytes, end + 36, point.bary_u);
            put_f32(&mut bytes, end + 40, point.bary_v);
            put_f32(&mut bytes, end + 44, point.normal_offset);
            put_f32(&mut bytes, end + 48, point.pack);
            put_f32(&mut bytes, end + 52, point.wet);
            put_f32(&mut bytes, end + 56, point.random);
            put_u32(&mut bytes, end + 60, point.id);
            end += 64;
        }
    }
    assert_eq!(end, end_len);

    let mut flags = 0u32;
    if packed {
        flags |= 1;
    }
    if has_stain {
        flags |= 2;
    }
    if has_glaze {
        flags |= 4;
    }
    if has_contacts {
        flags |= 8;
    }
    if has_cling {
        flags |= 16;
    }
    bytes[..8].copy_from_slice(b"BSNOW001");
    put_u32(&mut bytes, 8, 1);
    put_u32(&mut bytes, 12, flags);
    put_u32(&mut bytes, 16, f.frame);
    put_u32(&mut bytes, 20, v as u32);
    put_u32(&mut bytes, 24, idx as u32);
    put_u32(&mut bytes, 28, air as u32);
    put_u32(&mut bytes, 32, chunk_count as u32);
    put_u32(&mut bytes, 36, f.frame);
    for axis in 0..3 {
        put_f32(&mut bytes, 40 + axis * 4, global_min[axis]);
        put_f32(&mut bytes, 52 + axis * 4, global_max[axis]);
    }
    put_u64(&mut bytes, 64, positions as u64);
    put_u64(&mut bytes, 72, normals as u64);
    put_u64(&mut bytes, 80, surface as u64);
    put_u64(&mut bytes, 88, velocities as u64);
    put_u64(&mut bytes, 96, indices as u64);
    put_u64(&mut bytes, 104, air_off as u64);
    let digest = blake3::hash(&bytes[128..]);
    bytes[112..128].copy_from_slice(&digest.as_bytes()[..16]);
    bytes
}

fn encode_bsnow002_inline(f: &FixFrame) -> Vec<u8> {
    let v1 = encode_bsnow001(f);
    let payload = &v1[128..];
    let mut out = Vec::with_capacity(32 + 128 + 12 + payload.len());
    out.extend_from_slice(b"BSNOW002");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&f.frame.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(v1.len() as u64).to_le_bytes());
    out.extend_from_slice(&v1[..128]);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn encode_bsnow002_dedup(f: &FixFrame, dir: &Path) -> Vec<u8> {
    let v1 = encode_bsnow001(f);
    let payload = &v1[128..];
    let chunks_dir = dir.join("chunks");
    fs::create_dir_all(&chunks_dir).unwrap();
    let spans: Vec<(usize, usize)> = if payload.len() >= 8 {
        vec![(0, payload.len() / 2), (payload.len() / 2, payload.len())]
    } else {
        vec![(0, payload.len())]
    };
    let mut records = Vec::new();
    for (start, end) in spans {
        let raw = &payload[start..end];
        let hash = *blake3::hash(raw).as_bytes();
        let path = chunks_dir.join(format!("{}.bchk", hex32(&hash)));
        if !path.exists() {
            let mut blob = Vec::with_capacity(raw.len() + 1);
            blob.push(0);
            blob.extend_from_slice(raw);
            fs::write(&path, blob).unwrap();
        }
        records.push((hash, raw.len() as u32));
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"BSNOW002");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&f.frame.to_le_bytes());
    out.extend_from_slice(&(records.len() as u32).to_le_bytes());
    out.extend_from_slice(&(v1.len() as u64).to_le_bytes());
    out.extend_from_slice(&v1[..128]);
    for (hash, len) in records {
        out.extend_from_slice(&hash);
        out.extend_from_slice(&len.to_le_bytes());
    }
    out
}

#[derive(Clone, Debug, Default)]
struct DecodedSnow {
    frame: u32,
    flags: u32,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    surface: Vec<[f32; 4]>,
    velocities: Vec<[f32; 3]>,
    indices: Vec<u32>,
    air_count: usize,
    stain: Vec<[f32; 4]>,
    glaze: Vec<f32>,
    contacts: Vec<(u32, Vec<[f32; 6]>)>,
    cling_count: usize,
}

fn zstd_decode_chunk(data: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    let mut decoder =
        ruzstd::decoding::StreamingDecoder::new(data).map_err(|e| format!("zstd init: {e}"))?;
    let mut out = vec![0u8; expected];
    decoder
        .read_exact(&mut out)
        .map_err(|e| format!("zstd decode: {e}"))?;
    Ok(out)
}

fn reconstruct_v2_chunks(dir: &Path, bytes: &[u8]) -> Result<(Vec<u8>, u32, u32), String> {
    if bytes.len() < 160 || bytes.get(..8) != Some(&b"BSNOW002"[..]) {
        return Err("bad magic".into());
    }
    let version = get_u32(bytes, 8)?;
    if version != 2 {
        return Err("bad version".into());
    }
    let flags = get_u32(bytes, 12)?;
    let frame = get_u32(bytes, 16)?;
    let chunk_count = get_u32(bytes, 20)? as usize;
    let raw_len = usize::try_from(get_u64(bytes, 24)?).map_err(|_| "raw_len".to_string())?;
    let mut v1 = vec![0u8; raw_len];
    v1[..128].copy_from_slice(&bytes[32..160]);
    if flags & 1 == 0 {
        let mut off = 160usize;
        let mut cursor = 128usize;
        for _ in 0..chunk_count {
            let raw_chunk = get_u32(bytes, off)? as usize;
            let stored = get_u32(bytes, off + 4)? as usize;
            let codec = get_u32(bytes, off + 8)?;
            let start = off + 12;
            let data = bytes
                .get(start..start + stored)
                .ok_or_else(|| "truncated inline chunk".to_string())?;
            let end = cursor
                .checked_add(raw_chunk)
                .filter(|&e| e <= raw_len)
                .ok_or_else(|| "raw overflow".to_string())?;
            match codec {
                0 => {
                    if stored != raw_chunk {
                        return Err("raw chunk length mismatch".into());
                    }
                    v1[cursor..end].copy_from_slice(data);
                }
                1 => v1[cursor..end].copy_from_slice(&zstd_decode_chunk(data, raw_chunk)?),
                other => return Err(format!("unknown codec {other}")),
            }
            cursor = end;
            off = start + stored;
        }
        if cursor != raw_len || off != bytes.len() {
            return Err("chunk sum mismatch".into());
        }
    } else {
        let mut off = 160usize;
        let mut cursor = 128usize;
        for _ in 0..chunk_count {
            let mut hash = [0u8; 32];
            hash.copy_from_slice(&bytes[off..off + 32]);
            let len = get_u32(bytes, off + 32)? as usize;
            let blob = fs::read(dir.join("chunks").join(format!("{}.bchk", hex32(&hash))))
                .map_err(|e| format!("chunk read: {e}"))?;
            let (&codec, data) = blob
                .split_first()
                .ok_or_else(|| "empty chunk blob".to_string())?;
            let end = cursor
                .checked_add(len)
                .filter(|&e| e <= raw_len)
                .ok_or_else(|| "chunk overflow".to_string())?;
            match codec {
                0 => {
                    if data.len() != len {
                        return Err("raw chunk length mismatch".into());
                    }
                    v1[cursor..end].copy_from_slice(data);
                }
                1 => v1[cursor..end].copy_from_slice(&zstd_decode_chunk(data, len)?),
                other => return Err(format!("unknown chunk codec {other}")),
            }
            cursor = end;
            off += 36;
        }
        if cursor != raw_len || off != bytes.len() {
            return Err("dedup chunk sum mismatch".into());
        }
    }
    Ok((v1, flags, frame))
}

fn parse_v1(v1: &[u8]) -> Result<DecodedSnow, String> {
    if v1.len() < 128 || v1.get(..8) != Some(&b"BSNOW001"[..]) {
        return Err("bad v1 magic".into());
    }
    if get_u32(v1, 8)? != 1 {
        return Err("bad v1 version".into());
    }
    let flags = get_u32(v1, 12)?;
    if flags & !31 != 0 {
        return Err("unknown v1 flags".into());
    }
    let frame = get_u32(v1, 16)?;
    let vertex_count = get_u32(v1, 20)? as usize;
    let index_count = get_u32(v1, 24)? as usize;
    let air_count = get_u32(v1, 28)? as usize;
    let chunk_count = get_u32(v1, 32)? as usize;
    if get_u32(v1, 36)? != frame {
        return Err("frame check mismatch".into());
    }
    let mut min = [0.0f32; 3];
    let mut max = [0.0f32; 3];
    for axis in 0..3 {
        min[axis] = get_f32(v1, 40 + axis * 4)?;
        max[axis] = get_f32(v1, 52 + axis * 4)?;
        if !min[axis].is_finite() || !max[axis].is_finite() || min[axis] > max[axis] {
            return Err("invalid bounds".into());
        }
    }
    let packed = flags & 1 != 0;
    let has_stain = flags & 2 != 0;
    let has_glaze = flags & 4 != 0;
    let has_contacts = flags & 8 != 0;
    let has_cling = flags & 16 != 0;
    if packed && index_count == 0 {
        return Err("packed empty indices".into());
    }
    let want_chunks = if vertex_count == 0 {
        0
    } else {
        vertex_count.div_ceil(16384)
    };
    if chunk_count != want_chunks {
        return Err("chunk count mismatch".into());
    }
    let index_chunks = if index_count == 0 {
        0
    } else {
        index_count.div_ceil(256)
    };
    let positions = 128usize;
    let positions_len = chunk_count * 24 + vertex_count * 6;
    let normals_len = vertex_count * 4;
    let surface_len = vertex_count * 4;
    let velocities_len = vertex_count * 6;
    let indices_len = if packed {
        index_chunks * 4 + index_count * 2
    } else {
        index_count * 4
    };
    let air_len = air_count * 39;
    let normals = align16(positions + positions_len);
    let surface = align16(normals + normals_len);
    let velocities = align16(surface + surface_len);
    let indices = align16(velocities + velocities_len);
    let air_off = align16(indices + indices_len);
    let air_end = air_off + air_len;
    let stain_off = if has_stain {
        align16(air_end)
    } else {
        air_end
    };
    let stain_end = stain_off + if has_stain { vertex_count * 4 } else { 0 };
    let glaze_off = if has_glaze {
        align16(stain_end)
    } else {
        stain_end
    };
    let total_len = glaze_off + if has_glaze { vertex_count } else { 0 };
    let offsets = [
        get_u64(v1, 64)? as usize,
        get_u64(v1, 72)? as usize,
        get_u64(v1, 80)? as usize,
        get_u64(v1, 88)? as usize,
        get_u64(v1, 96)? as usize,
        get_u64(v1, 104)? as usize,
    ];
    if offsets != [positions, normals, surface, velocities, indices, air_off] {
        return Err("header offset mismatch".into());
    }
    if v1.len() < total_len {
        return Err("truncated frame".into());
    }
    if (has_contacts || has_cling) && has_contacts && v1.len() <= total_len {
        return Err("missing trailing".into());
    }
    if !(has_contacts || has_cling) && v1.len() != total_len {
        return Err("frame length mismatch".into());
    }
    let digest = blake3::hash(&v1[128..]);
    if digest.as_bytes()[..16] != v1[112..128] {
        return Err("checksum mismatch".into());
    }
    for (start, end) in [
        (positions + positions_len, normals),
        (normals + normals_len, surface),
        (surface + surface_len, velocities),
        (velocities + velocities_len, indices),
        (indices + indices_len, air_off),
        (air_end, stain_off),
        (stain_end, glaze_off),
    ] {
        if v1[start..end].iter().any(|&b| b != PAD_BYTE) {
            return Err("invalid padding".into());
        }
    }

    let mut positions_out = Vec::with_capacity(vertex_count);
    let mut cursor = positions;
    let mut gmin = [f32::INFINITY; 3];
    let mut gmax = [f32::NEG_INFINITY; 3];
    for chunk in 0..chunk_count {
        let start = chunk * 16384;
        let count = 16384.min(vertex_count - start);
        let box_bytes = &v1[cursor..cursor + 24];
        let mut lo = [0.0f32; 3];
        let mut hi = [0.0f32; 3];
        for axis in 0..3 {
            lo[axis] = f32::from_bits(u32::from_le_bytes(
                box_bytes[axis * 4..axis * 4 + 4].try_into().unwrap(),
            ));
            hi[axis] = f32::from_bits(u32::from_le_bytes(
                box_bytes[12 + axis * 4..16 + axis * 4].try_into().unwrap(),
            ));
            if !lo[axis].is_finite() || !hi[axis].is_finite() {
                return Err("non-finite chunk bounds".into());
            }
            gmin[axis] = gmin[axis].min(lo[axis]);
            gmax[axis] = gmax[axis].max(hi[axis]);
        }
        let data = &v1[cursor + 24..cursor + 24 + count * 6];
        for i in 0..count {
            let mut p = [0.0f32; 3];
            for axis in 0..3 {
                let q = u16::from_le_bytes(
                    data[i * 6 + axis * 2..i * 6 + axis * 2 + 2]
                        .try_into()
                        .unwrap(),
                );
                let extent = hi[axis] - lo[axis];
                p[axis] = if extent > 0.0 {
                    lo[axis] + extent * f32::from(q) / 65535.0
                } else {
                    lo[axis]
                };
            }
            positions_out.push(p);
        }
        cursor += 24 + count * 6;
    }
    if vertex_count == 0 {
        if min != [0.0; 3] || max != [0.0; 3] {
            return Err("empty mesh bounds mismatch".into());
        }
    } else if min != gmin || max != gmax {
        return Err("header bounds mismatch".into());
    }
    let mut normals_out = Vec::with_capacity(vertex_count);
    for i in 0..vertex_count {
        let qx = get_u16(v1, normals + i * 4)? as i16;
        let qy = get_u16(v1, normals + i * 4 + 2)? as i16;
        normals_out.push(oct_decode(qx, qy));
    }
    let mut surface_out = Vec::with_capacity(vertex_count);
    for i in 0..vertex_count {
        let base = surface + i * 4;
        surface_out.push([
            f32::from(v1[base]) / 255.0,
            f32::from(v1[base + 1]) / 255.0,
            f32::from(v1[base + 2]) / 255.0,
            f32::from(v1[base + 3]) / 255.0,
        ]);
    }
    let mut velocities_out = Vec::with_capacity(vertex_count);
    for i in 0..vertex_count {
        let base = velocities + i * 6;
        let mut vel = [0.0f32; 3];
        for axis in 0..3 {
            let half = get_u16(v1, base + axis * 2)?;
            let value = f16_to_f32(half);
            if !value.is_finite() {
                return Err("non-finite velocity".into());
            }
            vel[axis] = value;
        }
        velocities_out.push(vel);
    }
    let mut indices_out = Vec::with_capacity(index_count);
    if index_count > 0 {
        if packed {
            let mut off = indices;
            let mut start = 0;
            while start < index_count {
                let count = 256.min(index_count - start);
                let base = get_u32(v1, off)?;
                for i in 0..count {
                    let rel = get_u16(v1, off + 4 + i * 2)? as u32;
                    let value = base + rel;
                    if value as usize >= vertex_count {
                        return Err("index out of range".into());
                    }
                    indices_out.push(value);
                }
                off += 4 + count * 2;
                start += count;
            }
        } else {
            for i in 0..index_count {
                let value = get_u32(v1, indices + i * 4)?;
                if value as usize >= vertex_count {
                    return Err("index out of range".into());
                }
                indices_out.push(value);
            }
        }
    }
    for i in 0..air_count {
        let base = air_off + i * 39;
        for axis in 0..3 {
            if !get_f32(v1, base + axis * 4)?.is_finite() {
                return Err("non-finite air position".into());
            }
        }
        if !get_f32(v1, base + 25)?.is_finite() {
            return Err("non-finite air mass".into());
        }
    }
    let mut stain_out = Vec::new();
    if has_stain {
        for i in 0..vertex_count {
            let base = stain_off + i * 4;
            stain_out.push([
                f32::from(v1[base]) / 255.0,
                f32::from(v1[base + 1]) / 255.0,
                f32::from(v1[base + 2]) / 255.0,
                f32::from(v1[base + 3]) / 255.0,
            ]);
        }
    }
    let mut glaze_out = Vec::new();
    if has_glaze {
        for i in 0..vertex_count {
            let value = f32::from(v1[glaze_off + i]) / 255.0;
            glaze_out.push(value);
        }
    }
    let mut contacts = Vec::new();
    let mut cling_count = 0usize;
    if has_contacts || has_cling {
        let mut cursor = total_len;
        if has_contacts {
            let aligned = align16(cursor);
            if v1
                .get(cursor..aligned)
                .is_none_or(|gap| gap.iter().any(|&b| b != PAD_BYTE))
            {
                return Err("invalid trailing padding".into());
            }
            cursor = aligned;
            let colliders = get_u32(v1, cursor)? as usize;
            cursor += 4;
            if colliders == 0 {
                return Err("empty contacts".into());
            }
            for _ in 0..colliders {
                let collider = get_u32(v1, cursor)?;
                let count = get_u32(v1, cursor + 4)? as usize;
                cursor += 8;
                let mut verts = Vec::with_capacity(count);
                for _ in 0..count {
                    let rec = &v1
                        .get(cursor..cursor + 24)
                        .ok_or_else(|| "truncated contact".to_string())?;
                    let vals = [
                        f32::from_le_bytes(rec[0..4].try_into().unwrap()),
                        f32::from_le_bytes(rec[4..8].try_into().unwrap()),
                        f32::from_le_bytes(rec[8..12].try_into().unwrap()),
                        f32::from_le_bytes(rec[12..16].try_into().unwrap()),
                        f32::from_le_bytes(rec[16..20].try_into().unwrap()),
                        f32::from_le_bytes(rec[20..24].try_into().unwrap()),
                    ];
                    if vals.iter().any(|v| !v.is_finite()) {
                        return Err("non-finite contact".into());
                    }
                    verts.push(vals);
                    cursor += 24;
                }
                contacts.push((collider, verts));
            }
        }
        if has_cling {
            let aligned = align16(cursor);
            if v1
                .get(cursor..aligned)
                .is_none_or(|gap| gap.iter().any(|&b| b != PAD_BYTE))
            {
                return Err("invalid cling padding".into());
            }
            cursor = aligned;
            let count = get_u32(v1, cursor)? as usize;
            cursor += 4;
            if count == 0 {
                return Err("empty cling".into());
            }
            let end = cursor
                .checked_add(count * 64)
                .ok_or_else(|| "cling overflow".to_string())?;
            if end > v1.len() {
                return Err("truncated cling".into());
            }
            cursor = end;
            cling_count = count;
        }
        if cursor != v1.len() {
            return Err("trailing data".into());
        }
    }
    Ok(DecodedSnow {
        frame,
        flags,
        positions: positions_out,
        normals: normals_out,
        surface: surface_out,
        velocities: velocities_out,
        indices: indices_out,
        air_count,
        stain: stain_out,
        glaze: glaze_out,
        contacts,
        cling_count,
    })
}

fn decode_bsnow_file(dir: &Path, path: &Path) -> Result<DecodedSnow, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let (v1, _v2_flags, outer_frame) = reconstruct_v2_chunks(dir, &bytes)?;
    let decoded = parse_v1(&v1)?;
    if decoded.frame != outer_frame {
        return Err("outer/inner frame mismatch".into());
    }
    Ok(decoded)
}

fn decode_bsnow_in_dir(dir: &Path, frame: u32) -> DecodedSnow {
    let path = dir.join(format!("snow_{frame:06}.bsnow"));
    decode_bsnow_file(dir, &path)
        .unwrap_or_else(|e| panic!("decode {}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// PNG decoder (8/16-bit gray/RGB/RGBA, non-interlaced) for bake.snow maps
// ---------------------------------------------------------------------------

struct PngImage {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    channels: usize,
    /// Row-major samples (0..=255 for 8-bit, 0..=65535 for 16-bit).
    samples: Vec<u16>,
}

impl PngImage {
    fn pixel(&self, x: u32, y: u32) -> &[u16] {
        let idx = ((y * self.width + x) as usize) * self.channels;
        &self.samples[idx..idx + self.channels]
    }
}

fn paeth(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn decode_png(bytes: &[u8]) -> Result<PngImage, String> {
    if bytes.len() < 8 || bytes.get(..8) != Some(&[137u8, 80, 78, 71, 13, 10, 26, 10][..]) {
        return Err("bad PNG signature".into());
    }
    let mut off = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut idat = Vec::new();
    while off + 8 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        let kind = &bytes[off + 4..off + 8];
        let data = bytes
            .get(off + 8..off + 8 + len)
            .ok_or_else(|| "truncated PNG chunk".to_string())?;
        match kind {
            b"IHDR" => {
                width = u32::from_be_bytes(data[0..4].try_into().unwrap());
                height = u32::from_be_bytes(data[4..8].try_into().unwrap());
                bit_depth = data[8];
                color_type = data[9];
                if data[12] != 0 {
                    return Err("interlaced PNG unsupported".into());
                }
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        off += 12 + len;
    }
    let channels = match color_type {
        0 => 1usize,
        2 => 3,
        6 => 4,
        other => return Err(format!("unsupported PNG color type {other}")),
    };
    if bit_depth != 8 && bit_depth != 16 {
        return Err(format!("unsupported PNG bit depth {bit_depth}"));
    }
    let bpp = channels * usize::from(bit_depth / 8);
    let row_bytes = width as usize * bpp;
    let mut zlib = ZlibDecoder::new(&idat[..]);
    let mut raw = Vec::new();
    zlib.read_to_end(&mut raw)
        .map_err(|e| format!("PNG zlib: {e}"))?;
    let stride = row_bytes + 1;
    if raw.len() != stride * height as usize {
        return Err(format!(
            "PNG raw size mismatch: got {} want {}",
            raw.len(),
            stride * height as usize
        ));
    }
    let mut prev = vec![0u8; row_bytes];
    let mut samples = Vec::with_capacity(width as usize * height as usize * channels);
    for row in 0..height as usize {
        let line = &raw[row * stride..(row + 1) * stride];
        let filter = line[0];
        let mut cur = line[1..].to_vec();
        for i in 0..row_bytes {
            let a = if i >= bpp { i32::from(cur[i - bpp]) } else { 0 };
            let b = i32::from(prev[i]);
            let c = if i >= bpp { i32::from(prev[i - bpp]) } else { 0 };
            let v = i32::from(cur[i]);
            let pred = match filter {
                0 => 0,
                1 => a,
                2 => b,
                3 => (a + b) / 2,
                4 => paeth(a, b, c),
                other => return Err(format!("bad PNG filter {other}")),
            };
            cur[i] = ((v + pred) & 0xff) as u8;
        }
        if bit_depth == 8 {
            for &b in &cur {
                samples.push(u16::from(b));
            }
        } else {
            for pair in cur.as_chunks::<2>().0 {
                samples.push(u16::from_be_bytes(*pair));
            }
        }
        prev = cur;
    }
    Ok(PngImage {
        width,
        height,
        bit_depth,
        color_type,
        channels,
        samples,
    })
}

// ---------------------------------------------------------------------------
// Bake map oracle (independent rasterizer + coverage semantics)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct OracleSample {
    height: f32,
    normal: [f32; 3],
    surface: [f32; 4],
    stain: [f32; 4],
    glaze: f32,
}

fn raster_sample(mesh: &FixMesh, x: f32, y: f32) -> Option<OracleSample> {
    let mut best: Option<OracleSample> = None;
    let has_stain = mesh.stain.len() == mesh.positions.len();
    let has_glaze = mesh.glaze.len() == mesh.positions.len();
    for tri in mesh.indices.as_chunks::<3>().0 {
        let idx = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let p0 = mesh.positions[idx[0]];
        let p1 = mesh.positions[idx[1]];
        let p2 = mesh.positions[idx[2]];
        let (x0, y0) = (p0[0], p0[1]);
        let (x1, y1) = (p1[0], p1[1]);
        let (x2, y2) = (p2[0], p2[1]);
        let denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if !denom.is_finite() || denom.abs() <= 1e-12 {
            continue;
        }
        let l0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / denom;
        let l1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / denom;
        let l2 = 1.0 - l0 - l1;
        if l0 < -1e-5 || l1 < -1e-5 || l2 < -1e-5 {
            continue;
        }
        let sum = (l0.max(0.0) + l1.max(0.0) + l2.max(0.0)).max(1e-20);
        let bary = [l0.max(0.0) / sum, l1.max(0.0) / sum, l2.max(0.0) / sum];
        let height = bary[0] * p0[2] + bary[1] * p1[2] + bary[2] * p2[2];
        if best.is_some_and(|b| b.height >= height) {
            continue;
        }
        let mut normal = [0.0f32; 3];
        let mut surface = [0.0f32; 4];
        let mut stain = [0.0f32; 4];
        let mut glaze = 0.0f32;
        for (w, &i) in bary.iter().zip(&idx) {
            for axis in 0..3 {
                normal[axis] += mesh.normals[i][axis] * w;
            }
            for ch in 0..4 {
                surface[ch] += mesh.surface[i][ch] * w;
            }
            if has_stain {
                for ch in 0..4 {
                    stain[ch] += mesh.stain[i][ch] * w;
                }
            }
            if has_glaze {
                glaze += mesh.glaze[i] * w;
            }
        }
        best = Some(OracleSample {
            height,
            normal: norm3(normal),
            surface,
            stain,
            glaze,
        });
    }
    best
}

#[derive(Clone, Default)]
struct MapOracle {
    width: u32,
    height: u32,
    covered_mask: Vec<bool>,
    covered: u64,
    height_m: Vec<f32>,
    height_min: f32,
    height_max: f32,
    normal: Vec<[f32; 3]>,
    delta: Vec<[f32; 4]>,
    delta_max_abs: f32,
    stain: Vec<[f32; 4]>,
    soak: Vec<[f32; 4]>,
    melt_max: f32,
}

fn encode_norm_map(n: [f32; 3]) -> [f32; 3] {
    let n = norm3(n);
    [
        (n[0] * 0.5 + 0.5).clamp(0.0, 1.0),
        (n[1] * 0.5 + 0.5).clamp(0.0, 1.0),
        (n[2] * 0.5 + 0.5).clamp(0.0, 1.0),
    ]
}

#[allow(clippy::too_many_arguments)]
fn oracle_write_coverage(
    out: &mut MapOracle,
    idx: usize,
    cur: Option<OracleSample>,
    init: Option<OracleSample>,
    has_initial: bool,
    base_z: f32,
    normal: [f32; 3],
) {
    let Some(c) = cur else {
        let Some(i) = init else {
            return;
        };
        let height = base_z;
        let delta = base_z - i.height;
        let melt = (i.height - base_z).max(0.0);
        out.covered_mask[idx] = true;
        out.height_m[idx] = height;
        out.normal[idx] = encode_norm_map([0.0, 0.0, 1.0]);
        out.stain[idx] = [0.0; 4];
        out.delta[idx] = [delta, (-delta).max(0.0), delta.max(0.0), 1.0];
        out.soak[idx] = [0.0, 0.0, melt, 0.0];
        return;
    };
    let wet = c.surface[2];
    let melt_prog = c.surface[1].max(0.0);
    let stain_amt = c.stain[3];
    let (delta, melt) = match init {
        Some(i) => {
            let delta = c.height - i.height;
            let gate = melt_prog.max(if stain_amt > 0.0 || wet > 0.05 {
                1.0
            } else {
                0.0
            });
            (delta, (i.height - c.height).max(0.0) * gate)
        }
        None if has_initial => (c.height - base_z, 0.0),
        None => (0.0, melt_prog),
    };
    out.covered_mask[idx] = true;
    out.height_m[idx] = c.height;
    out.normal[idx] = encode_norm_map(normal);
    out.stain[idx] = c.stain;
    out.delta[idx] = if has_initial {
        [delta, (-delta).max(0.0), delta.max(0.0), 1.0]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };
    out.soak[idx] = [stain_amt, wet, melt, c.glaze];
}

fn oracle_dilate(out: &mut MapOracle, margin: u32) {
    let w = out.width as usize;
    let h = out.height as usize;
    let mut filled = out.covered_mask.clone();
    let mut frontier: Vec<usize> = out
        .covered_mask
        .iter()
        .enumerate()
        .filter_map(|(idx, &hit)| hit.then_some(idx))
        .collect();
    for _ in 0..margin {
        if frontier.is_empty() {
            break;
        }
        let mut next = Vec::new();
        for &src in &frontier {
            let row = src / w;
            let col = src % w;
            let height_val = out.height_m[src];
            let normal_val = out.normal[src];
            let delta_val = [out.delta[src][0], out.delta[src][1], out.delta[src][2]];
            let stain_val = out.stain[src];
            let soak_val = out.soak[src];
            for dr in -1i32..=1 {
                for dc in -1i32..=1 {
                    if dr == 0 && dc == 0 {
                        continue;
                    }
                    let nr = row as i32 + dr;
                    let nc = col as i32 + dc;
                    if nr < 0 || nc < 0 || nr >= h as i32 || nc >= w as i32 {
                        continue;
                    }
                    let dst = nr as usize * w + nc as usize;
                    if filled[dst] {
                        continue;
                    }
                    filled[dst] = true;
                    out.height_m[dst] = height_val;
                    out.normal[dst] = normal_val;
                    out.delta[dst][0] = delta_val[0];
                    out.delta[dst][1] = delta_val[1];
                    out.delta[dst][2] = delta_val[2];
                    out.stain[dst] = stain_val;
                    out.soak[dst] = soak_val;
                    next.push(dst);
                }
            }
        }
        frontier = next;
    }
}

fn bake_oracle(
    current: &FixMesh,
    initial: Option<&FixMesh>,
    width: u32,
    height: u32,
    min: [f32; 3],
    max: [f32; 3],
    margin: u32,
) -> MapOracle {
    let texels = (width * height) as usize;
    let mut out = MapOracle {
        width,
        height,
        covered_mask: vec![false; texels],
        height_m: vec![0.0; texels],
        normal: vec![[0.5, 0.5, 1.0]; texels],
        delta: vec![[0.0; 4]; texels],
        stain: vec![[0.0; 4]; texels],
        soak: vec![[0.0; 4]; texels],
        ..Default::default()
    };
    let dx = max[0] - min[0];
    let dy = max[1] - min[1];
    for row in 0..height {
        let y = max[1] - (row as f32 + 0.5) / height as f32 * dy;
        for col in 0..width {
            let x = min[0] + (col as f32 + 0.5) / width as f32 * dx;
            let cur = raster_sample(current, x, y);
            let init = initial.and_then(|m| raster_sample(m, x, y));
            if cur.is_none() && init.is_none() {
                continue;
            }
            let normal = cur.map_or([0.0, 0.0, 1.0], |s| s.normal);
            let idx = (row * width + col) as usize;
            oracle_write_coverage(
                &mut out,
                idx,
                cur,
                init,
                initial.is_some(),
                min[2],
                normal,
            );
        }
    }
    let mut covered = 0u64;
    let mut hmin = f32::INFINITY;
    let mut hmax = f32::NEG_INFINITY;
    let mut dmax = 0.0f32;
    let mut mmax = 0.0f32;
    for idx in 0..texels {
        if !out.covered_mask[idx] {
            continue;
        }
        covered += 1;
        hmin = hmin.min(out.height_m[idx]);
        hmax = hmax.max(out.height_m[idx]);
        dmax = dmax.max(out.delta[idx][0].abs());
        mmax = mmax.max(out.soak[idx][2].max(0.0));
    }
    out.covered = covered;
    out.height_min = if covered == 0 { 0.0 } else { hmin };
    out.height_max = if covered == 0 { 0.0 } else { hmax };
    out.delta_max_abs = dmax;
    out.melt_max = mmax;
    if margin > 0 && covered > 0 {
        oracle_dilate(&mut out, margin);
    }
    out
}

fn exr_planes(path: &Path, names: &[&str]) -> (usize, usize, Vec<Vec<f32>>) {
    let info = read_exr(path).unwrap_or_else(|e| panic!("read EXR {}: {e}", path.display()));
    let mut planes = Vec::with_capacity(names.len());
    for name in names {
        let ch = info.channels.get(*name).unwrap_or_else(|| {
            panic!(
                "EXR {} missing channel '{name}', have {:?}",
                path.display(),
                info.channels.keys().collect::<Vec<_>>()
            )
        });
        assert_eq!(
            ch.samples.len(),
            info.width * info.height,
            "EXR channel {} sample count",
            path.display()
        );
        assert_eq!(ch.nan_count, 0, "EXR {} channel {name} has NaN", path.display());
        assert_eq!(
            ch.inf_count, 0,
            "EXR {} channel {name} has Inf",
            path.display()
        );
        planes.push(ch.samples.clone());
    }
    (info.width, info.height, planes)
}

fn approx(a: f32, b: f32, tol: f32, what: &str) {
    assert!(
        (a - b).abs() <= tol && a.is_finite() && b.is_finite(),
        "{what}: got {a}, expected {b} (tol {tol})"
    );
}

// ---------------------------------------------------------------------------
// P-BB-17-1 — rain presets / config validation / CLI contract (GPU-free)
// ---------------------------------------------------------------------------

/// P-BB-17-1: `ba fluid presets` contract, preset values, CLI/weather validation errors.
#[test]
fn p_bb_17_1_rain_presets_contract_and_cli_errors() {
    let sb = Sandbox::new("t17-rain-presets").unwrap();
    let presets = cmd_ok(&sb.ba(&["fluid", "presets", "--json"]).unwrap(), "P-BB-17-1");
    assert_eq!(presets["schema_version"], json!(1), "P-BB-17-1");
    assert_eq!(presets["crate"], json!("ba-fluid-gpu"), "P-BB-17-1");
    let rain = presets["rain_presets"].as_array().expect("rain_presets");
    assert_eq!(rain.len(), 9, "P-BB-17-1: 9 rain presets");
    let want = [
        "light_drizzle",
        "steady_rain",
        "heavy_downpour",
        "wind_storm",
        "neon_noir",
        "blood_rain",
        "freezing_sleet",
        "tropical_monsoon",
        "custom",
    ];
    for name in want {
        let entry = rain
            .iter()
            .find(|e| e["preset"] == json!(name))
            .unwrap_or_else(|| panic!("P-BB-17-1: missing rain preset {name}"));
        assert_eq!(entry["config"]["preset"], json!(name), "P-BB-17-1");
    }
    let steady = rain
        .iter()
        .find(|e| e["preset"] == json!("steady_rain"))
        .unwrap()["config"]
        .clone();
    assert_eq!(steady["drops"], json!(50_000), "P-BB-17-1");
    num_close(&steady["fps"], 24.0, 1e-6, "P-BB-17-1 steady fps");
    num_close(&steady["rate_mm_hr"], 8.0, 1e-6, "P-BB-17-1 steady rate");
    num_close(&steady["min_mm"], 0.6, 1e-4, "P-BB-17-1 steady min_mm");
    num_close(&steady["max_mm"], 2.8, 1e-4, "P-BB-17-1 steady max_mm");
    num_close(&steady["shutter_angle"], 180.0, 1e-6, "P-BB-17-1 steady shutter");
    arr_close(&steady["wind"], &[0.45, 1.4], 1e-4, "P-BB-17-1 steady wind");
    arr_close(&steady["domain_min"], &[-9.0, -8.0, 0.0], 1e-6, "P-BB-17-1 domain_min");
    arr_close(&steady["domain_max"], &[9.0, 9.0, 8.0], 1e-6, "P-BB-17-1 domain_max");
    let blood = rain
        .iter()
        .find(|e| e["preset"] == json!("blood_rain"))
        .unwrap()["config"]
        .clone();
    num_close(&blood["rate_mm_hr"], 19.0, 1e-6, "P-BB-17-1 blood rate");
    arr_close(&blood["optics"]["tint"], &[1.0, 0.035, 0.018], 1e-6, "P-BB-17-1 blood tint");
    let sleet = rain
        .iter()
        .find(|e| e["preset"] == json!("freezing_sleet"))
        .unwrap()["config"]
        .clone();
    num_close(&sleet["sleet"], 0.78, 1e-4, "P-BB-17-1 sleet");
    let puddles = presets["receiver_presets"]["puddles"]
        .as_array()
        .expect("puddles");
    assert_eq!(puddles.len(), 3, "P-BB-17-1: 3 puddle presets");
    for name in ["asphalt_puddle", "cobblestone_puddle", "blood_pool"] {
        assert!(
            puddles.iter().any(|e| e["preset"] == json!(name)),
            "P-BB-17-1: missing puddle preset {name}"
        );
    }
    let drops = presets["receiver_presets"]["surface_drops"]
        .as_array()
        .expect("surface_drops");
    assert_eq!(drops.len(), 5, "P-BB-17-1: 5 surface presets");
    for name in [
        "glass_rain",
        "heavy_windshield",
        "condensation_mist",
        "blood_on_glass",
        "oil_beads",
    ] {
        assert!(
            drops.iter().any(|e| e["preset"] == json!(name)),
            "P-BB-17-1: missing surface preset {name}"
        );
    }

    // Rejected invocations: exit 2 with PARSE_ERROR / VALIDATION_ERROR.
    let nonempty = sb.path("nonempty");
    fs::create_dir_all(&nonempty).unwrap();
    fs::write(nonempty.join("keep.txt"), b"x").unwrap();
    let nonempty_s = nonempty.to_string_lossy().into_owned();
    let p = "P-BB-17-1";
    let cases: Vec<(Vec<String>, i32, &str)> = vec![
        (
            vec!["fluid".into(), "solve".into(), "--scene".into(), "rain".into(), "--out-dir".into(), nonempty_s.clone(), "--preset".into(), "no_such_preset".into(), "--json".into()],
            2,
            "preset",
        ),
        (
            vec!["fluid".into(), "solve".into(), "--scene".into(), "rain".into(), "--out-dir".into(), nonempty_s.clone(), "--preset".into(), "steady_rain".into(), "--rain".into(), r#"{"preset":"light_drizzle"}"#.into(), "--json".into()],
            2,
            "preset",
        ),
        (
            vec!["fluid".into(), "solve".into(), "--scene".into(), "rain".into(), "--out-dir".into(), nonempty_s.clone(), "--particles".into(), "22".into(), "--rain".into(), r#"{"drops":42}"#.into(), "--json".into()],
            2,
            "drops",
        ),
        (
            vec!["fluid".into(), "solve".into(), "--scene".into(), "rain".into(), "--out-dir".into(), nonempty_s.clone(), "--stride".into(), "2".into(), "--json".into()],
            2,
            "rain",
        ),
        (
            vec!["fluid".into(), "solve".into(), "--scene".into(), "rain".into(), "--rain".into(), r#"{"drops":64}"#.into(), "--json".into()],
            2,
            "out-dir",
        ),
        (
            vec!["fluid".into(), "solve".into(), "--scene".into(), "rain".into(), "--out-dir".into(), nonempty_s.clone(), "--frame-start".into(), "0".into(), "--json".into()],
            2,
            "frame-start",
        ),
        (
            vec!["fluid".into(), "solve".into(), "--scene".into(), "rain".into(), "--out-dir".into(), nonempty_s.clone(), "--frame-start".into(), "4294967295".into(), "--frames".into(), "2".into(), "--json".into()],
            2,
            "range",
        ),
        (
            vec!["fluid".into(), "solve".into(), "--scene".into(), "rain".into(), "--out-dir".into(), nonempty_s.clone(), "--rain".into(), "null".into(), "--json".into()],
            2,
            "JSON",
        ),
        (
            vec!["fluid".into(), "solve".into(), "--scene".into(), "rain".into(), "--out-dir".into(), nonempty_s.clone(), "--rain".into(), r#"{"drops":250001}"#.into(), "--json".into()],
            2,
            "drops",
        ),
        (
            vec!["fluid".into(), "solve".into(), "--scene".into(), "rain".into(), "--out-dir".into(), nonempty_s.clone(), "--rain".into(), r#"{"min_mm":3.0,"max_mm":2.0}"#.into(), "--json".into()],
            2,
            "diameters",
        ),
    ];
    for (args, exit, needle) in cases {
        let out = run_fluid(&sb, &args);
        out.assert_err(p);
        assert_eq!(out.code, Some(exit), "{p}: exit code for {args:?}\n{}", out.summary());
        let msg = cmd_err_message(&out);
        assert!(
            !msg.is_empty(),
            "{p}: empty error message for {args:?}\n{}",
            out.summary()
        );
        assert!(
            msg.to_lowercase().contains(&needle.to_lowercase()),
            "{p}: error for {args:?} should mention '{needle}', got: {msg}"
        );
    }

    // Weather and receiver validation (GPU-free because config validation runs
    // before the GPU bake; a valid config reaches the non-empty directory check).
    let weather_case = |humidity: f64,
                        air_c: f64,
                        glass_c: f64,
                        edge_c: f64,
                        condensation: i64,
                        extra: Option<(&str, Value)>| {
        let mut weather = json!({
            "resolution": [17, 17],
            "humidity": humidity,
            "air_c": air_c,
            "glass_c": glass_c,
            "edge_cooling_c": edge_c,
            "condensation": condensation,
            "pixel_size_m": 0.0,
            "refog_time_s": 2.0,
            "dry_time_s": 6.0,
            "surface_velocity": [0.0, 0.0, 0.0],
            "surface_acceleration": [0.0, 0.0, 0.0],
            "wind_z": 0.0,
            "impact_transfer": 0.08,
            "substrate": "glass",
            "albedo": [0.1, 0.15, 0.18],
        });
        if let Some((k, v)) = extra {
            weather[k] = v;
        }
        json!({
            "drops": 32,
            "surface_drops": {
                "preset": "glass_rain",
                "origin": [-0.5, -0.5, 0.1],
                "tangent_u": [1.0, 0.0, 0.0],
                "tangent_v": [0.0, 1.0, 0.0],
                "width_m": 1.0,
                "height_m": 1.0,
                "count": 16,
                "sliding": 2,
                "subdivisions": 8,
                "preroll_frames": 2,
                "weather": weather,
            }
        })
    };
    let valid = weather_case(0.88, 22.0, 14.0, 3.0, 32, None);
    let out = run_fluid(
        &sb,
        &[
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "rain".into(),
            "--out-dir".into(),
            nonempty_s.clone(),
            "--rain".into(),
            valid.to_string(),
            "--json".into(),
        ],
    );
    assert_eq!(
        out.code,
        Some(2),
        "P-BB-17-1: valid weather config must reach directory check\n{}",
        out.summary()
    );
    assert!(
        cmd_err_message(&out).contains("new or empty directory"),
        "P-BB-17-1: valid weather config should fail only on non-empty dir, got: {}",
        out.summary()
    );
    let bad_weather = vec![
        weather_case(0.0, 22.0, 14.0, 3.0, 32, None),
        weather_case(0.88, 61.0, 14.0, 3.0, 32, None),
        weather_case(0.88, 22.0, -61.0, 3.0, 32, None),
        weather_case(0.88, 22.0, 14.0, 51.0, 32, None),
        weather_case(0.88, 22.0, 14.0, 3.0, 100_001, None),
        weather_case(0.88, 22.0, 14.0, 3.0, 32, Some(("pixel_size_m", json!(0.1)))),
        weather_case(0.88, 22.0, 14.0, 3.0, 32, Some(("resolution", json!([8, 8])))),
        weather_case(0.88, 22.0, 14.0, 3.0, 32, Some(("refog_time_s", json!(0.0)))),
        weather_case(0.88, 22.0, 14.0, 3.0, 32, Some(("dry_time_s", json!(4000.0)))),
        weather_case(0.88, 22.0, 14.0, 3.0, 32, Some(("unknown_key", json!(1)))),
        weather_case(
            0.88,
            22.0,
            14.0,
            3.0,
            32,
            Some(("wiper", json!({"pivot_m":[0.0,0.0],"radius_m":[0.5,0.2],"angles_deg":[0.0,120.0],"start_s":0.0,"duration_s":0.2}))),
        ),
        weather_case(
            0.88,
            22.0,
            14.0,
            3.0,
            32,
            Some(("wiper", json!({"pivot_m":[0.0,0.0],"radius_m":[0.05,0.4],"angles_deg":[0.0,270.0],"start_s":0.0,"duration_s":0.2}))),
        ),
        weather_case(
            0.88,
            22.0,
            14.0,
            3.0,
            32,
            Some(("wiper", json!({"pivot_m":[0.0,0.0],"radius_m":[0.05,0.4],"angles_deg":[0.0,120.0],"start_s":0.0,"duration_s":0.0}))),
        ),
    ];
    for (i, cfg) in bad_weather.into_iter().enumerate() {
        let out = run_fluid(
            &sb,
            &[
                "fluid".into(),
                "solve".into(),
                "--scene".into(),
                "rain".into(),
                "--out-dir".into(),
                nonempty_s.clone(),
                "--rain".into(),
                cfg.to_string(),
                "--json".into(),
            ],
        );
        out.assert_err(p);
        assert_eq!(out.code, Some(2), "{p}: bad weather case {i}\n{}", out.summary());
        assert!(
            !cmd_err_message(&out).contains("new or empty directory"),
            "{p}: invalid weather case {i} reached dir check\n{}",
            out.summary()
        );
    }
    // The rejected invocations must not have altered the non-empty directory.
    assert_eq!(fs::read_dir(&nonempty).unwrap().count(), 1, "P-BB-17-1");
}

/// P-BB-17-1: generated rain config overrides validate against the independent range oracle.
#[test]
fn p_bb_17_1_rain_config_validation_property() {
    let sb = Sandbox::new("t17-rain-prop").unwrap();
    let nonempty = sb.path("nonempty");
    fs::create_dir_all(&nonempty).unwrap();
    fs::write(nonempty.join("keep.txt"), b"x").unwrap();
    let dir_s = nonempty.to_string_lossy().into_owned();
    let prop = "P-BB-17-1";
    bb_property(
        prop,
        12,
        gens::tuple((
            gens::i32_range(-5..=260_000),
            gens::f32_range(5.0..=250.0),
            gens::f32_range(-5.0..=1100.0),
            gens::f32_range(0.2..=5.5),
            gens::f32_range(0.2..=5.5),
            gens::f32_range(-10.0..=370.0),
        )),
        |_cx, (drops, fps, rate, min_mm, max_mm, shutter)| {
            let r2 = |v: f32| (f64::from(v) * 100.0).round() / 100.0;
            let fps_v = r2(fps);
            let rate_v = r2(rate);
            let min_v = r2(min_mm);
            let max_v = r2(max_mm);
            let shutter_v = r2(shutter);
            let valid = (1..=250_000).contains(&drops)
                && (12.0..=240.0).contains(&fps_v)
                && rate_v > 0.0
                && rate_v <= 1000.0
                && (0.5..=5.0).contains(&min_v)
                && (min_v..=5.0).contains(&max_v)
                && shutter_v > 0.0
                && shutter_v <= 360.0;
            let cfg = json!({
                "drops": drops,
                "fps": fps_v,
                "rate_mm_hr": rate_v,
                "min_mm": min_v,
                "max_mm": max_v,
                "shutter_angle": shutter_v,
            });
            let out = run_fluid(
                &sb,
                &[
                    "fluid".into(),
                    "solve".into(),
                    "--scene".into(),
                    "rain".into(),
                    "--out-dir".into(),
                    dir_s.clone(),
                    "--rain".into(),
                    cfg.to_string(),
                    "--json".into(),
                ],
            );
            out.assert_err(prop);
            assert_eq!(
                out.code,
                Some(2),
                "{prop}: {cfg}\n{}",
                out.summary()
            );
            let msg = cmd_err_message(&out);
            let reached_dir = msg.contains("new or empty directory");
            prop_assert_eq!(reached_dir, valid, "{prop}: cfg={cfg} msg={msg}");
            prop_assert!(!msg.is_empty(), "{prop}: empty error message");
        },
    )
    .check();
}

/// P-BB-17-1: generated surface weather dials validate against the independent range oracle.
#[test]
fn p_bb_17_1_rain_weather_validation_property() {
    let sb = Sandbox::new("t17-weather-prop").unwrap();
    let nonempty = sb.path("nonempty");
    fs::create_dir_all(&nonempty).unwrap();
    fs::write(nonempty.join("keep.txt"), b"x").unwrap();
    let dir_s = nonempty.to_string_lossy().into_owned();
    let prop = "P-BB-17-1";
    bb_property(
        prop,
        8,
        gens::tuple((
            gens::f32_range(0.0..=1.2),
            gens::f32_range(-60.0..=70.0),
            gens::f32_range(-70.0..=110.0),
            gens::f32_range(-5.0..=60.0),
            gens::i32_range(-5..=100_010),
        )),
        |_cx, (humidity, air_c, glass_c, edge_c, condensation)| {
            let r2 = |v: f32| (f64::from(v) * 100.0).round() / 100.0;
            let h = r2(humidity);
            let air = r2(air_c);
            let glass = r2(glass_c);
            let edge = r2(edge_c);
            let valid = (0.001..=1.0).contains(&h)
                && (-45.0..=60.0).contains(&air)
                && (-60.0..=100.0).contains(&glass)
                && (0.0..=50.0).contains(&edge)
                && (0..=100_000).contains(&condensation);
            let cfg = json!({
                "drops": 32,
                "surface_drops": {
                    "preset": "glass_rain",
                    "origin": [-0.5, -0.5, 0.1],
                    "tangent_u": [1.0, 0.0, 0.0],
                    "tangent_v": [0.0, 1.0, 0.0],
                    "width_m": 1.0,
                    "height_m": 1.0,
                    "count": 16,
                    "sliding": 2,
                    "subdivisions": 8,
                    "preroll_frames": 2,
                    "weather": {
                        "resolution": [17, 17],
                        "humidity": h,
                        "air_c": air,
                        "glass_c": glass,
                        "edge_cooling_c": edge,
                        "condensation": condensation,
                        "pixel_size_m": 0.0,
                        "refog_time_s": 2.0,
                        "dry_time_s": 6.0,
                        "surface_velocity": [0.0, 0.0, 0.0],
                        "surface_acceleration": [0.0, 0.0, 0.0],
                        "wind_z": 0.0,
                        "impact_transfer": 0.08,
                        "substrate": "glass",
                        "albedo": [0.1, 0.15, 0.18],
                    },
                },
            });
            let out = run_fluid(
                &sb,
                &[
                    "fluid".into(),
                    "solve".into(),
                    "--scene".into(),
                    "rain".into(),
                    "--out-dir".into(),
                    dir_s.clone(),
                    "--rain".into(),
                    cfg.to_string(),
                    "--json".into(),
                ],
            );
            out.assert_err(prop);
            assert_eq!(out.code, Some(2), "{prop}: {cfg}\n{}", out.summary());
            let msg = cmd_err_message(&out);
            let reached_dir = msg.contains("new or empty directory");
            prop_assert_eq!(reached_dir, valid, "{prop}: cfg={cfg} msg={msg}");
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// Snow validation (GPU-free)
// ---------------------------------------------------------------------------

const GROUND_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Ground", 0.8, 0.8, 0.1)?.at(0.0, 0.0, -0.05)?
    s.lint()?
}
"#;

/// P-BB-17-2: snow.solve, bake.physics SNOW and bake.snow validation plus GPU-off refusal.
#[test]
fn p_bb_17_2_snow_validation_and_gpu_off_refusal() {
    let sb = Sandbox::new("t17-snow-val").unwrap();
    let prop = "P-BB-17-2";
    write_scene_script(&sb, "s", GROUND_SCRIPT, prop);
    let out_dir = work_str(&sb, "snow_out");
    let out_path = sb.path("snow_out");
    let check_val = |params: Value| {
        let out = sb.ba_json("s", "snow.solve", &params).expect("spawn snow.solve");
        out.assert_exit(prop, 2);
        assert_eq!(
            out.err_code().as_deref(),
            Some("VALIDATION_ERROR"),
            "{prop}: expected VALIDATION_ERROR for {params}\n{}",
            out.summary()
        );
        assert!(!cmd_err_message(&out).trim().is_empty(), "{prop}");
        assert_eq!(snow_files_in(&out_path), 0, "{prop}: no output on validation");
    };
    check_val(json!({}));
    check_val(json!({"receivers": ["Ground"]}));
    check_val(json!({"output_dir": out_dir, "receivers": []}));
    check_val(json!({"output_dir": out_dir, "volumes": []}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "cell": 0.0}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "cell": -0.05}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "depth_m": 0.0}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "depth_m": -1.0}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "material": "lava"}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "material_overrides": {"bogus": 1.0}}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "material_overrides": {"density": 2000.0}}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "bounds": {"min": [0.0, 0.0, 0.0], "max": [0.0, 1.0, 1.0]}}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "frames": 0}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "frame_start": -1}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "overwrite": "yes"}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "action": "teleport"}));
    check_val(json!({"output_dir": out_dir, "receivers": "Ground"}));
    check_val(json!({"output_dir": out_dir, "receivers": [7]}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "bogus": true}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "powder": {"capacity": 64, "threshold": -1.0}}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "wind": {"velocity": [1.0, 0.0]}}));
    check_val(json!({"output_dir": out_dir, "receivers": ["Ground"], "cover": {"unknown": 1.0}}));

    // Empty import directory is a validation error; missing frame is NotFound;
    // Blender-relative output without an open .blend is INVALID_STATE.
    let empty_dir = work_str(&sb, "empty_cache");
    fs::create_dir_all(sb.path("empty_cache")).unwrap();
    let out = sb
        .ba_json("s", "snow.solve", &json!({"action": "import_sequence", "output_dir": empty_dir}))
        .unwrap();
    out.assert_exit(prop, 2);
    assert_eq!(out.err_code().as_deref(), Some("VALIDATION_ERROR"), "{prop}\n{}", out.summary());
    let out = sb
        .ba_json("s", "snow.solve", &json!({"action": "load_sequence_frame", "output_dir": empty_dir, "frame": 1}))
        .unwrap();
    out.assert_exit(prop, 3);
    assert_eq!(out.err_code().as_deref(), Some("NOT_FOUND"), "{prop}\n{}", out.summary());
    let out = sb
        .ba_json("s", "snow.solve", &json!({"action": "load_sequence_frame", "output_dir": "//snow", "frame": 1}))
        .unwrap();
    out.assert_exit(prop, 5);
    assert_eq!(out.err_code().as_deref(), Some("INVALID_STATE"), "{prop}\n{}", out.summary());
    let out = sb
        .ba_json(
            "s",
            "snow.solve",
            &json!({"output_dir": "//snow", "receivers": ["Ground"], "cell": 0.05, "frames": 1}),
        )
        .unwrap();
    out.assert_exit(prop, 5);
    assert_eq!(out.err_code().as_deref(), Some("INVALID_STATE"), "{prop}\n{}", out.summary());

    // Valid solve on a GPU-disabled session fails with INVALID_STATE naming GPU,
    // before writing any frame.
    let out = sb
        .ba_json(
            "s",
            "snow.solve",
            &json!({
                "output_dir": out_dir,
                "receivers": ["Ground"],
                "cell": 0.05,
                "depth_m": 0.05,
                "frames": 1,
                "frame_start": 0,
            }),
        )
        .unwrap();
    out.assert_exit(prop, 5);
    assert_eq!(out.err_code().as_deref(), Some("INVALID_STATE"), "{prop}\n{}", out.summary());
    assert!(
        cmd_err_message(&out).contains("GPU"),
        "{prop}: GPU-off error must name GPU, got: {}",
        out.summary()
    );
    assert_eq!(snow_files_in(&out_path), 0, "{prop}: no frames after GPU-off refusal");

    // bake.physics kind SNOW validation and GPU-off refusal.
    let out = sb
        .ba_json("s", "bake.physics", &json!({"kind": "SNOW", "frame_start": 0, "frame_end": 0, "gpu_snow": {}}))
        .unwrap();
    out.assert_exit(prop, 2);
    assert_eq!(out.err_code().as_deref(), Some("VALIDATION_ERROR"), "{prop}\n{}", out.summary());
    let out = sb
        .ba_json(
            "s",
            "bake.physics",
            &json!({
                "kind": "SNOW",
                "frame_start": 0,
                "frame_end": 1,
                "frame_step": 2,
                "gpu_snow": {"output_dir": out_dir, "receivers": ["Ground"], "cell": 0.05},
            }),
        )
        .unwrap();
    out.assert_exit(prop, 2);
    assert_eq!(out.err_code().as_deref(), Some("VALIDATION_ERROR"), "{prop}\n{}", out.summary());
    let out = sb
        .ba_json(
            "s",
            "bake.physics",
            &json!({
                "kind": "SNOW",
                "frame_start": 0,
                "frame_end": 0,
                "gpu_snow": {"output_dir": out_dir, "receivers": ["Ground"], "cell": 0.05},
            }),
        )
        .unwrap();
    out.assert_exit(prop, 5);
    assert_eq!(out.err_code().as_deref(), Some("INVALID_STATE"), "{prop}\n{}", out.summary());
    assert_eq!(snow_files_in(&out_path), 0, "{prop}");

    // bake.snow validation on the cached path with a valid frame 1 present.
    let cache_dir = sb.path("val_cache");
    write_frame_bytes(&cache_dir, 1, &encode_bsnow002_inline(&sample_frame(1)));
    let cache = cache_dir.to_string_lossy().into_owned();
    let maps = work_str(&sb, "maps_val");
    let val_bake = |params: Value| {
        let out = sb.ba_json("s", "bake.snow", &params).expect("spawn bake.snow");
        out.assert_exit(prop, 2);
        assert_eq!(
            out.err_code().as_deref(),
            Some("VALIDATION_ERROR"),
            "{prop}: expected VALIDATION_ERROR for {params}\n{}",
            out.summary()
        );
    };
    val_bake(json!({"cache_dir": cache, "output_dir": maps, "frame": 1, "maps": []}));
    val_bake(json!({"cache_dir": cache, "output_dir": maps, "frame": 1, "maps": ["height", "height"]}));
    val_bake(json!({"cache_dir": cache, "output_dir": maps, "frame": 1, "maps": ["gloss"]}));
    val_bake(json!({"cache_dir": cache, "output_dir": maps, "frame": 1, "format": "jpg"}));
    val_bake(json!({"cache_dir": cache, "output_dir": maps, "frame": 1, "width": 0}));
    val_bake(json!({"cache_dir": cache, "output_dir": maps, "frame": 1, "height": 0}));
    val_bake(json!({"cache_dir": cache, "frame": 1}));
    val_bake(json!({"output_dir": maps, "frame": 1}));
    val_bake(json!({"cache_dir": cache, "output_dir": maps}));
    val_bake(json!({"cache_dir": cache, "output_dir": maps, "frame": 1, "bogus": 1}));
    val_bake(json!({"cache_dir": cache, "output_dir": maps, "frame": 1, "normal_space": "object"}));
    assert!(!sb.path("maps_val").exists(), "{prop}: no map files on validation failure");
}

/// P-BB-17-2: `bake.snow` validation runs before any cache read, covering the
/// full parameter matrix (maps, format, dimensions, margin, regions, names)
/// on both an empty and a populated cache.
#[test]
fn p_bb_17_2_bake_snow_validation_order_and_region_error() {
    let sb = Sandbox::new("t17-snow-val").unwrap();
    let prop = "P-BB-17-2";
    let empty = work_str(&sb, "empty_cache");
    let cache_dir = sb.path("val_cache");
    write_frame_bytes(&cache_dir, 1, &encode_bsnow002_inline(&sample_frame(1)));
    let cache = cache_dir.to_string_lossy().into_owned();
    let maps = work_str(&sb, "maps_val");

    let check_invalid = |params: Value| {
        let out = sb.ba_json("s", "bake.snow", &params).expect("spawn bake.snow");
        out.assert_exit(prop, 2);
        assert_eq!(
            out.err_code().as_deref(),
            Some("VALIDATION_ERROR"),
            "{prop}: expected VALIDATION_ERROR for {params}\n{}",
            out.summary()
        );
        let env = out
            .err_json()
            .unwrap_or_else(|e| panic!("{prop}: error envelope for {params}: {e}\n{}", out.summary()));
        let hint = env["error"]["fix_hint"].as_str().unwrap_or("");
        assert!(
            !hint.trim().is_empty(),
            "{prop}: validation error needs a non-empty fix_hint for {params}: {env}"
        );
        out.assert_no_legacy_error_codes(prop);
        assert_no_legacy_ba_code(prop, &out.summary());
        assert!(
            !sb.path("maps_val").exists(),
            "{prop}: rejected request created map files: {params}"
        );
    };

    let cases = [
        json!({"maps": []}),
        json!({"maps": ["height", "height"]}),
        json!({"maps": ["gloss"]}),
        json!({"maps": [123]}),
        json!({"format": "jpg"}),
        json!({"normal_space": "object"}),
        json!({"resolution": 0}),
        json!({"resolution": 0, "width": 16, "height": 16}),
        json!({"width": 0}),
        json!({"height": 0}),
        json!({"margin_px": -1}),
        json!({"margin_px": 5_000_000_000u64}),
        json!({"region_min": [0.0, 0.0, 0.0]}),
        json!({"region_max": [1.0, 1.0, 1.0]}),
        json!({"region_min": [0.0, 0.0], "region_max": [1.0, 1.0, 1.0]}),
        json!({"region_min": [0.0, 0.0, 0.0], "region_max": [1.0, 1.0, 1.0, 1.0]}),
        json!({"region_min": [0.0, 0.0, 0.0], "region_max": [1e300, 1.0, 1.0]}),
        json!({"region_min": [1.0, 0.0, 0.0], "region_max": [1.0, 1.0, 1.0]}),
        json!({"region_min": [2.0, 0.0, 0.0], "region_max": [1.0, 1.0, 1.0]}),
        json!({"region_min": [0.0, 1.0, 0.0], "region_max": [1.0, 1.0, 1.0]}),
        json!({"region_min": [0.0, 2.0, 0.0], "region_max": [1.0, 1.0, 1.0]}),
        json!({"region_min": [0.0, 0.0, 1.0], "region_max": [1.0, 1.0, 0.0]}),
        json!({"target": "   "}),
        json!({"uv_map": ""}),
    ];
    for cache_dir in [&empty, &cache] {
        for extra in &cases {
            let mut params = json!({
                "cache_dir": cache_dir,
                "output_dir": maps,
                "frame": 1,
            });
            let obj = params.as_object_mut().expect("params object");
            for (k, v) in extra.as_object().expect("case object") {
                obj.insert(k.clone(), v.clone());
            }
            check_invalid(params);
        }
    }

    // Valid params against an empty cache reach the cache read and report NOT_FOUND.
    let empty_valid_maps = work_str(&sb, "maps_empty_valid");
    let missing = sb
        .ba_json(
            "s",
            "bake.snow",
            &json!({
                "cache_dir": empty,
                "output_dir": empty_valid_maps,
                "frame": 1,
                "maps": ["height"],
            }),
        )
        .expect("spawn bake.snow");
    missing.assert_exit(prop, 3);
    assert_eq!(
        missing.err_code().as_deref(),
        Some("NOT_FOUND"),
        "{prop}: valid request on empty cache should report NOT_FOUND\n{}",
        missing.summary()
    );
    assert_no_legacy_ba_code(prop, &missing.summary());
    assert!(
        !sb.path("maps_empty_valid").exists(),
        "{prop}: no map files when cache lookup fails"
    );

    // A flat-Z region (max.z == min.z) is valid and bakes a height map.
    let flat_maps = work_str(&sb, "maps_flat");
    let flat = sb
        .ba_json(
            "s",
            "bake.snow",
            &json!({
                "cache_dir": cache,
                "output_dir": flat_maps,
                "frame": 1,
                "maps": ["height"],
                "resolution": 8,
                "region_min": [-2.0, -2.0, 0.0],
                "region_max": [2.0, 2.0, 0.0],
            }),
        )
        .expect("spawn bake.snow");
    cmd_ok(&flat, prop);
    let height_path = sb.path("maps_flat/height.exr");
    assert!(
        height_path.is_file() && fs::metadata(&height_path).is_ok_and(|m| m.len() > 0),
        "{prop}: flat-Z region should bake a non-empty height.exr at {}",
        height_path.display()
    );
}

/// P-BB-17-2: generated invalid region bounds are rejected before any cache read.
#[test]
fn p_bb_17_2_bake_snow_region_validation_property() {
    let sb = Sandbox::new("t17-snow-region-prop").unwrap();
    let prop = "P-BB-17-2-region";
    let empty = work_str(&sb, "empty_cache");
    let cache_dir = sb.path("val_cache");
    write_frame_bytes(&cache_dir, 1, &encode_bsnow002_inline(&sample_frame(1)));
    let cache = cache_dir.to_string_lossy().into_owned();
    let maps = work_str(&sb, "maps_val");
    bb_property(
        prop,
        12,
        gens::tuple((
            gens::u8_range(0..=5),
            gens::f32_range(-8.0..=8.0),
            gens::f32_range(-8.0..=8.0),
            gens::f32_range(-8.0..=8.0),
            gens::f32_range(0.01..=2.0),
            gens::bool(),
        )),
        |_cx, (kind, x_raw, y_raw, z_raw, delta_raw, populated)| {
            let r2 = |v: f32| (f64::from(v) * 100.0).round() / 100.0;
            let x = r2(x_raw);
            let y = r2(y_raw);
            let z = r2(z_raw);
            let d = r2(delta_raw).max(0.01);
            let mut params = json!({
                "cache_dir": if populated { cache.as_str() } else { empty.as_str() },
                "output_dir": maps,
                "frame": 1,
                "maps": ["height"],
            });
            let region = match kind {
                0 => json!({"region_min": [x, y, z]}),
                1 => json!({"region_max": [x + d, y + d, z + d]}),
                2 => json!({"region_min": [x, y, z], "region_max": [x, y + d, z + d]}),
                3 => json!({"region_min": [x, y, z], "region_max": [x + d, y, z + d]}),
                4 => json!({"region_min": [x, y, z], "region_max": [x + d, y + d, z - d]}),
                _ => json!({"region_min": [x, y], "region_max": [x + d, y + d, z + d]}),
            };
            let obj = params.as_object_mut().expect("params object");
            for (key, value) in region.as_object().expect("region object") {
                obj.insert(key.clone(), value.clone());
            }
            let out = sb.ba_json("s", "bake.snow", &params).expect("spawn bake.snow");
            prop_assert_eq!(
                out.code,
                Some(2),
                "{prop}: kind={kind} params={params}\n{}",
                out.summary()
            );
            prop_assert_eq!(
                out.err_code().as_deref(),
                Some("VALIDATION_ERROR"),
                "{prop}: kind={kind} params={params}\n{}",
                out.summary()
            );
            let env = out.err_json().unwrap_or_else(|e| panic!("{prop}: error envelope: {e}"));
            let hint = env["error"]["fix_hint"].as_str().unwrap_or("");
            prop_assert!(!hint.trim().is_empty(), "{prop}: empty fix_hint for {params}");
            assert_no_legacy_ba_code(prop, &out.summary());
            prop_assert!(
                !sb.path("maps_val").exists(),
                "{prop}: rejected region created map files: {params}"
            );
        },
    )
    .check();
}

/// P-BB-17-2: generated snow.solve params validate before GPU work and valid ones refuse GPU-off.
#[test]
fn p_bb_17_2_snow_solve_validation_property() {
    let sb = Sandbox::new("t17-snow-prop").unwrap();
    let prop = "P-BB-17-2";
    write_scene_script(&sb, "s", GROUND_SCRIPT, prop);
    bb_property(
        prop,
        10,
        gens::tuple((
            gens::bool(),
            gens::f32_range(-0.05..=0.08),
            gens::f32_range(-0.02..=0.08),
            gens::i32_range(-1..=3),
            gens::u32_range(0..=5),
        )),
        |_cx, (has_receiver, cell_raw, depth_raw, frames, material_idx)| {
            let r4 = |v: f32| (f64::from(v) * 10_000.0).round() / 10_000.0;
            let cell = r4(cell_raw);
            let depth = r4(depth_raw);
            let materials = ["powder", "packed", "slush", "crust", "lava", "ice"];
            let material = materials[(material_idx % 6) as usize];
            let valid = has_receiver
                && cell > 0.0
                && depth > 0.0
                && frames >= 1
                && material_idx < 4;
            let receivers = if has_receiver {
                json!(["Ground"])
            } else {
                json!([])
            };
            let out_dir = work_str(&sb, "prop_out");
            let params = json!({
                "output_dir": out_dir,
                "receivers": receivers,
                "cell": cell,
                "depth_m": depth,
                "frames": frames,
                "frame_start": 0,
                "material": material,
            });
            let out = sb.ba_json("s", "snow.solve", &params).expect("spawn snow.solve");
            if valid {
                out.assert_exit(prop, 5);
                assert_eq!(
                    out.err_code().as_deref(),
                    Some("INVALID_STATE"),
                    "{prop}: valid params should fail GPU-off with INVALID_STATE: {params}\n{}",
                    out.summary()
                );
                prop_assert!(
                    cmd_err_message(&out).contains("GPU"),
                    "{prop}: GPU-off error message must name GPU: {}",
                    out.summary()
                );
            } else {
                out.assert_exit(prop, 2);
                assert_eq!(
                    out.err_code().as_deref(),
                    Some("VALIDATION_ERROR"),
                    "{prop}: invalid params must be VALIDATION_ERROR: {params}\n{}",
                    out.summary()
                );
            }
            prop_assert_eq!(snow_files_in(&sb.path("prop_out")), 0, "{prop}: files written");
        },
    )
    .check();
}

/// P-BB-17-2: invalid Blood s.snow configs fail cleanly at registration.
#[test]
fn p_bb_17_2_blood_snow_validation_failures() {
    let sb = Sandbox::new("t17-blood-val").unwrap();
    let prop = "P-BB-17-2";
    let bad_cell = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let ground = s.box("Ground", 0.8, 0.8, 0.1)?.at(0.0, 0.0, -0.05)?
    let _ = s.snow(baku.Snow {
        cell: 0.0,
        min: [-0.5, -0.5, -0.1],
        max: [0.5, 0.5, 0.4],
        last_frame: 1u32,
        solids: [baku.SnowSolid.plane_z(0.0)],
        covers: [baku.SnowCover.on([ground], 0.05)],
    })?
    s.lint()?
}
"#;
    let out = sb.run_blood("s", bad_cell, &[]).unwrap();
    out.assert_err(prop);
    assert_eq!(out.err_code().as_deref(), Some("SCRIPT_ERROR"), "{prop}\n{}", out.summary());
    let err_text = format!("{} {}", out.stderr, out.stdout).to_lowercase();
    assert!(err_text.contains("cell"), "{prop}: expected cell error, got: {}", out.summary());

    let bad_material = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let ground = s.box("Ground", 0.8, 0.8, 0.1)?.at(0.0, 0.0, -0.05)?
    let m = baku.SnowMaterial { density: -1.0 }
    let _ = s.snow(baku.Snow {
        materials: [m],
        cell: 0.05,
        min: [-0.5, -0.5, -0.1],
        max: [0.5, 0.5, 0.4],
        last_frame: 1u32,
        solids: [baku.SnowSolid.plane_z(0.0)],
        covers: [baku.SnowCover.on([ground], 0.05)],
    })?
    s.lint()?
}
"#;
    let out = sb.run_blood("s", bad_material, &[]).unwrap();
    out.assert_err(prop);
    assert_eq!(out.err_code().as_deref(), Some("SCRIPT_ERROR"), "{prop}\n{}", out.summary());
    assert!(
        format!("{} {}", out.stderr, out.stdout)
            .to_lowercase()
            .contains("density"),
        "{prop}: expected density error, got: {}",
        out.summary()
    );

    // Invalid collider grip is rejected at snow registration before any GPU work.
    let bad_grip = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let ground = s.box("Ground", 0.8, 0.8, 0.1)?.at(0.0, 0.0, -0.05)?
    let _ = s.snow(baku.Snow {
        materials: [baku.snow_packed()],
        cell: 0.05,
        min: [-0.5, -0.5, -0.1],
        max: [0.5, 0.5, 0.4],
        last_frame: 1u32,
        solids: [baku.SnowSolid.plane_z(0.0).with_grip(-1.0, 30.0)],
        covers: [baku.SnowCover.on([ground], 0.05)],
        couple_liquid: false,
    })?
    s.lint()?
}
"#;
    let out = sb.run_blood("s", bad_grip, &[]).unwrap();
    out.assert_err(prop);
    assert_eq!(out.err_code().as_deref(), Some("SCRIPT_ERROR"), "{prop}\n{}", out.summary());
    assert!(
        format!("{} {}", out.stderr, out.stdout)
            .to_lowercase()
            .contains("friction"),
        "{prop}: expected collider friction error, got: {}",
        out.summary()
    );
}

// ---------------------------------------------------------------------------
// P-BB-17-4 — BSNOW002 fixture load/import/dedup/corruption (GPU-free)
// ---------------------------------------------------------------------------

fn write_frame_bytes(dir: &Path, frame: u32, bytes: &[u8]) -> PathBuf {
    fs::create_dir_all(dir).unwrap();
    let path = dir.join(format!("snow_{frame:06}.bsnow"));
    fs::write(&path, bytes).unwrap();
    path
}

/// P-BB-17-4: synthetic BSNOW002 load_sequence_frame/import_sequence with attributes, collisions and non-mesh targets.
#[test]
fn p_bb_17_4_bsnow002_load_and_import_fixture() {
    let sb = Sandbox::new("t17-bsnow-load").unwrap();
    let prop = "P-BB-17-4";
    let cache = sb.path("cache");
    let cache_s = cache.to_string_lossy().into_owned();
    let f1 = sample_frame(1);
    let bytes = encode_bsnow002_inline(&f1);
    write_frame_bytes(&cache, 1, &bytes);
    // Verify our own fixture round-trips through the independent decoder.
    let decoded = decode_bsnow_in_dir(&cache, 1);
    assert_eq!(decoded.frame, 1, "{prop}");
    assert_eq!(decoded.positions.len(), 4, "{prop}");
    assert_eq!(decoded.indices, vec![0, 1, 2, 0, 2, 3], "{prop}");
    assert_eq!(decoded.air_count, 1, "{prop}");
    assert_eq!(decoded.stain.len(), 4, "{prop}");
    assert_eq!(decoded.glaze.len(), 4, "{prop}");
    assert_eq!(decoded.contacts.len(), 1, "{prop}");
    assert_eq!(decoded.contacts[0].1.len(), 2, "{prop}");
    assert_eq!(decoded.cling_count, 1, "{prop}");
    assert_eq!(decoded.flags & 31, 31, "{prop}: packed+stain+glaze+contacts+cling flags");

    let out = sb
        .ba_json(
            "s",
            "snow.solve",
            &json!({"action": "load_sequence_frame", "output_dir": cache_s, "frame": 1, "object": "SnowLoaded"}),
        )
        .unwrap();
    let res = cmd_ok(&out, prop);
    assert_eq!(res["object"], json!("SnowLoaded"), "{prop}");
    assert_eq!(res["frame"], json!(1), "{prop}");
    assert_eq!(res["vertices"], json!(4), "{prop}");
    assert_eq!(res["triangles"], json!(2), "{prop}");
    assert_eq!(res["uploads"], json!(1), "{prop}");
    assert_eq!(res["material"], json!("BA Snow"), "{prop}");
    assert_eq!(
        res["attributes"],
        json!(["snow_state", "snow_stain", "snow_glaze", "custom_normal"]),
        "{prop}: attributes"
    );
    let bounds = res["bounds"].as_array().expect("bounds");
    assert_eq!(bounds.len(), 2, "{prop}");
    let bmin = bounds[0].as_array().unwrap();
    let bmax = bounds[1].as_array().unwrap();
    approx(bmin[0].as_f64().unwrap() as f32, -1.0, 1e-4, "P-BB-17-4 min x");
    approx(bmin[1].as_f64().unwrap() as f32, -1.0, 1e-4, "P-BB-17-4 min y");
    approx(bmin[2].as_f64().unwrap() as f32, 0.25, 1e-4, "P-BB-17-4 min z");
    approx(bmax[0].as_f64().unwrap() as f32, 1.0, 1e-4, "P-BB-17-4 max x");
    approx(bmax[1].as_f64().unwrap() as f32, 1.0, 1e-4, "P-BB-17-4 max y");
    approx(bmax[2].as_f64().unwrap() as f32, 0.25, 1e-4, "P-BB-17-4 max z");

    // Object inspect reports the uploaded mesh and managed material.
    let detail = cmd_ok(
        &sb.ba_json("s", "scene.object_inspect", &json!({"name": "SnowLoaded"})).unwrap(),
        prop,
    );
    assert_eq!(detail["name"], json!("SnowLoaded"), "{prop}");
    assert_eq!(detail["mesh"]["vertices"], json!(4), "{prop}");
    assert_eq!(detail["mesh"]["polygons"], json!(2), "{prop}");
    assert_eq!(detail["materials"], json!(["BA Snow"]), "{prop}");

    // Repeated load replaces the same mesh object cleanly.
    let out = sb
        .ba_json(
            "s",
            "snow.solve",
            &json!({"action": "load_sequence_frame", "output_dir": cache_s, "frame": 1, "object": "SnowLoaded"}),
        )
        .unwrap();
    let res2 = cmd_ok(&out, prop);
    assert_eq!(res2["vertices"], json!(4), "{prop}");

    // Loading into a non-mesh object fails with INVALID_STATE.
    let cam_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.0).look_at(0.0, 0.0, 0.0) })?
}
"#;
    write_scene_script(&sb, "cam", cam_script, prop);
    let cams = cmd_ok(
        &sb.ba_json("cam", "scene.inspect", &json!({"type_filter": "CAMERA", "limit": 5})).unwrap(),
        prop,
    );
    let cam_name = cams["objects"][0]["name"]
        .as_str()
        .expect("camera object row")
        .to_owned();
    let out = sb
        .ba_json(
            "cam",
            "snow.solve",
            &json!({"action": "load_sequence_frame", "output_dir": cache_s, "frame": 1, "object": cam_name}),
        )
        .unwrap();
    out.assert_exit(prop, 5);
    assert_eq!(out.err_code().as_deref(), Some("INVALID_STATE"), "{prop}\n{}", out.summary());

    // Build a two-frame dedup cache sharing chunks; import publishes keyed objects.
    let dedup = sb.path("dedup");
    let dedup_s = dedup.to_string_lossy().into_owned();
    let frame1 = sample_frame(1);
    let mut frame2 = sample_frame(2);
    frame2.mesh.positions[0][2] = 0.25;
    let d1 = encode_bsnow002_dedup(&frame1, &dedup);
    let d2 = encode_bsnow002_dedup(&frame2, &dedup);
    write_frame_bytes(&dedup, 1, &d1);
    write_frame_bytes(&dedup, 2, &d2);
    assert_eq!(count_bchk(&dedup), 2, "{prop}: identical payloads share .bchk chunks");

    let out = sb
        .ba_json(
            "s",
            "snow.solve",
            &json!({"action": "import_sequence", "output_dir": dedup_s, "output_object": "Take"}),
        )
        .unwrap();
    let res = cmd_ok(&out, prop);
    assert_eq!(res["collection"], json!("Take"), "{prop}");
    assert_eq!(res["uploads"], json!(2), "{prop}");
    assert_eq!(res["frames"], json!(2), "{prop}");
    assert_eq!(res["frame_start"], json!(1), "{prop}");
    assert_eq!(res["frame_end"], json!(2), "{prop}");
    assert_eq!(res["objects"], json!(["Take.0001", "Take.0002"]), "{prop}");
    assert_eq!(res["material"], json!("BA Snow"), "{prop}");

    let meshes = cmd_ok(
        &sb.ba_json("s", "scene.inspect", &json!({"type_filter": "MESH", "limit": 20})).unwrap(),
        prop,
    );
    let names: Vec<String> = meshes["objects"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|o| o["name"].as_str().map(str::to_owned))
        .collect();
    assert!(names.contains(&"Take.0001".to_owned()), "{prop}: {names:?}");
    assert!(names.contains(&"Take.0002".to_owned()), "{prop}: {names:?}");
    let overview = cmd_ok(&sb.ba_json("s", "scene.inspect", &json!({})).unwrap(), prop);
    let snow_mat = overview["materials"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == json!("BA Snow"))
        .expect("BA Snow material");
    assert!(snow_mat["slots"].as_u64().unwrap_or(0) >= 2, "{prop}: {overview}");

    // Loading a missing frame reports NotFound and creates no object.
    let out = sb
        .ba_json(
            "s",
            "snow.solve",
            &json!({"action": "load_sequence_frame", "output_dir": cache_s, "frame": 99, "object": "MissingSnow"}),
        )
        .unwrap();
    out.assert_exit(prop, 3);
    assert_eq!(out.err_code().as_deref(), Some("NOT_FOUND"), "{prop}\n{}", out.summary());
    let meshes = cmd_ok(
        &sb.ba_json("s", "scene.inspect", &json!({"type_filter": "MESH", "limit": 50})).unwrap(),
        prop,
    );
    assert!(
        !meshes.to_string().contains("MissingSnow"),
        "{prop}: missing frame must not create an object"
    );

    // Import collision: a pre-existing unowned object with a target name fails
    // with INVALID_STATE and leaves the pre-existing object untouched.
    let collide_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Clash.0001", 0.2, 0.2, 0.2)?
    s.lint()?
}
"#;
    write_scene_script(&sb, "clash", collide_script, prop);
    let out = sb
        .ba_json(
            "clash",
            "snow.solve",
            &json!({"action": "import_sequence", "output_dir": dedup_s, "output_object": "Clash"}),
        )
        .unwrap();
    out.assert_exit(prop, 5);
    assert_eq!(out.err_code().as_deref(), Some("INVALID_STATE"), "{prop}\n{}", out.summary());
    let meshes = cmd_ok(
        &sb.ba_json("clash", "scene.inspect", &json!({"type_filter": "MESH", "limit": 20})).unwrap(),
        prop,
    );
    let names: Vec<String> = meshes["objects"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|o| o["name"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(names, vec!["Clash.0001".to_owned()], "{prop}: failed import rolled back: {names:?}");
}

/// P-BB-17-4: BSNOW002 dedup .bchk chunks, legacy BSNOW001 rejection and truncated/corrupt frame matrix.
#[test]
fn p_bb_17_4_bsnow002_dedup_chunks_and_corruption_matrix() {
    let sb = Sandbox::new("t17-bsnow-corrupt").unwrap();
    let prop = "P-BB-17-4";
    let dir = sb.path("fx");
    let dir_s = dir.to_string_lossy().into_owned();
    let base = sample_frame(1);

    let load_err = |params: Value, expected_code: &str, expected_exit: i32, what: &str| {
        let out = sb.ba_json("s", "snow.solve", &params).expect("spawn load");
        out.assert_no_panic(prop);
        assert!(!out.success(), "{prop}: {what} unexpectedly succeeded\n{}", out.summary());
        assert_eq!(out.code, Some(expected_exit), "{prop}: {what} exit\n{}", out.summary());
        assert_eq!(
            out.err_code().as_deref(),
            Some(expected_code),
            "{prop}: {what} code\n{}",
            out.summary()
        );
        assert!(!cmd_err_message(&out).trim().is_empty(), "{prop}: {what} message");
    };
    let load_bad = |bytes: Vec<u8>, what: &str| {
        write_frame_bytes(&dir, 1, &bytes);
        load_err(
            json!({"action": "load_sequence_frame", "output_dir": dir_s, "frame": 1, "object": "BadSnow"}),
            "INTERNAL_ERROR",
            1,
            what,
        );
    };

    // Legacy BSNOW001 external files are rejected by design.
    let v1 = encode_bsnow001(&base);
    assert_eq!(v1.get(..8), Some(&b"BSNOW001"[..]));
    load_bad(v1.clone(), "legacy BSNOW001 external file");

    // Valid BSNOW002 baseline for mutations.
    let valid = encode_bsnow002_inline(&base);
    write_frame_bytes(&dir, 1, &valid);
    let out = sb
        .ba_json(
            "s",
            "snow.solve",
            &json!({"action": "load_sequence_frame", "output_dir": dir_s, "frame": 1, "object": "GoodSnow"}),
        )
        .unwrap();
    cmd_ok(&out, prop);

    // Header/format corruptions.
    let _mutate = |off: usize, val: u8| {
        let mut b = valid.clone();
        b[off] = val;
        b
    };
    load_bad(valid[..16].to_vec(), "truncated below v2 header");
    load_bad(valid[..40].to_vec(), "truncated inside embedded header");
    load_bad(valid[..160].to_vec(), "header without chunk payload");
    load_bad(valid[..valid.len() - 1].to_vec(), "truncated chunk payload");
    let mut bad_magic = valid.clone();
    bad_magic[7] = b'3';
    load_bad(bad_magic, "outer magic typo");
    let mut bad_version = valid.clone();
    bad_version[8..12].copy_from_slice(&1u32.to_le_bytes());
    load_bad(bad_version, "outer version 1");
    let mut unknown_flags = valid.clone();
    unknown_flags[12..16].copy_from_slice(&2u32.to_le_bytes());
    load_bad(unknown_flags, "unknown v2 flags");
    let mut raw_mismatch = valid.clone();
    let bad_len = (valid.len() as u64 - 1).to_le_bytes();
    raw_mismatch[24..32].copy_from_slice(&bad_len);
    load_bad(raw_mismatch, "raw_len mismatch");
    let mut frame_mismatch = valid.clone();
    frame_mismatch[16..20].copy_from_slice(&2u32.to_le_bytes());
    load_bad(frame_mismatch, "outer/inner frame mismatch");
    let mut v2_chunk_count = valid.clone();
    v2_chunk_count[20..24].copy_from_slice(&2u32.to_le_bytes());
    load_bad(v2_chunk_count, "v2 chunk count mismatch");
    // Header section offset / bounds / flags mutations inside embedded v1 header
    // (starts at byte 32).
    let mut bad_offset = valid.clone();
    bad_offset[32 + 64..32 + 72].copy_from_slice(&999u64.to_le_bytes());
    load_bad(bad_offset, "section offset mismatch");
    let mut bad_bounds = valid.clone();
    bad_bounds[32 + 40..32 + 44].copy_from_slice(&2.0f32.to_le_bytes());
    bad_bounds[32 + 52..32 + 56].copy_from_slice(&(-2.0f32).to_le_bytes());
    load_bad(bad_bounds, "inverted bounds");
    let mut bad_v1_flag = valid.clone();
    bad_v1_flag[32 + 12..32 + 16].copy_from_slice(&32u32.to_le_bytes());
    load_bad(bad_v1_flag, "unknown v1 flag bit");
    let mut bad_v1_ver = valid.clone();
    bad_v1_ver[32 + 8..32 + 12].copy_from_slice(&9u32.to_le_bytes());
    load_bad(bad_v1_ver, "unknown v1 version");
    let mut checksum_flip = valid.clone();
    checksum_flip[32 + 112] ^= 0x01;
    load_bad(checksum_flip, "v1 checksum bit flip");
    let mut payload_flip = valid.clone();
    let last = payload_flip.len() - 1;
    payload_flip[last] ^= 0x01;
    load_bad(payload_flip, "payload bit flip");

    // Inline chunk header corruptions.
    let payload_len = (valid.len() - 160 - 12) as u32;
    let mut raw_len_field = valid.clone();
    raw_len_field[160..164].copy_from_slice(&(payload_len + 1).to_le_bytes());
    load_bad(raw_len_field, "inline raw chunk length mismatch");
    let mut stored_len_field = valid.clone();
    stored_len_field[164..168].copy_from_slice(&(payload_len - 1).to_le_bytes());
    load_bad(stored_len_field, "inline stored length mismatch");
    let mut bad_codec = valid.clone();
    bad_codec[168..172].copy_from_slice(&5u32.to_le_bytes());
    load_bad(bad_codec, "unknown inline codec");

    // Padding corruption in a 1-vertex fixture (creates an alignment gap).
    let small = FixFrame {
        frame: 1,
        mesh: FixMesh {
            positions: vec![[0.0, 0.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]],
            indices: Vec::new(),
            surface: vec![[0.0; 4]],
            velocities: vec![[0.0; 3]],
            stain: Vec::new(),
            glaze: Vec::new(),
        },
        air: Vec::new(),
        contacts: Vec::new(),
        cling: Vec::new(),
        force_raw_indices: false,
    };
    let mut bad_pad = encode_bsnow002_inline(&small);
    // Outer header 32 + v1 header 128 + inline chunk record 12 = 172; the
    // v1 gap is bytes 158..160 of the payload (1 vertex: 24 + 6 = 30 bytes).
    let pad_off = 172 + (158 - 128);
    bad_pad[pad_off] = 0x00;
    let digest = blake3::hash(&bad_pad[172..]);
    bad_pad[32 + 112..32 + 128].copy_from_slice(&digest.as_bytes()[..16]);
    load_bad(bad_pad, "invalid section padding");
    // Packed flag with zero indices (header checksum covers only the payload).
    let mut packed_empty = encode_bsnow002_inline(&small);
    packed_empty[32 + 12..32 + 16].copy_from_slice(&1u32.to_le_bytes());
    load_bad(packed_empty, "packed flag with zero indices");

    // Dedup cache: shared chunks, missing/corrupt .bchk, corrupt zstd blob.
    let dedup = sb.path("dedup_bad");
    let dedup_s = dedup.to_string_lossy().into_owned();
    let d1 = encode_bsnow002_dedup(&base, &dedup);
    write_frame_bytes(&dedup, 1, &d1);
    assert_eq!(count_bchk(&dedup), 2, "{prop}");
    let chunk_dir = dedup.join("chunks");
    let chunk_paths: Vec<PathBuf> = fs::read_dir(&chunk_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .collect();
    assert_eq!(chunk_paths.len(), 2, "{prop}");
    let chunk_path = chunk_paths[0].clone();
    let good_blob = fs::read(&chunk_path).unwrap();

    fs::remove_file(&chunk_path).unwrap();
    load_err(
        json!({"action": "load_sequence_frame", "output_dir": dedup_s, "frame": 1, "object": "BadSnow"}),
        "NOT_FOUND",
        3,
        "missing chunk file",
    );
    fs::write(&chunk_path, b"").unwrap();
    load_err(
        json!({"action": "load_sequence_frame", "output_dir": dedup_s, "frame": 1, "object": "BadSnow"}),
        "INTERNAL_ERROR",
        1,
        "empty chunk blob",
    );
    let mut garbage_zstd = vec![1u8];
    garbage_zstd.extend_from_slice(b"not a zstd frame");
    fs::write(&chunk_path, &garbage_zstd).unwrap();
    load_err(
        json!({"action": "load_sequence_frame", "output_dir": dedup_s, "frame": 1, "object": "BadSnow"}),
        "INTERNAL_ERROR",
        1,
        "corrupt zstd chunk",
    );
    let mut bad_codec_blob = good_blob.clone();
    bad_codec_blob[0] = 9;
    fs::write(&chunk_path, &bad_codec_blob).unwrap();
    load_err(
        json!({"action": "load_sequence_frame", "output_dir": dedup_s, "frame": 1, "object": "BadSnow"}),
        "INTERNAL_ERROR",
        1,
        "unknown chunk codec",
    );
    let mut flipped_blob = good_blob.clone();
    let last = flipped_blob.len() - 1;
    flipped_blob[last] ^= 0x40;
    fs::write(&chunk_path, &flipped_blob).unwrap();
    load_err(
        json!({"action": "load_sequence_frame", "output_dir": dedup_s, "frame": 1, "object": "BadSnow"}),
        "INTERNAL_ERROR",
        1,
        "bit-flipped chunk payload",
    );
    // Restoring the valid chunk lets the frame load again (no sticky corruption).
    fs::write(&chunk_path, &good_blob).unwrap();
    let out = sb
        .ba_json(
            "s",
            "snow.solve",
            &json!({"action": "load_sequence_frame", "output_dir": dedup_s, "frame": 1, "object": "RecoveredSnow"}),
        )
        .unwrap();
    let res = cmd_ok(&out, prop);
    assert_eq!(res["vertices"], json!(4), "{prop}");
    // No failed load created a "BadSnow" object.
    let meshes = cmd_ok(
        &sb.ba_json("s", "scene.inspect", &json!({"type_filter": "MESH", "limit": 50})).unwrap(),
        prop,
    );
    assert!(!meshes.to_string().contains("BadSnow"), "{prop}");
}

// ---------------------------------------------------------------------------
// P-BB-17-3 — bake.snow CPU maps from crafted BSNOW002 frames (GPU-free)
// ---------------------------------------------------------------------------

fn write_pair(dir: &Path, current: &FixMesh, initial: &FixMesh) {
    let f0 = FixFrame {
        frame: 0,
        mesh: initial.clone(),
        air: Vec::new(),
        contacts: Vec::new(),
        cling: Vec::new(),
        force_raw_indices: false,
    };
    let f1 = FixFrame {
        frame: 1,
        mesh: current.clone(),
        air: Vec::new(),
        contacts: Vec::new(),
        cling: Vec::new(),
        force_raw_indices: false,
    };
    write_frame_bytes(dir, 0, &encode_bsnow002_inline(&f0));
    write_frame_bytes(dir, 1, &encode_bsnow002_inline(&f1));
}

/// P-BB-17-3: bake.snow EXR oracle across all maps, PNG8/16 decoding and margin dilation.
#[test]
fn p_bb_17_3_bake_snow_maps_exr_oracle_and_png_formats() {
    let sb = Sandbox::new("t17-bake-maps").unwrap();
    let prop = "P-BB-17-3";
    let cache = sb.path("cache");
    let cache_s = cache.to_string_lossy().into_owned();
    let current = grid_mesh(
        0.8,
        true,
        [0.25, 0.5, 0.8, 0.9],
        Some([0.8, 0.2, 0.1, 0.6]),
        Some(0.4),
    );
    let initial = grid_mesh(1.0, false, [0.0; 4], None, None);
    write_pair(&cache, &current, &initial);
    let oracle = bake_oracle(
        &current,
        Some(&initial),
        8,
        8,
        [-1.0, -1.0, 0.0],
        [1.0, 1.0, 2.0],
        0,
    );
    assert_eq!(oracle.covered, 64, "{prop}: oracle coverage");

    let out_dir = sb.path("maps_exr");
    let out = sb
        .ba_json(
            "s",
            "bake.snow",
            &json!({
                "cache_dir": cache_s,
                "output_dir": out_dir.to_string_lossy(),
                "frame": 1,
                "initial_frame": 0,
                "maps": ["height", "normal", "delta", "stain", "soak"],
                "format": "exr32",
                "width": 8,
                "height": 8,
                "normal_space": "world",
                "region_min": [-1.0, -1.0, 0.0],
                "region_max": [1.0, 1.0, 2.0],
                "margin_px": 0,
            }),
        )
        .unwrap();
    let res = cmd_ok(&out, prop);
    assert_eq!(res["width"], json!(8), "{prop}");
    assert_eq!(res["height"], json!(8), "{prop}");
    assert_eq!(res["covered"], json!(64), "{prop}");
    approx(
        res["height_min"].as_f64().unwrap() as f32,
        oracle.height_min,
        0.002,
        "P-BB-17-3 height_min",
    );
    approx(
        res["height_max"].as_f64().unwrap() as f32,
        oracle.height_max,
        0.002,
        "P-BB-17-3 height_max",
    );
    approx(
        res["delta_max_abs"].as_f64().unwrap() as f32,
        oracle.delta_max_abs,
        0.002,
        "P-BB-17-3 delta_max_abs",
    );
    approx(
        res["melt_max"].as_f64().unwrap() as f32,
        oracle.melt_max,
        0.004,
        "P-BB-17-3 melt_max",
    );
    let paths = res["paths"].as_array().unwrap();
    assert_eq!(paths.len(), 5, "{prop}");
    let map_names = ["height", "normal", "delta", "stain", "soak"];
    for (i, name) in map_names.iter().enumerate() {
        let path = out_dir.join(format!("{name}.exr"));
        let returned = Path::new(paths[i].as_str().unwrap());
        let want_name = format!("{name}.exr");
        assert_eq!(
            returned.file_name().and_then(|n| n.to_str()),
            Some(want_name.as_str()),
            "{prop}: paths order"
        );
        assert!(path.is_file(), "{prop}: missing {}", path.display());
    }
    let (w, h, y_planes) = exr_planes(&out_dir.join("height.exr"), &["Y"]);
    assert_eq!((w, h), (8, 8), "{prop}");
    for idx in 0..64 {
        approx(y_planes[0][idx], oracle.height_m[idx], 0.004, "P-BB-17-3 height EXR");
    }
    let (_, _, n_planes) = exr_planes(&out_dir.join("normal.exr"), &["R", "G", "B", "A"]);
    for idx in 0..64 {
        for ch in 0..3 {
            approx(
                n_planes[ch][idx],
                oracle.normal[idx][ch],
                0.005,
                "P-BB-17-3 normal EXR",
            );
        }
        approx(n_planes[3][idx], 1.0, 1e-5, "P-BB-17-3 normal alpha");
    }
    let (_, _, d_planes) = exr_planes(&out_dir.join("delta.exr"), &["R", "G", "B", "A"]);
    for idx in 0..64 {
        for ch in 0..4 {
            approx(
                d_planes[ch][idx],
                oracle.delta[idx][ch],
                0.005,
                "P-BB-17-3 delta EXR",
            );
        }
    }
    let (_, _, s_planes) = exr_planes(&out_dir.join("stain.exr"), &["R", "G", "B", "A"]);
    let (_, _, k_planes) = exr_planes(&out_dir.join("soak.exr"), &["R", "G", "B", "A"]);
    for idx in 0..64 {
        for ch in 0..4 {
            approx(
                s_planes[ch][idx],
                oracle.stain[idx][ch],
                0.006,
                "P-BB-17-3 stain EXR",
            );
            approx(
                k_planes[ch][idx],
                oracle.soak[idx][ch],
                0.006,
                "P-BB-17-3 soak EXR",
            );
        }
    }

    // PNG8: height is 8-bit grayscale, other maps RGBA.
    let png8 = sb.path("maps_png8");
    let out = sb
        .ba_json(
            "s",
            "bake.snow",
            &json!({
                "cache_dir": cache_s,
                "output_dir": png8.to_string_lossy(),
                "frame": 1,
                "initial_frame": 0,
                "maps": ["height", "delta", "normal"],
                "format": "png8",
                "width": 8,
                "height": 8,
                "normal_space": "world",
                "region_min": [-1.0, -1.0, 0.0],
                "region_max": [1.0, 1.0, 2.0],
                "margin_px": 0,
            }),
        )
        .unwrap();
    cmd_ok(&out, prop);
    let height8 = decode_png(&fs::read(png8.join("height.png")).unwrap()).unwrap();
    assert_eq!((height8.width, height8.height), (8, 8), "{prop}");
    assert_eq!(height8.bit_depth, 8, "{prop}");
    assert_eq!(height8.color_type, 0, "{prop}: height PNG is grayscale");
    assert_eq!(height8.channels, 1, "{prop}");
    let delta8 = decode_png(&fs::read(png8.join("delta.png")).unwrap()).unwrap();
    assert_eq!(delta8.color_type, 6, "{prop}: delta PNG is RGBA");
    assert_eq!(delta8.channels, 4, "{prop}");
    let normal8 = decode_png(&fs::read(png8.join("normal.png")).unwrap()).unwrap();
    assert_eq!(normal8.color_type, 6, "{prop}");
    for idx in 0..64usize {
        let x = (idx % 8) as u32;
        let y = (idx / 8) as u32;
        let want_h = (oracle.height_m[idx].clamp(0.0, 1.0) * 255.0).round() as i32;
        let got_h = i32::from(height8.pixel(x, y)[0]);
        assert!(
            (got_h - want_h).abs() <= 1,
            "{prop}: png8 height at {idx}: got {got_h} want {want_h}"
        );
        let dp = delta8.pixel(x, y);
        for ch in 0..4 {
            let want = (oracle.delta[idx][ch].clamp(0.0, 1.0) * 255.0).round() as i32;
            let got = i32::from(dp[ch]);
            assert!(
                (got - want).abs() <= 1,
                "{prop}: png8 delta ch{ch} at {idx}: got {got} want {want}"
            );
        }
        let np = normal8.pixel(x, y);
        for ch in 0..3 {
            let want = (oracle.normal[idx][ch].clamp(0.0, 1.0) * 255.0).round() as i32;
            let got = i32::from(np[ch]);
            assert!(
                (got - want).abs() <= 1,
                "{prop}: png8 normal ch{ch} at {idx}: got {got} want {want}"
            );
        }
    }

    // PNG16: 16-bit grayscale height and 16-bit RGBA delta.
    let png16 = sb.path("maps_png16");
    let out = sb
        .ba_json(
            "s",
            "bake.snow",
            &json!({
                "cache_dir": cache_s,
                "output_dir": png16.to_string_lossy(),
                "frame": 1,
                "initial_frame": 0,
                "maps": ["height", "delta"],
                "format": "png16",
                "width": 8,
                "height": 8,
                "normal_space": "world",
                "region_min": [-1.0, -1.0, 0.0],
                "region_max": [1.0, 1.0, 2.0],
                "margin_px": 0,
            }),
        )
        .unwrap();
    cmd_ok(&out, prop);
    let height16 = decode_png(&fs::read(png16.join("height.png")).unwrap()).unwrap();
    assert_eq!(height16.bit_depth, 16, "{prop}");
    assert_eq!(height16.color_type, 0, "{prop}");
    let delta16 = decode_png(&fs::read(png16.join("delta.png")).unwrap()).unwrap();
    assert_eq!(delta16.bit_depth, 16, "{prop}");
    assert_eq!(delta16.color_type, 6, "{prop}");
    for idx in 0..64usize {
        let x = (idx % 8) as u32;
        let y = (idx / 8) as u32;
        let want_h = (f64::from(oracle.height_m[idx].clamp(0.0, 1.0)) * 65535.0).round() as i32;
        let got_h = i32::from(height16.pixel(x, y)[0]);
        assert!(
            (got_h - want_h).abs() <= 2,
            "{prop}: png16 height at {idx}: got {got_h} want {want_h}"
        );
        let dp = delta16.pixel(x, y);
        for ch in 0..4 {
            let want = (f64::from(oracle.delta[idx][ch].clamp(0.0, 1.0)) * 65535.0).round() as i32;
            let got = i32::from(dp[ch]);
            assert!(
                (got - want).abs() <= 2,
                "{prop}: png16 delta ch{ch} at {idx}: got {got} want {want}"
            );
        }
    }

    // Margin dilation duplicates border texels without changing reported coverage.
    let half = {
        let mut mesh = grid_mesh(0.7, false, [0.2, 0.0, 0.0, 1.0], None, None);
        mesh.positions = vec![
            [-1.0, -1.0, 0.7],
            [0.0, -1.0, 0.7],
            [0.0, 1.0, 0.7],
            [-1.0, 1.0, 0.7],
        ];
        mesh.normals = vec![[0.0, 0.0, 1.0]; 4];
        mesh.surface = vec![[0.2, 0.0, 0.0, 1.0]; 4];
        mesh.velocities = vec![[0.0; 3]; 4];
        mesh.indices = vec![0, 1, 2, 0, 2, 3];
        mesh
    };
    let half_cache = sb.path("half_cache");
    let half_s = half_cache.to_string_lossy().into_owned();
    let flat_initial = grid_mesh(0.7, false, [0.0; 4], None, None);
    write_pair(&half_cache, &half, &flat_initial);
    let bake_margin = |margin: u32, dir_name: &str| {
        let out_dir = sb.path(dir_name);
        let out = sb
            .ba_json(
                "s",
                "bake.snow",
                &json!({
                    "cache_dir": half_s,
                    "output_dir": out_dir.to_string_lossy(),
                    "frame": 1,
                    "initial_frame": 1,
                    "maps": ["height"],
                    "format": "exr32",
                    "width": 8,
                    "height": 8,
                    "normal_space": "world",
                    "region_min": [-1.0, -1.0, 0.0],
                    "region_max": [1.0, 1.0, 2.0],
                    "margin_px": margin,
                }),
            )
            .unwrap();
        let res = cmd_ok(&out, prop);
        let (_, _, y) = exr_planes(&out_dir.join("height.exr"), &["Y"]);
        (res, y.into_iter().next().unwrap())
    };
    let (res0, map0) = bake_margin(0, "maps_m0");
    let (res2, map2) = bake_margin(2, "maps_m2");
    assert_eq!(res0["covered"], json!(32), "{prop}: half quad coverage");
    assert_eq!(res2["covered"], json!(32), "{prop}: dilation keeps metric");
    for row in 0..8usize {
        assert_eq!(map0[row * 8 + 4], 0.0, "{prop}: uncovered col 4 at row {row}");
        approx(map2[row * 8 + 4], 0.7, 0.001, "P-BB-17-3 dilated col 4");
        approx(map2[row * 8 + 5], 0.7, 0.001, "P-BB-17-3 dilated col 5");
        assert_eq!(map2[row * 8 + 6], 0.0, "{prop}: col 6 beyond margin");
    }
}

/// P-BB-17-3: generated snow fixtures bake metrics match the independent rasterizer oracle.
#[test]
fn p_bb_17_3_bake_snow_maps_property() {
    let sb = Sandbox::new("t17-bake-prop").unwrap();
    let prop = "P-BB-17-3";
    let cache = sb.path("cache");
    let cache_s = cache.to_string_lossy().into_owned();
    let out_dir = sb.path("maps");
    let initial = grid_mesh(1.0, false, [0.0; 4], None, None);
    bb_property(
        prop,
        8,
        gens::tuple((
            gens::f32_range(0.4..=0.9),
            gens::f32_range(0.0..=1.0),
            gens::f32_range(0.0..=1.0),
            gens::f32_range(0.0..=1.0),
            gens::f32_range(0.0..=1.0),
        )),
        |_cx, (center_z, wet, melt_prog, stain_amt, glaze)| {
            let r2 = |v: f32| (f64::from(v) * 100.0).round() as f32 / 100.0;
            let z = r2(center_z);
            let wet_v = r2(wet);
            let melt_v = r2(melt_prog);
            let stain_v = r2(stain_amt);
            let glaze_v = r2(glaze);
            let current = grid_mesh(
                z,
                false,
                [0.25, melt_v, wet_v, 0.9],
                Some([0.8, 0.2, 0.1, stain_v]),
                Some(glaze_v),
            );
            write_pair(&cache, &current, &initial);
            let oracle = bake_oracle(
                &current,
                Some(&initial),
                4,
                4,
                [-1.0, -1.0, 0.0],
                [1.0, 1.0, 2.0],
                0,
            );
            let out = sb
                .ba_json(
                    "s",
                    "bake.snow",
                    &json!({
                        "cache_dir": cache_s,
                        "output_dir": out_dir.to_string_lossy(),
                        "frame": 1,
                        "initial_frame": 0,
                        "maps": ["height", "delta", "soak"],
                        "format": "exr32",
                        "width": 4,
                        "height": 4,
                        "normal_space": "world",
                        "region_min": [-1.0, -1.0, 0.0],
                        "region_max": [1.0, 1.0, 2.0],
                        "margin_px": 0,
                    }),
                )
                .unwrap();
            let res = cmd_ok(&out, prop);
            prop_assert_eq!(res["covered"].as_u64(), Some(16), "{prop}: covered");
            let hmin = res["height_min"].as_f64().unwrap() as f32;
            let hmax = res["height_max"].as_f64().unwrap() as f32;
            let dmax = res["delta_max_abs"].as_f64().unwrap() as f32;
            let mmax = res["melt_max"].as_f64().unwrap() as f32;
            prop_assert!((hmin - oracle.height_min).abs() <= 0.003, "{prop}: height_min {hmin} vs {}", oracle.height_min);
            prop_assert!((hmax - oracle.height_max).abs() <= 0.003, "{prop}: height_max {hmax} vs {}", oracle.height_max);
            prop_assert!((dmax - oracle.delta_max_abs).abs() <= 0.003, "{prop}: delta_max_abs {dmax} vs {}", oracle.delta_max_abs);
            prop_assert!((mmax - oracle.melt_max).abs() <= 0.006, "{prop}: melt_max {mmax} vs {}", oracle.melt_max);
        },
    )
    .check();
}

/// P-BB-17-3: target UV projection, frame/initial errors and empty mesh bake behavior.
#[test]
fn p_bb_17_3_bake_snow_target_uv_and_edge_cases() {
    let sb = Sandbox::new("t17-bake-edge").unwrap();
    let prop = "P-BB-17-3";
    let cache = sb.path("cache");
    let cache_s = cache.to_string_lossy().into_owned();
    let flat = quad_mesh(0.8, false);
    let init = quad_mesh(1.0, false);
    write_pair(&cache, &flat, &init);

    // Target UV projection: GroundUV has a planar UV 0..1 layout.
    let uv_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let g = s.mesh("GroundUV",
        [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = g.uv([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0])?
    s.lint()?
}
"#;
    write_scene_script(&sb, "uv", uv_script, prop);
    let out_dir = sb.path("uv_maps");
    let out = sb
        .ba_json(
            "uv",
            "bake.snow",
            &json!({
                "cache_dir": cache_s,
                "output_dir": out_dir.to_string_lossy(),
                "frame": 1,
                "initial_frame": 0,
                "maps": ["height", "normal"],
                "format": "exr32",
                "width": 4,
                "height": 4,
                "target": "GroundUV",
                "normal_space": "tangent",
                "margin_px": 0,
            }),
        )
        .unwrap();
    let res = cmd_ok(&out, prop);
    assert_eq!(res["covered"], json!(16), "{prop}: target UV covered");
    assert_eq!(res["width"], json!(4), "{prop}");
    assert_eq!(res["height"], json!(4), "{prop}");
    approx(res["height_min"].as_f64().unwrap() as f32, 0.8, 0.002, "P-BB-17-3 target height_min");
    approx(res["height_max"].as_f64().unwrap() as f32, 0.8, 0.002, "P-BB-17-3 target height_max");
    let (_, _, y) = exr_planes(&out_dir.join("height.exr"), &["Y"]);
    for &v in &y[0] {
        approx(v, 0.8, 0.003, "P-BB-17-3 target UV height");
    }
    let (_, _, n) = exr_planes(&out_dir.join("normal.exr"), &["R", "G", "B"]);
    for ch in 0..3 {
        let want = [0.5f32, 0.5, 1.0][ch];
        for &v in &n[ch] {
            approx(v, want, 0.01, "P-BB-17-3 target tangent normal");
        }
    }
    // Missing target object and missing UV layer are reported loudly.
    let out = sb
        .ba_json(
            "uv",
            "bake.snow",
            &json!({
                "cache_dir": cache_s,
                "output_dir": out_dir.to_string_lossy(),
                "frame": 1,
                "maps": ["height"],
                "width": 4,
                "height": 4,
                "target": "NoSuchObject",
            }),
        )
        .unwrap();
    out.assert_exit(prop, 1);
    assert_eq!(out.err_code().as_deref(), Some("INTERNAL_ERROR"), "{prop}\n{}", out.summary());
    assert!(
        cmd_err_message(&out).contains("NoSuchObject"),
        "{prop}: error should name missing target: {}",
        out.summary()
    );
    let out = sb
        .ba_json(
            "uv",
            "bake.snow",
            &json!({
                "cache_dir": cache_s,
                "output_dir": out_dir.to_string_lossy(),
                "frame": 1,
                "maps": ["height"],
                "width": 4,
                "height": 4,
                "target": "GroundUV",
                "uv_map": "MissingUV",
            }),
        )
        .unwrap();
    out.assert_exit(prop, 1);
    assert_eq!(out.err_code().as_deref(), Some("INTERNAL_ERROR"), "{prop}\n{}", out.summary());
    assert!(
        cmd_err_message(&out).contains("MissingUV") || cmd_err_message(&out).contains("no UV map"),
        "{prop}: error should name missing UV map: {}",
        out.summary()
    );

    // Frame mismatch inside the file is INVALID_STATE.
    let wrong = FixFrame {
        frame: 2,
        mesh: quad_mesh(0.5, false),
        air: Vec::new(),
        contacts: Vec::new(),
        cling: Vec::new(),
        force_raw_indices: false,
    };
    write_frame_bytes(&cache, 1, &encode_bsnow002_inline(&wrong));
    let out = sb
        .ba_json(
            "s",
            "bake.snow",
            &json!({
                "cache_dir": cache_s,
                "output_dir": out_dir.to_string_lossy(),
                "frame": 1,
                "maps": ["height"],
                "width": 4,
                "height": 4,
                "region_min": [-1.0, -1.0, 0.0],
                "region_max": [1.0, 1.0, 2.0],
            }),
        )
        .unwrap();
    out.assert_exit(prop, 5);
    assert_eq!(out.err_code().as_deref(), Some("INVALID_STATE"), "{prop}\n{}", out.summary());
    assert!(
        cmd_err_message(&out).contains("holds frame 2"),
        "{prop}: {}",
        out.summary()
    );

    // Explicit missing initial frame is NotFound; omitted default initial is optional.
    let mut f2_mesh = quad_mesh(0.6, false);
    f2_mesh.surface = vec![[0.25, 0.3, 0.0, 0.9]; 4];
    let f2 = FixFrame {
        frame: 2,
        mesh: f2_mesh,
        air: Vec::new(),
        contacts: Vec::new(),
        cling: Vec::new(),
        force_raw_indices: false,
    };
    write_frame_bytes(&cache, 2, &encode_bsnow002_inline(&f2));
    let missing_init_cache = sb.path("only_f2");
    let missing_init_s = missing_init_cache.to_string_lossy().into_owned();
    write_frame_bytes(&missing_init_cache, 2, &encode_bsnow002_inline(&f2));
    let out = sb
        .ba_json(
            "s",
            "bake.snow",
            &json!({
                "cache_dir": missing_init_s,
                "output_dir": out_dir.to_string_lossy(),
                "frame": 2,
                "initial_frame": 0,
                "maps": ["height"],
                "width": 4,
                "height": 4,
                "region_min": [-1.0, -1.0, 0.0],
                "region_max": [1.0, 1.0, 2.0],
            }),
        )
        .unwrap();
    out.assert_exit(prop, 3);
    assert_eq!(out.err_code().as_deref(), Some("NOT_FOUND"), "{prop}\n{}", out.summary());
    let out = sb
        .ba_json(
            "s",
            "bake.snow",
            &json!({
                "cache_dir": missing_init_s,
                "output_dir": out_dir.to_string_lossy(),
                "frame": 2,
                "maps": ["delta", "soak"],
                "width": 4,
                "height": 4,
                "region_min": [-1.0, -1.0, 0.0],
                "region_max": [1.0, 1.0, 2.0],
            }),
        )
        .unwrap();
    let res = cmd_ok(&out, prop);
    assert_eq!(res["covered"], json!(16), "{prop}");
    approx(res["delta_max_abs"].as_f64().unwrap() as f32, 0.0, 1e-5, "P-BB-17-3 no initial delta");
    approx(res["melt_max"].as_f64().unwrap() as f32, 0.3, 0.005, "P-BB-17-3 no initial melt");
    approx(res["height_min"].as_f64().unwrap() as f32, 0.6, 0.002, "P-BB-17-3 f2 height");

    // Empty mesh: declared region gives covered=0; no region is an error.
    let empty_cache = sb.path("empty_mesh");
    let empty_s = empty_cache.to_string_lossy().into_owned();
    let empty = FixFrame {
        frame: 1,
        mesh: FixMesh {
            positions: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
            surface: Vec::new(),
            velocities: Vec::new(),
            stain: Vec::new(),
            glaze: Vec::new(),
        },
        air: Vec::new(),
        contacts: Vec::new(),
        cling: Vec::new(),
        force_raw_indices: false,
    };
    write_frame_bytes(&empty_cache, 1, &encode_bsnow002_inline(&empty));
    let empty_maps = sb.path("empty_maps");
    let out = sb
        .ba_json(
            "s",
            "bake.snow",
            &json!({
                "cache_dir": empty_s,
                "output_dir": empty_maps.to_string_lossy(),
                "frame": 1,
                "initial_frame": 1,
                "maps": ["height", "normal"],
                "format": "exr32",
                "width": 4,
                "height": 4,
            }),
        )
        .unwrap();
    out.assert_exit(prop, 1);
    assert_eq!(out.err_code().as_deref(), Some("INTERNAL_ERROR"), "{prop}\n{}", out.summary());
    let out = sb
        .ba_json(
            "s",
            "bake.snow",
            &json!({
                "cache_dir": empty_s,
                "output_dir": empty_maps.to_string_lossy(),
                "frame": 1,
                "initial_frame": 1,
                "maps": ["height", "normal"],
                "format": "exr32",
                "width": 4,
                "height": 4,
                "region_min": [-1.0, -1.0, 0.0],
                "region_max": [1.0, 1.0, 2.0],
                "margin_px": 0,
            }),
        )
        .unwrap();
    let res = cmd_ok(&out, prop);
    assert_eq!(res["covered"], json!(0), "{prop}: empty mesh covered");
    let (_, _, y) = exr_planes(&empty_maps.join("height.exr"), &["Y"]);
    assert!(y[0].iter().all(|v| *v == 0.0), "{prop}: empty mesh height all zero");
    // Blender-relative output_dir without an open .blend is INVALID_STATE (after frame read).
    let out = sb
        .ba_json(
            "s",
            "bake.snow",
            &json!({
                "cache_dir": cache_s,
                "output_dir": "//maps",
                "frame": 2,
                "maps": ["height"],
                "width": 4,
                "height": 4,
                "region_min": [-1.0, -1.0, 0.0],
                "region_max": [1.0, 1.0, 2.0],
            }),
        )
        .unwrap();
    out.assert_exit(prop, 5);
    assert_eq!(out.err_code().as_deref(), Some("INVALID_STATE"), "{prop}\n{}", out.summary());
}

// ---------------------------------------------------------------------------
// P-BB-17-13 — snow look / material setup (GPU-free)
// ---------------------------------------------------------------------------

/// P-BB-17-13: shared Snow.Look, custom snow_material and clamped snow_look_ex options.
#[test]
fn p_bb_17_13_snow_look_and_material_setup() {
    let sb = Sandbox::new("t17-look").unwrap();
    let prop = "P-BB-17-13";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let shared = s.snow_look()?
    let again = s.snow_look()?
    let custom = s.snow_material("SnowCustom", 1.5, 0.05)?
    let tuned = s.snow_look_ex(baku.SnowLookOptions {
        name: "SnowTuned",
        tint: [0.25, 0.5, 0.75],
        grain: 2.0,
        grain_scale: 2.5,
        sparkle: 0.05,
        sparkle_intensity: 2.0,
        roughness_scale: 0.5,
        sss_scale: 0.25,
    })?
    let plain = s.snow_look_ex(baku.SnowLookOptions { name: "SnowPlain" })?
    let clamped = s.snow_look_ex(baku.SnowLookOptions {
        name: "SnowClamped",
        grain: -1.0,
        grain_scale: 0.0,
        sparkle: 2.0,
        sparkle_intensity: -2.0,
        roughness_scale: -1.0,
        sss_scale: -0.5,
    })?
    assert shared.id == again.id
    assert custom.id != shared.id
    assert tuned.id != shared.id
    assert plain.id != tuned.id
    assert clamped.id != tuned.id
    let _ = s.sphere("A", 0.2, 8)?.at(-0.9, 0.0, 0.2)?.mat(shared)?
    let _ = s.sphere("B", 0.2, 8)?.at(-0.3, 0.0, 0.2)?.mat(tuned)?
    let _ = s.sphere("C", 0.2, 8)?.at(0.3, 0.0, 0.2)?.mat(clamped)?
    let _ = s.sphere("D", 0.2, 8)?.at(0.9, 0.0, 0.2)?.mat(plain)?
    s.lint()?
}
"#;
    write_scene_script(&sb, "s", script, prop);
    let overview = cmd_ok(&sb.ba_json("s", "scene.inspect", &json!({})).unwrap(), prop);
    let materials = overview["materials"]
        .as_array()
        .expect("materials array");
    let mut names: Vec<(String, u64)> = Vec::new();
    for m in materials {
        if let Some(name) = m.get("name").and_then(Value::as_str) {
            names.push((name.to_owned(), m["slots"].as_u64().unwrap_or(0)));
        } else if let Some(name) = m.as_str() {
            names.push((name.to_owned(), 0));
        }
    }
    for expected in ["Snow.Look", "SnowTuned", "SnowPlain", "SnowClamped", "SnowCustom"] {
        let count = names.iter().filter(|(n, _)| n == expected).count();
        assert_eq!(count, 1, "{prop}: material '{expected}' must appear once: {names:?}");
    }
    let shared = names.iter().find(|(n, _)| n == "Snow.Look").unwrap();
    assert!(shared.1 >= 1, "{prop}: Snow.Look assigned to sphere: {names:?}");
    let rows = cmd_ok(
        &sb.ba_json("s", "scene.inspect", &json!({"type_filter": "MESH", "limit": 20})).unwrap(),
        prop,
    );
    let find_mat = |obj: &str| -> String {
        rows["objects"]
            .as_array()
            .unwrap()
            .iter()
            .find(|o| o["name"] == json!(obj))
            .unwrap_or_else(|| panic!("{prop}: missing object {obj}"))
            .get("materials")
            .and_then(|m| m.as_array())
            .and_then(|m| m.first())
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned()
    };
    assert_eq!(find_mat("A"), "Snow.Look", "{prop}");
    assert_eq!(find_mat("B"), "SnowTuned", "{prop}");
    assert_eq!(find_mat("C"), "SnowClamped", "{prop}");
    assert_eq!(find_mat("D"), "SnowPlain", "{prop}");
}

// ---------------------------------------------------------------------------
// GPU tests (each #[ignore = "gpu"], tiny domains safe on 6 GB)
// ---------------------------------------------------------------------------

const SNOW_GROUND_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let ground = s.box("Ground", 0.8, 0.8, 0.1)?.at(0.0, 0.0, -0.05)?
    let _ = s.sphere("Ball", 0.12, 8)?.at(0.0, 0.0, 0.65)?
    s.lint()?
}
"#;

/// P-BB-17-5 P-BB-17-6 P-BB-17-7: GPU cover settle, airborne fall records, volume gravity and bit determinism.
#[test]
#[ignore = "gpu"]
fn gpu_snow_solve_cover_settle_volume_gravity_and_determinism() {
    require_gpu("P-BB-17-5");
    let sb = Sandbox::new_gpu("t17-gpu-cover").unwrap();
    let prop = "P-BB-17-5";
    write_scene_script(&sb, "s", SNOW_GROUND_SCRIPT, prop);
    let dir = sb.path("cover_a");
    let dir_s = dir.to_string_lossy().into_owned();
    let params = json!({
        "output_dir": dir_s,
        "receivers": ["Ground"],
        "cell": 0.05,
        "depth_m": 0.06,
        "frame_start": 0,
        "frame_end": 2,
        "bounds": {"min": [-0.55, -0.55, -0.1], "max": [0.55, 0.55, 0.45]},
        "cover": {"seed": 11, "undulation": 0.05},
        "fall": {"flakes": 96, "size": [0.002, 0.006], "mix": [0.35, 0.1, 0.1, 0.45], "accumulation": 0.0, "seed": 5},
        "material": "packed",
    });
    let out = sb.ba_json("s", "snow.solve", &params).unwrap();
    let res = cmd_ok(&out, prop);
    assert_eq!(res["solver"], json!("GPU"), "{prop}");
    assert_eq!(res["types"], json!(["snow"]), "{prop}");
    assert_eq!(res["frame_start"], json!(0), "{prop}");
    assert_eq!(res["frame_end"], json!(2), "{prop}");
    assert_eq!(res["total_frames"], json!(3), "{prop}");
    assert_eq!(res["gpu_snow"]["frame_count"], json!(3), "{prop}");
    assert!(res["particles"].as_u64().unwrap_or(0) > 0, "{prop}: particles > 0");
    assert!(res["gpu_snow"]["max_speed"].as_f64().unwrap_or(f64::NAN).is_finite(), "{prop}");
    assert_eq!(snow_files_in(&dir), 3, "{prop}: 3 cache frames");
    let mut air_seen = 0usize;
    let mut frames_out = Vec::new();
    for frame in 0..=2u32 {
        let decoded = decode_bsnow_in_dir(&dir, frame);
        assert_eq!(decoded.frame, frame, "{prop}");
        assert!(!decoded.positions.is_empty() && !decoded.indices.is_empty(), "{prop}: frame {frame} mesh");
        assert_eq!(decoded.positions.len(), decoded.normals.len(), "{prop}");
        assert_eq!(decoded.positions.len(), decoded.surface.len(), "{prop}");
        assert_eq!(decoded.positions.len(), decoded.velocities.len(), "{prop}");
        let max_z = decoded
            .positions
            .iter()
            .map(|p| p[2])
            .fold(f32::NEG_INFINITY, f32::max);
        let min_z = decoded
            .positions
            .iter()
            .map(|p| p[2])
            .fold(f32::INFINITY, f32::min);
        assert!(min_z >= -0.12 && max_z <= 0.5, "{prop}: frame {frame} bounds within domain+pad: {min_z}..{max_z}");
        assert!(max_z > 0.01, "{prop}: frame {frame} snow surface height {max_z}");
        assert!(decoded.surface.iter().flatten().all(|v| (0.0..=1.0).contains(v)), "{prop}: surface range");
        assert!(decoded.normals.iter().all(|n| (n[0]*n[0]+n[1]*n[1]+n[2]*n[2]-1.0).abs() < 0.02), "{prop}: unit normals");
        air_seen += decoded.air_count;
        frames_out.push(decoded);
    }
    assert!(air_seen > 0, "{prop}: fall enabled should emit airborne records");

    // Determinism: a second solve of the same config produces identical frames.
    let dir_b = sb.path("cover_b");
    let mut params_b = params.clone();
    params_b["output_dir"] = json!(dir_b.to_string_lossy());
    let out = sb.ba_json("s", "snow.solve", &params_b).unwrap();
    cmd_ok(&out, prop);
    for frame in 0..=2u32 {
        let a = &frames_out[frame as usize];
        let b = decode_bsnow_in_dir(&dir_b, frame);
        assert_eq!(a.positions, b.positions, "{prop}: deterministic positions frame {frame}");
        assert_eq!(a.normals, b.normals, "{prop}: deterministic normals frame {frame}");
        assert_eq!(a.indices, b.indices, "{prop}: deterministic indices frame {frame}");
        assert_eq!(a.surface, b.surface, "{prop}: deterministic surface frame {frame}");
    }

    // Loose-snow volume falls under gravity: mean z and mean vz decrease.
    let vdir = sb.path("volume");
    let vdir_s = vdir.to_string_lossy().into_owned();
    let out = sb
        .ba_json(
            "s",
            "snow.solve",
            &json!({
                "output_dir": vdir_s,
                "volumes": ["Ball"],
                "cell": 0.05,
                "frame_start": 0,
                "frame_end": 3,
                "bounds": {"min": [-0.3, -0.3, 0.0], "max": [0.3, 0.3, 1.0]},
                "material": "powder",
            }),
        )
        .unwrap();
    let res = cmd_ok(&out, prop);
    assert!(res["particles"].as_u64().unwrap_or(0) > 0, "{prop}: volume particles");
    assert!(res["gpu_snow"]["escaped"].as_u64().unwrap_or(u64::MAX) <= res["particles"].as_u64().unwrap_or(0), "{prop}: escaped accounting");
    let f0 = decode_bsnow_in_dir(&vdir, 0);
    let f3 = decode_bsnow_in_dir(&vdir, 3);
    let mean_z = |f: &DecodedSnow| -> f32 {
        f.positions.iter().map(|p| p[2]).sum::<f32>() / f.positions.len().max(1) as f32
    };
    let mean_vz = |f: &DecodedSnow| -> f32 {
        f.velocities.iter().map(|v| v[2]).sum::<f32>() / f.velocities.len().max(1) as f32
    };
    assert!(mean_z(&f3) < mean_z(&f0) - 0.02, "{prop}: volume must fall ({} -> {})", mean_z(&f0), mean_z(&f3));
    assert!(mean_vz(&f3) < -0.2, "{prop}: falling volume should accelerate downward: {}", mean_vz(&f3));
    assert!(f3.positions.iter().all(|p| p[2] >= -0.001 && p[2] <= 1.01), "{prop}: volume stays in bounds");
}

/// P-BB-17-5 P-BB-17-13: stacked packed/powder covers lift the surface and materialize/map through Blood.
#[test]
#[ignore = "gpu"]
fn gpu_snow_layered_packed_powder_blood_bake_and_materialize() {
    require_gpu("P-BB-17-5");
    let sb = Sandbox::new_gpu("t17-gpu-layered").unwrap();
    let prop = "P-BB-17-5";
    let layered_maps = sb.path("maps_layered");
    let single_maps = sb.path("maps_single");
    let code = |out_dir: &Path, covers: &str| -> String {
        format!(
            r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let ground = s.box("Ground", 0.8, 0.8, 0.1)?.at(0.0, 0.0, -0.05)?
    let idx = s.snow(baku.Snow {{
        materials: [baku.snow_packed(), baku.snow_powder()],
        cell: 0.05,
        min: [-0.55, -0.55, -0.1],
        max: [0.55, 0.55, 0.4],
        last_frame: 2u32,
        solids: [baku.SnowSolid.plane_z(0.0).with_grip(0.6, 300.0)],
        covers: [{covers}],
        couple_liquid: false,
    }})?
    let _ = s.snow_materialize(idx, 2u32, "SnowLayered")?
    let st = s.snow_stats(idx)?
    assert st.particles > 0u32
    assert st.escaped <= st.particles
    s.snow_bake_maps(idx, 2u32, baku.SnowBakeOptions {{
        output_dir: "{out}",
        maps: ["height", "delta"],
        format: .Exr32,
        width: 16u32,
        height: 16u32,
        initial_frame: 0u32,
        normal_space: .World,
        region_min: .Some {{ value: [-0.45f32, -0.45, 0.0] }},
        region_max: .Some {{ value: [0.45f32, 0.45, 0.4] }},
        margin_px: 0u32,
    }})?
}}
"#,
            out = out_dir.to_string_lossy(),
            covers = covers
        )
    };
    let layered_script = code(
        &layered_maps,
        "baku.SnowCover.on([ground], 0.06).material(0u32).seed(1u32).within([-0.4, -0.4], [0.4, 0.4]), baku.SnowCover.on([ground], 0.04).material(1u32).seed(2u32).within([-0.4, -0.4], [0.4, 0.4])",
    );
    write_scene_script(&sb, "layered", &layered_script, prop);
    let single_script = code(
        &single_maps,
        "baku.SnowCover.on([ground], 0.06).material(0u32).seed(1u32).within([-0.4, -0.4], [0.4, 0.4])",
    );
    write_scene_script(&sb, "single", &single_script, prop);

    let height_stats = |dir: &Path, label: &str| -> (f32, f32) {
        let (_, _, y) = exr_planes(&dir.join("height.exr"), &["Y"]);
        let min = y[0].iter().copied().fold(f32::INFINITY, f32::min);
        let max = y[0].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(min.is_finite() && max.is_finite(), "{label}: non-finite height map");
        (min, max)
    };
    let (_, layered_max) = height_stats(&layered_maps, "layered");
    let (_, single_max) = height_stats(&single_maps, "single");
    assert!(
        layered_max > single_max + 0.012,
        "{prop}: stacked packed+powder covers must lift the surface (layered {layered_max} vs single {single_max})"
    );
    assert!(layered_max < 0.3, "{prop}: layered height {layered_max}");

    let detail = cmd_ok(
        &sb.ba_json("layered", "scene.object_inspect", &json!({"name": "SnowLayered"})).unwrap(),
        prop,
    );
    assert_eq!(detail["name"], json!("SnowLayered"), "{prop}");
    assert!(detail["mesh"]["vertices"].as_u64().unwrap_or(0) > 0, "{prop}: materialized snow mesh");
    assert_eq!(detail["materials"][0], json!("BA Snow"), "{prop}");
    let bbox = &detail["world_bbox"];
    for corner in ["min", "max"] {
        for v in bbox[corner].as_array().unwrap() {
            assert!(v.as_f64().unwrap().is_finite(), "{prop}: finite bounds");
        }
    }
}

/// P-BB-17-6: keyed foot presses a trough into cover snow and raises a displaced rim.
#[test]
#[ignore = "gpu"]
fn gpu_snow_footprint_depresses_and_raises_rim() {
    require_gpu("P-BB-17-6");
    let sb = Sandbox::new_gpu("t17-gpu-foot").unwrap();
    let prop = "P-BB-17-6";
    let maps = sb.path("maps_foot");
    let script = format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let ground = s.box("Ground", 0.9, 0.9, 0.1)?.at(0.0, 0.0, -0.05)?
    let foot = s.box("Foot", 0.16, 0.16, 0.24)?
        .at(0.0, 0.0, 0.5)?
        .key_loc(0u32, 0.0, 0.0, 0.5)?
        .key_loc(4u32, 0.0, 0.0, 0.10)?
    let idx = s.snow(baku.Snow {{
        materials: [baku.snow_packed()],
        cell: 0.04,
        min: [-0.45, -0.45, -0.1],
        max: [0.45, 0.45, 0.55],
        last_frame: 4u32,
        solids: [
            baku.SnowSolid.plane_z(0.0).with_grip(0.7, 300.0),
            baku.SnowSolid.mesh(foot).with_grip(0.7, 300.0),
        ],
        covers: [baku.SnowCover.on([ground], 0.09).within([-0.42, -0.42], [0.42, 0.42]).seed(3u32)],
        couple_liquid: false,
    }})?
    let _ = s.snow_materialize(idx, 4u32, "SnowFoot")?
    s.snow_bake_maps(idx, 4u32, baku.SnowBakeOptions {{
        output_dir: "{out}",
        maps: ["height", "delta"],
        format: .Exr32,
        width: 32u32,
        height: 32u32,
        initial_frame: 0u32,
        normal_space: .World,
        region_min: .Some {{ value: [-0.45f32, -0.45, 0.0] }},
        region_max: .Some {{ value: [0.45f32, 0.45, 0.45] }},
        margin_px: 0u32,
    }})?
}}
"#,
        out = maps.to_string_lossy()
    );
    write_scene_script(&sb, "s", &script, prop);
    let (_, _, y) = exr_planes(&maps.join("height.exr"), &["Y"]);
    let (_, _, d) = exr_planes(&maps.join("delta.exr"), &["R", "G", "B", "A"]);
    assert!(y[0].iter().all(|v| v.is_finite()), "{prop}: finite height map");
    assert!(y[0].iter().any(|v| *v > 0.02), "{prop}: snow remains around footprint");
    let min_delta = d[0].iter().copied().fold(f32::INFINITY, f32::min);
    let max_up = d[2].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(
        min_delta < -0.02,
        "{prop}: pressed footprint must depress snow (min delta {min_delta})"
    );
    assert!(
        d[1].iter().any(|v| *v > 0.02),
        "{prop}: displacement channel G must record the depression"
    );
    assert!(
        max_up > 0.0001,
        "{prop}: displaced snow must raise a rim above the initial surface (max +delta {max_up})"
    );
    let detail = cmd_ok(
        &sb.ba_json("s", "scene.object_inspect", &json!({"name": "SnowFoot"})).unwrap(),
        prop,
    );
    assert!(detail["mesh"]["vertices"].as_u64().unwrap_or(0) > 0, "{prop}");
    for corner in ["min", "max"] {
        for v in detail["world_bbox"][corner].as_array().unwrap() {
            assert!(v.as_f64().unwrap().is_finite(), "{prop}: finite mesh bounds");
        }
    }
}

/// P-BB-17-7: moving carrier transports snow, writes cache chunks and accumulates contact cling.
#[test]
#[ignore = "gpu"]
fn gpu_snow_moving_carrier_carries_snow_and_clings() {
    require_gpu("P-BB-17-7");
    let sb = Sandbox::new_gpu("t17-gpu-carrier").unwrap();
    let prop = "P-BB-17-7";
    let cache = sb.path("carrier_cache");
    let script = format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let plate = s.box("Plate", 0.5, 0.4, 0.1)?
        .at(0.0, 0.0, -0.05)?
        .key_loc(0u32, 0.0, 0.0, -0.05)?
        .key_loc(4u32, 0.18, 0.0, -0.05)?
    let idx = s.snow(baku.Snow {{
        materials: [baku.snow_packed()],
        cell: 0.05,
        min: [-0.45, -0.35, -0.15],
        max: [0.75, 0.35, 0.45],
        last_frame: 4u32,
        solids: [baku.SnowSolid.mesh(plate).with_grip(0.9, 320.0).with_cling(1.0)],
        covers: [baku.SnowCover.on([plate], 0.05).within([-0.2, -0.15], [0.2, 0.15]).seed(5u32)],
        cache: "{cache}",
        couple_liquid: false,
    }})?
    let _ = s.snow_materialize(idx, 4u32, "SnowCarried")?
    let st = s.snow_stats(idx)?
    assert st.particles > 0u32
    assert st.escaped <= st.particles
}}
"#,
        cache = cache.to_string_lossy()
    );
    write_scene_script(&sb, "s", &script, prop);
    let p0 = find_bsnow(&cache, 0).expect("frame 0 cache file");
    let p4 = find_bsnow(&cache, 4).expect("frame 4 cache file");
    let cache_dir0 = p0.parent().unwrap().to_path_buf();
    let f0 = decode_bsnow_file(&cache_dir0, &p0).expect("decode frame 0");
    let f4 = decode_bsnow_file(&cache_dir0, &p4).expect("decode frame 4");
    assert!(f0.positions.len() > 4 && f4.positions.len() > 4, "{prop}: snow mesh present");
    assert!(count_bchk(&cache_dir0) >= 1, "{prop}: dedup chunk files written");
    let centroid_x = |f: &DecodedSnow| f.positions.iter().map(|p| p[0]).sum::<f32>() / f.positions.len() as f32;
    assert!(
        centroid_x(&f4) > centroid_x(&f0) + 0.02,
        "{prop}: moving carrier must carry its snow (cx {} -> {})",
        centroid_x(&f0),
        centroid_x(&f4)
    );
    assert!(f4.positions.iter().all(|p| p[0].abs() < 1.2 && p[2].abs() < 0.6), "{prop}: carried snow remains near carrier");
    assert!(!f4.contacts.is_empty(), "{prop}: with_cling solid must emit contact records");
    let max_pack = f4
        .contacts
        .iter()
        .flat_map(|(_, verts)| verts.iter().map(|v| v[0]))
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(max_pack > 0.0, "{prop}: contact feedback snow_pack must accumulate, got {max_pack}");
    let detail = cmd_ok(
        &sb.ba_json("s", "scene.object_inspect", &json!({"name": "SnowCarried"})).unwrap(),
        prop,
    );
    assert!(detail["mesh"]["vertices"].as_u64().unwrap_or(0) > 4, "{prop}");
}

/// P-BB-17-8: tiny two-way snow-liquid coupling adds stain/glaze/wet state while uncoupled output omits it.
#[test]
#[ignore = "gpu"]
fn gpu_snow_liquid_coupling_stain_wet_tiny() {
    require_gpu("P-BB-17-8");
    let sb = Sandbox::new_gpu("t17-gpu-couple").unwrap();
    let prop = "P-BB-17-8";
    let make_script = |cache: &Path, coupled: bool| -> String {
        let coupling = if coupled {
            r#"couple_liquid: true,
        liquid_coupling: .Some { value: baku.SnowLiquidCoupling { liquid_temp_c: 37.0, stain_color: [0.8, 0.05, 0.02], wet_rate: 4.0, melt_rate: 1.5 } },"#
        } else {
            "couple_liquid: false,"
        };
        let liquid = if coupled {
            r#"    s.liquid(baku.Fluid {
        look: baku.liquid(.ArterialBlood),
        min: [-0.4, -0.4, -0.05],
        max: [0.4, 0.4, 0.6],
        grid: [24u32, 24u32, 24u32],
        particles_per_cell: 4u32,
        origin: [0.0, 0.0, 0.35],
        velocity: [0.0, 0.0, -4.0],
        radius: 0.07,
        first: 0u32,
        last: 5u32,
    })?
"#
        } else {
            ""
        };
        format!(
            r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let ground = s.box("Ground", 0.8, 0.8, 0.1)?.at(0.0, 0.0, -0.05)?
    let idx = s.snow(baku.Snow {{
        materials: [baku.snow_packed()],
        cell: 0.05,
        min: [-0.4, -0.4, -0.05],
        max: [0.4, 0.4, 0.6],
        last_frame: 5u32,
        solids: [baku.SnowSolid.plane_z(0.0).with_grip(0.6, 300.0)],
        covers: [baku.SnowCover.on([ground], 0.08).within([-0.36, -0.36], [0.36, 0.36]).seed(4u32)],
        {coupling}
        cache: "{cache}",
    }})?
{liquid}    let _ = s.snow_materialize(idx, 5u32, "SnowCoupled")?
}}
"#,
            coupling = coupling,
            cache = cache.to_string_lossy(),
            liquid = liquid
        )
    };
    let cold_cache = sb.path("uncoupled_cache");
    let coupled_cache = sb.path("coupled_cache");
    write_scene_script(&sb, "u", &make_script(&cold_cache, false), prop);
    let up3 = find_bsnow(&cold_cache, 5).expect("uncoupled frame 5");
    let ut = decode_bsnow_file(up3.parent().unwrap(), &up3).expect("decode uncoupled");
    assert_eq!(ut.flags & (2 | 4), 0, "{prop}: uncoupled frames must not carry stain/glaze sections");
    assert!(ut.stain.is_empty() && ut.glaze.is_empty(), "{prop}");
    assert!(!ut.positions.is_empty(), "{prop}: uncoupled snow mesh present");

    write_scene_script(&sb, "c", &make_script(&coupled_cache, true), prop);
    let cp3 = find_bsnow(&coupled_cache, 5).expect("coupled frame 5");
    let ct = decode_bsnow_file(cp3.parent().unwrap(), &cp3).expect("decode coupled");
    assert!(ct.flags & (2 | 4) != 0, "{prop}: coupled frames must carry stain/glaze state (flags {})", ct.flags);
    assert_eq!(ct.stain.len(), ct.positions.len(), "{prop}: stain channel length");
    assert_eq!(ct.glaze.len(), ct.positions.len(), "{prop}: glaze channel length");
    assert!(!ct.positions.is_empty(), "{prop}: coupled snow mesh present");
    let max_wet = ct.surface.iter().map(|s| s[2]).fold(0.0f32, f32::max);
    let max_stain = ct.stain.iter().map(|s| s[3]).fold(0.0f32, f32::max);
    let max_damage = ct.surface.iter().map(|s| s[1]).fold(0.0f32, f32::max);
    let max_glaze = ct.glaze.iter().copied().fold(0.0f32, f32::max);
    assert!(
        max_wet > 0.0 || max_stain > 0.0 || max_damage > 0.0 || max_glaze > 0.0,
        "{prop}: liquid contact must wet/stain/melt/glaze snow (wet {max_wet} stain {max_stain} damage {max_damage} glaze {max_glaze})"
    );
    // All coupled state channels remain bounded/finite.
    assert!(ct.surface.iter().flatten().all(|v| (0.0..=1.0).contains(v)), "{prop}");
    assert!(ct.stain.iter().flatten().all(|v| (0.0..=1.0).contains(v)), "{prop}");
    assert!(ct.glaze.iter().all(|v| (0.0..=1.0).contains(v)), "{prop}");
}

/// P-BB-17-9: s.snow auto cache, session.save BSNOW002 persistence, reopen render parity and missing-frame error.
#[test]
#[ignore = "gpu"]
fn gpu_snow_cache_session_save_reopen_render_parity() {
    require_gpu("P-BB-17-9");
    let sb = Sandbox::new_gpu("t17-gpu-session").unwrap();
    let prop = "P-BB-17-9";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.fps(24u32)?
    s.sky(0.01, 0.01, 0.02)?
    let dark = s.material("DarkFloor", baku.pbr(0.01, 0.01, 0.01, 0.0, 0.95))?
    let _ = s.box("Floor", 4.0, 4.0, 0.1)?.at(0.0, 0.0, -0.05)?.mat(dark)?
    let _ = s.light(baku.area(300.0, 1.5).at(0.0, -1.2, 2.2).look_at(0.0, 0.0, 0.35))?
    let _ = s.snow(baku.Snow {
        materials: [baku.snow_packed()],
        cell: 0.05,
        min: [-0.8, -0.6, -0.05],
        max: [0.8, 0.6, 0.9],
        last_frame: 2u32,
        solids: [baku.SnowSolid.plane_z(0.0).with_grip(0.6, 200.0)],
        volumes: [baku.SnowVolume.ball([-0.25, 0.0, 0.55], 0.22).velocity([1.5, 0.0, -1.5]).rest(false)],
        couple_liquid: false,
    })?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Main",
        camera: baku.camera(35.0).at(0.0, -2.0, 0.55).look_at(0.0, 0.0, 0.35),
    })?
}
"#;
    write_scene_script(&sb, "s1", script, prop);
    let png0 = sb.path("f0.png");
    let png2 = sb.path("f2.png");
    let render = |session: &str, frame: u32, out: &Path| -> Value {
        let out_cmd = sb
            .ba_json(
                session,
                "render.frame",
                &json!({
                    "frame": frame,
                    "preset": "workbench",
                    "width": 64,
                    "height": 48,
                    "path": out.to_string_lossy(),
                    "attach": "none",
                }),
            )
            .unwrap();
        cmd_ok(&out_cmd, prop)
    };
    let r0 = render("s1", 0, &png0);
    assert_eq!(r0["width"], json!(64), "{prop}");
    assert_eq!(r0["height"], json!(48), "{prop}");
    assert!(png0.is_file(), "{prop}: frame 0 PNG written");
    let _ = render("s1", 2, &png2);
    let img0 = read_image(&png0).unwrap_or_else(|e| panic!("{prop}: read png0: {e}"));
    let img2 = read_image(&png2).unwrap_or_else(|e| panic!("{prop}: read png2: {e}"));
    assert_eq!((img0.width, img0.height), (64, 48), "{prop}");
    assert!(img0.non_black_frac > 0.01, "{prop}: frame 0 must not be blank");
    assert!(img2.non_black_frac > 0.01, "{prop}: frame 2 must not be blank");

    let saved = sb.path("shot.blend");
    let out = sb
        .ba_json("s1", "session.save", &json!({"path": saved.to_string_lossy()}))
        .unwrap();
    cmd_ok(&out, prop);
    assert!(saved.is_file(), "{prop}: saved .blend");
    sb.shutdown_session("s1");
    ba_tear_bb::wait_until(
        std::time::Duration::from_secs(15),
        std::time::Duration::from_millis(25),
        "s1 shutdown",
        || sb.session_record("s1").is_none(),
    )
    .map_err(|e| format!("{prop}: {e:?}"))
    .unwrap();
    let cache_dir = sb.path("blendcache_shot").join("snow");
    assert!(cache_dir.is_dir(), "{prop}: blendcache_shot/snow missing");
    let saved_frames = [0u32, 2u32]
        .iter()
        .filter(|&&f| find_bsnow(&cache_dir, f).is_some())
        .count();
    assert_eq!(saved_frames, 2, "{prop}: session.save must persist frames 0 and 2");
    let f0_path = find_bsnow(&cache_dir, 0).unwrap();
    let decoded = decode_bsnow_file(f0_path.parent().unwrap(), &f0_path).expect("decode saved frame 0");
    assert!(!decoded.positions.is_empty() && !decoded.indices.is_empty(), "{prop}");

    // Reopen in a fresh session and compare rendered frame 0 parity.
    let out = sb
        .ba_json("s2", "session.open", &json!({"path": saved.to_string_lossy()}))
        .unwrap();
    cmd_ok(&out, prop);
    let r_png0 = sb.path("reopen_f0.png");
    let _ = render("s2", 0, &r_png0);
    let reopen0 = read_image(&r_png0).unwrap();
    let diff = image_diff(&img0, &reopen0).expect("image diff");
    assert!(
        diff.mae < 2.0 && diff.changed_frac < 0.02,
        "{prop}: reopened frame 0 render must match (mae {}, changed {})",
        diff.mae,
        diff.changed_frac
    );

    // Deleting a cached frame must fail loudly and name the missing .bsnow.
    let f2_path = find_bsnow(&cache_dir, 2).expect("frame 2 file");
    fs::remove_file(&f2_path).unwrap();
    let out = sb
        .ba_json(
            "s2",
            "render.frame",
            &json!({
                "frame": 2,
                "preset": "workbench",
                "width": 64,
                "height": 48,
                "path": sb.path("missing_f2.png").to_string_lossy(),
                "attach": "none",
            }),
        )
        .unwrap();
    out.assert_err(prop);
    let err_text = format!("{} {}", out.stderr, out.stdout);
    assert!(
        err_text.contains("snow_000002.bsnow"),
        "{prop}: missing frame error must name snow_000002.bsnow: {err_text}"
    );
}

fn rn_version(bytes: &[u8]) -> Result<u32, String> {
    if bytes.len() < 20 {
        return Err("truncated RN header".into());
    }
    if bytes.starts_with(b"RN01") {
        Ok(1)
    } else if bytes.starts_with(b"RN02") {
        Ok(2)
    } else if bytes.starts_with(b"RN03") {
        Ok(3)
    } else {
        Err("bad RN magic".into())
    }
}

struct RnFrame {
    version: u32,
    frame: u32,
    streaks: Vec<[f32; 12]>,
    water: Vec<[f32; 4]>,
    film: Vec<[f32; 4]>,
    beads: Vec<[f32; 16]>,
    traces: Vec<[f32; 2]>,
    condensation: Vec<[f32; 4]>,
}

fn read_rn_frame(dir: &Path, frame: u32) -> RnFrame {
    let path = dir.join(format!("rain_{frame:04}.bin"));
    let bytes = fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let version = rn_version(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let header_u32 = if version == 1 { 5 } else if version == 2 { 6 } else { 8 };
    let mut values = Vec::with_capacity(header_u32);
    for i in 0..header_u32 {
        let off = i * 4;
        values.push(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
    }
    let magic = match version {
        1 => "RN01",
        2 => "RN02",
        _ => "RN03",
    };
    assert_eq!(std::str::from_utf8(&bytes[..4]).unwrap(), magic);
    let frame_hdr = values[1];
    assert_eq!(frame_hdr, frame, "frame header mismatch");
    let streak_count = values[2] as usize;
    let water_cells = values[3] as usize;
    let film_cells = values[4] as usize;
    let beads = if version >= 2 { values[5] as usize } else { 0 };
    let traces = if version >= 3 { values[6] as usize } else { 0 };
    let condensation = if version >= 3 { values[7] as usize } else { 0 };
    let lanes = 12 * streak_count
        + 4 * (water_cells + film_cells)
        + 16 * beads
        + 2 * traces
        + 4 * condensation;
    let offset = header_u32 * 4;
    assert_eq!(
        bytes.len(),
        offset + lanes * 4,
        "{}: RN payload length mismatch",
        path.display()
    );
    let f = |index: usize| -> f32 {
        let at = offset + index * 4;
        f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    };
    let mut cursor = 0usize;
    let mut take = |n: usize| -> Vec<f32> {
        let vals: Vec<f32> = (0..n).map(|i| f(cursor + i)).collect();
        cursor += n;
        vals
    };
    let streak_lanes = take(12 * streak_count);
    let water_lanes = take(4 * water_cells);
    let film_lanes = take(4 * film_cells);
    let bead_lanes = take(16 * beads);
    let trace_lanes = take(2 * traces);
    let cond_lanes = take(4 * condensation);
    assert_eq!(cursor, lanes);
    let streaks: Vec<[f32; 12]> = streak_lanes
        .as_chunks::<12>()
        .0
        .to_vec();
    let water: Vec<[f32; 4]> = water_lanes
        .as_chunks::<4>()
        .0
        .to_vec();
    let film: Vec<[f32; 4]> = film_lanes
        .as_chunks::<4>()
        .0
        .to_vec();
    let bead_records: Vec<[f32; 16]> = bead_lanes
        .as_chunks::<16>()
        .0
        .to_vec();
    let trace_pairs: Vec<[f32; 2]> = trace_lanes
        .as_chunks::<2>()
        .0
        .to_vec();
    let cond_records: Vec<[f32; 4]> = cond_lanes
        .as_chunks::<4>()
        .0
        .to_vec();
    RnFrame {
        version,
        frame: frame_hdr,
        streaks,
        water,
        film,
        beads: bead_records,
        traces: trace_pairs,
        condensation: cond_records,
    }
}

/// P-BB-17-10 P-BB-17-11: rain RN02 cache kinematics, manifest blake3, puddle planes and overlapping range parity.
#[test]
#[ignore = "gpu"]
fn gpu_rain_rn_cache_kinematics_and_range_parity() {
    require_gpu("P-BB-17-10");
    let sb = Sandbox::new_gpu("t17-gpu-rain").unwrap();
    let prop = "P-BB-17-10";
    let cfg = json!({
        "preset": "steady_rain",
        "drops": 96,
        "fps": 24.0,
        "rate_mm_hr": 8.0,
        "min_mm": 2.0,
        "max_mm": 2.0,
        "wind": [0.0, 0.0],
        "gust": 0.0,
        "shear": 0.0,
        "shutter_angle": 180.0,
        "splash": 0.0,
        "puddle": {"preset": "asphalt_puddle", "center": [0.0, 0.0], "radius": [0.8, 0.8], "resolution": 32, "preroll_frames": 1}
    });
    let dir_a = sb.path("rain_a");
    let dir_b = sb.path("rain_b");
    let args = |dir: &Path, start: u32, frames: u32| -> Vec<String> {
        vec![
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "rain".into(),
            "--out-dir".into(),
            dir.to_string_lossy().into_owned(),
            "--frame-start".into(),
            start.to_string(),
            "--frames".into(),
            frames.to_string(),
            "--rain".into(),
            cfg.to_string(),
            "--json".into(),
        ]
    };
    let out = run_fluid(&sb, &args(&dir_a, 1, 2));
    let res = cmd_ok(&out, prop);
    assert_eq!(res["ok"], json!(true), "{prop}");
    assert_eq!(res["command"], json!("fluid.solve"), "{prop}");
    assert_eq!(res["scene"], json!("rain"), "{prop}");
    assert_eq!(res["preset"], json!("steady_rain"), "{prop}");
    assert_eq!(res["particles"], json!(96), "{prop}");
    assert_eq!(res["frames"], json!(2), "{prop}");
    assert_eq!(res["export"]["format"], json!("rain"), "{prop}");
    assert_eq!(res["export"]["frame_start"], json!(1), "{prop}");
    assert_eq!(res["export"]["frame_end"], json!(2), "{prop}");
    assert!(res["export"]["layers"]["rain"]["frames"] == json!(2), "{prop}: {res}");
    assert_eq!(res["export"]["layers"]["rain"]["first"], json!("rain_0001.bin"), "{prop}");

    let manifest_path = dir_a.join("rain.json");
    assert!(manifest_path.is_file(), "{prop}: manifest");
    let manifest: Value = serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    let seq = &manifest["sequence"];
    assert_eq!(seq["version"], json!(2), "{prop}: RN02 cache due to puddle");
    assert_eq!(seq["first"], json!(1), "{prop}");
    assert_eq!(seq["last"], json!(2), "{prop}");
    let samples = seq["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 2, "{prop}");
    for (i, sample) in samples.iter().enumerate() {
        let frame = 1 + i as u32;
        let frame_path = dir_a.join(format!("rain_{frame:04}.bin"));
        let bytes = fs::read(&frame_path).unwrap();
        let digest = blake3::hash(&bytes).to_string();
        assert_eq!(sample["blake3"], json!(digest), "{prop}: sample blake3 frame {frame}");
        let rn = read_rn_frame(&dir_a, frame);
        assert_eq!(rn.version, 2, "{prop}");
        assert_eq!(rn.frame, frame, "{prop}");
        assert_eq!(rn.water.len(), 2 * 32 * 32, "{prop}: puddle water plane count");
        assert!(rn.film.is_empty() && rn.beads.is_empty(), "{prop}");
        assert!(!rn.streaks.is_empty(), "{prop}: frame {frame} streaks");
        assert!(rn.streaks.len() <= 5 * 96, "{prop}: streak budget");
        let dt_shutter = (1.0 / 24.0) * (180.0 / 360.0);
        let expected_speed = 9.65 - 10.3 * (-0.6f64 * 2.0).exp();
        let mut full_exposures = 0usize;
        for s in &rn.streaks {
            // head = [x,y,z,width], tail = [x,y,z,glint], motion = [vx,vy,vz,kind]
            let head = [s[0], s[1], s[2]];
            let tail = [s[4], s[5], s[6]];
            let width = s[3];
            let glint = s[7];
            let vel = [s[8], s[9], s[10]];
            let kind = s[11];
            assert!(s.iter().all(|v| v.is_finite()), "{prop}: finite streak");
            assert!(head.iter().chain(tail.iter()).chain(vel.iter()).all(|v| v.abs() <= 1.0e4), "{prop}: bounded streak");
            assert_eq!(kind, 0.0, "{prop}: steady_rain sleet=0 emits kind 0");
            assert!((width - 0.002 * 1.85).abs() < 1.5e-4, "{prop}: fixed 2 mm projected diameter {width}");
            assert!((0.18..=1.5).contains(&glint), "{prop}: glint {glint}");
            assert!((vel[0]).abs() < 1e-3 && (vel[1]).abs() < 1e-3, "{prop}: zero wind");
            assert!((f64::from(vel[2]) + expected_speed).abs() < 0.05, "{prop}: terminal speed {} want {}", vel[2], -expected_speed);
            let travel = tail[2] - head[2];
            let max_travel = expected_speed * dt_shutter;
            assert!(travel > 0.0, "{prop}: tail above head");
            assert!(
                f64::from(travel) <= max_travel + 2e-3,
                "{prop}: shutter travel {travel} exceeds max {max_travel}"
            );
            // A full exposure starts at shutter open and ends at frame close.
            // Drops hitting the floor/puddle within the shutter, and drops born
            // at the domain top mid-shutter (wrap-newborn near z=8), expose a
            // shorter interval; every other streak must expose the full shutter.
            let fully_exposed =
                (max_travel + 2e-3..8.0 - max_travel - 2e-3).contains(&f64::from(head[2]));
            if fully_exposed {
                assert!(
                    (f64::from(travel) - max_travel).abs() < 2e-3,
                    "{prop}: shutter travel {travel} want {max_travel}"
                );
                full_exposures += 1;
            } else {
                assert!(
                    f64::from(head[2]) <= max_travel + 2e-3
                        || f64::from(head[2]) >= 8.0 - max_travel - 2e-3,
                    "{prop}: unexpected partial shutter travel {travel} at head z {}",
                    head[2]
                );
            }
            assert!((tail[0] - head[0]).abs() < 1e-3 && (tail[1] - head[1]).abs() < 1e-3, "{prop}: zero wind vertical flight");
            assert!((-1e-3..=8.001).contains(&head[2]), "{prop}: head within vertical domain");
        }
        assert!(full_exposures > 0, "{prop}: at least one full shutter exposure expected");
        for w in &rn.water {
            assert!(w.iter().all(|v| v.is_finite()), "{prop}: finite water plane");
        }
        // First half of `water` holds bulk depth (w[0] >= 0); second half is the
        // signed wave-displacement plane (precipitation/cache.rs:246-251).
        for w in &rn.water[..rn.water.len() / 2] {
            assert!(w[0] >= 0.0, "{prop}: nonnegative bulk water depth");
        }
        for f in &rn.film[..rn.film.len() / 2] {
            assert!(f.iter().all(|v| v.is_finite()), "{prop}: finite film plane");
            assert!(f[0] >= 0.0, "{prop}: nonnegative film depth");
            assert!((0.0..=1.0).contains(&f[3]), "{prop}: wet mask in [0,1]: {}", f[3]);
        }
    }
    let manifest_digest = manifest["blake3"].as_str().unwrap();
    assert_eq!(manifest_digest.len(), 64, "{prop}: manifest blake3 hex length");
    assert!(manifest_digest.chars().all(|c| c.is_ascii_hexdigit()), "{prop}");

    // Separate overlapping frame windows produce byte-identical frame 2 files.
    let out = run_fluid(&sb, &args(&dir_b, 2, 2));
    cmd_ok(&out, prop);
    let a2 = fs::read(dir_a.join("rain_0002.bin")).unwrap();
    let b2 = fs::read(dir_b.join("rain_0002.bin")).unwrap();
    assert_eq!(a2, b2, "{prop}: overlapping frame 2 must be byte-identical across separate bakes");
    assert!(dir_b.join("rain_0003.bin").is_file(), "{prop}");

    // Non-empty output directory is refused without clobbering its contents.
    let out = run_fluid(&sb, &args(&dir_a, 1, 1));
    out.assert_err(prop);
    assert_eq!(out.code, Some(2), "{prop}\n{}", out.summary());
    assert!(
        cmd_err_message(&out).contains("new or empty directory"),
        "{prop}: {}",
        out.summary()
    );
}

/// P-BB-17-12: RN03 weather traces, bead slots, condensation nucleation consistency and dew-point switch.
#[test]
#[ignore = "gpu"]
fn gpu_rain_weather_rn03_traces_and_condensation() {
    require_gpu("P-BB-17-12");
    let sb = Sandbox::new_gpu("t17-gpu-weather").unwrap();
    let prop = "P-BB-17-12";
    let cfg = json!({
        "preset": "steady_rain",
        "drops": 64,
        "min_mm": 2.0,
        "max_mm": 2.0,
        "wind": [0.0, 0.0],
        "domain_min": [-2.0, -2.0, 0.0],
        "domain_max": [2.0, 2.0, 4.0],
        "surface_drops": {
            "preset": "glass_rain",
            "origin": [-0.5, -0.5, 0.1],
            "tangent_u": [1.0, 0.0, 0.0],
            "tangent_v": [0.0, 1.0, 0.0],
            "width_m": 1.0,
            "height_m": 1.0,
            "count": 32,
            "sliding": 4,
            "subdivisions": 8,
            "preroll_frames": 2,
            "weather": {
                "resolution": [33, 33],
                "humidity": 0.9,
                "air_c": 22.0,
                "glass_c": 5.0,
                "edge_cooling_c": 3.0,
                "condensation": 32,
                "pixel_size_m": 0.0,
                "refog_time_s": 2.0,
                "dry_time_s": 6.0,
                "surface_velocity": [0.0, 0.0, 0.0],
                "surface_acceleration": [0.0, 0.0, 0.0],
                "wind_z": 0.0,
                "impact_transfer": 0.08,
                "substrate": "glass",
                "albedo": [0.1, 0.15, 0.18],
                "wiper": {
                    "pivot_m": [0.5, 0.5],
                    "radius_m": [0.05, 0.45],
                    "angles_deg": [0.0, 120.0],
                    "start_s": 0.0,
                    "duration_s": 0.2
                },
            },
        },
    });
    let dir = sb.path("weather_a");
    let out = run_fluid(
        &sb,
        &[
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "rain".into(),
            "--out-dir".into(),
            dir.to_string_lossy().into_owned(),
            "--frame-start".into(),
            "1".into(),
            "--frames".into(),
            "2".into(),
            "--rain".into(),
            cfg.to_string(),
            "--json".into(),
        ],
    );
    let res = cmd_ok(&out, prop);
    assert_eq!(res["scene"], json!("rain"), "{prop}");
    let manifest: Value = serde_json::from_slice(&fs::read(dir.join("rain.json")).unwrap()).unwrap();
    assert_eq!(manifest["sequence"]["version"], json!(3), "{prop}: RN03 weather cache");
    let mut active_condensation = 0usize;
    let mut wet_max = 0.0f32;
    let mut trace_nonuniform = false;
    for frame in 1..=2u32 {
        let rn = read_rn_frame(&dir, frame);
        assert_eq!(rn.version, 3, "{prop}");
        assert_eq!(rn.beads.len(), 32, "{prop}: bead slots");
        assert_eq!(rn.traces.len(), 33 * 33, "{prop}: weather trace grid");
        assert_eq!(rn.condensation.len(), 32, "{prop}: condensation site count");
        assert!(rn.film.is_empty() && rn.water.is_empty(), "{prop}");
        for t in &rn.traces {
            assert!(
                (0.0..=1.0).contains(&t[0]) && (0.0..=1.0).contains(&t[1]),
                "{prop}: trace range {t:?}"
            );
            wet_max = wet_max.max(t[1]);
        }
        let first = rn.traces[0];
        trace_nonuniform |= rn.traces.iter().any(|t| (t[0] - first[0]).abs() > 1e-6 || (t[1] - first[1]).abs() > 1e-6);
        for c in &rn.condensation {
            let [u, v, volume, radius] = *c;
            assert!(
                (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v),
                "{prop}: condensation uv {c:?}"
            );
            if volume > 0.0 {
                assert!(
                    (0.00005_f32.next_down()..=0.0008_f32.next_up()).contains(&radius),
                    "{prop}: active condensation radius {radius}"
                );
                active_condensation += 1;
            } else {
                assert_eq!(volume, 0.0, "{prop}");
                assert_eq!(radius, 0.0, "{prop}: inactive site must be zero {c:?}");
            }
        }
        for b in &rn.beads {
            assert!(b.iter().all(|v| v.is_finite()), "{prop}: finite bead");
            assert!(b[2] >= 0.0 && b[3] >= 0.0, "{prop}: bead volume/radius");
            assert!((b[2] == 0.0) == (b[3] == 0.0), "{prop}: bead volume/radius pairing");
            assert!(b[6] == 0.0 || b[6] == 1.0, "{prop}: sliding flag");
        }
    }
    assert!(wet_max > 0.0, "{prop}: rain impacts must wet the weather pane");
    assert!(trace_nonuniform, "{prop}: weather traces must vary spatially");
    assert!(
        active_condensation > 0,
        "{prop}: cold glass below dew point must nucleate condensation sites"
    );
    // A warm pane above the dew point must nucleate no condensation.
    let mut warm = cfg.clone();
    warm["surface_drops"]["weather"]["glass_c"] = json!(45.0);
    let warm_dir = sb.path("weather_warm");
    let out = run_fluid(
        &sb,
        &[
            "fluid".into(),
            "solve".into(),
            "--scene".into(),
            "rain".into(),
            "--out-dir".into(),
            warm_dir.to_string_lossy().into_owned(),
            "--frame-start".into(),
            "1".into(),
            "--frames".into(),
            "1".into(),
            "--rain".into(),
            warm.to_string(),
            "--json".into(),
        ],
    );
    cmd_ok(&out, prop);
    let rn = read_rn_frame(&warm_dir, 1);
    assert!(
        rn.condensation.iter().all(|c| c[2] == 0.0 && c[3] == 0.0),
        "{prop}: warm glass above dew point must stay free of condensation"
    );
}