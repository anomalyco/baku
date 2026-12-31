// SPDX-FileCopyrightText: 2001-2002 NaN Holding BV
// SPDX-FileCopyrightText: 2026 Baku contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//! Legacy Blender Tex Clouds (ORIGINAL_PERLIN, scalar) evaluated on the CPU
//! for the Displace modifier.
//!
//! Faithful port of Blender 5.3:
//! - `source/blender/blenlib/intern/noise_c.cc`: `g_perlin_data_ub`,
//!   `g_perlin_data_v3`, `noise3_perlin`, `orgPerlinNoiseU`,
//!   `BLI_noise_generic_turbulence`.
//! - `source/blender/render/intern/texture_procedural.cc`: `clouds`.
//! - `source/blender/render/intern/texture_common.h`: `BRICONT`.
//! - `source/blender/modifiers/intern/MOD_displace.cc` and
//!   `MOD_util.cc`: local-space texture coordinates and displacement.
//!
//! The permutation and gradient tables are Blender's unmodified original
//! Perlin tables. The displacement still evaluates local-space coordinates
//! and true angle-weighted vertex normals, matching Blender.

use anyhow::ensure;
use ba_data_abi::blend::{Blend, scene::ModifierSummary};
use ba_geonodes_gpu::{Engine, Mesh, Vec4};

const TEX_CLOUDS: i64 = 1;
const TEX_STDPERLIN: i64 = 1;
const TEX_DEFAULT: i64 = 0;
const TEX_COLORBAND: i64 = 1;
const TEX_NO_CLAMP: i64 = 1 << 10;

#[derive(Clone, Copy, Debug)]
pub(super) enum Direction {
    X,
    Y,
    Z,
    Normal,
}

#[derive(Clone, Debug)]
pub(super) struct Clouds {
    pub(super) direction: Direction,
    pub(super) strength: f32,
    pub(super) midlevel: f32,
    scale: f32,
    pub(super) detail: u32,
    hard: bool,
    contrast: f32,
    bright: f32,
    clamp: bool,
}

pub(super) fn decode(file: &Blend<'_>, m: &ModifierSummary) -> Option<Clouds> {
    let v = file.get(m.old)?;
    if v.ty() != "DisplaceModifierData"
        || v.int("texmapping") != 0
        || v.int("space") != 0
        || !v.string("defgrp_name").is_empty()
    {
        return None;
    }
    let direction = match v.int("direction") {
        0 => Direction::X,
        1 => Direction::Y,
        2 => Direction::Z,
        3 => Direction::Normal,
        _ => return None,
    };
    let strength = v.float("strength");
    let midlevel = v.float("midlevel");
    if !strength.is_finite() || !midlevel.is_finite() || v.ptr("texture") == 0 {
        return None;
    }
    let tex = v.follow("texture")?;
    let flag = tex.int("flag");
    if tex.ty() != "Tex"
        || tex.int("use_nodes") != 0
        || tex.int("type") != TEX_CLOUDS
        || tex.int("stype") != TEX_DEFAULT
        || tex.int("noisebasis") != TEX_STDPERLIN
        || flag & TEX_COLORBAND != 0
    {
        return None;
    }
    let hard = match tex.int("noisetype") {
        0 => false,
        1 => true,
        _ => return None,
    };
    let depth = tex.int("noisedepth");
    if !(0..=30).contains(&depth) {
        return None;
    }
    let noise_size = tex.float("noisesize");
    let contrast = tex.float("contrast");
    let bright = tex.float("bright");
    if !noise_size.is_finite() || noise_size <= 0.0 || !contrast.is_finite() || !bright.is_finite()
    {
        return None;
    }
    let scale = 1.0 / noise_size;
    if !scale.is_finite() {
        return None;
    }
    Some(Clouds {
        direction,
        strength,
        midlevel,
        scale,
        detail: depth as u32,
        hard,
        contrast,
        bright,
        clamp: flag & TEX_NO_CLAMP == 0,
    })
}

impl Clouds {
    fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            self.strength.is_finite()
                && self.midlevel.is_finite()
                && self.scale.is_finite()
                && self.scale > 0.0
                && self.detail <= 30
                && self.contrast.is_finite()
                && self.bright.is_finite(),
            "invalid clouds displacement settings"
        );
        Ok(())
    }

    fn value(&self, p: [f32; 3]) -> f32 {
        let mut tin = turbulence(p, self.scale, self.detail, self.hard);
        tin = (tin - 0.5) * self.contrast + self.bright - 0.5;
        if self.clamp {
            tin = tin.clamp(0., 1.);
        }
        tin
    }
}

pub(super) fn apply(engine: &Engine, cage: &Mesh, settings: &Clouds) -> anyhow::Result<Mesh> {
    settings.validate()?;
    cage.validate()?;
    if cage.vertex_count() == 0 || settings.strength == 0.0 {
        return Ok(cage.clone());
    }
    let positions = cage.positions.cpu()?;
    let normals = cage.normals.cpu()?;
    let mut displaced = Vec::with_capacity(positions.len());
    for (position, normal) in positions.iter().zip(normals) {
        let p = position.truncate();
        let value = settings.value(p.to_array());
        let delta = (value - settings.midlevel) * settings.strength;
        let delta = if delta.is_finite() { delta } else { 0.0 };
        let mut moved = p.to_array();
        match settings.direction {
            Direction::X => moved[0] += delta,
            Direction::Y => moved[1] += delta,
            Direction::Z => moved[2] += delta,
            Direction::Normal => {
                let direction = normal.truncate().to_array();
                moved[0] += direction[0] * delta;
                moved[1] += direction[1] * delta;
                moved[2] += direction[2] * delta;
            }
        }
        displaced.push(Vec4::new(moved[0], moved[1], moved[2], 1.0));
    }
    let positions = engine.upload(&displaced)?;
    cage.with_positions(engine, positions)
}

// Transcribed from Blender's `BLI_noise_generic_turbulence` with
// `orgPerlinNoiseU`: octaves reuse one reciprocal noise size and are scaled
// by powers of two before each sample.
fn turbulence(p: [f32; 3], scale: f32, detail: u32, hard: bool) -> f32 {
    let x = p[0] * scale;
    let y = p[1] * scale;
    let z = p[2] * scale;
    let mut sum = 0.0;
    let mut amp = 1.0;
    let mut fscale = 1.0;
    for _ in 0..=detail {
        let mut t = 0.5 + 0.5 * noise3_perlin([fscale * x, fscale * y, fscale * z]);
        if hard {
            t = (2.0 * t - 1.0).abs();
        }
        sum += t * amp;
        amp *= 0.5;
        fscale *= 2.0;
    }
    let normalization = (1u64 << detail) as f32 / ((1u64 << (detail + 1)) - 1) as f32;
    sum *= normalization;
    sum
}

#[inline]
fn setup(val: f32) -> (usize, usize, f32, f32) {
    let t = val + 10000.0;
    let b0 = ((t as i32) & 255) as usize;
    let b1 = (b0 + 1) & 255;
    let r0 = t - t.floor();
    let r1 = r0 - 1.0;
    (b0, b1, r0, r1)
}

#[inline]
fn lerp(t: f32, a: f32, b: f32) -> f32 {
    a + t * (b - a)
}

#[inline]
fn value_at(q: [f32; 3], rx: f32, ry: f32, rz: f32) -> f32 {
    rx * q[0] + ry * q[1] + rz * q[2]
}

#[inline]
fn surve(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

// Blender's `noise3_perlin` from the original Perlin tables. The byte
// permutation and gradient vector arrays are duplicated in Blender to 512
// entries; all indices are masked to 256 here, which reads the same rows.
fn noise3_perlin(vec: [f32; 3]) -> f32 {
    let (bx0, bx1, rx0, rx1) = setup(vec[0]);
    let (by0, by1, ry0, ry1) = setup(vec[1]);
    let (bz0, bz1, rz0, rz1) = setup(vec[2]);

    let i = PERM[bx0] as usize;
    let j = PERM[bx1] as usize;
    let b00 = PERM[(i + by0) & 255] as usize;
    let b10 = PERM[(j + by0) & 255] as usize;
    let b01 = PERM[(i + by1) & 255] as usize;
    let b11 = PERM[(j + by1) & 255] as usize;

    let sx = surve(rx0);
    let sy = surve(ry0);
    let sz = surve(rz0);

    let mut q = GRAD[(b00 + bz0) & 255];
    let u = value_at(q, rx0, ry0, rz0);
    q = GRAD[(b10 + bz0) & 255];
    let v = value_at(q, rx1, ry0, rz0);
    let mut a = lerp(sx, u, v);

    q = GRAD[(b01 + bz0) & 255];
    let u = value_at(q, rx0, ry1, rz0);
    q = GRAD[(b11 + bz0) & 255];
    let v = value_at(q, rx1, ry1, rz0);
    let mut b = lerp(sx, u, v);

    let c = lerp(sy, a, b);

    q = GRAD[(b00 + bz1) & 255];
    let u = value_at(q, rx0, ry0, rz1);
    q = GRAD[(b10 + bz1) & 255];
    let v = value_at(q, rx1, ry0, rz1);
    a = lerp(sx, u, v);

    q = GRAD[(b01 + bz1) & 255];
    let u = value_at(q, rx0, ry1, rz1);
    q = GRAD[(b11 + bz1) & 255];
    let v = value_at(q, rx1, ry1, rz1);
    b = lerp(sx, u, v);

    let d = lerp(sy, a, b);
    1.5 * lerp(sz, c, d)
}

// First 256 entries of `g_perlin_data_ub` and `g_perlin_data_v3`.
const PERM: [u8; 256] = [
    0xa2, 0xa0, 0x19, 0x3b, 0xf8, 0xeb, 0xaa, 0xee, 0xf3, 0x1c, 0x67, 0x28, 0x1d, 0xed, 0x00, 0xde,
    0x95, 0x2e, 0xdc, 0x3f, 0x3a, 0x82, 0x35, 0x4d, 0x6c, 0xba, 0x36, 0xd0, 0xf6, 0x0c, 0x79, 0x32,
    0xd1, 0x59, 0xf4, 0x08, 0x8b, 0x63, 0x89, 0x2f, 0xb8, 0xb4, 0x97, 0x83, 0xf2, 0x8f, 0x18, 0xc7,
    0x51, 0x14, 0x65, 0x87, 0x48, 0x20, 0x42, 0xa8, 0x80, 0xb5, 0x40, 0x13, 0xb2, 0x22, 0x7e, 0x57,
    0xbc, 0x7f, 0x6b, 0x9d, 0x86, 0x4c, 0xc8, 0xdb, 0x7c, 0xd5, 0x25, 0x4e, 0x5a, 0x55, 0x74, 0x50,
    0xcd, 0xb3, 0x7a, 0xbb, 0xc3, 0xcb, 0xb6, 0xe2, 0xe4, 0xec, 0xfd, 0x98, 0x0b, 0x96, 0xd3, 0x9e,
    0x5c, 0xa1, 0x64, 0xf1, 0x81, 0x61, 0xe1, 0xc4, 0x24, 0x72, 0x49, 0x8c, 0x90, 0x4b, 0x84, 0x34,
    0x38, 0xab, 0x78, 0xca, 0x1f, 0x01, 0xd7, 0x93, 0x11, 0xc1, 0x58, 0xa9, 0x31, 0xf9, 0x44, 0x6d,
    0xbf, 0x33, 0x9c, 0x5f, 0x09, 0x94, 0xa3, 0x85, 0x06, 0xc6, 0x9a, 0x1e, 0x7b, 0x46, 0x15, 0x30,
    0x27, 0x2b, 0x1b, 0x71, 0x3c, 0x5b, 0xd6, 0x6f, 0x62, 0xac, 0x4f, 0xc2, 0xc0, 0x0e, 0xb1, 0x23,
    0xa7, 0xdf, 0x47, 0xb0, 0x77, 0x69, 0x05, 0xe9, 0xe6, 0xe7, 0x76, 0x73, 0x0f, 0xfe, 0x6e, 0x9b,
    0x56, 0xef, 0x12, 0xa5, 0x37, 0xfc, 0xae, 0xd9, 0x03, 0x8e, 0xdd, 0x10, 0xb9, 0xce, 0xc9, 0x8d,
    0xda, 0x2a, 0xbd, 0x68, 0x17, 0x9f, 0xbe, 0xd4, 0x0a, 0xcc, 0xd2, 0xe8, 0x43, 0x3d, 0x70, 0xb7,
    0x02, 0x7d, 0x99, 0xd8, 0x0d, 0x60, 0x8a, 0x04, 0x2c, 0x3e, 0x92, 0xe5, 0xaf, 0x53, 0x07, 0xe0,
    0x29, 0xa6, 0xc5, 0xe3, 0xf5, 0xf7, 0x4a, 0x41, 0x26, 0x6a, 0x16, 0x5e, 0x52, 0x2d, 0x21, 0xad,
    0xf0, 0x91, 0xff, 0xea, 0x54, 0xfa, 0x66, 0x1a, 0x45, 0x39, 0xcf, 0x75, 0xa4, 0x88, 0xfb, 0x5d,
];

const GRAD: [[f32; 3]; 256] = [
    [0.33783, 0.715698, -0.611206],
    [-0.944031, -0.326599, -0.045624],
    [-0.101074, -0.416443, -0.903503],
    [0.799286, 0.49411, -0.341949],
    [-0.854645, 0.518036, 0.033936],
    [0.42514, -0.437866, -0.792114],
    [-0.358948, 0.597046, 0.717377],
    [-0.985413, 0.144714, 0.089294],
    [-0.601776, -0.33728, -0.723907],
    [-0.449921, 0.594513, 0.666382],
    [0.208313, -0.10791, 0.972076],
    [0.575317, 0.060425, 0.815643],
    [0.293365, -0.875702, -0.383453],
    [0.293762, 0.465759, 0.834686],
    [-0.846008, -0.233398, -0.47934],
    [-0.115814, 0.143036, -0.98291],
    [0.204681, -0.949036, -0.239532],
    [0.946716, -0.263947, 0.184326],
    [-0.235596, 0.573822, 0.784332],
    [0.203705, -0.372253, -0.905487],
    [0.756989, -0.651031, 0.055298],
    [0.497803, 0.814697, -0.297363],
    [-0.16214, 0.063995, -0.98468],
    [-0.329254, 0.834381, 0.441925],
    [0.703827, -0.527039, -0.476227],
    [0.956421, 0.266113, 0.119781],
    [0.480133, 0.482849, 0.7323],
    [-0.18631, 0.961212, -0.203125],
    [-0.748474, -0.656921, -0.090393],
    [-0.085052, -0.165253, 0.982544],
    [-0.76947, 0.628174, -0.115234],
    [0.383148, 0.537659, 0.751068],
    [0.616486, -0.668488, -0.415924],
    [-0.259979, -0.630005, 0.73175],
    [0.570953, -0.087952, 0.816223],
    [-0.458008, 0.023254, 0.888611],
    [-0.196167, 0.976563, -0.088287],
    [-0.263885, -0.69812, -0.665527],
    [0.437134, -0.892273, -0.112793],
    [-0.621674, -0.230438, 0.748566],
    [0.232422, 0.900574, -0.367249],
    [0.22229, -0.796143, 0.562744],
    [-0.665497, -0.73764, 0.11377],
    [0.670135, 0.704803, 0.232605],
    [0.895599, 0.429749, -0.114655],
    [-0.11557, -0.474243, 0.872742],
    [0.621826, 0.604004, -0.498444],
    [-0.832214, 0.012756, 0.55426],
    [-0.702484, 0.705994, -0.089661],
    [-0.692017, 0.649292, 0.315399],
    [-0.175995, -0.977997, 0.111877],
    [0.096954, -0.04953, 0.994019],
    [0.635284, -0.606689, -0.477783],
    [-0.261261, -0.607422, -0.750153],
    [0.983276, 0.165436, 0.075958],
    [-0.29837, 0.404083, -0.864655],
    [-0.638672, 0.507721, 0.578156],
    [0.388214, 0.412079, 0.824249],
    [0.556183, -0.208832, 0.804352],
    [0.778442, 0.562012, 0.27951],
    [-0.616577, 0.781921, -0.091522],
    [0.196289, 0.051056, 0.979187],
    [-0.121216, 0.207153, -0.970734],
    [-0.173401, -0.384735, 0.906555],
    [0.161499, -0.723236, -0.671387],
    [0.178497, -0.006226, -0.983887],
    [-0.126038, 0.15799, 0.97934],
    [0.830475, -0.024811, 0.556458],
    [-0.510132, -0.76944, 0.384247],
    [0.81424, 0.200104, -0.544891],
    [-0.112549, -0.393311, -0.912445],
    [0.56189, 0.152222, -0.813049],
    [0.198914, -0.254517, -0.946381],
    [-0.41217, 0.690979, -0.593811],
    [-0.407257, 0.324524, 0.853668],
    [-0.690186, 0.366119, -0.624115],
    [-0.428345, 0.844147, -0.322296],
    [-0.21228, -0.297546, -0.930756],
    [-0.273071, 0.516113, 0.811798],
    [0.928314, 0.371643, 0.007233],
    [0.785828, -0.479218, -0.390778],
    [-0.704895, 0.058929, 0.706818],
    [0.173248, 0.203583, 0.963562],
    [0.422211, -0.904297, -0.062469],
    [-0.363312, -0.182465, 0.913605],
    [0.254028, -0.552307, -0.793945],
    [-0.28891, -0.765747, -0.574554],
    [0.058319, 0.291382, 0.954803],
    [0.946136, -0.303925, 0.111267],
    [-0.078156, 0.443695, -0.892731],
    [0.182098, 0.89389, 0.409515],
    [-0.680298, -0.213318, 0.701141],
    [0.062469, 0.848389, -0.525635],
    [-0.72879, -0.641846, 0.238342],
    [-0.88089, 0.427673, 0.202637],
    [-0.532501, -0.21405, 0.818878],
    [0.948975, -0.305084, 0.07962],
    [0.925446, 0.374664, 0.055817],
    [0.820923, 0.565491, 0.079102],
    [0.25882, 0.099792, -0.960724],
    [-0.294617, 0.910522, 0.289978],
    [0.137115, 0.320038, -0.937408],
    [-0.908386, 0.345276, -0.235718],
    [-0.936218, 0.138763, 0.322754],
    [0.366577, 0.925934, -0.090637],
    [0.309296, -0.686829, -0.657684],
    [0.66983, 0.024445, 0.742065],
    [-0.917999, -0.059113, -0.392059],
    [0.365509, 0.462158, -0.807922],
    [0.083374, 0.996399, -0.014801],
    [0.593842, 0.253143, -0.763672],
    [0.974976, -0.165466, 0.148285],
    [0.918976, 0.137299, 0.369537],
    [0.294952, 0.694977, 0.655731],
    [0.943085, 0.152618, -0.295319],
    [0.58783, -0.598236, 0.544495],
    [0.203796, 0.678223, 0.705994],
    [-0.478821, -0.661011, 0.577667],
    [0.719055, -0.1698, -0.673828],
    [-0.132172, -0.965332, 0.225006],
    [-0.981873, -0.14502, 0.121979],
    [0.763458, 0.579742, 0.284546],
    [-0.893188, 0.079681, 0.442474],
    [-0.795776, -0.523804, 0.303802],
    [0.734955, 0.67804, -0.007446],
    [0.15506, 0.986267, -0.056183],
    [0.258026, 0.571503, -0.778931],
    [-0.681549, -0.702087, -0.206116],
    [-0.96286, -0.177185, 0.203613],
    [-0.470978, -0.515106, 0.716095],
    [-0.740326, 0.57135, 0.354095],
    [-0.56012, -0.824982, -0.074982],
    [-0.507874, 0.753204, 0.417969],
    [-0.503113, 0.038147, 0.863342],
    [0.594025, 0.673553, -0.439758],
    [-0.119873, -0.005524, -0.992737],
    [0.098267, -0.213776, 0.971893],
    [-0.615631, 0.643951, 0.454163],
    [0.896851, -0.441071, 0.032166],
    [-0.555023, 0.750763, -0.358093],
    [0.398773, 0.304688, 0.864929],
    [-0.722961, 0.303589, 0.620544],
    [-0.63559, -0.621948, -0.457306],
    [-0.293243, 0.072327, 0.953278],
    [-0.491638, 0.661041, -0.566772],
    [-0.304199, -0.572083, -0.761688],
    [0.908081, -0.398956, 0.127014],
    [-0.523621, -0.549683, -0.650848],
    [-0.932922, -0.19986, 0.299408],
    [0.099426, 0.140869, 0.984985],
    [-0.020325, -0.999756, -0.002319],
    [0.952667, 0.280853, -0.11615],
    [-0.971893, 0.082581, 0.220337],
    [0.65921, 0.705292, -0.260651],
    [0.733063, -0.175537, 0.657043],
    [-0.555206, 0.429504, -0.712189],
    [0.400421, -0.89859, 0.179352],
    [0.750885, -0.19696, 0.630341],
    [0.785675, -0.569336, 0.241821],
    [-0.058899, -0.464111, 0.883789],
    [0.129608, -0.94519, 0.299622],
    [-0.357819, 0.907654, 0.219238],
    [-0.842133, -0.439117, -0.312927],
    [-0.313477, 0.84433, 0.434479],
    [-0.241211, 0.053253, 0.968994],
    [0.063873, 0.823273, 0.563965],
    [0.476288, 0.862152, -0.172516],
    [0.620941, -0.298126, 0.724915],
    [0.25238, -0.749359, -0.612122],
    [-0.577545, 0.386566, 0.718994],
    [-0.406342, -0.737976, 0.538696],
    [0.04718, 0.556305, 0.82959],
    [-0.802856, 0.587463, 0.101166],
    [-0.707733, -0.705963, 0.026428],
    [0.374908, 0.68457, 0.625092],
    [0.472137, 0.208405, -0.856506],
    [-0.703064, -0.581085, -0.409821],
    [-0.417206, -0.736328, 0.532623],
    [-0.447876, -0.20285, -0.870728],
    [0.086945, -0.990417, 0.107086],
    [0.183685, 0.018341, -0.982788],
    [0.560638, -0.428864, 0.708282],
    [0.296722, -0.952576, -0.0672],
    [0.135773, 0.990265, 0.030243],
    [-0.068787, 0.654724, 0.752686],
    [0.762604, -0.551758, 0.337585],
    [-0.819611, -0.407684, 0.402466],
    [-0.727844, -0.55072, -0.408539],
    [-0.855774, -0.480011, 0.19281],
    [0.693176, -0.079285, 0.716339],
    [0.226013, 0.650116, -0.725433],
    [0.246704, 0.953369, -0.173553],
    [-0.970398, -0.239227, -0.03244],
    [0.136383, -0.394318, 0.908752],
    [0.813232, 0.558167, 0.164368],
    [0.40451, 0.549042, -0.731323],
    [-0.380249, -0.566711, 0.730865],
    [0.022156, 0.932739, 0.359741],
    [0.00824, 0.996552, -0.082306],
    [0.956635, -0.065338, -0.283722],
    [-0.743561, 0.008209, 0.668579],
    [-0.859589, -0.509674, 0.035767],
    [-0.852234, 0.363678, -0.375977],
    [-0.201965, -0.970795, -0.12915],
    [0.313477, 0.947327, 0.06546],
    [-0.254028, -0.528259, 0.81015],
    [0.628052, 0.601105, 0.49411],
    [-0.494385, 0.868378, 0.037933],
    [0.275635, -0.086426, 0.957336],
    [-0.197937, 0.468903, -0.860748],
    [0.895599, 0.399384, 0.195801],
    [0.560791, 0.825012, -0.069214],
    [0.304199, -0.849487, 0.43103],
    [0.096375, 0.93576, 0.339111],
    [-0.051422, 0.408966, -0.911072],
    [0.330444, 0.942841, -0.042389],
    [-0.452362, -0.786407, 0.420563],
    [0.134308, -0.933472, -0.332489],
    [0.80191, -0.566711, -0.188934],
    [-0.987946, -0.105988, 0.112518],
    [-0.24408, 0.892242, -0.379791],
    [-0.920502, 0.229095, -0.316376],
    [0.7789, 0.325958, 0.535706],
    [-0.912872, 0.185211, -0.36377],
    [-0.184784, 0.565369, -0.803833],
    [-0.018463, 0.119537, 0.992615],
    [-0.259247, -0.935608, 0.239532],
    [-0.82373, -0.449127, -0.345947],
    [-0.433105, 0.659515, 0.614349],
    [-0.822754, 0.378845, -0.423676],
    [0.687195, -0.674835, -0.26889],
    [-0.246582, -0.800842, 0.545715],
    [-0.729187, -0.207794, 0.651978],
    [0.653534, -0.610443, -0.447388],
    [0.492584, -0.023346, 0.869934],
    [0.609039, 0.009094, -0.79306],
    [0.962494, -0.271088, -0.00885],
    [0.2659, -0.004913, 0.963959],
    [0.651245, 0.553619, -0.518951],
    [0.280548, -0.84314, 0.458618],
    [-0.175293, -0.983215, 0.049805],
    [0.035339, -0.979919, 0.196045],
    [-0.982941, 0.164307, -0.082245],
    [0.233734, -0.97226, -0.005005],
    [-0.747253, -0.611328, 0.260437],
    [0.645599, 0.592773, 0.481384],
    [0.117706, -0.949524, -0.29068],
    [-0.535004, -0.791901, -0.294312],
    [-0.627167, -0.214447, 0.748718],
    [-0.047974, -0.813477, -0.57959],
    [-0.175537, 0.477264, -0.860992],
    [0.738556, -0.414246, -0.53183],
    [0.562561, -0.704071, 0.433289],
    [-0.754944, 0.64801, -0.100586],
    [0.114716, 0.044525, -0.992371],
    [0.966003, 0.244873, -0.082764],
];

#[cfg(test)]
mod tests {
    use super::*;
    use ba_geonodes_gpu::{Topology, Vec2, Vec3};

    fn stock_clouds(noise_size: f32, depth: u32, hard: bool) -> Clouds {
        Clouds {
            direction: Direction::Normal,
            strength: 1.0,
            midlevel: 0.0,
            scale: 1.0 / noise_size,
            detail: depth,
            hard,
            contrast: 1.0,
            bright: 1.0,
            clamp: false,
        }
    }

    // Scalar texture evaluations captured from stock Blender 5.3
    // (Texture.evaluate, CLOUDS, ORIGINAL_PERLIN, default contrast/brightness
    // and use_clamp=False). Points cover negative coordinates and all octaves.
    const STOCK_POINTS: [[f32; 3]; 13] = [
        [0.0, 0.0, 0.0],
        [0.29, 0.0, 0.625],
        [-0.29, 0.0, 0.625],
        [0.17, -0.65, 0.05],
        [0.123456, -0.234567, 0.345678],
        [-1.0, -0.9354838, 0.0],
        [314159. / 100000., -271828. / 100000., 141421. / 100000.],
        [10.25, 20.5, -7.125],
        [-9999.25, 10000.75, -10001.5],
        [0.5, 0.5, 0.5],
        [1.0, 1.0, 1.0],
        [-0.0001, 0.0001, 0.0002],
        [100.3, -200.7, 300.1],
    ];

    fn check_stock(noise_size: f32, depth: u32, hard: bool, expected: [u32; 13]) {
        let settings = stock_clouds(noise_size, depth, hard);
        for (index, point) in STOCK_POINTS.iter().enumerate() {
            let got = settings.value(*point).to_bits();
            assert_eq!(
                got, expected[index],
                "stock sample {index} differs: got 0x{got:08x}, expected 0x{:08x}",
                expected[index]
            );
        }
    }

    #[test]
    fn matches_stock_blender_clouds_samples() {
        check_stock(
            0.32,
            2,
            false,
            [
                0x3f000000, 0x3f0faf2c, 0x3eeeb85c, 0x3e7cb748, 0x3f00074a, 0x3f13ac52, 0x3f026aa2,
                0x3f05491c, 0x3f01a24c, 0x3f04dd0c, 0x3f13a478, 0x3f000d90, 0x3f0f5c34,
            ],
        );
        check_stock(
            1.0,
            0,
            false,
            [
                0x3f000000, 0x3ec9e6be, 0x3eff0ea0, 0x3ed7cf02, 0x3ed279d0, 0x3efe776a, 0x3ee3cca8,
                0x3ea781dc, 0x3f16f7cc, 0x3ef1ac22, 0x3f000000, 0x3f000000, 0x3ef26d00,
            ],
        );
        check_stock(
            1.0,
            3,
            false,
            [
                0x3f000000, 0x3ee55348, 0x3f118a1c, 0x3ee4250e, 0x3ed02262, 0x3eecb8b0, 0x3ee84ea0,
                0x3ed9b160, 0x3f0c0cf0, 0x3ef85bd0, 0x3f000000, 0x3f000304, 0x3ee48cf0,
            ],
        );
        check_stock(
            0.5,
            22,
            false,
            [
                0x3f000000, 0x3f017230, 0x3f239996, 0x3efa4f60, 0x3edaef9e, 0x3edd5c02, 0x3eeaf46a,
                0x3f08555c, 0x3eff40ee, 0x3f000000, 0x3f000000, 0x3f000996, 0x3ed2e528,
            ],
        );
        check_stock(
            2.5,
            4,
            true,
            [
                0x00000000, 0x3df182f8, 0x3ded9fc0, 0x3e1e8648, 0x3db77bd0, 0x3ec22454, 0x3ea8b6c8,
                0x3e681de8, 0x3eb678ac, 0x3e417ae0, 0x3e02701c, 0x38030000, 0x3e0e9210,
            ],
        );
    }

    fn angle_weighted_normals(positions: &[Vec4], topology: &Topology) -> Vec<[f32; 3]> {
        fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
            [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
        }
        fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        }
        fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
            a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        }
        fn normalize(v: [f64; 3]) -> [f64; 3] {
            let length = dot(v, v).sqrt();
            [v[0] / length, v[1] / length, v[2] / length]
        }
        let point = |index: u32| {
            let p = positions[index as usize].truncate();
            [p.x as f64, p.y as f64, p.z as f64]
        };
        let mut sums = vec![[0.0; 3]; positions.len()];
        for face in topology.faces() {
            let origin = point(face[0]);
            let mut normal = [0.0; 3];
            for pair in face[1..].windows(2) {
                let a = sub(point(pair[0]), origin);
                let b = sub(point(pair[1]), origin);
                let n = cross(a, b);
                for k in 0..3 {
                    normal[k] += n[k];
                }
            }
            let normal = normalize(normal);
            for (corner, &vertex) in face.iter().enumerate() {
                let previous = face[(corner + face.len() - 1) % face.len()];
                let next = face[(corner + 1) % face.len()];
                let center = point(vertex);
                let u = normalize(sub(point(previous), center));
                let v = normalize(sub(point(next), center));
                let angle = dot(u, v).clamp(-1.0, 1.0).acos();
                for k in 0..3 {
                    sums[vertex as usize][k] += normal[k] * angle;
                }
            }
        }
        sums.into_iter()
            .map(|sum| {
                let n = normalize(sum);
                [n[0] as f32, n[1] as f32, n[2] as f32]
            })
            .collect()
    }

    #[test]
    fn apply_preserves_uvs_and_recomputes_angle_weighted_normals() -> anyhow::Result<()> {
        let engine = Engine::cpu();
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.2, 0.0, 0.0),
            Vec3::new(0.15, 0.8, 0.05),
            Vec3::new(0.2, 0.1, 0.9),
        ];
        let mut topology = Topology::default();
        for face in [&[0u32, 2, 1][..], &[0, 1, 3], &[1, 2, 3], &[2, 0, 3]] {
            topology.push(face);
        }
        let uvs = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.25),
            Vec2::new(0.5, 1.0),
            Vec2::new(-0.25, 0.75),
        ];
        let before = Mesh::new(&engine, &positions, topology, &uvs)?;
        let settings = super::Clouds {
            direction: Direction::Normal,
            strength: 0.05,
            midlevel: 0.5,
            scale: 1.0 / 0.32,
            detail: 2,
            hard: false,
            contrast: 1.0,
            bright: 1.0,
            clamp: false,
        };
        let after = apply(&engine, &before, &settings)?;
        assert_eq!(engine.download(&before.uvs)?, engine.download(&after.uvs)?);
        assert_eq!(after.topology.indices, before.topology.indices);
        assert_eq!(after.topology.face_offsets, before.topology.face_offsets);

        let before_positions = engine.download(&before.positions)?;
        let before_normals = engine.download(&before.normals)?;
        let after_positions = engine.download(&after.positions)?;
        let after_normals = engine.download(&after.normals)?;
        let mut changed = false;
        for i in 0..before.vertex_count() {
            let p = before_positions[i].truncate();
            let n = before_normals[i].truncate();
            let delta = (settings.value(p.to_array()) - settings.midlevel) * settings.strength;
            let moved = p.to_array();
            let direction = n.to_array();
            let expected = [
                moved[0] + direction[0] * delta,
                moved[1] + direction[1] * delta,
                moved[2] + direction[2] * delta,
            ];
            let got = after_positions[i].truncate().to_array();
            for k in 0..3 {
                assert!((got[k] - expected[k]).abs() < 1e-6, "vertex {i}");
            }
            changed |= (after_normals[i].truncate() - n).length() > 1e-4;
        }
        assert!(changed, "displacement must update normals");

        let weighted = angle_weighted_normals(&after_positions, &after.topology);
        for i in 0..before.vertex_count() {
            let got = after_normals[i].truncate().to_array();
            let expected = weighted[i];
            let alignment = (0..3).map(|k| got[k] * expected[k]).sum::<f32>();
            assert!(alignment > 0.99999, "normal {i} is not angle weighted");
        }
        Ok(())
    }
}
