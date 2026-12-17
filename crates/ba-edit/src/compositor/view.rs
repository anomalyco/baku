//! Blender 5.3 display transforms sampled with OpenColorIO 2.5.1.
//! See README.md for the shaper, baker inputs and packing convention.
use super::*;
use std::{io::Read, sync::OnceLock};

pub(super) fn lut(look: Option<Look>) -> &'static [[f32; 4]] {
    static TABLES: [OnceLock<Vec<[f32; 4]>>; 4] = [const { OnceLock::new() }; 4];
    let Some(look) = look else { return &[[0.; 4]] };
    TABLES[look as usize].get_or_init(|| {
        let data: &[u8] = match look {
            Look::Agx => include_bytes!("agx.lut.gz"),
            Look::AgxPunchy => include_bytes!("punchy.lut.gz"),
            Look::AgxMediumHighContrast => include_bytes!("contrast.lut.gz"),
            Look::Aces => include_bytes!("aces.lut.gz"),
        };
        let mut bytes = Vec::new();
        flate2::read::GzDecoder::new(data)
            .read_to_end(&mut bytes)
            .unwrap();
        assert_eq!(bytes.len(), 65 * 65 * 65 * 6);
        let mut prev = [0u16; 3];
        bytes
            .as_chunks::<6>()
            .0
            .iter()
            .map(|rgb| {
                let mut v = [0.; 4];
                for i in 0..3 {
                    prev[i] =
                        prev[i].wrapping_add(u16::from_le_bytes([rgb[i * 2], rgb[i * 2 + 1]]));
                    v[i] = prev[i] as f32 / 65535.;
                }
                v
            })
            .collect()
    })
}

pub(super) fn display(v: Vec3, table: &[[f32; 4]]) -> Vec3 {
    if table.len() == 1 {
        return v.clamp(Vec3::ZERO, Vec3::ONE).map(|x| {
            if x <= 0.0031308 {
                12.92 * x
            } else {
                1.055 * x.powf(1. / 2.4) - 0.055
            }
        });
    }
    // Tetrahedral interpolation: walk the cube along decreasing fractions.
    let pos = v
        .map(|x| ((x.max(0.) + 1. / 4096.).log2() + 12.) * (64. / 24.))
        .clamp(Vec3::ZERO, Vec3::splat(64.));
    let base = pos.floor().min(Vec3::splat(63.));
    let f = pos - base;
    let i = base.dot(Vec3::new(1., 65., 4225.)) as usize;
    let mut axes = [(f.x, 1), (f.y, 65), (f.z, 4225)];
    axes.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let [(a, j), (b, k), (c, _)] = axes;
    let get = |n: usize| Vec4::from(table[n]).truncate();
    get(i) * (1. - a) + get(i + j) * (a - b) + get(i + j + k) * (b - c) + get(i + 4291) * c
}
