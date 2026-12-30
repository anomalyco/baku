//! Outlines of the printable ASCII characters, for text that names no font.
//!
//! `bfont.bin` holds the glyphs of DejaVu Sans 2.37 (Bitstream Vera license,
//! see `LICENSE-DejaVu.txt`) at one unit per em. Its quadratic curves are
//! raised to cubic Beziers and its straight sides have vector handles.
//! In codepoint order: advance (f32 LE), contour count (u8), then each
//! cyclic contour's point count (u16 LE), left handle, point and right
//! handle (three float2s), and a two-bit mask of vector handles.
use std::sync::OnceLock;

#[derive(Clone, Copy)]
pub(super) struct Point {
    pub hl: [f32; 2],
    pub co: [f32; 2],
    pub hr: [f32; 2],
    pub vl: bool,
    pub vr: bool,
}

pub(super) struct Spline {
    pub points: Vec<Point>,
}

pub(super) struct Glyph {
    pub advance: f32,
    pub splines: Vec<Spline>,
}

pub(super) const ASCENT: f32 = 0.8;
pub(super) const EM: f32 = 1.0;

pub(super) fn glyph(codepoint: u32) -> Option<&'static Glyph> {
    static ASCII: OnceLock<Vec<Glyph>> = OnceLock::new();
    let glyphs = ASCII.get_or_init(|| {
        let mut bytes = &include_bytes!("bfont.bin")[..];
        let mut read = |size: usize| {
            let (prefix, tail) = bytes.split_at(size);
            bytes = tail;
            prefix
        };
        (32..=126)
            .map(|_| {
                let advance = f32::from_le_bytes(read(4).try_into().unwrap());
                let splines = (0..read(1)[0])
                    .map(|_| {
                        let len = u16::from_le_bytes(read(2).try_into().unwrap());
                        let points = (0..len)
                            .map(|_| {
                                let p = read(24).as_chunks::<4>().0;
                                let raw = |i: usize| {
                                    [f32::from_le_bytes(p[i]), f32::from_le_bytes(p[i + 1])]
                                };
                                let (hl, co, hr) = (raw(0), raw(2), raw(4));
                                let flags = read(1)[0];
                                Point {
                                    hl,
                                    co,
                                    hr,
                                    vl: flags & 1 != 0,
                                    vr: flags & 2 != 0,
                                }
                            })
                            .collect();
                        Spline { points }
                    })
                    .collect();
                Glyph { advance, splines }
            })
            .collect()
    });
    glyphs.get(codepoint.checked_sub(32)? as usize)
}
