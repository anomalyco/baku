//! Printable ASCII splines from Blender's GPL built-in Bfont
//! (release/datafiles/bfont.pfb). Extracted at unit size with no bevel.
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
                                let flags = read(1)[0];
                                let vl = flags & 1 != 0;
                                let vr = flags & 2 != 0;
                                // Blender's evaluated VChar keeps the PFB outline on its
                                // integer 1/1000-em grid. Curve conversion used to extract
                                // bfont.bin aligned near-collinear handles, moving them off
                                // that grid (e.g. glyph '2' point 8's left handle). Restore
                                // the lattice for non-vector handles; vector handles are not
                                // sampled and keep their authored values.
                                let snap = |v: f32| {
                                    (f64::from(v) * 1000.0).round() as i32 as f32 * 0.001f32
                                };
                                let hl = raw(0);
                                let co = raw(2);
                                let hr = raw(4);
                                Point {
                                    hl: if vl { hl } else { hl.map(snap) },
                                    co,
                                    hr: if vr { hr } else { hr.map(snap) },
                                    vl,
                                    vr,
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
