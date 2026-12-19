//! Float look-dev probes. One loader for PNG, JPEG, WebP and EXR, a pair
//! comparison and per-region statistics, in the file's own numeric space:
//! integer formats as display values in 0..1, EXR as unclamped scene-linear.

pub mod command;
mod diff;
mod draw;
mod load;
mod stats;
#[cfg(test)]
mod tests;

pub use diff::{Diff, DiffOptions, Iou, Tile, diff, silhouette};
pub use draw::{Preview, crop_sheet, heatmap, preview};
pub use load::{Frame, Space, SpaceChoice, load, load_bytes, mask_from, write_exr};
pub use stats::{Profile, Region, RegionStats, Stats, StatsOptions, grid_regions, stats};

/// Rec.709 luma of one RGB sample, in whichever space the frame is in.
#[inline]
pub(crate) fn luma([r, g, b]: [f32; 3]) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

#[inline]
pub(crate) fn finite(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

/// sRGB transfer of a linear value, clamped to the display range.
#[inline]
pub(crate) fn encode(linear: f32) -> f32 {
    let v = linear.clamp(0., 1.);
    if v <= 0.003_130_8 {
        12.92 * v
    } else if v >= 1. {
        1.
    } else {
        1.055 * v.powf(1. / 2.4) - 0.055
    }
}

/// Inverse sRGB transfer of a display value in 0..1.
#[inline]
pub(crate) fn decode(display: f32) -> f32 {
    let v = display.clamp(0., 1.);
    if v <= 0.040_45 {
        v / 12.92
    } else if v >= 1. {
        1.
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

pub(crate) fn round6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}
