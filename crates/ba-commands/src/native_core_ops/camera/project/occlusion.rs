//! How much of an object other objects hide from a camera, from a CPU depth buffer.
//!
//! Every surface the camera sees in a render is rasterized into a depth and object-index
//! buffer at a low resolution; each target is then rasterized alone and its pixels compared
//! with the buffer. Geometric only: transparency and holdouts are ignored, faces whose
//! material renders only as a volume are not surfaces.

use super::surfaces::{Shown, shown};
use super::view::{Camera, r5, widen};
use crate::native_core_ops::geom::math::{V3, lerp, transform_point};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

/// Long side of the buffer in pixels when occlusion_resolution is not given.
pub(crate) const OCCLUSION_RESOLUTION: i64 = 512;
/// Occluders listed per row, most hiding first.
const MAX_OCCLUDERS: usize = 5;
/// The longest and shortest buffer side a request may ask for.
const RESOLUTION_RANGE: (i64, i64) = (16, 4096);

/// One target's pixels at one frame.
#[derive(Clone, Default)]
pub(crate) struct OccCount {
    pixels: u64,
    visible: u64,
    /// Pixels hidden per occluder, most first.
    occluders: Vec<(String, u64)>,
}

impl OccCount {
    /// Share of the target's in-frame pixels not hidden by other objects; None out of frame.
    fn unoccluded(&self) -> Option<f64> {
        (self.pixels > 0).then(|| self.visible as f64 / self.pixels as f64)
    }

    fn share(&self, px: u64) -> f64 {
        px as f64 / self.pixels.max(1) as f64
    }

    fn json(&self) -> Value {
        json!({
            "unoccluded_fraction": self.unoccluded().map(r5),
            "pixels": self.pixels,
            "occluders": self.occluders.iter().take(MAX_OCCLUDERS)
                .map(|(name, px)| json!({"name": name, "fraction": r5(self.share(*px))}))
                .collect::<Vec<_>>(),
        })
    }
}

/// Occlusion of one row at one frame; parts are the members of an include_children group, each
/// hidden by anything else, its own group included.
#[derive(Clone, Default)]
pub(crate) struct OccRow {
    whole: OccCount,
    parts: Vec<(String, OccCount)>,
}

impl OccRow {
    pub(crate) fn json(&self) -> Value {
        let mut out = self.whole.json();
        if self.parts.is_empty() {
            return out;
        }
        let mut parts: Vec<&(String, OccCount)> = self
            .parts
            .iter()
            .filter(|(_, c)| c.unoccluded().is_some_and(|f| f < 1.0))
            .collect();
        parts.sort_by(|a, b| {
            let f = |c: &OccCount| c.unoccluded().unwrap_or(1.0);
            f(&a.1).total_cmp(&f(&b.1))
        });
        out["parts"] = parts
            .iter()
            .map(|(name, c)| {
                let mut p = c.json();
                p["name"] = json!(name);
                p
            })
            .collect();
        out
    }
}

/// An occluder over a frame range: its largest share, where, and the frames it hides anything in.
struct OccSpan {
    name: String,
    fraction: f64,
    peak_frame: i64,
    frames: u64,
    frame_start: i64,
    frame_end: i64,
}

/// Occlusion of one row over a frame range.
#[derive(Default)]
pub(crate) struct OccSummary {
    unoccluded: Option<(f64, f64)>,
    min_frame: Option<i64>,
    pixels: Option<(f64, f64)>,
    occluders: Vec<OccSpan>,
    parts: Vec<(String, OccSummary)>,
}

impl OccSummary {
    fn add_count(&mut self, frame: i64, c: &OccCount) {
        let Some(f) = c.unoccluded() else {
            return;
        };
        if self.unoccluded.is_none_or(|(lo, _)| f < lo) {
            self.min_frame = Some(frame);
        }
        widen(&mut self.unoccluded, f, f);
        widen(&mut self.pixels, c.pixels as f64, c.pixels as f64);
        for (name, px) in &c.occluders {
            let share = c.share(*px);
            match self.occluders.iter_mut().find(|s| s.name == *name) {
                Some(s) => {
                    if share > s.fraction {
                        s.fraction = share;
                        s.peak_frame = frame;
                    }
                    s.frames += 1;
                    s.frame_end = frame;
                }
                None => self.occluders.push(OccSpan {
                    name: name.clone(),
                    fraction: share,
                    peak_frame: frame,
                    frames: 1,
                    frame_start: frame,
                    frame_end: frame,
                }),
            }
        }
    }

    pub(crate) fn add(&mut self, frame: i64, row: &OccRow) {
        self.add_count(frame, &row.whole);
        for (i, (name, c)) in row.parts.iter().enumerate() {
            if self.parts.len() <= i {
                self.parts.push((name.clone(), OccSummary::default()));
            }
            self.parts[i].1.add_count(frame, c);
        }
    }

    pub(crate) fn json(&self) -> Value {
        let range = |r: Option<(f64, f64)>| {
            r.map(|(a, b)| json!({"min": r5(a), "max": r5(b)}))
                .unwrap_or(Value::Null)
        };
        let mut occluders: Vec<&OccSpan> = self.occluders.iter().collect();
        occluders.sort_by(|a, b| b.fraction.total_cmp(&a.fraction));
        let mut out = json!({
            "unoccluded_fraction": range(self.unoccluded),
            "min_frame": self.min_frame,
            "pixels": range(self.pixels),
            "occluders": occluders.iter().take(MAX_OCCLUDERS).map(|s| json!({
                "name": s.name,
                "fraction": r5(s.fraction),
                "peak_frame": s.peak_frame,
                "frames": s.frames,
                "frame_start": s.frame_start,
                "frame_end": s.frame_end,
            })).collect::<Vec<_>>(),
        });
        if !self.parts.is_empty() {
            let mut parts: Vec<&(String, OccSummary)> = self
                .parts
                .iter()
                .filter(|(_, s)| s.unoccluded.is_some_and(|(lo, _)| lo < 1.0))
                .collect();
            parts.sort_by(|a, b| {
                let lo = |s: &OccSummary| s.unoccluded.map_or(1.0, |(lo, _)| lo);
                lo(&a.1).total_cmp(&lo(&b.1))
            });
            out["parts"] = parts
                .iter()
                .map(|(name, s)| {
                    let mut p = s.json();
                    p["name"] = json!(name);
                    p
                })
                .collect();
        }
        out
    }
}

/// The buffer's width and height: `long_side`, within what a request may ask for, along
/// the longer side of a frame of `aspect` (width over height).
pub(crate) fn buffer_size(aspect: f64, long_side: i64) -> [usize; 2] {
    let long = long_side.clamp(RESOLUTION_RANGE.0, RESOLUTION_RANGE.1) as usize;
    let short = |side: f64| (side.round().max(1.0) as usize).min(long);
    if aspect >= 1.0 {
        [long, short(long as f64 / aspect)]
    } else {
        [short(long as f64 * aspect), long]
    }
}

/// The part of a convex polygon (the first `n` of `poly`) at depth >= `limit` (`near`) or
/// <= `limit`; returns its vertex count.
fn clip(poly: &mut [V3; 8], n: usize, limit: f64, near: bool) -> usize {
    let inside = |p: &V3| if near { -p[2] >= limit } else { -p[2] <= limit };
    let mut out = [[0.0; 3]; 8];
    let mut k = 0;
    for i in 0..n {
        let (p, q) = (poly[i], poly[(i + 1) % n]);
        let (ip, iq) = (inside(&p), inside(&q));
        if ip {
            out[k] = p;
            k += 1;
        }
        if ip != iq {
            out[k] = lerp(p, q, (limit + p[2]) / (p[2] - q[2]));
            k += 1;
        }
    }
    *poly = out;
    k
}

/// Rasterizes a surface: `put(pixel, key)` per covered pixel centre, where key grows towards
/// the camera (1 / depth for a perspective camera, -depth for an orthographic one). Triangles
/// are clipped to the near and far planes; those that are haze are left out.
fn raster(
    cam: &Camera,
    [width, height]: [usize; 2],
    shown: &Shown,
    mut put: impl FnMut(usize, f64),
) {
    let surface = &shown.surface;
    let perspective = cam.perspective();
    let (w, h) = (width as f64, height as f64);
    let local: Vec<V3> = surface
        .positions
        .iter()
        .map(|p| transform_point(&cam.view, *p))
        .collect();
    for (t, tri) in surface.triangles.iter().enumerate() {
        if !shown.solid(t) {
            continue;
        }
        let mut poly = [[0.0; 3]; 8];
        for (corner, vertex) in poly.iter_mut().zip(tri) {
            *corner = local
                .get(*vertex as usize)
                .copied()
                .unwrap_or([f64::NAN; 3]);
        }
        let n = clip(&mut poly, 3, cam.clip_start, true);
        let n = clip(&mut poly, n, cam.clip_end, false);
        if n < 3 {
            continue;
        }
        // Buffer coordinates and depth key of each corner.
        let mut screen = [[0.0; 3]; 8];
        let mut finite = true;
        for (s, c) in screen.iter_mut().zip(&poly).take(n) {
            let depth = -c[2];
            let (rx, ry) = if perspective {
                (c[0] / depth, c[1] / depth)
            } else {
                (c[0], c[1])
            };
            let (u, v) = cam.to_frame(rx, ry);
            *s = [u * w, v * h, if perspective { 1.0 / depth } else { -depth }];
            finite &= s.iter().all(|x| x.is_finite());
        }
        if !finite {
            continue;
        }
        for i in 1..n - 1 {
            let (a, b, c) = (screen[0], screen[i], screen[i + 1]);
            let area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
            if !area.is_finite() || area.abs() < 1e-12 {
                continue;
            }
            let lo = |x: [f64; 3], limit: f64| {
                (x[0].min(x[1]).min(x[2]) - 0.5).floor().clamp(0.0, limit)
            };
            let hi = |x: [f64; 3], limit: f64| {
                (x[0].max(x[1]).max(x[2]) - 0.5)
                    .ceil()
                    .clamp(-1.0, limit - 1.0)
            };
            let xs = [a[0], b[0], c[0]];
            let ys = [a[1], b[1], c[1]];
            let (x0, x1) = (lo(xs, w) as i64, hi(xs, w) as i64);
            let (y0, y1) = (lo(ys, h) as i64, hi(ys, h) as i64);
            let inv = 1.0 / area;
            for y in y0..=y1 {
                let py = y as f64 + 0.5;
                for x in x0..=x1 {
                    let px = x as f64 + 0.5;
                    let w0 = ((b[0] - px) * (c[1] - py) - (c[0] - px) * (b[1] - py)) * inv;
                    let w1 = ((c[0] - px) * (a[1] - py) - (a[0] - px) * (c[1] - py)) * inv;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    put(
                        y as usize * width + x as usize,
                        w0 * a[2] + w1 * b[2] + w2 * c[2],
                    );
                }
            }
        }
    }
}

/// Nearest depth key per pixel of one target, stamped by generation so nothing is cleared
/// between targets.
#[derive(Default)]
struct Scratch {
    key: Vec<f64>,
    stamp: Vec<u32>,
    pixels: Vec<usize>,
    generation: u32,
}

impl Scratch {
    fn begin(&mut self, n: usize) {
        if self.key.len() != n {
            self.key = vec![0.0; n];
            self.stamp = vec![0; n];
        }
        self.generation += 1;
        self.pixels.clear();
    }

    fn put(&mut self, p: usize, k: f64) {
        if self.stamp[p] != self.generation {
            self.stamp[p] = self.generation;
            self.key[p] = k;
            self.pixels.push(p);
        } else if k > self.key[p] {
            self.key[p] = k;
        }
    }
}

/// Covered pixels, pixels seen, and pixels hidden per occluding surface.
#[derive(Default)]
struct Tally {
    pixels: u64,
    visible: u64,
    hidden: BTreeMap<usize, u64>,
}

impl Tally {
    fn count(self, surfaces: &[Shown]) -> OccCount {
        let mut occluders: Vec<(String, u64)> = self
            .hidden
            .into_iter()
            .map(|(id, px)| (surfaces[id].surface.name.clone(), px))
            .collect();
        occluders.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        OccCount {
            pixels: self.pixels,
            visible: self.visible,
            occluders,
        }
    }
}

/// How much of each target (a list of member objects) is hidden at the frame the scene stands
/// at, seen through `cam` in a buffer of `size`, and by what.
pub(crate) fn measure(
    engine: &NativeEngine,
    cam: &Camera,
    size: [usize; 2],
    targets: &[Vec<String>],
) -> Result<Vec<OccRow>, CommandError> {
    let surfaces = shown(engine)?;
    let index: HashMap<&str, usize> = surfaces
        .iter()
        .enumerate()
        .map(|(i, s)| (s.surface.name.as_str(), i))
        .collect();
    let pixels = size[0] * size[1];
    // The scene's nearest surface per pixel and which object it belongs to.
    let mut depth = vec![f64::NEG_INFINITY; pixels];
    let mut owner = vec![usize::MAX; pixels];
    for (id, surface) in surfaces.iter().enumerate() {
        if !surface.camera {
            continue;
        }
        raster(cam, size, surface, |p, k| {
            if k > depth[p] {
                depth[p] = k;
                owner[p] = id;
            }
        });
    }
    // Whether the buffer's front surface at a pixel is the target itself, else who hides it.
    let judge = |p: usize, k: f64, own: &[usize], tally: &mut Tally| {
        tally.pixels += 1;
        let id = owner[p];
        let tolerance = 1e-5 * k.abs().max(1.0);
        if id == usize::MAX || own.contains(&id) || depth[p] <= k + tolerance {
            tally.visible += 1;
        } else {
            *tally.hidden.entry(id).or_default() += 1;
        }
    };
    let (mut part, mut group) = (Scratch::default(), Scratch::default());
    let mut rows = Vec::with_capacity(targets.len());
    for members in targets {
        let ids: Vec<Option<usize>> = members
            .iter()
            .map(|name| index.get(name.as_str()).copied())
            .collect();
        let own: Vec<usize> = ids.iter().flatten().copied().collect();
        let mut parts = Vec::new();
        group.begin(pixels);
        for (name, id) in members.iter().zip(&ids) {
            part.begin(pixels);
            if let Some(id) = *id {
                raster(cam, size, &surfaces[id], |p, k| {
                    part.put(p, k);
                    group.put(p, k);
                });
            }
            if members.len() > 1 {
                let mut tally = Tally::default();
                let alone: Vec<usize> = id.iter().copied().collect();
                for &p in &part.pixels {
                    judge(p, part.key[p], &alone, &mut tally);
                }
                parts.push((name.clone(), tally.count(&surfaces)));
            }
        }
        let mut whole = Tally::default();
        for &p in &group.pixels {
            judge(p, group.key[p], &own, &mut whole);
        }
        rows.push(OccRow {
            whole: whole.count(&surfaces),
            parts,
        });
    }
    Ok(rows)
}
