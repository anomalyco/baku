//! Blender applies view curves to scene-linear pixels *before* OCIO.
//! Bake the RGB channels followed by the combined curve, as in
//! BKE_curvemapping_premultiply (the opposite order to a shader RGB curve).
use ba_data_abi::blend::{Blend, Value};
use ba_data_abi::scene_graph::{Scene, wire};
use glam::Vec2;

pub(super) struct Channel {
    lo: f32,
    hi: f32,
    left: f32,
    right: f32,
    lut: [f32; 257],
}
impl Channel {
    pub(super) fn eval(&self, x: f32) -> f32 {
        if x <= self.lo {
            return self.lut[0] + (x - self.lo) * self.left;
        }
        if x >= self.hi {
            return self.lut[256] + (x - self.hi) * self.right;
        }
        let f = (x - self.lo) * (256. / (self.hi - self.lo));
        let i = (f as usize).min(255);
        self.lut[i] + (self.lut[i + 1] - self.lut[i]) * (f - i as f32)
    }
}

fn channel(map: Value<'_>, index: usize) -> Option<Channel> {
    let cm = map.field("cm")?.at(index)?;
    let n = usize::try_from(cm.int("totpoint")).ok()?;
    if n < 2 {
        return None;
    }
    let points: Vec<_> = cm
        .array("curve")
        .take(n)
        .map(|p| (Vec2::new(p.float("x"), p.float("y")), p.int("flag")))
        .collect();
    if points.len() != n {
        return None;
    }
    bake(
        &points,
        [map.float("clipr.xmin"), map.float("clipr.xmax")],
        map.int("flag") & 16 != 0,
    )
}

pub(super) fn bake(points: &[(Vec2, i64)], clip: [f32; 2], extend: bool) -> Option<Channel> {
    let n = points.len();
    if n < 2
        || points.iter().any(|(p, _)| !p.is_finite())
        || points.windows(2).any(|w| w[0].0.x > w[1].0.x)
    {
        return None;
    }
    let lo = clip[0].min(points[0].0.x);
    let hi = clip[1].max(points[n - 1].0.x);
    if hi <= lo || !(hi - lo).is_finite() {
        return None;
    }
    let mut handles = Vec::with_capacity(n);
    for (i, &(p, flags)) in points.iter().enumerate() {
        let a = if i > 0 {
            p - points[i - 1].0
        } else {
            points[1].0 - p
        };
        let b = if i + 1 < n { points[i + 1].0 - p } else { a };
        let dir = (a.normalize_or_zero() + b.normalize_or_zero()).normalize_or_zero() / 2.5614;
        let (mut left, mut right) = if flags & 2 != 0 {
            (p - a / 3., p + b / 3.)
        } else {
            (p - dir * a.length(), p + dir * b.length())
        };
        if flags & 6 == 4 && i > 0 && i + 1 < n {
            if a.y * b.y <= 0. {
                left.y = p.y;
                right.y = p.y;
            } else {
                left.y = left
                    .y
                    .clamp(p.y.min(points[i - 1].0.y), p.y.max(points[i - 1].0.y));
                right.y = right
                    .y
                    .clamp(p.y.min(points[i + 1].0.y), p.y.max(points[i + 1].0.y));
            }
        }
        handles.push([left, p, right]);
    }
    if n > 2 {
        for (i, j, side) in [(0, 1, 2), (n - 1, n - 2, 0)] {
            if points[i].1 & 6 != 0 {
                continue;
            }
            let p = points[i].0;
            let mut v = handles[j][2 - side] - p;
            v.x = if i == 0 { v.x.max(0.) } else { v.x.min(0.) };
            if v.length() > f32::EPSILON {
                v *= handles[i][side].distance(p) / v.length();
                handles[i][side] = p + v;
                handles[i][2 - side] = p - v;
            }
        }
    }
    let slope = |v: Vec2| {
        if !extend || v.x == 0. { 0. } else { v.y / v.x }
    };
    let left = slope(handles[0][0] - points[0].0);
    let right = slope(handles[n - 1][2] - points[n - 1].0);
    let mut samples = Vec::with_capacity((n - 1) * 32);
    for pair in handles.windows(2) {
        let [_, p, mut a] = pair[0];
        let [mut b, q, _] = pair[1];
        let width = q.x - p.x;
        let extent = (a.x - p.x).abs() + (b.x - q.x).abs();
        if extent > width {
            a = p + (a - p) * (width / extent);
            b = q + (b - q) * (width / extent);
        }
        // Blender's CM_RESOL cubic forward differences before table resampling.
        let d1 = 3. * (a - p) / 31.;
        let d2 = 3. * (p - 2. * a + b) / (31. * 31.);
        let d3 = (q - p + 3. * (a - b)) / (31. * 31. * 31.);
        let mut pos = p;
        let mut step = d1 + d2 + d3;
        let mut delta = 2. * d2 + 6. * d3;
        for _ in 0..32 {
            samples.push(pos);
            pos += step;
            step += delta;
            delta += 6. * d3;
        }
    }
    let mut j = 0;
    let lut = std::array::from_fn(|i| {
        let x = lo + (hi - lo) / 256. * i as f32;
        while j + 1 < samples.len() && samples[j].x <= x {
            j += 1;
        }
        let b = samples[j];
        if j == 0 || x >= b.x {
            return if (x - b.x).abs() < 1e-6 {
                b.y
            } else {
                b.y + (x - b.x) * if j == 0 { left } else { right }
            };
        }
        let a = samples[j - 1];
        let t = if b.x == a.x {
            0.
        } else {
            (x - a.x) / (b.x - a.x)
        };
        a.y * (1. - t) + b.y * t
    });
    Some(Channel {
        lo,
        hi,
        left,
        right,
        lut,
    })
}

pub(super) fn bake_bytes(file: &Blend<'_>) -> Option<Vec<u8>> {
    let view = file
        .ids("GLOB")
        .next()
        .and_then(|g| g.follow("curscene"))
        .or_else(|| file.ids("SC").next())?
        .field("view_settings")?;
    if view.int("flag") & 1 == 0 {
        return None;
    }
    let map = view.follow("curve_mapping")?;
    if map.ty() != "CurveMapping" || map.int("flag") & 32 != 0 {
        return None;
    }
    encode(
        map.int("tone") == 2,
        map.floats::<3>("black"),
        map.floats::<3>("white"),
        |i| channel(map, i),
    )
}

fn encode(
    film: bool,
    black: [f32; 3],
    white: [f32; 3],
    channel: impl Fn(usize) -> Option<Channel>,
) -> Option<Vec<u8>> {
    let combined = channel(3)?;
    let mut bytes = b"BAVIEW01".to_vec();
    bytes.extend(u32::from(film).to_le_bytes());
    for i in 0..3 {
        let mut c = channel(if film { 3 } else { i })?;
        if !film {
            c.lut = c.lut.map(|x| combined.eval(x));
            c.left *= combined.left;
            c.right *= combined.right;
        }
        let multiplier = 1. / (white[i] - black[i]).max(1e-5);
        for v in [black[i], multiplier, c.lo, c.hi, c.left, c.right]
            .into_iter()
            .chain(c.lut)
        {
            if !v.is_finite() || v.abs() > 1e10 {
                return None;
            }
            bytes.extend(super::super::geometry::color_bytes(v));
        }
    }
    Some(bytes)
}

/// How the handles of a [`ViewCurvePoint`] lie, as `CurveMapPoint.handle_type` in Blender.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CurveHandle {
    #[default]
    Auto,
    AutoClamped,
    Vector,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewCurvePoint {
    pub x: f32,
    pub y: f32,
    pub handle: CurveHandle,
}

/// The curves of Blender's colour management (`view_settings.curve_mapping`), which act on
/// scene-linear colour before exposure and view transform.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewCurves {
    /// `FILMLIKE`: the combined curve alone, on the strongest and the weakest channel, which
    /// keeps the hue.
    pub film_like: bool,
    /// Past its ends a curve goes on straight (`EXTRAPOLATED`), or level (`HORIZONTAL`).
    pub extrapolate: bool,
    /// Red, green, blue and combined. An empty one is the straight line that changes nothing.
    pub curves: [Vec<ViewCurvePoint>; 4],
    pub black_level: [f32; 3],
    pub white_level: [f32; 3],
}

impl ViewCurves {
    const NAMES: [&str; 4] = ["red", "green", "blue", "combined"];
    /// A file counts the points of a curve in 16 bits.
    const MOST_POINTS: usize = i16::MAX as usize;

    /// The curves as a renderer reads them, or what is wrong with them.
    pub fn bake(&self) -> std::result::Result<Vec<u8>, String> {
        for (name, points) in Self::NAMES.into_iter().zip(&self.curves) {
            if points.len() == 1 {
                return Err(format!("the {name} curve needs two points or more, or none"));
            }
            if points.len() > Self::MOST_POINTS {
                let count = points.len();
                return Err(format!("the {name} curve has {count} points, a file holds {}", Self::MOST_POINTS));
            }
            if let Some(i) = points.iter().position(|p| !(p.x.is_finite() && p.y.is_finite())) {
                return Err(format!("point {i} of the {name} curve is not a finite number"));
            }
            if let Some(i) = points.windows(2).position(|p| p[1].x <= p[0].x) {
                return Err(format!(
                    "point {} of the {name} curve, at x {}, does not lie right of the one before, at x {}",
                    i + 1,
                    points[i + 1].x,
                    points[i].x
                ));
            }
        }
        for (i, name) in Self::NAMES.into_iter().take(3).enumerate() {
            let (black, white) = (self.black_level[i], self.white_level[i]);
            if !(black.is_finite() && white.is_finite() && white > black) {
                return Err(format!("the white level of {name}, {white}, is not above its black level, {black}"));
            }
        }
        encode(self.film_like, self.black_level, self.white_level, |i| {
            let points: Vec<_> = (self.stored(i).into_iter())
                .map(|(x, y, flag)| (Vec2::new(x, y), i64::from(flag)))
                .collect();
            bake(&points, [0., 1.], self.extrapolate)
        })
        .ok_or_else(|| "the curves are too steep or too large to be used".to_owned())
    }

    /// Points of one curve as `CurveMapPoint` keeps them, with `CUMA_HANDLE_*`.
    pub(crate) fn stored(&self, curve: usize) -> Vec<(f32, f32, i16)> {
        if self.curves[curve].is_empty() {
            let (mut low, mut high) = (0f32, 1f32);
            if !self.extrapolate {
                // Level past its ends, the line has to reach as far as the other curves do, or
                // it would cut what they are there for.
                for p in self.curves.iter().flatten() {
                    low = low.min(p.x).min(p.y);
                    high = high.max(p.x).max(p.y);
                }
            }
            return vec![(low, low, 0), (high, high, 0)];
        }
        let points = self.curves[curve].iter();
        points
            .map(|p| {
                let flag = match p.handle {
                    CurveHandle::Auto => 0,
                    CurveHandle::Vector => 2,
                    CurveHandle::AutoClamped => 4,
                };
                (p.x, p.y, flag)
            })
            .collect()
    }

    /// Whether all points lie from 0 to 1, where Blender keeps them while `use_clip` is on.
    pub(crate) fn clipped(&self) -> bool {
        let inside = |v: f32| (0. ..=1.).contains(&v);
        self.curves.iter().flatten().all(|p| inside(p.x) && inside(p.y))
    }
}

/// Gives a scene curves that do not come from its file, instead of those it has.
pub fn set_view_curves(scene: &mut Scene, baked: Vec<u8>) {
    scene.assets.0.retain(|_, asset| !asset.starts_with(b"BAVIEW01"));
    let hash = wire::slab_hash(13, 1, 1, baked.len() as u64, &baked);
    scene.assets.0.insert(hash[..16].try_into().unwrap(), baked);
}

pub(super) fn stage(file: &Blend<'_>, scene: &mut Scene) -> Option<()> {
    set_view_curves(scene, bake_bytes(file)?);
    Some(())
}

/// For a shader, sample the combined curve first, then individual channels.
/// Keep the varying factor and input as graph links, not baked-in defaults.
pub(super) fn shader(file: &Blend<'_>, n: &super::BlenderNode) -> Option<super::Definition> {
    let (kind, count) = match n.idname.as_str() {
        "ShaderNodeRGBCurve" => (0u32, 4),
        "ShaderNodeVectorCurve" => (1, 3),
        "ShaderNodeFloatCurve" => (2, 1),
        _ => return None,
    };
    let map = file.get(n.old)?.follow("storage")?;
    if map.ty() != "CurveMapping" || map.int("flag") & 32 != 0 {
        return None;
    }
    let curves = (0..count)
        .map(|i| channel(map, i))
        .collect::<Option<Vec<_>>>()?;
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for i in 0..count {
        let mut points = map.field("cm")?.at(i)?.array("curve");
        lo = lo.min(points.next()?.float("x"));
        hi = hi.max(points.last()?.float("x"));
    }
    if hi <= lo || !(hi - lo).is_finite() {
        return None;
    }
    let mut bytes = b"BACRV001".to_vec();
    bytes.extend(kind.to_le_bytes());
    bytes.extend(u32::from(map.int("flag") & 16 != 0).to_le_bytes());
    for v in [lo, hi] {
        bytes.extend(super::super::geometry::color_bytes(v));
    }
    for i in 0..=256 {
        let mut x = lo + (i as f32 / 256.) * (hi - lo);
        if kind == 0 {
            x = curves[3].eval(x);
        }
        for c in curves.iter().take(3) {
            let y = c.eval(x);
            if !y.is_finite() || y.abs() > 1e10 {
                return None;
            }
            bytes.extend(super::super::geometry::color_bytes(y));
        }
    }
    let mut def = super::Definition::new(if kind == 2 { "mix_float" } else { "mix_color" })
        .at(0, "fac")
        .at(1, "a")
        .output_at(0, "result");
    def.curve = Some(bytes);
    Some(def)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_curve_without_points_changes_nothing() {
        let handle = CurveHandle::Auto;
        let points = [(0., 0.), (0.5, 0.5), (1., 0.75), (8., 1.)];
        let points = points.map(|(x, y)| ViewCurvePoint { x, y, handle });
        let bake = |film_like, extrapolate| {
            let curves = ViewCurves {
                film_like,
                extrapolate,
                curves: [vec![], vec![], vec![], points.to_vec()],
                black_level: [0.; 3],
                white_level: [1.; 3],
            };
            let baked = curves.bake().unwrap();
            let values = baked[12..].as_chunks::<4>().0.iter();
            values.map(|&v| f32::from_le_bytes(v)).collect::<Vec<_>>()
        };
        // Film-like leaves the curves of the channels out.
        let (all, alone) = (bake(false, false), bake(true, false));
        assert_eq!(alone[2..4], [0., 8.]);
        for (i, (a, b)) in all.iter().zip(&alone).enumerate() {
            assert!((a - b).abs() < 1e-5, "value {i}: {a} is not {b}");
        }
        // Going on straight they never end: Blender's own line, from 0 to 1.
        assert_eq!(bake(false, true)[2..4], [0., 1.]);
    }
}
