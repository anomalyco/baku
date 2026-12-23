//! Blender applies view curves to scene-linear pixels *before* OCIO.
//! Bake the RGB channels followed by the combined curve, as in
//! BKE_curvemapping_premultiply (the opposite order to a shader RGB curve).
use ba_blend::{Blend, Value};
use ba_scene_graph::{Scene, wire};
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
    let combined = channel(map, 3)?;
    let black = map.floats::<3>("black");
    let white = map.floats::<3>("white");
    let film = map.int("tone") == 2;
    let mut bytes = b"BAVIEW01".to_vec();
    bytes.extend(u32::from(film).to_le_bytes());
    for i in 0..3 {
        let mut c = channel(map, if film { 3 } else { i })?;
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

pub(super) fn stage(file: &Blend<'_>, scene: &mut Scene) -> Option<()> {
    let bytes = bake_bytes(file)?;
    let hash = wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
    scene.assets.0.insert(hash[..16].try_into().unwrap(), bytes);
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
