//! Baked CurveMapping lookup matching BKE_curvemapping_evaluateF.
use super::super::Value;

#[derive(Clone, Copy)]
struct Vec2 {
    x: f32,
    y: f32,
}
impl Vec2 {
    fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
    fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
    fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
    fn normalize_or_zero(self) -> Self {
        let l = self.length();
        if l > 0. {
            Self {
                x: self.x / l,
                y: self.y / l,
            }
        } else {
            Self { x: 0., y: 0. }
        }
    }
    fn distance(self, o: Self) -> f32 {
        (self.x - o.x).hypot(self.y - o.y)
    }
}
impl std::ops::Add for Vec2 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y)
    }
}
impl std::ops::Sub for Vec2 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y)
    }
}
impl std::ops::Mul<f32> for Vec2 {
    type Output = Self;
    fn mul(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s)
    }
}
impl std::ops::Div<f32> for Vec2 {
    type Output = Self;
    fn div(self, s: f32) -> Self {
        Self::new(self.x / s, self.y / s)
    }
}
impl std::ops::AddAssign for Vec2 {
    fn add_assign(&mut self, o: Self) {
        self.x += o.x;
        self.y += o.y;
    }
}
impl std::ops::MulAssign<f32> for Vec2 {
    fn mul_assign(&mut self, s: f32) {
        self.x *= s;
        self.y *= s;
    }
}
impl std::ops::Mul<Vec2> for f32 {
    type Output = Vec2;
    fn mul(self, v: Vec2) -> Vec2 {
        Vec2::new(self * v.x, self * v.y)
    }
}

pub struct Curve {
    lo: f32,
    hi: f32,
    left: f32,
    right: f32,
    lut: [f32; 257],
}
impl Curve {
    pub fn eval(&self, x: f32) -> f32 {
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

/// Bake the same cubic table Blender builds in BKE_curvemapping_changed.
pub fn read(map: Value<'_>) -> Option<Curve> {
    let cm = map.field("cm")?.at(0)?;
    let n = usize::try_from(cm.int("totpoint")).ok()?;
    if !(2..=1024).contains(&n) {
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

fn bake(points: &[(Vec2, i64)], clip: [f32; 2], extend: bool) -> Option<Curve> {
    let n = points.len();
    if n < 2
        || points.iter().any(|(p, _)| !p.is_finite())
        || points.windows(2).any(|w| w[0].0.x > w[1].0.x)
    {
        return None;
    }
    let lo = clip[0].min(points[0].0.x);
    let hi = clip[1].max(points[n - 1].0.x);
    let span = hi - lo;
    if !span.is_finite() || span <= 0.0 {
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
    let slope = |v: Vec2| if !extend || v.x == 0. { 0. } else { v.y / v.x };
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
        let d1 = (a - p) * 3. / 31.;
        let d2 = 3. * (p - a * 2. + b) / (31. * 31.);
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
    Some(Curve {
        lo,
        hi,
        left,
        right,
        lut,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_accepts_coordinates_and_spans_above_previous_caps() {
        let points = vec![
            (Vec2::new(0.0, 0.0), 0),
            (Vec2::new(1.0e7, 1.0), 0),
            (Vec2::new(2.0e7, 0.0), 0),
        ];
        let curve = bake(&points, [0.0, 0.0], false).expect("large curve");
        assert!(curve.lo.is_finite() && curve.hi.is_finite());
        assert!((curve.hi - 2.0e7).abs() < 1.0, "hi {}", curve.hi);
    }

    #[test]
    fn bake_rejects_nonfinite_and_zero_width_ranges() {
        let nan = vec![
            (Vec2::new(0.0, 0.0), 0),
            (Vec2::new(f32::NAN, 1.0), 0),
        ];
        assert!(bake(&nan, [0.0, 1.0], false).is_none());
        let same_x = vec![
            (Vec2::new(1.0, 0.0), 0),
            (Vec2::new(1.0, 1.0), 0),
        ];
        assert!(bake(&same_x, [1.0, 1.0], false).is_none());
        let finite = vec![
            (Vec2::new(0.0, 0.0), 0),
            (Vec2::new(1.0, 1.0), 0),
        ];
        assert!(bake(&finite, [f32::INFINITY, f32::INFINITY], false).is_none());
    }
}
