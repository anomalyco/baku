// Exact open area of a square cut by the local tangent plane. Projecting
// the unit square on its normal gives the sum of two uniform variables;
// integrate the resulting trapezoid analytically (linear limit for b=0).
fn open_area(sd: f32, n: vec2<f32>) -> f32 {
  let a = max(abs(n.x), abs(n.y));
  let b = min(abs(n.x), abs(n.y));
  let t = sd + 0.5 * (a + b);
  if (t <= 0.0) { return 0.0; }
  if (t >= a + b) { return 1.0; }
  if (b < 1e-5) { return clamp(t / max(a, 1e-5), 0.0, 1.0); }
  if (t < b) { return t * t / (2.0 * a * b); }
  if (t < a) { return (t - 0.5 * b) / a; }
  let h = a + b - t;
  return 1.0 - h * h / (2.0 * a * b);
}

// A closed link has neither a fluid velocity DOF nor material flux.
// Both operators use the same quantization and cut-cell threshold.
fn aperture(a:vec4<f32>, b:vec4<f32>, axis:u32, inv_dx:f32)->f32 {
  let lower = a.w <= b.w;
  let sd = select(b, a, lower);
  if (sd.w <= 0.0) { return 0.0; }
  let tangent = vec2<f32>(sd[(axis + 1u) % 3u], sd[(axis + 2u) % 3u]);
  let centre = sd.w * inv_dx + select(-0.5, 0.5, lower) * sd[axis];
  let area = round(255.0 * open_area(centre, tangent)) / 255.0;
  return select(area, 0.0, area < 0.02);
}

// Raise only *open* V6 links to the next representable UNORM8 area.
// Preserve the exact zero mask used by material exchange, including slits
// sealed by aperture(). This area also weights the swept wall flux.
fn projection_aperture(area: f32, v6: bool) -> f32 {
  if (!v6 || area == 0.0) { return area; }
  return max(area, ceil(0.025 * 255.0) / 255.0);
}
