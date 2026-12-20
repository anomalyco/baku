//! Characteristic solution in the transom frame. Keep in sync with transport.wgsl.
const PERIOD: f32 = 2.0;

/// For a shallow layer of depth H, linearized Saint-Venant in the
/// hull frame gives (v² - gH) h_yy = gH h_xx. Above critical speed the
/// two characteristics carry the port and starboard transom impulses.
/// Smooth the onset at critical speed and damp the impulse with age.
pub(super) fn shallow(x: f32, y: f32, v: f32, beam: f32, length: f32, depth: f32) -> f32 {
    let c2 = 9.81 * depth;
    let excess = v * v - c2;
    if excess <= 0.0 || y <= 0.0 {
        return 0.0;
    }
    let slope = (c2 / excess).sqrt();
    let width = 0.18 * beam + 0.035 * y;
    let r = (x.abs() - 0.4 * beam - y * slope) / width;
    if r.abs() >= 6.0 {
        return 0.0;
    }
    let pulse = (1.0 - 2.0 * r * r) * (-r * r).exp();
    0.035
        * beam
        * pulse
        * (excess / (v * v))
        * (1.0 - (-y / beam).exp())
        * (-y / (3.0 * length)).exp()
}

/// Water moves aft at v. Use a periodic lattice in material coordinates:
/// the number of rows is integral over v * PERIOD, so the seam has no jump.
/// An integer hash keeps cell centres identical across CPU and WGSL.
pub(super) fn film_edge(x: f32, y: f32, t: f32, v: f32, beam: f32) -> f32 {
    let travel = PERIOD * v.max(0.1);
    let rows = (travel / (0.23 * beam).max(0.2) + 0.5)
        .floor()
        .clamp(2., 2048.);
    let a = y / travel - t / PERIOD;
    let phase = std::f32::consts::TAU * a;
    let u = x / (0.13 * beam).max(0.12)
        + 0.36 * (3.0 * phase + 1.2 * x).sin()
        + 0.14 * (7.0 * phase - 2.5 * x).sin();
    let w = a * rows + 0.26 * (4.2 * x + 2. * phase).sin();
    let mut first = 10f32;
    let mut second = 10f32;
    for j in -1..=1 {
        for i in -1..=1 {
            let ix = u.floor() as i32 + i;
            let iy = w.floor() as i32 + j;
            let line = iy.rem_euclid(rows as i32);
            let mut h =
                (ix as u32).wrapping_mul(0x9e3779b9) ^ (line as u32).wrapping_mul(0x85ebca6b);
            h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
            h ^= h >> 15;
            let dx = (ix as f32 - u) + 0.16 + (h & 255) as f32 * (0.68 / 255.);
            let dy = (iy as f32 - w) + 0.16 + ((h >> 8) & 255) as f32 * (0.68 / 255.);
            let d = dx * dx + dy * dy;
            second = second.min(d.max(first));
            first = first.min(d);
        }
    }
    second.sqrt() - first.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn film_travels_with_water_and_wraps() {
        for v in [2.0, 7.2, 15.0] {
            for j in 0..100 {
                let y = j as f32 * 0.17;
                let sample = |d, t| film_edge(0.41, d, t, v, 2.5);
                let edge = sample(y, 0.0);
                assert!((edge - sample(y + v * 0.25, 0.25)).abs() < 1e-4);
                assert!((edge - sample(y, PERIOD)).abs() < 1e-4);
            }
        }
    }
    #[test]
    fn shallow_characteristic_tracks_depth() {
        let (v, beam, y) = (10f32, 2.0, 10.0);
        for depth in [0.4, 1.5, 3.] {
            let c2 = 9.81 * depth;
            let crest = 0.4 * beam + y * (c2 / (v * v - c2)).sqrt();
            let h = |x| shallow(x, y, v, beam, 8., depth);
            assert!(h(crest) > 0.01 && h(crest) > h(crest + 1.0));
            assert_eq!(h(crest), h(-crest));
        }
    }
}
