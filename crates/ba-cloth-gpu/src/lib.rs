//! World-space cloth, SI units. Samples include the supplied rest frame.
//! Uses Baku's lazy, shared GPU device; topology and materials need no adapter.
pub mod garment;
mod gpu;
pub mod softbody;
mod topology;
pub use gpu::{BindVertex, Collider, PaletteMatrix, Solver};
use serde::{Deserialize, Serialize};
pub use topology::Topology;
pub type Point = [f32; 3];
pub type Face = [u32; 3];
pub type Result<T> = std::result::Result<T, String>;

pub(crate) fn budget_bytes(budget_mb: u32) -> u64 {
    u64::from(budget_mb) << 20
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Fabric {
    pub name: &'static str,
    pub kg_m2: f32,
    pub stretch: f32,
    pub shear: f32,
    pub bend: f32,
    pub drag: f32,
    pub lift: f32,
    pub friction: f32,
}
const fn fabric(name: &'static str, kg_m2: f32, compliance: Point, surface: Point) -> Fabric {
    let [stretch, shear, bend] = compliance;
    let [drag, lift, friction] = surface;
    Fabric {
        name,
        kg_m2,
        stretch,
        shear,
        bend,
        drag,
        lift,
        friction,
    }
}
/// Starting estimates, not measured swatch calibrations. Compliance in m/N
/// (distance) and radians/Nm (angle), not per-step stiffness coefficients.
pub const PRESETS: [Fabric; 7] = [
    fabric(
        "cotton_twill",
        0.24,
        [0.00004, 0.0009, 1600.],
        [1.1, 0.12, 0.45],
    ),
    fabric("denim", 0.43, [0.00002, 0.0004, 600.], [1.2, 0.08, 0.55]),
    fabric(
        "wool_coat",
        0.56,
        [0.00005, 0.0007, 430.],
        [1.35, 0.09, 0.62],
    ),
    fabric("silk", 0.07, [0.00008, 0.002, 18000.], [0.75, 0.28, 0.21]),
    fabric("leather", 0.72, [0.00003, 0.0003, 220.], [1.04, 0.06, 0.52]),
    fabric("jersey", 0.18, [0.001, 0.005, 4600.], [1.15, 0.15, 0.51]),
    fabric("linen", 0.19, [0.00003, 0.001, 1100.], [1.08, 0.14, 0.39]),
];
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    pub fps: f32,
    pub gravity: Point,
    pub wind: Point,
    pub damping: f32,
    /// 0 damps against still air, 1 against the motion of the targets.
    pub follow: f32,
    pub substeps: u32,
    pub iterations: u32,
    pub thickness: f32,
    pub self_distance: f32,
    pub pin_compliance: f32,
    pub speed_limit: f32,
    pub budget_mb: u32,
    /// Let contradictory kinematic targets yield to cloth strain/contact.
    pub relax_pins: bool,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            fps: 24.,
            gravity: [0., 0., -9.81],
            wind: [0.; 3],
            damping: 0.7,
            follow: 0.,
            substeps: 12,
            iterations: 1,
            thickness: 0.003,
            self_distance: 0.006,
            pin_compliance: 0.0001,
            speed_limit: 20.,
            budget_mb: 512,
            relax_pins: false,
        }
    }
}
impl Settings {
    fn validate(&self, solid: bool) -> Result<()> {
        let max_iterations = if solid { 8 } else { 2 };
        if !(8..=20).contains(&self.substeps)
            || !(1..=max_iterations).contains(&self.iterations)
            || !(1.0..=1000.).contains(&self.fps)
            || !(0.00001..=10.).contains(&self.thickness)
            || !(0.0..=10.).contains(&self.self_distance)
            || !(0.001..=1000.).contains(&self.speed_limit)
            || !(0.0..=1.).contains(&self.follow)
            || ![self.pin_compliance, self.damping]
                .into_iter()
                .all(|x| (0.0..=1e6).contains(&x))
            || !self
                .wind
                .iter()
                .chain(&self.gravity)
                .all(|x| x.abs() <= 1e4)
        {
            return Err(format!(
                "invalid XPBD settings (8–20 substeps, 1–{max_iterations} iterations, SI units)"
            ));
        }
        Ok(())
    }
}
fn points(points: &[Point], count: usize) -> Result<()> {
    if points.len() != count || !points.iter().flatten().all(|x| x.abs() <= 1e6) {
        return Err("invalid positions or changing topology".into());
    }
    Ok(())
}
fn faces(faces: &[Face], count: usize) -> Result<()> {
    if faces.iter().flatten().any(|&i| i as usize >= count) {
        return Err("triangle index out of range".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_is_not_clamped_to_two_gigabytes() {
        let budget = budget_bytes(2049);
        assert_eq!(budget, 2049u64 << 20);
        assert_eq!(budget_bytes(0), 0);
        assert_eq!(budget_bytes(u32::MAX), u64::from(u32::MAX) << 20);
    }
}
