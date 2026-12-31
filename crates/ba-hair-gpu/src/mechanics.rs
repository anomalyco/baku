//! Slipping circular fibres, SI units. The number of render children is not
//! the radius of a solid elastic rod. Multiplicity scales mass and rigidity
//! together, so it enters the interaction model, not the isolated response.
use crate::{Error, Guide};
use glam::{DVec3, Quat, Vec3};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy)]
pub struct Fibre {
    pub diameter: f64,
    pub young: f64,
    pub density: f64,
    pub poisson: f64,
}
impl Default for Fibre {
    fn default() -> Self {
        Self {
            diameter: 70e-6,
            young: 3e9,
            density: 1300.,
            poisson: 0.35,
        }
    }
}
impl Fibre {
    pub fn mass_per_metre(self) -> f64 {
        self.density * PI * self.diameter.powi(2) * 0.25
    }
    pub fn ei(self) -> f64 {
        self.young * PI * self.diameter.powi(4) / 64.
    }
    pub fn gj(self) -> f64 {
        self.ei() / (1. + self.poisson)
    }
    pub fn ea(self) -> f64 {
        self.young * PI * self.diameter.powi(2) / 4.
    }
    pub fn hinge(self, length: f64) -> f64 {
        0.55 * (self.ei() * self.mass_per_metre() * 9.81 * length).sqrt()
    }
    pub fn validate(self) -> Result<(), Error> {
        if !(1e-5..=3e-4).contains(&self.diameter)
            || !(1e7..=1e11).contains(&self.young)
            || !(400.0..=3000.).contains(&self.density)
            || !(0.0..0.5).contains(&self.poisson)
        {
            return Err(Error::Invalid(
                "invalid fibre diameter, modulus, density or Poisson ratio",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub enum Binding {
    /// Anchor point only. No moment.
    #[default]
    Swivel,
    /// Band-local unit tangent and rotational stiffness (N m / rad).
    Hinge { axis: [f32; 3], stiffness: f32 },
    /// Fixed tangent at the boundary, not a fixed first segment.
    Clamp { axis: [f32; 3] },
}
impl Binding {
    pub fn axis(self) -> [f32; 3] {
        match self {
            Self::Swivel => [0.; 3],
            Self::Hinge { axis, .. } | Self::Clamp { axis } => axis,
        }
    }
    pub fn rotational_stiffness(self, f: Fibre, first_length: f64) -> f64 {
        let half = first_length / (2. * f.ei());
        match self {
            Self::Swivel => 0.,
            Self::Hinge { stiffness, .. } => 1. / (half + 1. / stiffness as f64),
            Self::Clamp { .. } => 1. / half,
        }
    }
}
#[derive(Debug, Clone)]
pub struct Rod {
    /// Initial head-local points. Distinct from the intrinsic curvature.
    pub points: Vec<[f32; 3]>,
    /// Rest tangents. Empty means a naturally straight shaft.
    pub rest: Vec<[f32; 3]>,
    /// Additional intrinsic roll per edge, in radians (not absolute angles).
    pub roll: Vec<f32>,
    pub binding: Binding,
    /// Physical fibres represented in crossflow.
    pub population: f32,
    pub velocity: [f32; 3],
}
impl From<&Guide> for Rod {
    fn from(g: &Guide) -> Self {
        Self {
            points: g.points.to_vec(),
            rest: g
                .points
                .windows(2)
                .map(|p| (Vec3::from(p[1]) - Vec3::from(p[0])).normalize().to_array())
                .collect(),
            roll: g.roll.to_vec(),
            ..Self::straight(Vec::new())
        }
    }
}
impl Rod {
    pub fn straight(points: Vec<[f32; 3]>) -> Self {
        Self {
            points,
            rest: vec![],
            roll: vec![],
            binding: Binding::Swivel,
            population: 1.,
            velocity: [0.; 3],
        }
    }
    pub fn lengths(&self) -> Vec<f64> {
        self.points
            .windows(2)
            .map(|w| {
                Vec3::from(w[1])
                    .as_dvec3()
                    .distance(Vec3::from(w[0]).as_dvec3())
            })
            .collect()
    }
    pub fn validate(&self) -> Result<(), Error> {
        if !matches!(self.points.len(), 17 | 33 | 65 | 129)
            || self.points.iter().any(|&p| !crate::bounded(p, 4.))
            || self.lengths().iter().any(|x| !(0.0001..=0.25).contains(x))
            || (!self.rest.is_empty()
                && (self.rest.len() + 1 != self.points.len()
                    || self
                        .rest
                        .iter()
                        .any(|&t| !(0.999..=1.001).contains(&Vec3::from(t).length_squared()))))
            || (!self.roll.is_empty()
                && (self.roll.len() + 1 != self.points.len()
                    || self
                        .roll
                        .iter()
                        .any(|r| !r.is_finite() || r.abs() > std::f32::consts::PI)))
            || !(0.01..=100000.).contains(&self.population)
            || !crate::bounded(self.velocity, 150.)
        {
            return Err(Error::Invalid(
                "invalid arc table, roll, intrinsic shape, population or velocity",
            ));
        }
        if !matches!(self.binding, Binding::Swivel)
            && !(0.999..=1.001).contains(&Vec3::from(self.binding.axis()).length_squared())
        {
            return Err(Error::Invalid("unit boundary axis required"));
        }
        if let Binding::Hinge { stiffness, .. } = self.binding
            && !(0.0..=0.01).contains(&stiffness)
        {
            return Err(Error::Invalid("invalid hinge"));
        }
        Ok(())
    }
}

/// The roll of a circular shaft is quasistatic. Balance the end torque
/// across *each* element; do not wrap its accumulated angle at a full turn.
pub fn axial_phase(rod: &Rod, f: Fibre, end_torque: f64) -> Vec<f64> {
    let mut phi = 0.;
    rod.lengths()
        .into_iter()
        .enumerate()
        .map(|(i, l)| {
            phi += rod.roll.get(i).copied().unwrap_or(0.) as f64 + l * end_torque / f.gj();
            phi
        })
        .collect()
}

/// Smallest swing, with an explicit material-normal continuation at a reversal.
/// The result maps the previous +Z onto t and preserves the transverse frame.
pub fn transport(prev: Quat, t: Vec3) -> Quat {
    let z = prev * Vec3::Z;
    let axis = z.cross(t);
    let d = z.dot(t);
    let r = if axis.length_squared() > 1e-14 {
        Quat::from_axis_angle(axis.normalize(), axis.length().atan2(d))
    } else if d < 0. {
        Quat::from_axis_angle(prev * Vec3::X, std::f32::consts::PI)
    } else {
        Quat::IDENTITY
    };
    let q = (r * prev).normalize();
    if q.dot(prev) < 0. { -q } else { q }
}
pub fn directors(points: &[[f32; 3]], root: Quat, phase: &[f64]) -> Result<Vec<Quat>, Error> {
    if points.len() != phase.len() + 1 || !root.is_normalized() {
        return Err(Error::Invalid("invalid director shape"));
    }
    let mut bishop = root;
    let mut out = Vec::with_capacity(phase.len());
    for (p, &roll) in points.windows(2).zip(phase) {
        let t = (Vec3::from(p[1]) - Vec3::from(p[0]))
            .try_normalize()
            .ok_or(Error::Invalid("degenerate tangent"))?;
        if !roll.is_finite() {
            return Err(Error::Invalid("non-finite twist"));
        }
        bishop = transport(bishop, t);
        out.push((bishop * Quat::from_rotation_z(roll as f32)).normalize());
    }
    Ok(out)
}

/// Integrate transported *edge* detail, not world-space offsets. Equivalent
/// to a per-curve prefix sum of R_current R_rest^T e_child in Geometry Nodes.
pub fn follow(root: Vec3, edges: &[Vec3], rotations: &[Quat]) -> Result<Vec<Vec3>, Error> {
    if edges.len() != rotations.len() || !root.is_finite() {
        return Err(Error::Invalid("bad follower"));
    }
    let mut p = root;
    let mut v = vec![p];
    for (&e, &q) in edges.iter().zip(rotations) {
        if !e.is_finite() || !q.is_normalized() {
            return Err(Error::Invalid("bad follower frame"));
        }
        p += q * e;
        v.push(p);
    }
    Ok(v)
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub fps: f32,
    pub substeps: u32,
    /// Maximum number of nonlinear length/contact iterations per substep.
    pub iterations: u32,
    pub fibre: Fibre,
    pub gravity: [f32; 3],
    pub tip_force: [f32; 3],
    pub end_torque: f64,
    /// Relative viscous relaxation rate (s^-1).
    pub viscosity: f32,
    pub air_density: f32,
    pub cross_drag: f32,
    pub axial_drag: f32,
    /// Fractional external exposure, additionally attenuated by local optical depth.
    pub exposure: f32,
    pub friction: f32,
    pub kinetic: f32,
    pub margin: f32,
    pub elastic: bool,
    pub coupling: f32,
    pub pressure: f32,
    pub pitch: f32,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            fps: 24.,
            substeps: 8,
            iterations: 6,
            fibre: Fibre::default(),
            gravity: [0., 0., -9.81],
            tip_force: [0.; 3],
            end_torque: 0.,
            viscosity: 1.7,
            air_density: 1.2,
            cross_drag: 1.2,
            axial_drag: 0.06,
            exposure: 1.,
            friction: 0.30,
            kinetic: 0.20,
            margin: 0.0018,
            elastic: false,
            coupling: 0.,
            pressure: 0.,
            pitch: 0.012,
        }
    }
}
impl Settings {
    pub fn validate(&self) -> Result<(), Error> {
        self.fibre.validate()?;
        if !self.fps.is_finite()
            || self.fps <= 0.0
            || self.substeps < 1
            || self.iterations < 1
            || !crate::bounded(self.gravity, 200.)
            || !crate::bounded(self.tip_force, 0.1)
            || !self.end_torque.is_finite()
            || self.end_torque.abs() > 0.01
            || !(0.0..=100.).contains(&self.viscosity)
            || !(0.0..=10.).contains(&self.air_density)
            || !(0.0..=10.).contains(&self.cross_drag)
            || !(0.0..=10.).contains(&self.axial_drag)
            || !(0.0..=1.).contains(&self.exposure)
            || !(0.0..=2.).contains(&self.friction)
            || !(0.0..=self.friction).contains(&self.kinetic)
            || !(0.0..=0.05).contains(&self.margin)
            || !(0.0..=200.).contains(&self.coupling)
            || !(0.0..=500.).contains(&self.pressure)
            || !(0.004..=0.12).contains(&self.pitch)
        {
            return Err(Error::Invalid(
                "invalid clock, material or contact settings",
            ));
        }
        Ok(())
    }
}

pub fn shelter(optical_depth: f64) -> f64 {
    if optical_depth == 0. {
        1.
    } else {
        -(-optical_depth).exp_m1() / optical_depth
    }
}
pub fn drag_force(
    s: &Settings,
    relative: DVec3,
    tangent: DVec3,
    length: f64,
    population: f64,
    depth: f64,
) -> DVec3 {
    let a = tangent * tangent.dot(relative);
    let b = relative - a;
    (a * (a.length() * f64::from(s.axial_drag)) + b * (b.length() * f64::from(s.cross_drag)))
        * (0.5
            * f64::from(s.air_density)
            * s.fibre.diameter
            * length
            * population
            * f64::from(s.exposure)
            * shelter(depth))
}
pub fn implicit_slip(u: f64, h: f64, beta: f64) -> f64 {
    2. * u / (1. + (1. + 4. * h * beta * u.abs()).sqrt())
}

/// Exact block elimination of the compliant bending subsystem:
/// x = (M+h² Jᵀ diag(EI/L) J)^-1 (M y+h² Jᵀ diag(EI/L) C⁰).
/// C_i=e_i/l_i-e_{i-1}/l_{i-1} is the chordal curvature increment. This
/// is equivalent (Woodbury) to solving the full coupled XPBD multiplier
/// system J M^-1 Jᵀ + diag(L/EI)/h². Boundary x0 is eliminated. Precompute
/// in f64 so a short hinge does not require hundreds of local iterations.
pub struct Bending {
    pub mass: Vec<f64>,
    pub inverse: Vec<f64>,
    pub influence: Vec<f64>,
    pub hinge: f64,
    pub lengths: Vec<f64>,
}
impl Bending {
    pub fn new(rod: &Rod, s: &Settings) -> Result<Self, Error> {
        rod.validate()?;
        s.validate()?;
        let l = rod.lengths();
        let n = l.len();
        let f = s.fibre;
        let h = 1. / (s.fps * s.substeps as f32) as f64;
        let mass: Vec<_> = (0..n)
            .map(|i| 0.5 * f.mass_per_metre() * (l[i] + l.get(i + 1).copied().unwrap_or(0.)))
            .collect();
        let mut a = vec![0.; n * n];
        let mut inv = vec![0.; n * n];
        let kh = rod.binding.rotational_stiffness(f, l[0]);
        let mut op = vec![0.; n * n];
        for i in 0..n {
            a[i * n + i] += mass[i];
            inv[i * n + i] = 1.;
            let stiff = if i == 0 {
                kh
            } else {
                2. * f.ei() / (l[i] + l[i - 1])
            };
            let mut row = [(i, 1. / l[i]), (0, 0.), (0, 0.)];
            if i > 0 {
                row[1] = (i - 1, -1. / l[i] - 1. / l[i - 1]);
            }
            if i > 1 {
                row[2] = (i - 2, 1. / l[i - 1]);
            }
            for (j, x) in row {
                op[j * n + i] += x * h * h * stiff;
                for (k, y) in row {
                    a[j * n + k] += x * y * h * h * stiff;
                }
            }
        }
        // Symmetric positive definite, no pivot permutation necessary.
        for j in 0..n {
            let diag = a[j * n + j];
            if !diag.is_finite() || diag <= 0. {
                return Err(Error::Invalid("ill-conditioned bending matrix"));
            }
            for k in 0..n {
                a[j * n + k] /= diag;
                inv[j * n + k] /= diag;
            }
            for i in 0..n {
                if i == j {
                    continue;
                }
                let w = a[i * n + j];
                if w == 0. {
                    continue;
                }
                for k in 0..n {
                    a[i * n + k] -= w * a[j * n + k];
                    inv[i * n + k] -= w * inv[j * n + k];
                }
            }
        }
        let mut inf = vec![0.; n * n];
        for i in 0..n {
            for j in 0..n {
                for k in j.saturating_sub(2)..=j {
                    inf[i * n + j] += inv[i * n + k] * op[k * n + j];
                }
            }
            for j in 0..n {
                inv[i * n + j] *= mass[j];
            }
        }
        Ok(Self {
            mass,
            inverse: inv,
            influence: inf,
            hinge: kh,
            lengths: l,
        })
    }
}

/// A closed two-population stencil, including its reaction. Used to
/// calibrate viscosity against the conservative grid limit.
pub fn exchange(a: (DVec3, f64), b: (DVec3, f64), rate: f64, h: f64) -> (DVec3, DVec3) {
    let mean = (a.0 * a.1 + b.0 * b.1) / (a.1 + b.1);
    let blend = -(-rate * h).exp_m1();
    (a.0.lerp(mean, blend), b.0.lerp(mean, blend))
}
/// Loading envelope for an elliptical band with half axes a and b.
pub fn aperture(offset: [f64; 2], half: [f64; 2], radius: f64) -> bool {
    if !radius.is_finite() || radius < 0. || !half.iter().all(|&x| x.is_finite() && x > radius) {
        return false;
    }
    (offset[0] / (half[0] - radius)).hypot(offset[1] / (half[1] - radius)) <= 1.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_settings_accept_high_rates_and_reject_invalid_values() {
        let base = || Settings {
            fps: 480.0,
            substeps: 128,
            iterations: 80,
            ..Settings::default()
        };
        assert!(base().validate().is_ok());
        for bad in [
            Settings { fps: 0.0, ..base() },
            Settings { fps: f32::NAN, ..base() },
            Settings { substeps: 0, ..base() },
            Settings { iterations: 0, ..base() },
        ] {
            assert!(bad.validate().is_err());
        }
    }
}
