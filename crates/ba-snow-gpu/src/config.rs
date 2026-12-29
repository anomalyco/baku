use glam::{Quat, Vec3};

use crate::{SnowError, SnowResult};
use ba_fluid_gpu::collider::{Collider, ColliderKeyframe, ColliderPose, ColliderShape};

/// Density of ice, the hard limit of compaction.
pub const ICE_DENSITY: f32 = 917.0;

/// Mechanical state of one kind of snow. Stiffness is softened against field
/// measurements so that explicit steps stay long; strengths are not.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnowMaterial {
    /// kg/m3 of the undisturbed snow.
    pub density: f32,
    /// Pascal.
    pub youngs: f32,
    pub poisson: f32,
    /// Growth of stiffness with log density.
    pub stiffening: f32,
    /// Pressure that starts to collapse the pores, pascal.
    pub crush: f32,
    /// Growth of the crushing pressure with log density.
    pub crush_hardening: f32,
    /// Pascal.
    pub tensile: f32,
    /// Shear strength without load, pascal.
    pub cohesion: f32,
    /// Growth of the bond strengths with log density.
    pub strength_hardening: f32,
    pub friction_deg: f32,
    /// Crack opening that breaks every bond, metres.
    pub crack_opening: f32,
    /// Slip that breaks every bond, metres.
    pub crack_slip: f32,
    /// Bond share restored per unit of log compaction.
    pub healing: f32,
    /// Seconds for broken bonds to sinter while pressed together; infinite for never.
    pub sinter_time: f32,
    /// Share of the bond strength that broken snow keeps.
    pub residual: f32,
    /// How much loaded snow flows aside instead of losing pore space, 0..1.
    /// Raises the rim around prints.
    pub displacement: f32,
    /// Fraction of the local velocity gradient lost per second.
    pub damping: f32,
    /// Relative spread of strength between neighbouring points.
    pub variation: f32,
    /// 0 dry, 1 soaked. Drives shading only.
    pub wetness: f32,
}

impl SnowMaterial {
    /// Fresh, dry, light. Collapses under a boot and bursts into dust.
    pub fn powder() -> Self {
        Self {
            density: 130.0,
            youngs: 2.4e4,
            poisson: 0.2,
            stiffening: 2.6,
            crush: 700.0,
            crush_hardening: 3.4,
            tensile: 180.0,
            cohesion: 260.0,
            strength_hardening: 3.0,
            friction_deg: 24.0,
            crack_opening: 0.0012,
            crack_slip: 0.006,
            healing: 4.0,
            sinter_time: f32::INFINITY,
            residual: 0.08,
            displacement: 0.15,
            damping: 1.0,
            variation: 0.45,
            wetness: 0.0,
        }
    }

    /// Settled, cohesive winter snow: crisp prints, clean cut walls, blocks.
    pub fn packed() -> Self {
        Self {
            density: 260.0,
            youngs: 1.0e5,
            poisson: 0.22,
            stiffening: 3.0,
            crush: 2.6e3,
            crush_hardening: 3.0,
            tensile: 1.3e3,
            cohesion: 1.9e3,
            strength_hardening: 3.0,
            friction_deg: 29.0,
            crack_opening: 0.0016,
            crack_slip: 0.006,
            healing: 3.0,
            sinter_time: 40.0,
            residual: 0.14,
            displacement: 0.45,
            damping: 1.0,
            variation: 0.4,
            wetness: 0.05,
        }
    }

    /// Wet and heavy: sticks, clumps and flows without cracking.
    pub fn slush() -> Self {
        Self {
            density: 480.0,
            youngs: 6.0e4,
            poisson: 0.3,
            stiffening: 2.0,
            crush: 1.8e3,
            crush_hardening: 5.0,
            tensile: 1.6e3,
            cohesion: 1.1e3,
            strength_hardening: 1.5,
            friction_deg: 17.0,
            crack_opening: 0.012,
            crack_slip: 0.05,
            healing: 10.0,
            sinter_time: 0.6,
            residual: 0.55,
            displacement: 0.7,
            damping: 4.0,
            variation: 0.2,
            wetness: 0.85,
        }
    }

    /// Wind slab or refrozen crust: stiff, brittle, breaks into plates.
    pub fn crust() -> Self {
        Self {
            density: 380.0,
            youngs: 2.2e5,
            poisson: 0.22,
            stiffening: 1.6,
            crush: 1.6e4,
            crush_hardening: 4.0,
            tensile: 6.0e3,
            cohesion: 9.0e3,
            strength_hardening: 2.0,
            friction_deg: 31.0,
            crack_opening: 0.0006,
            crack_slip: 0.002,
            healing: 0.5,
            sinter_time: f32::INFINITY,
            residual: 0.04,
            displacement: 0.4,
            damping: 1.0,
            variation: 0.5,
            wetness: 0.15,
        }
    }

    pub fn named(name: &str) -> SnowResult<Self> {
        match name {
            "powder" => Ok(Self::powder()),
            "packed" => Ok(Self::packed()),
            "slush" => Ok(Self::slush()),
            "crust" => Ok(Self::crust()),
            _ => Err(SnowError::InvalidConfig(format!(
                "unknown snow '{name}'; expected powder, packed, slush or crust"
            ))),
        }
    }

    /// Log compaction at which the pores are gone.
    pub fn ice_limit(&self) -> f32 {
        (ICE_DENSITY / self.density).ln()
    }

    /// Log compaction beyond which stiffness stops growing. Real snow keeps
    /// stiffening; following it would only shorten the step.
    pub fn stiff_limit(&self) -> f32 {
        (400.0 / self.density).ln().max(0.0)
    }

    pub fn bulk(&self) -> f32 {
        self.youngs / (3.0 * (1.0 - 2.0 * self.poisson))
    }

    pub fn shear(&self) -> f32 {
        self.youngs / (2.0 * (1.0 + self.poisson))
    }

    /// Elastic wave speed of snow compacted by `densest`, m/s.
    pub fn wave_speed(&self, densest: f32) -> f32 {
        let modulus = self.bulk() + 4.0 / 3.0 * self.shear();
        let a = densest.clamp(0.0, self.ice_limit());
        let gain = (self.stiffening * a.min(self.stiff_limit()) - a).exp();
        (modulus * gain.max(1.0) / self.density).sqrt()
    }

    /// Stable step for a lone point as a share of the elastic limit (Bai &
    /// Schroeder 2022, quadratic splines); tighter than the bulk limit.
    pub(crate) fn particle_courant(&self) -> f32 {
        0.92 * ((1.0 - self.poisson) / (2.0 * (1.0 + self.poisson))).sqrt()
    }

    /// Volume gained per unit of shear once loaded snow slides.
    pub(crate) fn swelling(&self) -> f32 {
        0.45 * self.displacement * self.friction_deg.to_radians().tan() * (1.0 - self.wetness)
    }

    pub fn validate(&self) -> SnowResult<()> {
        let positive = [
            ("density", self.density),
            ("youngs", self.youngs),
            ("crush", self.crush),
            ("crack_opening", self.crack_opening),
            ("crack_slip", self.crack_slip),
            ("sinter_time", self.sinter_time),
        ];
        for (name, value) in positive {
            if value.is_nan() || value <= 0.0 {
                return Err(SnowError::InvalidConfig(format!(
                    "{name} must be positive, got {value}"
                )));
            }
        }
        let unsigned = [
            ("stiffening", self.stiffening),
            ("crush_hardening", self.crush_hardening),
            ("tensile", self.tensile),
            ("cohesion", self.cohesion),
            ("strength_hardening", self.strength_hardening),
            ("healing", self.healing),
            ("damping", self.damping),
        ];
        for (name, value) in unsigned {
            if !value.is_finite() || value < 0.0 {
                return Err(SnowError::InvalidConfig(format!(
                    "{name} must be zero or more, got {value}"
                )));
            }
        }
        if self.density >= ICE_DENSITY {
            return Err(SnowError::InvalidConfig(format!(
                "density {} is not below ice ({ICE_DENSITY})",
                self.density
            )));
        }
        if !(0.0..0.5).contains(&self.poisson)
            || !(0.0..90.0).contains(&self.friction_deg)
            || !(0.0..=1.0).contains(&self.variation)
            || !(0.0..=1.0).contains(&self.residual)
            || !(0.0..1.0).contains(&self.displacement)
            || !(0.0..=1.0).contains(&self.wetness)
        {
            return Err(SnowError::InvalidConfig(
                "poisson, friction_deg, variation, residual, displacement or wetness is out of range".into(),
            ));
        }
        Ok(())
    }
}

/// A solid the snow meets. Any mesh or analytic shape, still or keyframed.
#[derive(Debug, Clone)]
pub struct SnowCollider {
    pub solid: Collider,
    pub friction: f32,
    /// Bond strength between snow and this surface, pascal. A slab of depth
    /// `h` lets go once it is pulled harder than `adhesion / (density * h)`.
    pub adhesion: f32,
    /// Half thickness given to open sheets, metres. Zero picks half a cell.
    pub shell: f32,
    /// Accumulate per-vertex `snow_pack`, `snow_wet`, and `snow_stain` contact
    /// feedback on mesh/deforming-mesh solids. Enabled automatically for
    /// [`ColliderShape::DeformingMesh`]; off by default for static/rigid solids.
    pub track_contact: bool,
    /// Share of snow that clings to this surface, 0..1. Zero disables clinging.
    pub cling: f32,
}

impl SnowCollider {
    pub fn new(id: impl Into<String>, shape: ColliderShape) -> Self {
        let track_contact = matches!(&shape, ColliderShape::DeformingMesh(_));
        Self {
            solid: Collider {
                id: id.into(),
                shape,
                linear_velocity: [0.0; 3],
                angular_velocity: [0.0; 3],
                keyframes: Vec::new(),
                pivot: None,
                sticky: false,
                friction_override: None,
                adhesion_override: None,
                enabled: true,
            },
            friction: 0.35,
            adhesion: 60.0,
            shell: 0.0,
            track_contact,
            cling: 0.0,
        }
    }

    pub fn keys(mut self, keyframes: Vec<ColliderKeyframe>) -> Self {
        self.solid.keyframes = keyframes;
        self
    }

    pub fn pivot(mut self, pivot: [f32; 3]) -> Self {
        self.solid.pivot = Some(pivot);
        self
    }

    pub fn grip(mut self, friction: f32, adhesion: f32) -> Self {
        self.friction = friction;
        self.adhesion = adhesion;
        self
    }

    pub fn track_contact(mut self, enabled: bool) -> Self {
        self.track_contact = enabled;
        self
    }

    pub fn cling(mut self, amount: f32) -> Self {
        self.cling = amount;
        if amount > 0.0 {
            self.track_contact = true;
        }
        self
    }

    /// Pose and velocity at a fractional frame. Keys are joined with
    /// continuous velocity: linear joints would strike the snow with a shock
    /// at every key.
    pub(crate) fn pose(&self, frame: f64, frame_dt: f32) -> ColliderPose {
        let mut pose = self.solid.pose(frame, frame_dt);
        let keys = &self.solid.keyframes;
        let end = keys.partition_point(|k| f64::from(k.frame) < frame);
        if end == 0 || end == keys.len() {
            return pose;
        }
        let rate = |i: usize| -> Option<(Vec3, Vec3)> {
            let (a, b) = (keys.get(i.wrapping_sub(1))?, keys.get(i)?);
            let span = (b.frame - a.frame) as f32;
            let turn = Quat::from_array(b.rotation).normalize()
                * Quat::from_array(a.rotation).normalize().conjugate();
            let turn = if turn.w < 0.0 { -turn } else { turn }.to_scaled_axis();
            Some((
                (Vec3::from(b.translation) - Vec3::from(a.translation)) / span,
                turn / span,
            ))
        };
        let Some((shift, turn)) = rate(end) else {
            return pose;
        };
        // Harmonic mean per axis: no overshoot, and rest stays rest.
        let blend = |other: Option<(Vec3, Vec3)>| {
            let mean = |p: Vec3, q: Vec3| {
                Vec3::from_array(std::array::from_fn(|k| {
                    if p[k] * q[k] > 0.0 {
                        2.0 * p[k] * q[k] / (p[k] + q[k])
                    } else {
                        0.0
                    }
                }))
            };
            other.map_or((shift, turn), |o| (mean(o.0, shift), mean(o.1, turn)))
        };
        let (v0, w0) = blend(rate(end - 1));
        let (v1, w1) = blend(rate(end + 1));
        let (a, b) = (&keys[end - 1], &keys[end]);
        let span = (b.frame - a.frame) as f32;
        let t = ((frame - f64::from(a.frame)) / f64::from(span)) as f32;
        let (t2, t3) = (t * t, t * t * t);
        let at = |total: Vec3, p: Vec3, q: Vec3| {
            ((t3 - 2.0 * t2 + t) * p + (t3 - t2) * q) * span + (3.0 * t2 - 2.0 * t3) * total
        };
        let speed = |total: Vec3, p: Vec3, q: Vec3| {
            (3.0 * t2 - 4.0 * t + 1.0) * p
                + (3.0 * t2 - 2.0 * t) * q
                + (6.0 * t - 6.0 * t2) * total / span
        };
        pose.translation = Vec3::from(a.translation) + at(shift * span, v0, v1);
        pose.linear_velocity = speed(shift * span, v0, v1) / frame_dt;
        pose.rotation = (Quat::from_scaled_axis(at(turn * span, w0, w1))
            * Quat::from_array(a.rotation))
        .normalize();
        pose.angular_velocity = speed(turn * span, w0, w1) / frame_dt;
        pose
    }

    /// Largest distance of any point from the rotation pivot, metres.
    pub(crate) fn radius(&self) -> Option<f32> {
        let pivot = Vec3::from(self.solid.pivot.unwrap_or_default());
        let far = |p: [f32; 3], r: f32| Vec3::from(p).distance(pivot) + r;
        match &self.solid.shape {
            ColliderShape::Plane { .. } => None,
            ColliderShape::Box {
                center,
                half_extents,
            } => Some(far(*center, Vec3::from(*half_extents).length())),
            ColliderShape::Sphere { center, radius } => Some(far(*center, *radius)),
            ColliderShape::Capsule { a, b, radius } => Some(far(*a, *radius).max(far(*b, *radius))),
            ColliderShape::Cylinder {
                center,
                radius,
                half_height,
            } => Some(far(*center, radius.hypot(*half_height))),
            ColliderShape::TriangleMesh(mesh) => {
                mesh.vertices.iter().map(|v| far(*v, 0.0)).reduce(f32::max)
            }
            ColliderShape::DeformingMesh(mesh) => {
                let (lo, hi) = mesh.total_bounds();
                Some(far(lo, 0.0).max(far(hi, 0.0)))
            }
        }
    }

    /// Local-space AABB of bounded shapes; `None` for infinite planes.
    pub(crate) fn local_aabb(&self) -> Option<(Vec3, Vec3)> {
        match &self.solid.shape {
            ColliderShape::Plane { .. } => None,
            ColliderShape::Box {
                center,
                half_extents,
            } => {
                let (c, h) = (Vec3::from(*center), Vec3::from(*half_extents));
                Some((c - h, c + h))
            }
            ColliderShape::Sphere { center, radius } => {
                let (c, r) = (Vec3::from(*center), Vec3::splat(*radius));
                Some((c - r, c + r))
            }
            ColliderShape::Capsule { a, b, radius } => {
                let (a, b, r) = (Vec3::from(*a), Vec3::from(*b), Vec3::splat(*radius));
                Some((a.min(b) - r, a.max(b) + r))
            }
            ColliderShape::Cylinder {
                center,
                radius,
                half_height,
            } => {
                let c = Vec3::from(*center);
                let h = Vec3::new(*radius, *radius, *half_height);
                Some((c - h, c + h))
            }
            ColliderShape::TriangleMesh(mesh) => {
                if mesh.vertices.is_empty() {
                    return Some((Vec3::ZERO, Vec3::ZERO));
                }
                let (lo, hi) = mesh.vertices.iter().map(|v| Vec3::from(*v)).fold(
                    (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)),
                    |(lo, hi), v| (lo.min(v), hi.max(v)),
                );
                let pad = Vec3::splat(self.shell.max(0.0));
                Some((lo - pad, hi + pad))
            }
            ColliderShape::DeformingMesh(mesh) => {
                let (lo, hi) = mesh.total_bounds();
                let pad = Vec3::splat(self.shell.max(0.0));
                Some((Vec3::from(lo) - pad, Vec3::from(hi) + pad))
            }
        }
    }

    /// Swept world-space AABB across the step ending at `frame` if this collider
    /// moves during that interval.
    ///
    /// Returns `None` when disabled or stationary, `Some(None)` for a moving
    /// unbounded plane, and `Some(Some((min, max)))` for a moving bounded solid.
    pub(crate) fn moving_swept_aabb(
        &self,
        frame: u32,
        frame_dt: f32,
        domain_span: f32,
    ) -> Option<Option<(Vec3, Vec3)>> {
        if !self.solid.enabled {
            return None;
        }
        if let ColliderShape::DeformingMesh(mesh) = &self.solid.shape {
            let f1 = f64::from(frame);
            let f0 = if frame == 0 { 0.0 } else { f1 - 1.0 };
            let speed = mesh
                .max_speed(f0 + 1e-4, frame_dt)
                .max(mesh.max_speed(f1, frame_dt));
            if speed <= 1e-6 {
                return None;
            }
            let (lo0, hi0) = mesh.bounds_at(f0);
            let (lo1, hi1) = mesh.bounds_at(f1);
            let pad = Vec3::splat(self.shell.max(0.0));
            let lo = Vec3::from(lo0).min(Vec3::from(lo1)) - pad;
            let hi = Vec3::from(hi0).max(Vec3::from(hi1)) + pad;
            return Some(Some((lo, hi)));
        }
        const SAMPLES: usize = 8;
        let start = f64::from(frame.saturating_sub(1));
        let r = self.radius().unwrap_or(domain_span).min(domain_span);
        let local = self.local_aabb();
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        let mut peak_speed = 0.0f32;
        for s in 0..=SAMPLES {
            let u = if frame == 0 {
                0.0
            } else {
                (s as f64 / SAMPLES as f64).max(1e-4)
            };
            let pose = self.pose(start + u, frame_dt);
            let speed = pose.linear_velocity.length() + pose.angular_velocity.length() * r;
            peak_speed = peak_speed.max(speed);
            if let Some((llo, lhi)) = local {
                let centre = pose.pivot + pose.translation;
                let origin = centre - pose.rotation * pose.pivot;
                for k in 0..8 {
                    let corner = Vec3::new(
                        if k & 1 == 0 { llo.x } else { lhi.x },
                        if k & 2 == 0 { llo.y } else { lhi.y },
                        if k & 4 == 0 { llo.z } else { lhi.z },
                    );
                    let w = origin + pose.rotation * corner;
                    lo = lo.min(w);
                    hi = hi.max(w);
                }
            }
        }
        if peak_speed <= 1e-6 {
            return None;
        }
        if local.is_none() {
            return Some(None);
        }
        let margin = Vec3::splat(peak_speed * frame_dt * 0.55 / SAMPLES as f32);
        Some(Some((lo - margin, hi + margin)))
    }
}

#[derive(Debug, Clone)]
pub struct SnowConfig {
    /// Grid cell, metres. Points sit at half this pitch.
    pub cell: f32,
    pub fps: f32,
    /// World bounds. Snow leaving them is removed and counted.
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub gravity: [f32; 3],
    pub materials: Vec<SnowMaterial>,
    pub colliders: Vec<SnowCollider>,
    /// Steps per frame; 0 derives them from stiffness and collider speed.
    pub substeps: u32,
    /// Share of the elastic stability limit used per step.
    pub courant: f32,
    /// Snow slower than this may rest, m/s.
    pub rest_speed: f32,
    /// Frames without motion before a block rests.
    pub rest_frames: u32,
    /// Accumulate the contact impulse on every collider.
    pub measure_contact: bool,
    /// Step only active `4^3` blocks and their frozen 1-ring ghost boundary.
    /// Setting `false` forces every occupied block awake on every frame.
    pub active_tiles: bool,
    /// Soft GPU-residency target in bytes for particle buffers before sleeping
    /// `16^3`-cell macro-tiles are parked losslessly in host RAM (never a hard
    /// limit: all active and ghost-ring tiles always remain GPU-resident).
    /// `0` derives a target automatically from the adapter; `u64::MAX` keeps
    /// all sleeping tiles GPU-resident.
    pub tile_vram_target: u64,
}

impl Default for SnowConfig {
    fn default() -> Self {
        Self {
            cell: 0.02,
            fps: 24.0,
            min: [-1.0, -1.0, -0.2],
            max: [1.0, 1.0, 1.5],
            gravity: [0.0, 0.0, -9.81],
            materials: vec![SnowMaterial::packed()],
            colliders: Vec::new(),
            substeps: 0,
            courant: 0.5,
            rest_speed: 0.03,
            rest_frames: 5,
            measure_contact: false,
            active_tiles: true,
            tile_vram_target: 0,
        }
    }
}

impl SnowConfig {
    pub fn spacing(&self) -> f32 {
        self.cell * 0.5
    }

    pub fn validate(&self) -> SnowResult<()> {
        let bad = |what: &str| Err(SnowError::InvalidConfig(what.into()));
        if !self.cell.is_finite() || self.cell <= 0.0 {
            return bad("cell must be positive");
        }
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return bad("fps must be positive");
        }
        if !self.gravity.iter().all(|g| g.is_finite()) {
            return bad("gravity must be finite");
        }
        if !(self.courant > 0.0 && self.courant <= 1.0) {
            return bad("courant must be within (0, 1]");
        }
        if !self.rest_speed.is_finite() || self.rest_speed < 0.0 {
            return bad("rest_speed must be zero or more");
        }
        if self.materials.is_empty() || self.materials.len() > 256 {
            return bad("between 1 and 256 materials are required");
        }
        for (lo, hi) in self.min.iter().zip(&self.max) {
            if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                return bad("bounds must be finite and max must exceed min");
            }
        }
        for m in &self.materials {
            m.validate()?;
        }
        for c in &self.colliders {
            c.solid.validate()?;
            if !(c.friction.is_finite()
                && c.friction >= 0.0
                && c.adhesion.is_finite()
                && c.adhesion >= 0.0)
                || !c.shell.is_finite()
                || c.shell < 0.0
                || !c.cling.is_finite()
                || c.cling < 0.0
            {
                return bad("collider friction, adhesion, shell and cling must be zero or more");
            }
        }
        Ok(())
    }

    /// Fastest surface point of any collider during the step that ends at `frame`, m/s.
    pub fn collider_speed(&self, frame: u32) -> f32 {
        let span = Vec3::from(self.max).distance(self.min.into());
        let frame_dt = 1.0 / self.fps;
        // Sample across the interval so oscillating colliders that reverse at a
        // keyframe (zero endpoint velocity) still report their mid-frame peak.
        let samples: &[f64] = if frame == 0 {
            &[0.0]
        } else {
            &[1e-4, 0.25, 0.5, 0.75, 1.0]
        };
        let start = f64::from(frame.saturating_sub(1));
        self.colliders
            .iter()
            .filter(|c| c.solid.enabled)
            .map(|c| {
                if let ColliderShape::DeformingMesh(mesh) = &c.solid.shape {
                    if frame == 0 {
                        return 0.0;
                    }
                    let pad = 4.0 * self.cell + c.shell.max(0.0);
                    return mesh.max_displacement_in_domain(
                        frame - 1,
                        self.min,
                        self.max,
                        pad,
                    ) / frame_dt;
                }
                let r = c.radius().unwrap_or(span).min(span);
                samples
                    .iter()
                    .map(|&u| {
                        let pose = c.pose(start + u, frame_dt);
                        pose.linear_velocity.length() + pose.angular_velocity.length() * r
                    })
                    .fold(0.0, f32::max)
            })
            .fold(0.0, f32::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyed_motion_has_continuous_velocity_and_hits_its_keys() {
        let q = |a: f32| Quat::from_rotation_y(a).to_array();
        let keys = [
            (0, 0.0, 0.0),
            (4, 0.0, 0.0),
            (8, 0.4, 0.5),
            (12, 1.0, 1.2),
            (20, 1.0, 1.2),
        ];
        let solid = SnowCollider::new(
            "s",
            ColliderShape::Sphere {
                center: [0.0; 3],
                radius: 0.1,
            },
        )
        .keys(
            keys.iter()
                .map(|&(frame, x, a)| ColliderKeyframe {
                    frame,
                    translation: [x, 0.0, 0.0],
                    rotation: q(a),
                })
                .collect(),
        );
        let dt = 1.0 / 24.0;
        for (frame, x, a) in keys {
            let p = solid.pose(f64::from(frame), dt);
            assert!((p.translation.x - x).abs() < 1e-5, "{frame}");
            assert!(
                p.rotation.angle_between(Quat::from_rotation_y(a)) < 1e-3,
                "{frame}"
            );
            let (before, after) = (
                solid.pose(f64::from(frame) - 1e-3, dt),
                solid.pose(f64::from(frame) + 1e-3, dt),
            );
            assert!(
                (before.linear_velocity - after.linear_velocity).length() < 0.02,
                "{frame}"
            );
            assert!(
                (before.angular_velocity - after.angular_velocity).length() < 0.02,
                "{frame}"
            );
        }
        let (a, b) = (solid.pose(6.0, dt), solid.pose(6.001, dt));
        assert!(
            ((b.translation - a.translation).x / (0.001 * dt) - a.linear_velocity.x).abs() < 0.02
        );
    }

    #[test]
    fn collider_speed_captures_mid_frame_peak_on_reversal() {
        let shaker = SnowCollider::new(
            "shaker",
            ColliderShape::Sphere {
                center: [0.0; 3],
                radius: 0.1,
            },
        )
        .keys(vec![
            ColliderKeyframe {
                frame: 0,
                translation: [0.0, 0.0, 0.0],
                rotation: Quat::IDENTITY.to_array(),
            },
            ColliderKeyframe {
                frame: 1,
                translation: [0.1, 0.0, 0.0],
                rotation: Quat::IDENTITY.to_array(),
            },
            ColliderKeyframe {
                frame: 2,
                translation: [0.0, 0.0, 0.0],
                rotation: Quat::IDENTITY.to_array(),
            },
        ]);
        let cfg = SnowConfig {
            fps: 24.0,
            colliders: vec![shaker],
            ..Default::default()
        };
        // Endpoint at frame 1 reverses direction (v = 0), yet mean speed across
        // [0, 1] is 0.1 * 24 = 2.4 m/s and the Hermite peak exceeds it.
        assert!(
            cfg.collider_speed(1) >= 2.4,
            "got {}",
            cfg.collider_speed(1)
        );
    }
}
