//! Grid-aligned moving-domain state and particle reconciliation.
//!
//! Shifting the simulation window only changes the grid origin in exact
//! integer cell steps. Inertial particle positions and velocities stay in the
//! same world frame inside the window, so no fictitious forces and no
//! interpolation diffusion are introduced. Particles that leave through an
//! open face are culled; closed faces clamp; open-face sponge strips damp
//! inward backflow.

use crate::config::BoundaryMask;
use crate::types::GpuParticle;

/// Statistics of one moving-window update.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WindowShiftStats {
    /// Integer cells shifted on this update (the delta applied now).
    pub shift_cells: [i64; 3],
    /// Cumulative integer cell offset from the base window origin.
    pub total_offset_cells: [i64; 3],
    /// Number of non-zero shifts applied since construction.
    pub shift_events: u64,
    /// Particles removed because they were dead or left through an open face.
    pub culled_particles: usize,
    /// Particles whose velocity was damped by an open-face sponge strip.
    pub damped_particles: usize,
    /// New world-space window minimum.
    pub new_min: [f32; 3],
    /// New world-space window maximum.
    pub new_max: [f32; 3],
}

/// Moving-window origin state in exact integer cell offsets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowState {
    pub base_min: [f32; 3],
    pub base_max: [f32; 3],
    pub cell_offset: [i64; 3],
    pub shift_events: u64,
}

impl WindowState {
    pub fn new(base_min: [f32; 3], base_max: [f32; 3]) -> Self {
        Self {
            base_min,
            base_max,
            cell_offset: [0; 3],
            shift_events: 0,
        }
    }

    /// Constant physical size of the window.
    pub fn size(&self) -> [f32; 3] {
        [
            self.base_max[0] - self.base_min[0],
            self.base_max[1] - self.base_min[1],
            self.base_max[2] - self.base_min[2],
        ]
    }

    /// World-space bounds for the current integer cell offset.
    ///
    /// The origin is evaluated in `f64` from the fixed base so thousands of
    /// shifts cannot accumulate floating-point drift.
    pub fn current_bounds(&self, dx: f32) -> ([f32; 3], [f32; 3]) {
        let mut min = [0.0f32; 3];
        let mut max = [0.0f32; 3];
        for axis in 0..3 {
            let offset = self.cell_offset[axis] as f64 * f64::from(dx);
            min[axis] = (f64::from(self.base_min[axis]) + offset) as f32;
            max[axis] = (f64::from(self.base_max[axis]) + offset) as f32;
        }
        (min, max)
    }

    /// Exact grid-aligned integer-cell delta that centers the window on
    /// `desired_center_local`.
    pub fn compute_delta(&self, desired_center_local: [f32; 3], dx: f32) -> [i64; 3] {
        if !dx.is_finite() || dx <= 0.0 || desired_center_local.iter().any(|c| !c.is_finite()) {
            return [0; 3];
        }
        let size = self.size();
        let mut delta = [0i64; 3];
        for axis in 0..3 {
            let desired_min =
                f64::from(desired_center_local[axis]) - 0.5 * f64::from(size[axis]);
            let target = ((desired_min - f64::from(self.base_min[axis])) / f64::from(dx))
                .round() as i64;
            delta[axis] = target.saturating_sub(self.cell_offset[axis]);
        }
        delta
    }

    /// Applies an integer cell delta and returns the updated world-space bounds.
    pub fn apply_delta(&mut self, delta: [i64; 3], dx: f32) -> ([f32; 3], [f32; 3]) {
        if delta != [0; 3] {
            for axis in 0..3 {
                self.cell_offset[axis] = self.cell_offset[axis].saturating_add(delta[axis]);
            }
            self.shift_events = self.shift_events.saturating_add(1);
        }
        self.current_bounds(dx)
    }
}

/// Reconciles primary particles with a shifted window.
///
/// Interior particles keep their exact inertial position, velocity, APIC
/// matrix and flags. Dead particles and particles outside an open face are
/// removed by in-place compaction. Particles outside a closed face are clamped
/// to half a cell inside the wall with their outward normal velocity zeroed.
/// Inside an open-face sponge strip the inward normal velocity (or the whole
/// velocity when `outflow_only` is false) is damped by
/// `((band - d) / band)^2 * sponge_strength`.
///
/// Returns `(culled_count, damped_count)`.
#[allow(clippy::too_many_arguments)]
pub fn reconcile_particles_for_window(
    particles: &mut Vec<GpuParticle>,
    new_min: [f32; 3],
    new_max: [f32; 3],
    dx: f32,
    boundaries: &BoundaryMask,
    sponge_cells: u32,
    sponge_strength: f32,
    outflow_only: bool,
    shift_delta: [i64; 3],
) -> (usize, usize) {
    let _ = shift_delta;
    let closed = [
        boundaries.x_min_closed,
        boundaries.x_max_closed,
        boundaries.y_min_closed,
        boundaries.y_max_closed,
        boundaries.z_min_closed,
        boundaries.z_max_closed,
    ];
    let lo_margin = [
        new_min[0] + 0.5 * dx,
        new_min[1] + 0.5 * dx,
        new_min[2] + 0.5 * dx,
    ];
    let hi_margin = [
        new_max[0] - 0.5 * dx,
        new_max[1] - 0.5 * dx,
        new_max[2] - 0.5 * dx,
    ];
    let sponge_width = sponge_cells as f32 * dx;
    let strength = sponge_strength.clamp(0.0, 1.0);
    let use_sponge = sponge_cells > 0 && sponge_width > 0.0 && strength > 0.0;

    let mut culled = 0usize;
    let mut damped = 0usize;
    let mut write = 0usize;
    for read in 0..particles.len() {
        let mut particle = particles[read];
        if particle.c2_flags[3].to_bits() & 1 == 0 {
            culled += 1;
            continue;
        }

        let mut escaped = false;
        for axis in 0..3 {
            let position = particle.pos_mass[axis];
            if !closed[2 * axis] && position < new_min[axis] {
                escaped = true;
            }
            if !closed[2 * axis + 1] && position > new_max[axis] {
                escaped = true;
            }
        }
        if escaped {
            culled += 1;
            continue;
        }

        for axis in 0..3 {
            let position = particle.pos_mass[axis];
            if closed[2 * axis] && position < lo_margin[axis] {
                particle.pos_mass[axis] = lo_margin[axis];
                if particle.vel_vol[axis] < 0.0 {
                    particle.vel_vol[axis] = 0.0;
                }
            } else if closed[2 * axis + 1] && position > hi_margin[axis] {
                particle.pos_mass[axis] = hi_margin[axis];
                if particle.vel_vol[axis] > 0.0 {
                    particle.vel_vol[axis] = 0.0;
                }
            }
        }

        if use_sponge {
            let before = particle.vel_vol;
            for axis in 0..3 {
                if !closed[2 * axis] {
                    let distance = particle.pos_mass[axis] - new_min[axis];
                    if distance >= 0.0 && distance < sponge_width {
                        let t = (sponge_width - distance) / sponge_width;
                        let weight = t * t * strength;
                        let factor = 1.0 - weight;
                        if outflow_only {
                            if particle.vel_vol[axis] > 0.0 {
                                particle.vel_vol[axis] *= factor;
                            }
                        } else {
                            for v in particle.vel_vol.iter_mut().take(3) {
                                *v *= factor;
                            }
                        }
                    }
                }
                if !closed[2 * axis + 1] {
                    let distance = new_max[axis] - particle.pos_mass[axis];
                    if distance >= 0.0 && distance < sponge_width {
                        let t = (sponge_width - distance) / sponge_width;
                        let weight = t * t * strength;
                        let factor = 1.0 - weight;
                        if outflow_only {
                            if particle.vel_vol[axis] < 0.0 {
                                particle.vel_vol[axis] *= factor;
                            }
                        } else {
                            for v in particle.vel_vol.iter_mut().take(3) {
                                *v *= factor;
                            }
                        }
                    }
                }
            }
            if particle.vel_vol != before {
                damped += 1;
            }
        }

        particles[write] = particle;
        write += 1;
    }
    particles.truncate(write);
    (culled, damped)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn particle(pos: [f32; 3], vel: [f32; 3], active: bool) -> GpuParticle {
        GpuParticle {
            pos_mass: [pos[0], pos[1], pos[2], 2.0],
            vel_vol: [vel[0], vel[1], vel[2], 0.001],
            c0_wet: [0.1, 0.2, 0.3, 0.4],
            c1_age: [0.5, 0.6, 0.7, 0.8],
            c2_flags: [0.9, 1.0, 1.1, f32::from_bits(u32::from(active))],
        }
    }

    fn open_x_max() -> BoundaryMask {
        BoundaryMask {
            x_max_closed: false,
            ..BoundaryMask::all_closed()
        }
    }

    #[test]
    fn integer_snapping_is_grid_aligned() {
        let mut state = WindowState::new([0.0; 3], [1.0; 3]);
        let dx = 0.25;
        let delta = state.compute_delta([0.5 + 0.75, 0.5, 0.5 - 0.5], dx);
        assert_eq!(delta, [3, 0, -2]);
        let (min, max) = state.apply_delta(delta, dx);
        assert_eq!(min, [0.75, 0.0, -0.5]);
        assert_eq!(max, [1.75, 1.0, 0.5]);
        assert_eq!(state.cell_offset, [3, 0, -2]);
        assert_eq!(state.shift_events, 1);

        // Fractional positions snap to the nearest integer cell.
        let delta = state.compute_delta([0.5 + 0.75 + 0.12, 0.5, 0.0], dx);
        assert_eq!(delta, [0, 0, 0]);
        let delta = state.compute_delta([0.5 + 0.75 + 0.13, 0.5, 0.0], dx);
        assert_eq!(delta, [1, 0, 0]);

        // Degenerate inputs do not move the window.
        assert_eq!(state.compute_delta([f32::NAN, 0.0, 0.0], dx), [0; 3]);
        assert_eq!(state.compute_delta([0.0; 3], 0.0), [0; 3]);
    }

    #[test]
    fn bounds_do_not_drift_over_ten_thousand_shifts() {
        let base_min = [0.1f32, -0.35, 2.0];
        let base_max = [1.1f32, 0.65, 3.0];
        let dx = 0.075f32;
        let mut state = WindowState::new(base_min, base_max);
        for i in 0..10_000i64 {
            let delta = match i % 4 {
                0 => [1, 0, 0],
                1 => [-1, 0, 0],
                2 => [0, 1, -1],
                _ => [0, 0, 1],
            };
            state.apply_delta(delta, dx);
        }
        assert_eq!(state.shift_events, 10_000);
        assert_eq!(state.cell_offset, [0, 2500, 0]);
        let (min, max) = state.current_bounds(dx);
        for axis in 0..3 {
            let expected_min = (f64::from(base_min[axis])
                + state.cell_offset[axis] as f64 * f64::from(dx)) as f32;
            let expected_max = (f64::from(base_max[axis])
                + state.cell_offset[axis] as f64 * f64::from(dx)) as f32;
            assert_eq!(min[axis].to_bits(), expected_min.to_bits());
            assert_eq!(max[axis].to_bits(), expected_max.to_bits());
        }
    }

    #[test]
    fn open_face_culls_and_compacts() {
        let mut particles = vec![
            particle([0.5, 0.5, 0.5], [1.0, 0.0, 0.0], true),
            particle([0.2, 0.2, 0.2], [0.0; 3], false),
            particle([1.2, 0.5, 0.5], [2.0, 0.0, 0.0], true),
            particle([0.3, -0.1, 0.5], [0.0, -1.0, 0.0], true),
        ];
        let original = particles[0];
        let boundaries = open_x_max();
        let (culled, damped) = reconcile_particles_for_window(
            &mut particles,
            [0.0; 3],
            [1.0; 3],
            0.1,
            &boundaries,
            0,
            0.0,
            true,
            [0, 0, 0],
        );
        assert_eq!(culled, 2);
        assert_eq!(damped, 0);
        assert_eq!(particles.len(), 2);
        assert_eq!(particles[0], original);
        // Closed y_min face clamps with zero outward normal velocity.
        assert!((particles[1].pos_mass[1] - 0.05).abs() < 1e-6);
        assert_eq!(particles[1].vel_vol[1], 0.0);
    }

    #[test]
    fn closed_faces_clamp_and_zero_outward_normal_velocity() {
        let boundaries = BoundaryMask::all_closed();
        let mut particles = vec![
            particle([1.1, -0.05, 0.5], [2.0, -3.0, 1.0], true),
            particle([1.2, 1.05, 0.2], [1.5, 2.5, -1.0], true),
            particle([0.5, 0.5, 0.5], [0.25, -0.25, 0.75], true),
        ];
        let untouched = particles[2];
        let (culled, damped) = reconcile_particles_for_window(
            &mut particles,
            [0.0; 3],
            [1.0; 3],
            0.1,
            &boundaries,
            4,
            0.5,
            true,
            [0, 0, 0],
        );
        assert_eq!(culled, 0);
        assert_eq!(damped, 0);
        assert!((particles[0].pos_mass[0] - 0.95).abs() < 1e-6);
        assert!((particles[0].pos_mass[1] - 0.05).abs() < 1e-6);
        assert_eq!(particles[0].vel_vol[0], 0.0);
        assert_eq!(particles[0].vel_vol[1], 0.0);
        assert_eq!(particles[0].vel_vol[2], 1.0);
        assert!((particles[1].pos_mass[0] - 0.95).abs() < 1e-6);
        assert!((particles[1].pos_mass[1] - 0.95).abs() < 1e-6);
        assert_eq!(particles[1].vel_vol[0], 0.0);
        assert_eq!(particles[1].vel_vol[1], 0.0);
        assert_eq!(particles[1].vel_vol[2], -1.0);
        assert_eq!(particles[2], untouched);
    }

    #[test]
    fn outflow_only_sponge_damps_inward_backflow() {
        let boundaries = open_x_max();
        let dx = 0.1;
        let band = 0.4;
        let strength = 0.5;
        let mut particles = vec![
            particle([0.9, 0.5, 0.5], [-2.0, 1.0, 0.0], true),
            particle([0.9, 0.3, 0.5], [2.0, 1.0, 0.0], true),
            particle([0.2, 0.5, 0.5], [-2.0, 1.0, 0.0], true),
        ];
        let outflow = particles[1];
        let interior = particles[2];
        let (culled, damped) = reconcile_particles_for_window(
            &mut particles,
            [0.0; 3],
            [1.0; 3],
            dx,
            &boundaries,
            4,
            strength,
            true,
            [1, 0, 0],
        );
        assert_eq!(culled, 0);
        assert_eq!(damped, 1);
        let distance = 1.0 - 0.9;
        let t = (band - distance) / band;
        let weight = t * t * strength;
        assert!((particles[0].vel_vol[0] - (-2.0 * (1.0 - weight))).abs() < 1e-6);
        assert_eq!(particles[0].vel_vol[1], 1.0);
        assert_eq!(particles[1], outflow);
        assert_eq!(particles[2], interior);
    }

    #[test]
    fn interior_particles_are_completely_untouched() {
        let boundaries = BoundaryMask {
            x_max_closed: false,
            z_max_closed: false,
            ..BoundaryMask::all_closed()
        };
        let interior = particle([0.5, 0.5, 0.5], [1.25, -0.75, 0.5], true);
        let mut particles = vec![interior];
        let (culled, damped) = reconcile_particles_for_window(
            &mut particles,
            [0.0; 3],
            [1.0; 3],
            0.05,
            &boundaries,
            4,
            1.0,
            true,
            [2, -1, 0],
        );
        assert_eq!((culled, damped), (0, 0));
        assert_eq!(particles.len(), 1);
        assert_eq!(particles[0], interior);
    }
}
