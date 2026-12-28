//! Garments on the GPU: woven cloth that hardly stretches, folds instead of
//! squashing, keeps its creases and stays outside bodies and inner layers.
//!
//! All garments of a scene are solved together, so layers push both ways. A
//! frame is many short substeps. Each one runs `forces`, a free flight, then
//! `stages` in order, and takes the new velocity from the distance covered.
#![allow(clippy::neg_cmp_op_on_partial_ord)] // `!(x > 0.)` also catches NaN.

mod air;
mod assembly;
mod attach;
mod bend;
mod body;
mod bvh;
pub mod cache;
mod chamber;
mod cloth_contact;
#[cfg(test)]
mod cloth_contact_test;
mod coarse;
mod fabrics;
pub mod folds;
#[cfg(test)]
mod geometry;
mod gpu;
mod guard;
pub mod measure;
mod membrane;
mod patches;
mod seam;
mod sim;
mod types;
pub use assembly::fold_angle;
pub use sim::{Part, Simulation};
pub use types::*;

use crate::Result;
use assembly::Assembly;
use sim::{Core, Stage};

/// Stages that change velocities before the free flight.
fn forces(
    core: &Core,
    config: &Config,
    cloth: &Assembly,
    bodies: &[Body],
) -> Result<Vec<Box<dyn Stage>>> {
    Ok(vec![
        Box::new(air::Air::new(core, config, cloth, bodies)?),
        Box::new(chamber::Chambers::new(core, config, cloth)?),
    ])
}

/// Stages that correct positions after it. The order is part of the method:
/// bending, tension, seams, contact.
fn stages(
    core: &Core,
    config: &Config,
    cloth: &Assembly,
    bodies: &[Body],
) -> Result<Vec<Box<dyn Stage>>> {
    let (attach_pre, attach_post) = attach::build(core, config, cloth, bodies)?;
    let tension = coarse::Tension::new(core, cloth)?;
    let membrane = membrane::Membrane::new(core, cloth, &tension)?;
    let seams = seam::Seams::new(core, config, cloth, &membrane.slopes)?;
    let mut stages: Vec<Box<dyn Stage>> = Vec::new();
    if let Some(pre) = attach_pre {
        stages.push(Box::new(pre));
    }
    stages.extend([
        Box::new(bend::Bending::new(core, cloth)?) as Box<dyn Stage>,
        Box::new(tension),
        Box::new(membrane),
        Box::new(seams),
    ]);
    if let Some(post) = attach_post {
        stages.push(Box::new(post));
    }
    let mut contact = match config.self_collision {
        true => Some(cloth_contact::ClothContact::new(core, config, cloth)?),
        false => None,
    };
    if bodies.iter().any(|b| !b.triangles.is_empty()) {
        let mut bodies = body::Bodies::new(core, config, cloth, bodies)?;
        if let Some(contact) = &mut contact {
            contact.keep_out(bodies.fence(core, contact.way(), contact.counts_buffer()));
        }
        stages.push(Box::new(bodies));
    }
    if let Some(contact) = contact {
        stages.push(Box::new(contact));
    }
    Ok(stages)
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use crate::{Face, Point};

    pub fn cotton() -> Material {
        Material {
            name: "cotton".into(),
            kg_m2: 0.12,
            stretch: [4000., 3000.],
            shear: 120.,
            poisson: 0.1,
            max_stretch: [0.01, 0.012],
            bend: [6e-6, 4e-6, 3e-6],
            bend_hardening: 0.,
            crease_angle: f32::INFINITY,
            crease_rate: 0.,
            damping: [0.001, 0.002],
            thickness: 0.0004,
            friction: [0.45, 0.35],
            body_friction: [0.4, 0.3],
            drag: 1.1,
            skin_drag: 0.05,
            lift: 0.6,
        }
    }

    /// Flat sheet in the XY plane at `z`, `nx` by `ny` squares with alternating diagonals.
    pub fn sheet(nx: usize, ny: usize, size: [f32; 2], z: f32) -> (Vec<Point>, Vec<Face>) {
        let at = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
        let mut points = vec![];
        for j in 0..=ny {
            for i in 0..=nx {
                points.push([
                    (i as f32 / nx as f32 - 0.5) * size[0],
                    (j as f32 / ny as f32 - 0.5) * size[1],
                    z,
                ]);
            }
        }
        let mut faces = vec![];
        for j in 0..ny {
            for i in 0..nx {
                let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                if (i + j) % 2 == 0 {
                    faces.extend([[a, b, c], [a, c, d]]);
                } else {
                    faces.extend([[a, b, d], [b, c, d]]);
                }
            }
        }
        (points, faces)
    }

    #[test]
    fn a_free_sheet_falls_and_pins_follow_their_target() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let (points, faces) = sheet(8, 8, [0.5, 0.5], 1.);
        let mut g = Garment::new("sheet", points.clone(), faces, cotton());
        g.pins = vec![0.; points.len()];
        g.pins[0] = 1.;
        let free = Garment::new("free", points.clone(), g.triangles.clone(), cotton());
        // The two start in the same place.
        let config = Config {
            self_collision: false,
            ..Default::default()
        };
        let mut sim = Simulation::new(config, &[g, free], &[]).unwrap();
        let mut targets = [points.clone(), points.clone()].concat();
        targets[0] = [0., 0., 1.1];
        let frame = Frame {
            targets: &targets,
            bodies: &[],
            wind: None,
        };
        let out = sim.advance(&frame).unwrap();
        assert_eq!(out[0], targets[0]);
        let t = 1. / 24.;
        let fall = 0.5 * 9.81 * t * t * (1. + 1. / 40.);
        let last = out[2 * points.len() - 1][2];
        assert!((last - (1. - fall)).abs() < 2e-4, "{last}");
    }
}
