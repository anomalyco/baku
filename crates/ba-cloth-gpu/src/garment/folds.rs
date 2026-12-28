//! Generic, angle-driven bend-slack folds and creases.
//!
//! A [`BendHinge`] describes a bending joint by its pivot, rotation axis, limb
//! direction and current bend angle. Fold placement depends on the cloth's
//! position relative to the hinge, never on mesh connectivity. The bend onset
//! is a C2 ramp after a small dead zone, so folds appear and vanish smoothly as
//! the angle grows from zero.
use crate::{Face, Point, Result};
use std::f32::consts::TAU;

/// Bend angle below which a hinge produces no folds, radians (about 6 degrees).
pub const ONSET_RAD: f32 = 0.105;
/// Angular span over which folds fade in after [`ONSET_RAD`], radians.
pub const ONSET_SPAN_RAD: f32 = 0.5;

/// One generic hinge driving slack folds around a bending joint.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BendHinge {
    /// Pivot of the joint in world space.
    pub origin: [f32; 3],
    /// Unit rotation axis of the joint.
    pub axis: [f32; 3],
    /// Unit direction along the limb leaving the joint.
    pub limb_dir: [f32; 3],
    /// Signed bend angle at the joint in radians; non-positive bends give no folds.
    pub bend_rad: f32,
    /// Characteristic cloth radius around the limb axis, metres.
    pub radius: f32,
    /// Half-length of the fold band along the limb from the hinge, metres.
    pub span: f32,
    /// Peak displacement amplitude along the smooth vertex normal, metres.
    pub amplitude: f32,
    /// Fold frequency along the limb, cycles per metre.
    pub frequency: f32,
    /// Crease sharpness exponent; 1 is a smooth wave, higher values sharpen ridges.
    pub sharpness: f32,
}

impl Default for BendHinge {
    fn default() -> Self {
        Self {
            origin: [0.; 3],
            axis: [0., 0., 1.],
            limb_dir: [0., 1., 0.],
            bend_rad: 0.,
            radius: 0.1,
            span: 0.2,
            amplitude: 0.,
            frequency: 10.,
            sharpness: 1.,
        }
    }
}

impl BendHinge {
    fn validate(&self) -> Result<()> {
        let all = [
            self.origin[0],
            self.origin[1],
            self.origin[2],
            self.axis[0],
            self.axis[1],
            self.axis[2],
            self.limb_dir[0],
            self.limb_dir[1],
            self.limb_dir[2],
            self.bend_rad,
            self.radius,
            self.span,
            self.amplitude,
            self.frequency,
            self.sharpness,
        ];
        if !all.iter().all(|v| v.is_finite()) {
            return Err("bend hinge has a non-finite value".into());
        }
        if length(self.axis) <= 1e-8 || length(self.limb_dir) <= 1e-8 {
            return Err("bend hinge axis and limb_dir must be non-zero".into());
        }
        if !(self.radius > 0. && self.span > 0.) {
            return Err("bend hinge radius and span must be positive".into());
        }
        if self.frequency < 0. {
            return Err("bend hinge frequency must be non-negative".into());
        }
        if !(self.sharpness > 0.) {
            return Err("bend hinge sharpness must be positive".into());
        }
        Ok(())
    }
}

#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn length(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

#[inline]
fn normalize(a: [f32; 3]) -> [f32; 3] {
    let len = length(a);
    if len > 1e-12 {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        [0., 0., 1.]
    }
}

#[inline]
fn smootherstep(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * t * (t * (t * 6. - 15.) + 10.)
}

/// Smooth, area-weighted vertex normals of a triangle mesh.
fn vertex_normals(positions: &[Point], tris: &[Face]) -> Vec<Point> {
    let mut normals = vec![[0.; 3]; positions.len()];
    for &[a, b, c] in tris {
        let (a, b, c) = (a as usize, b as usize, c as usize);
        let p = |i: usize| {
            let p = positions[i];
            glam::Vec3::new(p[0], p[1], p[2])
        };
        let n = (p(b) - p(a)).cross(p(c) - p(a));
        for &i in &[a, b, c] {
            normals[i][0] += n.x;
            normals[i][1] += n.y;
            normals[i][2] += n.z;
        }
    }
    for n in &mut normals {
        let len = length(*n);
        if len > 1e-12 {
            *n = [n[0] / len, n[1] / len, n[2] / len];
        } else {
            *n = [0., 0., 1.];
        }
    }
    normals
}

/// Computes displaced positions and per-vertex fold slack for a set of hinges.
///
/// `out_pos` starts as `posed_pos` and receives displacements along the smooth
/// posed vertex normal. `out_slack` receives a `[0, 1]` fold factor per vertex.
/// Passing `None` for either output skips that output.
pub fn apply_bend_folds(
    rest_pos: &[Point],
    posed_pos: &[Point],
    tris: &[Face],
    hinges: &[BendHinge],
    mut out_pos: Option<&mut [Point]>,
    mut out_slack: Option<&mut [f32]>,
) -> Result<()> {
    let n = posed_pos.len();
    if rest_pos.len() != n {
        return Err("rest and posed positions have different counts".into());
    }
    crate::points(rest_pos, n)?;
    crate::points(posed_pos, n)?;
    crate::faces(tris, n)?;
    if let Some(pos) = out_pos.as_ref()
        && pos.len() != n
    {
        return Err("out_pos length does not match vertices".into());
    }
    if let Some(slack) = out_slack.as_ref()
        && slack.len() != n
    {
        return Err("out_slack length does not match vertices".into());
    }
    for (i, hinge) in hinges.iter().enumerate() {
        hinge.validate().map_err(|e| format!("hinge {i}: {e}"))?;
    }
    if let Some(pos) = out_pos.as_deref_mut() {
        pos.copy_from_slice(posed_pos);
    }
    if let Some(slack) = out_slack.as_deref_mut() {
        slack.fill(0.);
    }
    if hinges.is_empty() {
        return Ok(());
    }
    let posed_normals = vertex_normals(posed_pos, tris);
    let rest_normals = vertex_normals(rest_pos, tris);
    let normals: Vec<Point> = posed_normals
        .iter()
        .zip(&rest_normals)
        .map(|(&p, &r)| {
            if dot(p, p) < 0.25 {
                r
            } else if dot(p, r) < 0. {
                [-p[0], -p[1], -p[2]]
            } else {
                p
            }
        })
        .collect();
    for hinge in hinges {
        let axis = normalize(hinge.axis);
        let limb = normalize(hinge.limb_dir);
        let bend = hinge.bend_rad.max(0.);
        let t = ((bend - ONSET_RAD) / ONSET_SPAN_RAD).clamp(0., 1.);
        let gate = smootherstep(t);
        if gate <= 0. {
            continue;
        }
        let sharp = hinge.sharpness.clamp(0.25, 8.);
        let sat = bend / (bend + 0.25);
        let amp = hinge.amplitude.abs();
        let amp_gate = amp / (amp + 0.01);
        for i in 0..n {
            let p = posed_pos[i];
            let d = [
                p[0] - hinge.origin[0],
                p[1] - hinge.origin[1],
                p[2] - hinge.origin[2],
            ];
            let along = dot(d, limb);
            let u = along.abs() / hinge.span;
            if u >= 1. {
                continue;
            }
            let along_axis = dot(d, axis);
            if along_axis.abs() >= 2. * hinge.radius {
                continue;
            }
            let perp_limb = [
                d[0] - limb[0] * along,
                d[1] - limb[1] * along,
                d[2] - limb[2] * along,
            ];
            let r_limb = length(perp_limb) / hinge.radius;
            // Full strength alongside the limb, fading smoothly to zero at twice
            // its radius so one joint cannot reach the opposite limb or torso.
            let radial = 1. - smootherstep((r_limb - 0.8) / 1.2);
            if radial <= 0. {
                continue;
            }
            let env = smootherstep((1. - u).clamp(0., 1.));
            if env <= 0. {
                continue;
            }
            let wave = if hinge.frequency > 0. {
                0.5 - 0.5 * (TAU * hinge.frequency * along).cos()
            } else {
                1.
            };
            // Folds are added after the settled cloth and cannot collide again, so they
            // only lift away from the body (ridges); valleys stay on the settled surface.
            // A raised cosine is smooth at the valleys without the sharp V cusps of |sin|.
            let shaped = wave.powf(sharp.max(1.0));
            let slack = (0.72 * gate * sat * radial * env * amp_gate * (0.4 + 0.6 * shaped))
                .clamp(0., 1.);
            if let Some(out) = out_slack.as_deref_mut()
                && slack > out[i]
            {
                out[i] = slack;
            }
            if let Some(out) = out_pos.as_deref_mut() {
                let disp = hinge.amplitude * gate * sat * radial * env * shaped;
                let nrm = normals[i];
                out[i][0] += nrm[0] * disp;
                out[i][1] += nrm[1] * disp;
                out[i][2] += nrm[2] * disp;
            }
        }
    }
    if let Some(pos) = out_pos.as_deref()
        && pos.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("bend folds produced a non-finite position".into());
    }
    if let Some(slack) = out_slack.as_deref()
        && slack.iter().any(|v| !v.is_finite())
    {
        return Err("bend folds produced a non-finite slack".into());
    }
    Ok(())
}

/// Convenience wrapper returning displaced positions and per-vertex slack.
pub fn bend_folds(
    rest_pos: &[Point],
    posed_pos: &[Point],
    tris: &[Face],
    hinges: &[BendHinge],
) -> Result<(Vec<Point>, Vec<f32>)> {
    let mut positions = posed_pos.to_vec();
    let mut slack = vec![0.; posed_pos.len()];
    apply_bend_folds(
        rest_pos,
        posed_pos,
        tris,
        hinges,
        Some(&mut positions),
        Some(&mut slack),
    )?;
    Ok((positions, slack))
}

/// Per-vertex dihedral fold change between a rest and a posed mesh, radians.
///
/// Each vertex receives the largest absolute change of fold angle among the
/// interior edges of its incident triangles. Zero means the cloth did not bend
/// relative to its rest shape.
pub fn vertex_fold_delta(
    rest_pos: &[Point],
    posed_pos: &[Point],
    tris: &[Face],
) -> Result<Vec<f32>> {
    let n = posed_pos.len();
    if rest_pos.len() != n {
        return Err("rest and posed positions have different counts".into());
    }
    crate::points(rest_pos, n)?;
    crate::points(posed_pos, n)?;
    crate::faces(tris, n)?;
    let mut edges: std::collections::HashMap<(u32, u32), [Option<u32>; 2]> = Default::default();
    for &[a, b, c] in tris {
        for (x, y, z) in [(a, b, c), (b, c, a), (c, a, b)] {
            let key = (x.min(y), x.max(y));
            let slot = edges.entry(key).or_insert([None, None]);
            if slot[0].is_none() {
                slot[0] = Some(z);
            } else if slot[1].is_none() && slot[0] != Some(z) {
                slot[1] = Some(z);
            }
        }
    }
    let mut out = vec![0.; n];
    let at = |p: &[Point], i: u32| {
        let v = p[i as usize];
        glam::Vec3::new(v[0], v[1], v[2])
    };
    for ((a, b), [c, d]) in edges {
        let (Some(c), Some(d)) = (c, d) else {
            continue;
        };
        let rest = crate::garment::fold_angle(
            at(rest_pos, a),
            at(rest_pos, b),
            at(rest_pos, c),
            at(rest_pos, d),
        );
        let posed = crate::garment::fold_angle(
            at(posed_pos, a),
            at(posed_pos, b),
            at(posed_pos, c),
            at(posed_pos, d),
        );
        let delta = (posed - rest).abs();
        if !delta.is_finite() {
            continue;
        }
        for v in [a, b, c, d] {
            if delta > out[v as usize] {
                out[v as usize] = delta;
            }
        }
    }
    Ok(out)
}
