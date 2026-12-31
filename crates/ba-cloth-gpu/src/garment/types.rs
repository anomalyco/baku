//! Inputs of the garment simulation. SI units, world space.
use crate::{Face, Point, Result};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

/// Default physical stiffness (N/m for an isolated vertex, N/m per metre along a
/// pinned edge) when `Garment::pins` has a soft weight in `(0, 1)` and
/// `Garment::pin_stiffness` is empty. Scaled by `w / (1 - w)`.
pub const DEFAULT_PIN_STIFFNESS: f32 = 400.;
/// Default physical stiffness per area (N/m per m²) for a 2D soft-pinned patch
/// when `Garment::pin_stiffness` is empty. Scaled by `w / (1 - w)`.
pub const DEFAULT_PIN_AREA_STIFFNESS: f32 = 20_000.;

/// One fabric. Values are measured properties of the cloth, never of the mesh
/// or the time step: refining a pattern does not change how it drapes.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    /// Mass per area, kg/m².
    pub kg_m2: f32,
    /// Tension and compression stiffness along warp and weft, N/m.
    pub stretch: [f32; 2],
    /// In-plane shear stiffness, N/m.
    pub shear: f32,
    /// Coupling between warp and weft strain, from 0 to below 0.5.
    pub poisson: f32,
    /// Strain at which warp and weft stop giving, such as 0.01.
    pub max_stretch: [f32; 2],
    /// Bending rigidity along warp, weft and bias, N·m. Bias is at least a quarter
    /// of warp plus weft, which is what threads give that turn freely.
    pub bend: [f32; 3],
    /// Relative growth of bending rigidity with squared curvature, m².
    pub bend_hardening: f32,
    /// Fold angle in radians, over 1 cm of cloth, past which a fold starts to
    /// stay. Infinity never creases.
    pub crease_angle: f32,
    /// Share of the excess fold angle that stays, 1/s.
    pub crease_rate: f32,
    /// Internal damping times of stretching and bending, s.
    pub damping: [f32; 2],
    /// Thickness of one layer, m.
    pub thickness: f32,
    /// Static and kinetic Coulomb friction, cloth on cloth.
    pub friction: [f32; 2],
    /// Static and kinetic Coulomb friction, cloth on bodies.
    pub body_friction: [f32; 2],
    /// Drag coefficients across and along the surface, and lift. They count per
    /// area of cloth, both sides together.
    pub drag: f32,
    pub skin_drag: f32,
    pub lift: f32,
}

/// The shape in which the cloth carries no in-plane strain.
#[derive(Clone, Debug)]
pub enum Rest {
    /// The given mesh itself. `warp` is projected onto every triangle.
    Shape { positions: Vec<Point>, warp: Point },
    /// Flat sewing pattern in metres, three corners per triangle, x along the
    /// weft and y along the warp.
    Pattern { corners: Vec<[[f32; 2]; 3]> },
}

/// Fold angles the cloth returns to when nothing acts on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestFold {
    Flat,
    /// The angles of `Rest::Shape`, or of the starting pose for a pattern.
    FromShape,
}

/// A pressed fold: pleat, trouser crease, collar or lapel roll line.
#[derive(Clone, Copy, Debug)]
pub struct Crease {
    pub edge: [u32; 2],
    /// Signed fold angle in radians, 0 flat, positive where the cloth bends away
    /// from the front of its triangles (a ridge), negative in a valley.
    pub angle: f32,
    /// Bending rigidity relative to the fabric across this edge.
    pub stiffness: f32,
}

/// Vertices sewn together in pairs. Zero frames from frame 0 start closed.
///
/// The edges draw together from `start_frame` on and meet after `frames`. From
/// then on they are one row of vertices. Where one edge is longer than the
/// other, it is gathered into it. A pair that something holds apart stays open,
/// see `Simulation::open_seams`.
#[derive(Clone, Debug)]
pub struct Seam {
    pub pairs: Vec<[u32; 2]>,
    pub start_frame: u32,
    pub frames: u32,
}

/// Air held by a closed set of triangles, such as a quilted pocket of a puffer.
/// Edges joined by seams count as closed. The triangles may be wound either way;
/// where they enclose nothing at the start, the first one faces out.
#[derive(Clone, Debug)]
pub struct Chamber {
    pub triangles: Vec<u32>,
    /// Overpressure at the starting volume, Pa.
    pub pressure: f32,
    /// Keeps pressure times volume: squeezing raises the pressure.
    pub sealed: bool,
}

/// Anchors a cloth vertex to a barycentric point on a body triangle, with
/// separate physical stiffnesses along the triangle normal and tangent plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attachment {
    /// Vertex index within the owning garment.
    pub vertex: u32,
    /// Index of the body in the simulation's body slice.
    pub body: u32,
    /// Triangle index within that body.
    pub triangle: u32,
    /// Barycentric weights on the body triangle (sum to 1).
    pub barycentric: [f32; 3],
    /// Signed rest offset along the body triangle's unit normal, m.
    pub offset: f32,
    /// Stiffness along the body triangle normal, N/m.
    pub normal_stiffness: f32,
    /// Stiffness in the body triangle's tangent (sliding) plane, N/m.
    pub tangent_stiffness: f32,
}

/// Connects a vertex of one garment to a vertex or edge point of the same or
/// another garment with a physical spring (or rigid link when `stiffness` is
/// `f32::INFINITY`). Set `vertex_b[0] == vertex_b[1]` (or `t == 0.0`) for a
/// vertex-to-vertex tie.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tie {
    pub garment_a: u32,
    pub vertex_a: u32,
    pub garment_b: u32,
    pub vertex_b: [u32; 2],
    /// Interpolation parameter along `vertex_b[0] -> vertex_b[1]`, in `[0, 1]`.
    pub t: f32,
    /// Target distance between the two points, m (0 pulls them together).
    pub rest_length: f32,
    /// Physical stiffness, N/m (`f32::INFINITY` for a rigid distance link).
    pub stiffness: f32,
}

#[derive(Clone, Debug)]
pub struct Garment {
    pub name: String,
    /// Starting pose in the world.
    pub positions: Vec<Point>,
    pub triangles: Vec<Face>,
    pub rest: Rest,
    pub folds: RestFold,
    pub materials: Vec<Material>,
    /// One material per triangle. Empty uses the first everywhere.
    pub triangle_material: Vec<u32>,
    /// Worn order. A higher layer stays outside every lower one.
    pub layer: u32,
    /// Optional worn-order layer per triangle (for panels such as collars or
    /// cuffs within one garment). Empty uses `layer` everywhere.
    pub triangle_layer: Vec<u32>,
    /// Optional generic part ID per triangle for `Config::disabled_collisions`.
    /// Empty uses 0 everywhere.
    pub triangle_part: Vec<u32>,
    /// 1 follows the frame's target, 0 is free, between is a soft hold. Empty is free.
    pub pins: Vec<f32>,
    /// Optional explicit physical soft-pin stiffness per vertex, N/m
    /// (`f32::INFINITY` acts as a hard pin). Empty derives mesh-independent
    /// stiffness from `pins`.
    pub pin_stiffness: Vec<f32>,
    /// Rest size of elastic and ribbing per vertex along warp and weft: 0.8
    /// pulls in by 20 %. Empty is 1.
    pub elastic: Vec<[f32; 2]>,
    /// Bending rigidity multiplier per vertex, such as interfacing. Empty is 1.
    pub stiffness: Vec<f32>,
    pub creases: Vec<Crease>,
    pub seams: Vec<Seam>,
    pub chambers: Vec<Chamber>,
    pub attachments: Vec<Attachment>,
}

/// Wind with travelling gusts and divergence-free eddies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wind {
    pub velocity: Point,
    /// Gusts of one to four seconds: rms change of the speed, relative to the mean.
    pub gust: f32,
    /// Eddies: rms velocity in each direction, relative to the mean speed. Open
    /// ground has about 0.15, a street 0.3.
    pub turbulence: f32,
    /// Size of the largest eddy, m.
    pub eddy: f32,
    pub seed: u32,
}

/// A body the cloth collides with. Its vertices move, its triangles stay the same.
#[derive(Clone, Debug)]
pub struct Body {
    pub name: String,
    pub positions: Vec<Point>,
    /// Counter-clockwise seen from outside.
    pub triangles: Vec<Face>,
    /// Multiplies the body friction of the fabric.
    pub friction: f32,
    /// Distance kept between this surface and the cloth, m.
    pub gap: f32,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub fps: f32,
    pub gravity: Point,
    /// kg/m³.
    pub air_density: f32,
    pub wind: Wind,
    /// Substeps per frame. `None` picks them from the speed and the mesh.
    pub substeps: Option<u32>,
    /// Loss of velocity to the surroundings, 1/s. Air drag is separate.
    pub damping: f32,
    pub self_collision: bool,
    /// Treat consistently wound open colliders as outer surfaces when fitting
    /// a garment. Recover overlap within a local cloth edge of the surface.
    /// Leave off for free sheets that can be approached from either side.
    pub exterior_contact: bool,
    /// Generic vertex-to-vertex or vertex-to-edge ties across garments.
    pub ties: Vec<Tie>,
    /// Unordered pairs of `Garment::triangle_part` IDs that skip cloth-cloth
    /// collision (including `[p, p]` to disable self-collision within part `p`).
    pub disabled_collisions: Vec<[u32; 2]>,
    /// Maximum wait for a single GPU read-back. `None` waits without a deadline.
    pub timeout: Option<Duration>,
    /// Optional cooperative cancellation flag checked before and during GPU waits.
    pub cancel: Option<Arc<AtomicBool>>,
}

/// What changes during one frame. Slices cover all garments or bodies in order.
#[derive(Clone, Copy, Debug, Default)]
pub struct Frame<'a> {
    /// Pin targets at the end of the frame, one per cloth vertex. Empty keeps the last.
    pub targets: &'a [Point],
    /// Body vertices at the end of the frame. Empty keeps the last.
    pub bodies: &'a [Point],
    /// Replaces the wind from this frame on.
    pub wind: Option<Wind>,
}

impl Default for Wind {
    fn default() -> Self {
        Self {
            velocity: [0.; 3],
            gust: 0.,
            turbulence: 0.,
            eddy: 0.5,
            seed: 1,
        }
    }
}
impl Default for Config {
    fn default() -> Self {
        Self {
            fps: 24.,
            gravity: [0., 0., -9.81],
            air_density: 1.2,
            wind: Wind::default(),
            substeps: None,
            damping: 0.,
            self_collision: true,
            exterior_contact: false,
            ties: vec![],
            disabled_collisions: vec![],
            timeout: Some(ba_fluid_gpu::gpu_context::DEFAULT_READBACK_TIMEOUT),
            cancel: None,
        }
    }
}

impl Wind {
    pub(crate) fn validate(&self) -> Result<()> {
        let strength = [self.gust, self.turbulence];
        if !self.velocity.iter().all(|v| v.is_finite())
            || !strength.iter().all(|v| v.is_finite() && *v >= 0.)
            || !(self.eddy.is_finite() && self.eddy > 0.)
        {
            return Err("invalid wind".into());
        }
        Ok(())
    }
}
impl Config {
    pub(crate) fn validate(&self) -> Result<()> {
        self.wind.validate()?;
        let finite = self.gravity.iter().all(|v| v.is_finite());
        if !(self.fps.is_finite() && self.fps > 0.)
            || self.substeps == Some(0)
            || !finite
            || !(self.damping >= 0. && self.air_density >= 0.)
        {
            return Err("invalid cloth settings".into());
        }
        for tie in &self.ties {
            if !(0. ..=1.).contains(&tie.t)
                || !(tie.rest_length.is_finite() && tie.rest_length >= 0.)
                || !(tie.stiffness >= 0.)
            {
                return Err("invalid garment tie".into());
            }
        }
        Ok(())
    }

    pub(crate) fn validate_with(&self, garments: &[Garment], bodies: &[Body]) -> Result<()> {
        self.validate()?;
        for tie in &self.ties {
            let ga = garments
                .get(tie.garment_a as usize)
                .ok_or("garment tie names an unknown garment")?;
            let gb = garments
                .get(tie.garment_b as usize)
                .ok_or("garment tie names an unknown garment")?;
            if tie.vertex_a as usize >= ga.positions.len()
                || tie.vertex_b[0] as usize >= gb.positions.len()
                || tie.vertex_b[1] as usize >= gb.positions.len()
            {
                return Err("garment tie names an unknown vertex".into());
            }
        }
        for g in garments {
            for a in &g.attachments {
                let body = bodies.get(a.body as usize).ok_or_else(|| {
                    format!("garment '{}': attachment names an unknown body", g.name)
                })?;
                if a.triangle as usize >= body.triangles.len() {
                    return Err(format!(
                        "garment '{}': attachment names an unknown body triangle",
                        g.name
                    ));
                }
            }
        }
        Ok(())
    }
}
impl Body {
    pub(crate) fn validate(&self) -> Result<()> {
        crate::points(&self.positions, self.positions.len())?;
        crate::faces(&self.triangles, self.positions.len())?;
        if !(self.friction >= 0. && self.gap >= 0.) {
            return Err(format!("body '{}' has an invalid value", self.name));
        }
        Ok(())
    }
}

impl Material {
    pub fn validate(&self) -> Result<()> {
        let [warp, weft] = self.stretch;
        let positive = [self.kg_m2, warp, weft, self.shear, self.thickness];
        let finite = [
            &self.bend[..],
            &self.damping,
            &self.max_stretch,
            &self.friction,
            &self.body_friction,
            &[
                self.bend_hardening,
                self.crease_rate,
                self.drag,
                self.skin_drag,
                self.lift,
            ],
        ];
        if !positive.iter().all(|v| v.is_finite() && *v > 0.)
            || !finite
                .iter()
                .copied()
                .flatten()
                .all(|v| v.is_finite() && *v >= 0.)
            || !(self.crease_angle >= 0.)
            || !(0. ..0.5).contains(&self.poisson)
        {
            return Err(format!("fabric '{}' has an invalid value", self.name));
        }
        let [warp, weft, bias] = self.bend;
        if bias < 0.2499 * (warp + weft) {
            return Err(format!(
                "fabric '{}' bends more easily along the bias than its threads allow",
                self.name
            ));
        }
        Ok(())
    }
}

impl Garment {
    /// A free garment whose given mesh is its rest shape, warp along Z.
    pub fn new(
        name: impl Into<String>,
        positions: Vec<Point>,
        triangles: Vec<Face>,
        material: Material,
    ) -> Self {
        Self {
            name: name.into(),
            rest: Rest::Shape {
                positions: positions.clone(),
                warp: [0., 0., 1.],
            },
            positions,
            triangles,
            folds: RestFold::FromShape,
            materials: vec![material],
            triangle_material: vec![],
            layer: 0,
            triangle_layer: vec![],
            triangle_part: vec![],
            pins: vec![],
            pin_stiffness: vec![],
            elastic: vec![],
            stiffness: vec![],
            creases: vec![],
            seams: vec![],
            chambers: vec![],
            attachments: vec![],
        }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        self.problem().map_or(Ok(()), |what| {
            Err(format!("garment '{}': {what}", self.name))
        })
    }

    fn problem(&self) -> Option<String> {
        let (n, m) = (self.positions.len(), self.triangles.len());
        if n == 0 || m == 0 {
            return Some("needs vertices and triangles".into());
        }
        if let Err(e) = crate::points(&self.positions, n).and(crate::faces(&self.triangles, n)) {
            return Some(e);
        }
        let per_vertex = [
            (self.pins.len(), "pins"),
            (self.pin_stiffness.len(), "pin_stiffness"),
            (self.elastic.len(), "elastic"),
            (self.stiffness.len(), "stiffness"),
        ];
        for (len, what) in per_vertex {
            if len != 0 && len != n {
                return Some(format!("{what} needs one value per vertex"));
            }
        }
        if !self.pins.iter().all(|p| (0. ..=1.).contains(p)) {
            return Some("pin weights go from 0 to 1".into());
        }
        if !self.pin_stiffness.iter().all(|k| *k >= 0.) {
            return Some("pin stiffness must be non-negative".into());
        }
        if !self.triangle_layer.is_empty() && self.triangle_layer.len() != m {
            return Some("triangle layers do not match its triangles".into());
        }
        if !self.triangle_part.is_empty() && self.triangle_part.len() != m {
            return Some("triangle parts do not match its triangles".into());
        }
        let mut scales = self.elastic.iter().flatten().chain(&self.stiffness);
        if !scales.all(|s| s.is_finite() && *s > 0.) {
            return Some("elastic and stiffness must be positive".into());
        }
        let kinds = self.materials.len();
        if kinds == 0 {
            return Some("needs a material".into());
        }
        if !self.triangle_material.is_empty()
            && (self.triangle_material.len() != m
                || self.triangle_material.iter().any(|&k| k as usize >= kinds))
        {
            return Some("triangle materials do not match its triangles".into());
        }
        if let Some(e) = self.materials.iter().find_map(|k| k.validate().err()) {
            return Some(e);
        }
        match &self.rest {
            Rest::Shape { positions, warp } => {
                if crate::points(positions, n).is_err() {
                    return Some("the rest shape does not match its vertices".into());
                }
                if !warp.iter().all(|v| v.is_finite()) || warp.iter().all(|v| *v == 0.) {
                    return Some("the warp direction is empty".into());
                }
            }
            Rest::Pattern { corners } => {
                if corners.len() != m || !corners.iter().flatten().flatten().all(|v| v.is_finite())
                {
                    return Some("the pattern does not match its triangles".into());
                }
            }
        }
        let known = |v: u32| (v as usize) < n;
        for c in &self.creases {
            if !c.edge.into_iter().all(known) || !c.angle.is_finite() || !(c.stiffness > 0.) {
                return Some(format!("invalid crease {}-{}", c.edge[0], c.edge[1]));
            }
        }
        for [a, b] in self.seams.iter().flat_map(|s| s.pairs.iter().copied()) {
            if a == b || !known(a) || !known(b) {
                return Some(format!("invalid seam {a}-{b}"));
            }
        }
        for c in &self.chambers {
            if !c.pressure.is_finite() || c.triangles.iter().any(|&t| t as usize >= m) {
                return Some("invalid air chamber".into());
            }
        }
        for a in &self.attachments {
            let sum: f32 = a.barycentric.iter().sum();
            if !known(a.vertex)
                || !a.barycentric.iter().all(|w| w.is_finite())
                || (sum - 1.).abs() > 1e-2
                || !a.offset.is_finite()
                || !(a.normal_stiffness.is_finite() && a.normal_stiffness >= 0.)
                || !(a.tangent_stiffness.is_finite() && a.tangent_stiffness >= 0.)
            {
                return Some(format!("invalid attachment on vertex {}", a.vertex));
            }
        }
        None
    }
}
