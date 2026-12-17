//! Volumetric XPBD. Positions are world-space metres, stiffness in pascals.
mod cage;
use crate::{
    Face, Point, Result, Settings, Solver,
    gpu::{Input, Model},
    points,
    topology::Batch,
};
use bytemuck::{Pod, Zeroable, cast_slice};
pub use cage::{Cage, Embedding};
use glam::{Mat3, Vec3};
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Material {
    pub name: &'static str,
    pub density: f32,
    pub youngs_modulus: f32,
    pub poisson_ratio: f32,
    pub damping: f32,
    pub friction: f32,
}
const fn material(
    name: &'static str,
    density: f32,
    youngs_modulus: f32,
    poisson_ratio: f32,
    damping: f32,
    friction: f32,
) -> Material {
    Material {
        name,
        density,
        youngs_modulus,
        poisson_ratio,
        damping,
        friction,
    }
}
/// Isotropic starting estimates, not clinical tissue calibrations.
pub const PRESETS: [Material; 6] = [
    material("flesh", 1000., 18000., 0.49, 3., 0.45),
    material("muscle", 1060., 60000., 0.495, 2., 0.4),
    material("cushion_foam", 60., 30000., 0.22, 4., 0.6),
    material("silicone_rubber", 1100., 350000., 0.49, 1.2, 0.7),
    material("jelly", 1030., 12000., 0.495, 0.65, 0.35),
    material("firm_rubber", 1150., 2500000., 0.485, 1.5, 0.8),
];
impl Material {
    /// Physical Lamé pair. The stable energy uses λ + μ in its quadratic
    /// determinant term, preserving the linearized moduli even at ν = 0.
    pub fn lame(self) -> Result<(f32, f32)> {
        let nu = self.poisson_ratio;
        if !(0.0..=0.495).contains(&nu)
            || !(1.0..=1e10).contains(&self.youngs_modulus)
            || !(0.001..=1e6).contains(&self.density)
            || !(0.0..=1e4).contains(&self.damping)
            || !(0.0..=10.).contains(&self.friction)
        {
            return Err("invalid soft-body material (Poisson ratio 0..0.495)".into());
        }
        let mu = self.youngs_modulus / (2. * (1. + nu));
        Ok((2. * mu * nu / (1. - 2. * nu), mu))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Tet {
    ids: [u32; 4],
    inverse: [[f32; 4]; 3],
    lambda: [f32; 4],
}

fn edges(nodes: &[Point], ids: [u32; 4]) -> Mat3 {
    let [a, b, c, d] = ids.map(|i| Vec3::from(nodes[i as usize]));
    Mat3::from_cols(b - a, c - a, d - a)
}

impl Cage {
    /// Explicit meshes can render the nodes themselves, or supply their
    /// own rest-space embedding via the public Cage fields.
    pub fn explicit(nodes: Vec<Point>, tets: Vec<[u32; 4]>) -> Self {
        let embedding = (0..nodes.len() as u32)
            .map(|i| Embedding {
                ids: [i; 4],
                weights: [1., 0., 0., 0.],
            })
            .collect();
        Self {
            nodes,
            tets,
            embedding,
        }
    }
    pub fn volume(&self) -> f32 {
        self.tets
            .iter()
            .map(|&ids| {
                if ids.iter().all(|&i| (i as usize) < self.nodes.len()) {
                    f64::from(edges(&self.nodes, ids).determinant().abs()) / 6.
                } else {
                    f64::NAN
                }
            })
            .sum::<f64>() as f32
    }
    fn prepare(&self, pins: &[f32], material: Material, s: Settings) -> Result<(Model, Vec<Tet>)> {
        let (lambda, mu) = material.lame()?;
        let bulk = lambda + mu;
        let n = self.nodes.len();
        let mut mass = vec![0.; n];
        let mut masks = vec![0u128; n];
        let mut colors = Vec::<Vec<Tet>>::new();
        let rate = s.fps * s.substeps as f32;
        for &ids in &self.tets {
            if ids.iter().any(|&i| i as usize >= n) {
                return Err("tetrahedron index out of bounds".into());
            }
            let dm = edges(&self.nodes, ids);
            let volume = dm.determinant().abs() / 6.;
            let inv = dm.inverse();
            let scale = dm
                .to_cols_array()
                .into_iter()
                .map(f32::abs)
                .fold(0., f32::max);
            if !inv.is_finite()
                || !volume.is_finite()
                || volume <= 1e-8 * scale.powi(3)
                || volume < 1e-18
            {
                return Err("degenerate rest tetrahedron".into());
            }
            let color = ids
                .iter()
                .fold(0u128, |m, &i| m | masks[i as usize])
                .trailing_ones() as usize;
            if color >= 128 {
                return Err("tetrahedral valence exceeds 128 colors".into());
            }
            for id in ids {
                masks[id as usize] |= 1 << color;
                mass[id as usize] += 0.25 * volume * material.density;
            }
            if color == colors.len() {
                colors.push(vec![]);
            }
            let alpha = rate * rate / volume;
            let inverse = [
                inv.x_axis.extend(alpha / bulk).to_array(),
                inv.y_axis.extend(alpha / mu).to_array(),
                inv.z_axis.extend(mu / bulk).to_array(),
            ];
            colors[color].push(Tet {
                ids,
                inverse,
                lambda: [0.; 4],
            });
        }
        if mass.iter().any(|&m| m <= 0. || !m.is_finite()) {
            return Err("orphan or invalid cage vertex".into());
        }
        let inv = mass
            .iter()
            .zip(pins)
            .map(|(&m, &w)| if w == 1. { 0. } else { 1. / m })
            .collect();
        let mut rules = Vec::with_capacity(self.tets.len());
        let batches = colors
            .into_iter()
            .map(|group| {
                let batch = Batch {
                    start: rules.len() as u32,
                    count: group.len() as u32,
                    bend: false,
                };
                rules.extend(group);
                batch
            })
            .collect();
        Ok((
            Model {
                inv,
                batches,
                air: [0., 0., material.friction],
                embedded: self.embedding.len(),
            },
            rules,
        ))
    }
}

struct Influence {
    surface: usize,
    node: usize,
    weight: f32,
}

pub struct SoftSolver {
    gpu: Solver,
    nodes: Vec<Point>,
    rest: Vec<Point>,
    influences: Vec<Influence>,
    hard: Vec<usize>,
    queued: Vec<Vec<Point>>,
    pub bytes: u64,
}

impl SoftSolver {
    pub fn new(
        cage: Cage,
        rest: &[Point],
        pins: &[f32],
        material: Material,
        settings: Settings,
        body: &[Point],
        faces: &[Face],
    ) -> Result<Self> {
        let initial = cage.nodes.clone();
        Self::from_pose(cage, &initial, rest, pins, material, settings, body, faces)
    }
    /// The initial pose is separate from Dm so a simulation can start
    /// deformed, flat or inverted without corrupting its rest volumes.
    #[allow(clippy::too_many_arguments)]
    pub fn from_pose(
        cage: Cage,
        initial: &[Point],
        rest: &[Point],
        pins: &[f32],
        material: Material,
        mut settings: Settings,
        body: &[Point],
        faces: &[Face],
    ) -> Result<Self> {
        let n = cage.nodes.len();
        if !(4..=1_000_000).contains(&n)
            || !(1..=1_000_000).contains(&rest.len())
            || !(1..=2_000_000).contains(&cage.tets.len())
            || pins.len() != rest.len()
            || pins.iter().any(|w| !(0.0..=1.).contains(w))
        {
            return Err("invalid soft-body mesh or goal weights".into());
        }
        points(&cage.nodes, n)?;
        points(initial, n)?;
        points(rest, cage.embedding.len())?;
        settings.self_distance = 0.;
        settings.relax_pins = false;
        settings.damping = material.damping;
        settings.validate(true)?;
        let mut weights = vec![0f32; n];
        let mut sum = vec![0f32; n];
        let mut influences = Vec::new();
        let mut hard = vec![];
        let mut packed = Vec::with_capacity(rest.len());
        for (surface, e) in cage.embedding.iter().enumerate() {
            if e.ids.iter().any(|&i| i as usize >= n)
                || e.weights.iter().any(|w| !(0.0..=1.).contains(w))
                || (e.weights.iter().sum::<f32>() - 1.).abs() > 1e-5
            {
                return Err("invalid barycentric embedding".into());
            }
            packed.push([e.ids, e.weights.map(f32::to_bits)]);
            let pin = pins[surface];
            if pin == 1. {
                hard.push(surface);
            }
            if pin == 0. {
                continue;
            }
            for (id, w) in e.ids.into_iter().zip(e.weights) {
                if w == 0. {
                    continue;
                }
                let node = id as usize;
                weights[node] = weights[node].max(pin);
                sum[node] += w * pin;
                influences.push(Influence {
                    surface,
                    node,
                    weight: w * pin,
                });
            }
        }
        // Lift animated displacements through the normalized transpose
        // of the embedding. A translation is reproduced exactly.
        for b in &mut influences {
            b.weight /= sum[b.node];
        }
        let (model, rules) = cage.prepare(&weights, material, settings)?;
        let gpu = Solver::build(
            Input {
                model,
                initial,
                pins: &weights,
                rules: cast_slice(&rules),
                incident: cast_slice(&packed),
            },
            settings,
            body,
            faces,
        )?;
        Ok(Self {
            bytes: gpu.bytes,
            gpu,
            nodes: cage.nodes,
            rest: rest.to_vec(),
            influences,
            hard,
            queued: vec![],
        })
    }
    pub fn adapter(&self) -> String {
        self.gpu.adapter()
    }
    pub fn capacity(&self) -> usize {
        self.gpu.capacity()
    }
    pub fn enqueue(&mut self, targets: &[Point], body: &[Point]) -> Result<()> {
        points(targets, self.rest.len())?;
        if self.influences.is_empty() {
            self.gpu.enqueue(&self.nodes, body)?;
        } else {
            let mut goals = self.nodes.clone();
            for b in &self.influences {
                let displacement =
                    Vec3::from(targets[b.surface]) - Vec3::from(self.rest[b.surface]);
                goals[b.node] = (Vec3::from(goals[b.node]) + b.weight * displacement).to_array();
            }
            self.gpu.enqueue(&goals, body)?;
        }
        self.queued
            .push(self.hard.iter().map(|&i| targets[i]).collect());
        Ok(())
    }
    pub fn drain(&mut self) -> Result<Vec<Vec<Point>>> {
        let mut frames = self.gpu.drain()?;
        for (frame, goals) in frames.iter_mut().zip(self.queued.drain(..)) {
            for (&i, p) in self.hard.iter().zip(goals) {
                frame[i] = p;
            }
        }
        Ok(frames)
    }
    pub fn advance(&mut self, targets: &[Point], body: &[Point]) -> Result<Vec<Point>> {
        if !self.queued.is_empty() {
            return Err("drain pending soft-body frames first".into());
        }
        self.enqueue(targets, body)?;
        Ok(self.drain()?.remove(0))
    }
}
