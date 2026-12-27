//! Volumetric XPBD. Positions are world-space metres, stiffness in pascals.
#![forbid(unsafe_code)]
mod cage;
mod cpu;
pub mod layer;
pub mod skin;
use crate::{
    BindVertex, Face, PaletteMatrix, Point, Result, Settings, Solver,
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
        if !(0.0..0.5).contains(&nu)
            || !(1.0..=1e10).contains(&self.youngs_modulus)
            || !(0.001..=1e6).contains(&self.density)
            || !(0.0..=1e4).contains(&self.damping)
            || !(0.0..=10.).contains(&self.friction)
        {
            return Err("invalid soft-body material (Poisson ratio must be in [0, 0.5))".into());
        }
        let mu = self.youngs_modulus / (2. * (1. + nu));
        let lambda = 2. * mu * nu / (1. - 2. * nu);
        if !mu.is_finite() || !lambda.is_finite() || !(lambda + mu).is_finite() {
            return Err("invalid soft-body material (Lamé modulus overflow)".into());
        }
        Ok((lambda, mu))
    }
}

/// Two in-plane fibre families on a boundary element give a membrane.
/// Interior directions can instead describe fascicles. Each xyz is a
/// unit direction in material space; w is effective axial modulus in Pa
/// (for a shell: Et * tributary area / tet volume). Zero disables it.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub struct Reinforcement {
    pub fibres: [[f32; 4]; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Tet {
    ids: [u32; 4],
    inverse: [[f32; 4]; 3],
    lambda: [f32; 4],
    fibres: [[f32; 4]; 2],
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
    fn prepare(
        &self,
        pins: &[f32],
        material: Material,
        s: Settings,
        layers: &[Reinforcement],
    ) -> Result<(Model, Vec<Tet>)> {
        if !layers.is_empty() && layers.len() != self.tets.len() {
            return Err("one reinforcement per tetrahedron required".into());
        }
        let (lambda, mu) = material.lame()?;
        let bulk = lambda + mu;
        let n = self.nodes.len();
        let mut mass = vec![0.; n];
        // Inline 128-color bitset avoids per-vertex heap allocations in the
        // common case; higher-valence meshes spill lazily with no color cap.
        let mut masks = vec![0u128; n];
        let mut overflow: Vec<Vec<u64>> = Vec::new();
        let mut colors = Vec::<Vec<Tet>>::new();
        let mut reinforced = false;
        let rate = s.fps * s.substeps as f32;
        for (index, &ids) in self.tets.iter().enumerate() {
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
            let used_lo = ids.iter().fold(0u128, |m, &i| m | masks[i as usize]);
            let color = if used_lo != u128::MAX {
                used_lo.trailing_ones() as usize
            } else {
                if overflow.is_empty() {
                    overflow.resize_with(n, Vec::new);
                }
                let mut word = 0;
                loop {
                    let used = ids.iter().fold(0u64, |m, &i| {
                        m | overflow[i as usize].get(word).copied().unwrap_or(0)
                    });
                    if used != u64::MAX {
                        break 128 + word * 64 + used.trailing_ones() as usize;
                    }
                    word += 1;
                }
            };
            if color < 128 {
                let bit = 1u128 << color;
                for id in ids {
                    masks[id as usize] |= bit;
                    mass[id as usize] += 0.25 * volume * material.density;
                }
            } else {
                let word = (color - 128) / 64;
                let bit = 1u64 << ((color - 128) % 64);
                for id in ids {
                    let mask = &mut overflow[id as usize];
                    if mask.len() <= word {
                        mask.resize(word + 1, 0);
                    }
                    mask[word] |= bit;
                    mass[id as usize] += 0.25 * volume * material.density;
                }
            }
            if color == colors.len() {
                colors.push(vec![]);
            }
            let alpha = rate * rate / volume;
            let mut fibres = layers.get(index).copied().unwrap_or_default().fibres;
            for fibre in &mut fibres {
                let axis = Vec3::from_slice(fibre);
                if !axis.is_finite() || !fibre[3].is_finite() || fibre[3] < 0. {
                    return Err("invalid fibre".into());
                }
                if fibre[3] > 0. {
                    let dir = axis.try_normalize().ok_or("zero fibre direction")?;
                    *fibre = (inv * dir).extend(alpha / fibre[3]).to_array();
                    if !fibre.iter().all(|v| v.is_finite()) || fibre[3] == 0. {
                        return Err("fibre compliance outside numeric range".into());
                    }
                    reinforced = true;
                }
            }
            let inverse = [
                inv.x_axis.extend(alpha / bulk).to_array(),
                inv.y_axis.extend(alpha / mu).to_array(),
                inv.z_axis.extend(mu / bulk).to_array(),
            ];
            colors[color].push(Tet {
                ids,
                inverse,
                lambda: [0.; 4],
                fibres,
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
                reinforced,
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

// Translation alone is insufficient for a node lying off a rotating
// painted patch. Choose two non-collinear support directions in rest
// space (largest radius, then largest area) for each such node.
struct Patch {
    node: usize,
    axes: [usize; 2],
    offset: Vec3,
}
fn basis(x: Vec3, y: Vec3) -> Option<Mat3> {
    let a = x.try_normalize()?;
    let c = a.cross(y).try_normalize()?;
    Some(Mat3::from_cols(a, c.cross(a), c))
}
fn patches(nodes: &[Point], rest: &[Point], influences: &[Influence]) -> Vec<Patch> {
    if influences.is_empty() {
        return vec![];
    }
    let mut centers = vec![Vec3::ZERO; nodes.len()];
    for b in influences {
        centers[b.node] += b.weight * Vec3::from(rest[b.surface]);
    }
    let mut axes = vec![[0usize; 2]; nodes.len()];
    let mut lengths = vec![0f32; nodes.len()];
    for axis in 0..2 {
        lengths.fill(0.);
        for b in influences {
            let i = b.node;
            let v = Vec3::from(rest[b.surface]) - centers[i];
            let length = if axis == 0 {
                v.length_squared()
            } else {
                v.cross(Vec3::from(rest[axes[i][0]]) - centers[i])
                    .length_squared()
            };
            if length > lengths[i] {
                lengths[i] = length;
                axes[i][axis] = b.surface;
            }
        }
    }
    axes.into_iter()
        .enumerate()
        .filter_map(|(node, axes)| {
            let offset = Vec3::from(nodes[node]) - centers[node];
            if lengths[node] <= 1e-18 || offset.length_squared() < 1e-16 {
                return None;
            }
            let [x, y] = axes.map(|i| Vec3::from(rest[i]) - centers[node]);
            Some(Patch {
                node,
                axes,
                offset: basis(x, y)?.transpose() * offset,
            })
        })
        .collect()
}
enum Backend {
    Gpu(Box<Solver>),
    Cpu(Box<cpu::CpuSoft>),
}

pub struct SoftSolver {
    backend: Backend,
    nodes: Vec<Point>,
    rest: Vec<Point>,
    patches: Vec<Patch>,
    influences: Vec<Influence>,
    /// Cage nodes directly influenced by at least one surface vertex.
    has_surface_goal: Vec<bool>,
    /// Cage nodes with no direct surface influence, plus their tet-graph neighbors
    /// for smooth harmonic goal diffusion (reproduces rigid translation exactly).
    interior: Vec<(usize, Vec<usize>)>,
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
    /// Construct with `core_depth` pinning: cage nodes strictly deeper than
    /// `core_depth` metres from `rest` are held to their evaluated-surface goal.
    /// `core_depth <= 0` disables core pinning. Uses GPU when available, else
    /// falls back cleanly to the deterministic CPU XPBD solver.
    #[allow(clippy::too_many_arguments)]
    pub fn with_core_depth(
        cage: Cage,
        rest: &[Point],
        pins: &[f32],
        material: Material,
        settings: Settings,
        core_depth: f32,
        body: &[Point],
        faces: &[Face],
    ) -> Result<Self> {
        let initial = cage.nodes.clone();
        Self::build(
            cage,
            &initial,
            rest,
            pins,
            material,
            settings,
            core_depth,
            false,
            body,
            faces,
            &[],
        )
    }
    /// Construct explicitly on the deterministic CPU XPBD backend (no GPU required).
    #[allow(clippy::too_many_arguments)]
    pub fn new_cpu(
        cage: Cage,
        rest: &[Point],
        pins: &[f32],
        material: Material,
        settings: Settings,
        core_depth: f32,
        body: &[Point],
        faces: &[Face],
    ) -> Result<Self> {
        let initial = cage.nodes.clone();
        Self::build(
            cage,
            &initial,
            rest,
            pins,
            material,
            settings,
            core_depth,
            true,
            body,
            faces,
            &[],
        )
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
        settings: Settings,
        body: &[Point],
        faces: &[Face],
    ) -> Result<Self> {
        Self::build(
            cage,
            initial,
            rest,
            pins,
            material,
            settings,
            0.0,
            false,
            body,
            faces,
            &[],
        )
    }
    /// Explicitly oriented fibre families, in original (pre-colouring) tet order.
    #[allow(clippy::too_many_arguments)]
    pub fn reinforced(
        cage: Cage,
        initial: &[Point],
        rest: &[Point],
        pins: &[f32],
        material: Material,
        settings: Settings,
        body: &[Point],
        faces: &[Face],
        layers: &[Reinforcement],
        force_cpu: bool,
    ) -> Result<Self> {
        Self::build(
            cage, initial, rest, pins, material, settings, 0., force_cpu, body, faces, layers,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn build(
        cage: Cage,
        initial: &[Point],
        rest: &[Point],
        pins: &[f32],
        material: Material,
        mut settings: Settings,
        core_depth: f32,
        force_cpu: bool,
        body: &[Point],
        faces: &[Face],
        layers: &[Reinforcement],
    ) -> Result<Self> {
        let n = cage.nodes.len();
        if n < 4
            || u32::try_from(n).is_err()
            || rest.is_empty()
            || u32::try_from(rest.len()).is_err()
            || cage.tets.is_empty()
            || u32::try_from(cage.tets.len()).is_err()
            || pins.len() != rest.len()
            || pins.iter().any(|w| !(0.0..=1.).contains(w))
            || !core_depth.is_finite()
            || core_depth < 0.0
        {
            return Err("invalid soft-body mesh or goal weights".into());
        }
        points(&cage.nodes, n)?;
        points(initial, n)?;
        points(rest, cage.embedding.len())?;
        settings.self_distance = 0.;
        settings.relax_pins = false;
        settings.damping = material.damping;
        // Damp relative to the moving evaluated-surface goal frame so carried
        // soft solids never drag behind in world space (identical to 0 when static).
        settings.follow = 1.;
        settings.validate(true)?;
        let mut weights = vec![0f32; n];
        let mut pin_sum = vec![0f32; n];
        let mut all_sum = vec![0f32; n];
        let mut pin_influences = Vec::new();
        let mut all_influences = Vec::new();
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
            for (id, w) in e.ids.into_iter().zip(e.weights) {
                if w == 0. {
                    continue;
                }
                let node = id as usize;
                all_sum[node] += w;
                all_influences.push(Influence {
                    surface,
                    node,
                    weight: w,
                });
                if pin > 0. {
                    // Only a coincident full goal may prescribe a cage DOF.
                    // A vertex inside a tet must not freeze its four corners.
                    weights[node] = weights[node].max(pin * w);
                    pin_sum[node] += w * pin;
                    pin_influences.push(Influence {
                        surface,
                        node,
                        weight: w * pin,
                    });
                }
            }
        }
        // Derive every surface-adjacent cage node's goal from the evaluated surface:
        // pinned nodes keep their pin-weighted support; unpinned nodes use the full
        // embedding's normalized transpose so their moving-frame velocity is exact.
        let mut influences = Vec::with_capacity(all_influences.len());
        let mut has_surface_goal = vec![false; n];
        for mut b in pin_influences {
            b.weight /= pin_sum[b.node];
            has_surface_goal[b.node] = true;
            influences.push(b);
        }
        for mut b in all_influences {
            if pin_sum[b.node] == 0. {
                b.weight /= all_sum[b.node];
                has_surface_goal[b.node] = true;
                influences.push(b);
            }
        }

        // Hold cage nodes deeper than `core_depth` from the rest surface.
        if core_depth > 0.0 {
            let d2_thresh = core_depth * core_depth;
            for (i, &node) in cage.nodes.iter().enumerate() {
                if weights[i] >= 1.0 {
                    continue;
                }
                let p = Vec3::from(node);
                let mut min_d2 = f32::INFINITY;
                for &s in rest {
                    let d2 = p.distance_squared(Vec3::from(s));
                    if d2 < min_d2 {
                        min_d2 = d2;
                        if min_d2 <= d2_thresh {
                            break;
                        }
                    }
                }
                if min_d2 > d2_thresh {
                    weights[i] = 1.0;
                }
            }
        }

        // Build adjacency only for deep interior nodes with no direct surface influence.
        let mut interior = Vec::new();
        if has_surface_goal.iter().any(|&h| !h) {
            let mut adj = vec![Vec::<usize>::new(); n];
            for &tet in &cage.tets {
                if tet.iter().any(|&id| id as usize >= n) {
                    continue;
                }
                for a in 0..4 {
                    for b in (a + 1)..4 {
                        let (u, v) = (tet[a] as usize, tet[b] as usize);
                        if !has_surface_goal[u] {
                            adj[u].push(v);
                        }
                        if !has_surface_goal[v] {
                            adj[v].push(u);
                        }
                    }
                }
            }
            for (i, mut nbs) in adj.into_iter().enumerate() {
                if !has_surface_goal[i] {
                    nbs.sort_unstable();
                    nbs.dedup();
                    interior.push((i, nbs));
                }
            }
        }

        let (model, rules) = cage.prepare(&weights, material, settings, layers)?;
        let use_gpu = !force_cpu && ba_fluid_gpu::gpu_context::gpu_available();
        let (backend, bytes) = if use_gpu {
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
            let b = gpu.bytes;
            (Backend::Gpu(Box::new(gpu)), b)
        } else {
            let cpu = cpu::CpuSoft::new(
                initial,
                model.inv,
                &weights,
                rules,
                model.reinforced,
                cage.embedding,
                material.friction,
                settings,
                body,
                faces,
            )?;
            let b = cpu.bytes;
            (Backend::Cpu(Box::new(cpu)), b)
        };
        Ok(Self {
            bytes,
            backend,
            patches: patches(&cage.nodes, rest, &influences),
            nodes: cage.nodes,
            rest: rest.to_vec(),
            influences,
            has_surface_goal,
            interior,
            hard,
            queued: vec![],
        })
    }
    pub fn adapter(&self) -> String {
        match &self.backend {
            Backend::Gpu(gpu) => gpu.adapter(),
            Backend::Cpu(_) => "cpu".to_owned(),
        }
    }
    pub fn capacity(&self) -> usize {
        match &self.backend {
            Backend::Gpu(gpu) => gpu.capacity(),
            Backend::Cpu(_) => usize::MAX,
        }
    }
    /// Add the speed of the moving targets once at the start of the next frame,
    /// for a soft solid that is already in motion when a take begins.
    pub fn launch(&mut self) {
        match &mut self.backend {
            Backend::Gpu(gpu) => gpu.launch(),
            Backend::Cpu(cpu) => cpu.launch(),
        }
    }
    pub fn bind_evaluated(&mut self, sources: &[crate::Collider]) -> Result<()> {
        match &mut self.backend {
            Backend::Gpu(gpu) => {
                gpu.bind_evaluated(sources)?;
                self.bytes = gpu.bytes;
                Ok(())
            }
            Backend::Cpu(_) => Err("resident GPU colliders require a GPU adapter".into()),
        }
    }
    pub fn bind_colliders(
        &mut self,
        vertices: &[BindVertex],
        initial: &[PaletteMatrix],
    ) -> Result<()> {
        match &mut self.backend {
            Backend::Gpu(gpu) => {
                gpu.bind_colliders(vertices, initial)?;
                self.bytes = gpu.bytes;
                Ok(())
            }
            Backend::Cpu(_) => Err("skinned GPU colliders require a GPU adapter".into()),
        }
    }
    pub fn enqueue(&mut self, targets: &[Point], body: &[Point]) -> Result<()> {
        self.enqueue_palette(targets, body, &[])
    }
    fn compute_goals(&self, targets: &[Point]) -> Vec<Point> {
        let mut goals = self.nodes.clone();
        if self.influences.is_empty() {
            return goals;
        }
        for b in &self.influences {
            let displacement = Vec3::from(targets[b.surface]) - Vec3::from(self.rest[b.surface]);
            goals[b.node] = (Vec3::from(goals[b.node]) + b.weight * displacement).to_array();
        }
        if !self.patches.is_empty() {
            let mut centers = vec![Vec3::ZERO; goals.len()];
            for b in &self.influences {
                centers[b.node] += b.weight * Vec3::from(targets[b.surface]);
            }
            for patch in &self.patches {
                let center = centers[patch.node];
                let [x, y] = patch.axes.map(|i| Vec3::from(targets[i]) - center);
                if let Some(frame) = basis(x, y) {
                    goals[patch.node] = (center + frame * patch.offset).to_array();
                }
            }
        }
        if !self.interior.is_empty() {
            // Diffuse displacement from surface-adjacent nodes into deep interior nodes.
            let mut disp: Vec<Vec3> = goals
                .iter()
                .zip(&self.nodes)
                .map(|(&g, &r)| Vec3::from(g) - Vec3::from(r))
                .collect();
            let mut sum = Vec3::ZERO;
            let mut cnt = 0usize;
            for (i, &has) in self.has_surface_goal.iter().enumerate() {
                if has {
                    sum += disp[i];
                    cnt += 1;
                }
            }
            let mean = if cnt > 0 {
                sum / cnt as f32
            } else {
                Vec3::ZERO
            };
            for &(i, _) in &self.interior {
                disp[i] = mean;
            }
            for _ in 0..24 {
                for (i, nbs) in &self.interior {
                    if !nbs.is_empty() {
                        let acc: Vec3 = nbs.iter().map(|&j| disp[j]).sum();
                        disp[*i] = acc / nbs.len() as f32;
                    }
                }
            }
            for &(i, _) in &self.interior {
                goals[i] = (Vec3::from(self.nodes[i]) + disp[i]).to_array();
            }
        }
        goals
    }
    pub fn enqueue_palette(
        &mut self,
        targets: &[Point],
        body: &[Point],
        palette: &[PaletteMatrix],
    ) -> Result<()> {
        points(targets, self.rest.len())?;
        let goals = self.compute_goals(targets);
        match &mut self.backend {
            Backend::Gpu(gpu) => gpu.enqueue_palette(&goals, body, palette)?,
            Backend::Cpu(cpu) => {
                if !palette.is_empty() {
                    return Err("unexpected collider palette".into());
                }
                cpu.enqueue(&goals, body)?;
            }
        }
        self.queued
            .push(self.hard.iter().map(|&i| targets[i]).collect());
        Ok(())
    }
    pub fn drain(&mut self) -> Result<Vec<Vec<Point>>> {
        let mut frames = match &mut self.backend {
            Backend::Gpu(gpu) => gpu.drain()?,
            Backend::Cpu(cpu) => cpu.drain(),
        };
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

#[test]
fn rotating_goal_patch_keeps_its_normal_offset() {
    // The node is not on the painted plane. Translating by the mean
    // displacement alone would leave the node above it after a half turn.
    let nodes = [[0., 0., 1.]];
    let rest = [[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]];
    let influences: Vec<_> = (0..4)
        .map(|surface| Influence {
            surface,
            node: 0,
            weight: 0.25,
        })
        .collect();
    let fit = patches(&nodes, &rest, &influences);
    let [x, y] = fit[0]
        .axes
        .map(|i| Vec3::from(rest[i]) * Vec3::new(-1., 1., -1.));
    let rotated = basis(x, y).unwrap() * fit[0].offset;
    assert!(rotated.distance(Vec3::NEG_Z) < 1e-6);
}
