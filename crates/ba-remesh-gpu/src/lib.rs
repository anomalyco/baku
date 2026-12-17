//! Sparse, world-space mesh processing. Distances use the input coordinate unit.
use anyhow::{Result, ensure};

#[derive(Default, Clone, Debug, PartialEq)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// Per triangle material index. Empty means a single material.
    pub materials: Vec<u32>,
    /// Active UV layer per triangle corner, or empty.
    pub uvs: Vec<[[f32; 2]; 3]>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    DualContour,
    SurfaceNets,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Op {
    Union = 1,
    Difference,
    Intersect,
    SmoothUnion,
    SmoothDifference,
}
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub voxel_size: f32,
    pub mode: Mode,
    pub smooth_radius: f32,
    pub transfer_attributes: bool,
    pub budget_bytes: u64,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            voxel_size: 0.01,
            mode: Mode::DualContour,
            smooth_radius: 0.0,
            transfer_attributes: true,
            budget_bytes: 512 << 20,
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Decimate {
    pub target_tris: usize,
    pub preserve_uv_seams: bool,
    pub preserve_boundaries: bool,
    pub preserve_sharp: bool,
}
impl Mesh {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.triangles.is_empty()
                && self.triangles.len() < (1 << 30)
                && self.positions.len() < (1 << 30),
            "invalid mesh size"
        );
        ensure!(
            self.positions.iter().flatten().all(|v| v.is_finite())
                && self.uvs.iter().flatten().flatten().all(|v| v.is_finite()),
            "non-finite coordinates"
        );
        ensure!(
            [self.uvs.len(), self.materials.len()]
                .iter()
                .all(|&n| n == 0 || n == self.triangles.len()),
            "inconsistent attribute count"
        );
        for &tri in &self.triangles {
            ensure!(
                tri.iter().all(|&i| (i as usize) < self.positions.len()),
                "triangle index out of range"
            );
            let [a, b, c] =
                tri.map(|i| glam::DVec3::from(self.positions[i as usize].map(f64::from)));
            ensure!(
                (b - a).cross(c - a).length_squared() > 0.,
                "degenerate triangle"
            );
        }
        Ok(())
    }
}
mod qem;
pub use qem::{decimate, decimate_best_effort};
mod topology;
pub use topology::check_closed;

pub fn remesh(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    a: &Mesh,
    settings: Settings,
) -> Result<Mesh> {
    remesh_adaptive(device, queue, a, settings, 0., true)
}

/// Reduce flat regions before attribute reprojection. A closed triangular
/// surface has an even number of faces; round the retained fraction to pairs.
pub fn remesh_adaptive(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    a: &Mesh,
    mut settings: Settings,
    adaptivity: f64,
    preserve_sharp: bool,
) -> Result<Mesh> {
    ensure!(
        (0.0..1.0).contains(&adaptivity),
        "adaptivity must be in [0, 1)"
    );
    if !preserve_sharp {
        settings.mode = Mode::SurfaceNets;
    }
    compute(device, queue, a, None, settings, adaptivity, preserve_sharp)
}
pub fn boolean(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    a: &Mesh,
    b: &Mesh,
    op: Op,
    settings: Settings,
) -> Result<Mesh> {
    compute(device, queue, a, Some((b, op)), settings, 0., true)
}

mod gpu;
mod scene;
use gpu::compute;
pub use scene::sampled_chamfer;
