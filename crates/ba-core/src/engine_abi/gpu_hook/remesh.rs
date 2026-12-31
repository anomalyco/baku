//! Pure-Blood GPU sparse mesh-processing façade over the engine GPU hook.

use anyhow::{Result, anyhow, ensure};
use std::borrow::Cow;

use super::wire::{Reader, Writer};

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

impl Mode {
    fn tag(self) -> u32 {
        match self {
            Self::DualContour => 0,
            Self::SurfaceNets => 1,
        }
    }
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

impl Op {
    fn tag(self) -> u32 {
        self as u32
    }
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

fn is_non_degenerate(positions: &[[f32; 3]], tri: [u32; 3]) -> bool {
    let [a, b, c] = tri.map(|i| glam::DVec3::from(positions[i as usize].map(f64::from)));
    (b - a).cross(c - a).length_squared() > 0.
}

impl Mesh {
    fn is_clean(&self) -> bool {
        !self.triangles.is_empty()
            && self.positions.iter().flatten().all(|v| v.is_finite())
            && self.uvs.iter().flatten().flatten().all(|v| v.is_finite())
            && [self.uvs.len(), self.materials.len()]
                .iter()
                .all(|&n| n == 0 || n == self.triangles.len())
            && self
                .triangles
                .iter()
                .all(|tri| tri.iter().all(|&i| (i as usize) < self.positions.len()))
            && self
                .triangles
                .iter()
                .all(|&tri| is_non_degenerate(&self.positions, tri))
    }

    pub fn validate(&self) -> Result<()> {
        let mut writer = Writer::new_with_header();
        push_mesh(&mut writer, self);
        let out = super::invoke(super::GPU_REMESH_VALIDATE, &writer.into_vec())?;
        ensure!(
            out.is_empty(),
            "unexpected payload from GPU_REMESH_VALIDATE"
        );
        Ok(())
    }

    /// Validate structure and repair zero-area degenerate triangles
    /// topologically without punching cracks into closed manifold meshes.
    pub fn repair_degenerates(&self) -> Result<Cow<'_, Mesh>> {
        if self.is_clean() {
            return Ok(Cow::Borrowed(self));
        }
        let mut writer = Writer::new_with_header();
        push_mesh(&mut writer, self);
        let out = super::invoke(super::GPU_REMESH_REPAIR, &writer.into_vec())?;
        let repaired = decode_mesh_response(&out)?;
        Ok(Cow::Owned(repaired))
    }
}

fn push_mesh(writer: &mut Writer, mesh: &Mesh) {
    writer.push_u64(u64::try_from(mesh.positions.len()).expect("position count fits u64"));
    for position in &mesh.positions {
        writer.push_f32x3(*position);
    }
    writer.push_u64(u64::try_from(mesh.triangles.len()).expect("triangle count fits u64"));
    for triangle in &mesh.triangles {
        writer.push_u32x3(*triangle);
    }
    writer.push_u64(u64::try_from(mesh.materials.len()).expect("material count fits u64"));
    for &material in &mesh.materials {
        writer.push_u32(material);
    }
    writer.push_u64(u64::try_from(mesh.uvs.len()).expect("uv count fits u64"));
    for uv in &mesh.uvs {
        for corner in uv {
            writer.push_f32x2(*corner);
        }
    }
}

fn read_count(reader: &mut Reader<'_>, elem_bytes: usize) -> Result<usize> {
    let raw = reader.read_u64()?;
    let bytes = super::wire::check_count(raw, elem_bytes)?;
    Ok(bytes / elem_bytes)
}

fn read_mesh(reader: &mut Reader<'_>) -> Result<Mesh> {
    let n_pos = read_count(reader, 12)?;
    let mut positions = Vec::with_capacity(n_pos);
    for _ in 0..n_pos {
        positions.push(reader.read_f32x3()?);
    }
    let n_tri = read_count(reader, 12)?;
    let mut triangles = Vec::with_capacity(n_tri);
    for _ in 0..n_tri {
        triangles.push(reader.read_u32x3()?);
    }
    let n_mat = read_count(reader, 4)?;
    let mut materials = Vec::with_capacity(n_mat);
    for _ in 0..n_mat {
        materials.push(reader.read_u32()?);
    }
    let n_uv = read_count(reader, 24)?;
    let mut uvs = Vec::with_capacity(n_uv);
    for _ in 0..n_uv {
        uvs.push([
            reader.read_f32x2()?,
            reader.read_f32x2()?,
            reader.read_f32x2()?,
        ]);
    }
    Ok(Mesh {
        positions,
        triangles,
        materials,
        uvs,
    })
}

fn decode_mesh_response(out: &[u8]) -> Result<Mesh> {
    let mut reader = Reader::new_with_header(out)?;
    let mesh = read_mesh(&mut reader)?;
    reader.finish()?;
    Ok(mesh)
}

fn push_settings(writer: &mut Writer, settings: &Settings) {
    writer.push_f32(settings.voxel_size);
    writer.push_u32(settings.mode.tag());
    writer.push_f32(settings.smooth_radius);
    writer.push_bool(settings.transfer_attributes);
    writer.push_u64(settings.budget_bytes);
}

fn push_decimate(writer: &mut Writer, cfg: &Decimate) -> Result<()> {
    let target =
        u64::try_from(cfg.target_tris).map_err(|_| anyhow!("decimate target_tris exceeds u64"))?;
    writer.push_u64(target);
    writer.push_bool(cfg.preserve_uv_seams);
    writer.push_bool(cfg.preserve_boundaries);
    writer.push_bool(cfg.preserve_sharp);
    Ok(())
}

pub fn remesh(a: &Mesh, settings: Settings) -> Result<Mesh> {
    let mut writer = Writer::new_with_header();
    push_mesh(&mut writer, a);
    push_settings(&mut writer, &settings);
    let out = super::invoke(super::GPU_REMESH_RUN, &writer.into_vec())?;
    decode_mesh_response(&out)
}

pub fn remesh_adaptive(
    a: &Mesh,
    settings: Settings,
    adaptivity: f64,
    preserve_sharp: bool,
) -> Result<Mesh> {
    let mut writer = Writer::new_with_header();
    push_mesh(&mut writer, a);
    push_settings(&mut writer, &settings);
    writer.push_f64(adaptivity);
    writer.push_bool(preserve_sharp);
    let out = super::invoke(super::GPU_REMESH_ADAPTIVE, &writer.into_vec())?;
    decode_mesh_response(&out)
}

pub fn boolean(a: &Mesh, b: &Mesh, op: Op, settings: Settings) -> Result<Mesh> {
    let mut writer = Writer::new_with_header();
    push_mesh(&mut writer, a);
    push_mesh(&mut writer, b);
    writer.push_u32(op.tag());
    push_settings(&mut writer, &settings);
    let out = super::invoke(super::GPU_REMESH_BOOLEAN, &writer.into_vec())?;
    decode_mesh_response(&out)
}

fn run_decimate(mesh: &Mesh, cfg: Decimate, exact: bool) -> Result<Mesh> {
    let mut writer = Writer::new_with_header();
    push_mesh(&mut writer, mesh);
    push_decimate(&mut writer, &cfg)?;
    writer.push_bool(exact);
    let out = super::invoke(super::GPU_REMESH_DECIMATE, &writer.into_vec())?;
    decode_mesh_response(&out)
}

pub fn decimate(mesh: &Mesh, cfg: Decimate) -> Result<Mesh> {
    run_decimate(mesh, cfg, true)
}

pub fn decimate_best_effort(mesh: &Mesh, cfg: Decimate) -> Result<Mesh> {
    run_decimate(mesh, cfg, false)
}

pub fn check_closed(mesh: &Mesh) -> Result<()> {
    let mut writer = Writer::new_with_header();
    push_mesh(&mut writer, mesh);
    let out = super::invoke(super::GPU_REMESH_CHECK_CLOSED, &writer.into_vec())?;
    ensure!(
        out.is_empty(),
        "unexpected payload from GPU_REMESH_CHECK_CLOSED"
    );
    Ok(())
}

pub fn sampled_chamfer(a: &Mesh, b: &Mesh, pitch: f32) -> Result<f64> {
    let mut writer = Writer::new_with_header();
    push_mesh(&mut writer, a);
    push_mesh(&mut writer, b);
    writer.push_f32(pitch);
    let out = super::invoke(super::GPU_REMESH_CHAMFER, &writer.into_vec())?;
    let mut reader = Reader::new_with_header(&out)?;
    let value = reader.read_f64()?;
    reader.finish()?;
    Ok(value)
}
