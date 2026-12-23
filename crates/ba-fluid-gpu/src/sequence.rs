//! Layered fluid sequences, shared by the standalone CLI and Blender.
//!
//! `sequence.json` is a sealed index, published last. Liquid frames keep the
//! original `.bfluid` v1 layout. V3 indexes a separate point-only `.bfluid`
//! spray stream (one 48-byte record per live droplet); V1 embedded records
//! are still seekable. Volumes are OpenVDB.
//! The regular grids use implicit topology rather than repeating every triangle,
//! UV position and normal. `.ba_mseq` = `TF01`, `WT01` or `SW01`, frame, width and height
//! (u32 LE), then four zlib-compressed, row-major f32 LE planes in one stream:
//! thickness, U/V flux, wet mask; or depth, X/Y momentum, bed elevation. The
//! index carries the world transform and physical settings. Playback uses the
//! same CPU tessellation as live extraction, with no GPU or solver initialization.

use crate::export::{self, BfluidFrame};
use crate::mesher::FluidMesh;
use crate::session::FluidSession;
use crate::shallow_water::ShallowWaterConfig;
use crate::thin_film::ThinFilmConfig;
use crate::wetting::{self, Chart};
use crate::{FluidError, FluidResult, SolverMode, vdb_writer};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use tempfile::NamedTempFile;
use zlib_rs::{Inflate, InflateFlush, Status};

pub const MANIFEST: &str = "sequence.json";
// V4 derives cut-cell contour topology from the same TF01 / WT01
// samples. Older manifests have counts for the previous tessellator.
// V5 adds a checked adjacent liquid scalar sidecar and mixing/foam settings.
// V7 stores filtered optical support separately from physical radii.
// V8 halves the sparse scattering pitch and carries per-phase SSS.
// V9 distinguishes cell momenta (SC02) from legacy face discharges (SC01).
const VERSION: u32 = 9;
const DROP_FIELDS: [&str; 3] = ["film_radius", "fog_radius", "wall_limit"];
const SCALAR_MAGIC: [u8; 4] = *b"BSAT";
const SCALAR_VERSION: u32 = 1;
const MAX_SCALAR_COLUMNS: usize = 32;

/// Local playback semi-axes for a filtered spray, film or bubble record.
/// Clamp stretch before computing width so a wall cannot shrink the
/// volume of an already filtered sphere (radius <= wall_limit).
pub fn droplet_axes(radius: f32, kind: f32, speed: f32, wall_limit: f32) -> [f32; 3] {
    let cap = wall_limit.max(0.);
    let radius = radius.min(cap);
    if kind != 0. || radius <= 0. {
        return [radius; 3];
    }
    let stretch = 1. + ((speed - 0.9).max(0.) * 0.8).min(3.5);
    let actual = stretch.min(cap / radius);
    let width = radius / actual.sqrt();
    [width, width, (radius * actual).min(cap)]
}

/// Liquid point attributes whose names are also part of the persisted
/// sidecar format. Aliases are accepted when reading existing takes.
const LIQUID_SCALARS: [&str; 16] = [
    "mix_color_r",
    "mix_color_g",
    "mix_color_b",
    "mix_absorption_r",
    "mix_absorption_g",
    "mix_absorption_b",
    "mix_roughness",
    "mix_ior",
    "mix_transmission",
    "mix_metallic",
    "mix_subsurface",
    "foam_density",
    "foam_edge",
    "foam_age",
    "foam",
    "edge_foam",
];

fn liquid_scalar_name(name: &str) -> Option<&'static str> {
    LIQUID_SCALARS
        .iter()
        .chain(&DROP_FIELDS)
        .copied()
        .find(|known| *known == name)
}

fn scalar_file(layer: Layer, frame: u32) -> String {
    if layer == Layer::Spray {
        return format!("spray_{frame:04}.scalars");
    }
    format!("frame_{frame:04}.scalars")
}

fn validate_scalar_columns(
    vertex_count: usize,
    scalars: &[(&'static str, Vec<f32>)],
) -> FluidResult<()> {
    if scalars.len() > MAX_SCALAR_COLUMNS {
        return Err(invalid("too many liquid scalar columns"));
    }
    let mut seen = BTreeMap::new();
    for (name, values) in scalars {
        if liquid_scalar_name(name).is_none() {
            return Err(invalid(format!("unknown liquid scalar '{name}'")));
        }
        if seen.insert(*name, ()).is_some() {
            return Err(invalid(format!("duplicate liquid scalar '{name}'")));
        }
        if values.len() != vertex_count {
            return Err(invalid(format!(
                "liquid scalar '{name}' has {} values for {vertex_count} vertices",
                values.len()
            )));
        }
        if !export::all_finite(values) {
            return Err(invalid(format!(
                "liquid scalar '{name}' contains a non-finite value"
            )));
        }
    }
    for (group, channels) in [
        ("mix_color", ["mix_color_r", "mix_color_g", "mix_color_b"]),
        (
            "mix_absorption",
            ["mix_absorption_r", "mix_absorption_g", "mix_absorption_b"],
        ),
    ] {
        let mut present = 0;
        for channel in channels {
            if scalars.iter().any(|(name, _)| *name == channel) {
                present += 1;
            }
        }
        if present != 0 && present != 3 {
            return Err(invalid(format!(
                "liquid scalar '{group}' needs r, g and b channels"
            )));
        }
    }
    Ok(())
}

fn encode_scalars(
    frame: u32,
    vertex_count: usize,
    scalars: &[(&'static str, Vec<f32>)],
) -> FluidResult<Vec<u8>> {
    validate_scalar_columns(vertex_count, scalars)?;
    let vertices = u32::try_from(vertex_count)
        .map_err(|_| invalid("too many liquid vertices for scalar cache"))?;
    let columns =
        u32::try_from(scalars.len()).map_err(|_| invalid("too many liquid scalar columns"))?;
    let mut out = Vec::with_capacity(20 + scalars.len() * (vertex_count * 4 + 24));
    out.extend_from_slice(&SCALAR_MAGIC);
    out.extend_from_slice(&SCALAR_VERSION.to_le_bytes());
    out.extend_from_slice(&frame.to_le_bytes());
    out.extend_from_slice(&vertices.to_le_bytes());
    out.extend_from_slice(&columns.to_le_bytes());
    for (name, values) in scalars {
        let len =
            u32::try_from(name.len()).map_err(|_| invalid("liquid scalar name is too long"))?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        #[cfg(target_endian = "little")]
        out.extend_from_slice(bytemuck::cast_slice(values));
        #[cfg(target_endian = "big")]
        for &value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(out)
}

fn read_u32(bytes: &[u8], offset: &mut usize) -> FluidResult<u32> {
    let end = (*offset)
        .checked_add(4)
        .ok_or_else(|| invalid("liquid scalar offset overflow"))?;
    let slice = bytes
        .get(*offset..end)
        .ok_or_else(|| invalid("truncated liquid scalar cache"))?;
    *offset = end;
    Ok(u32::from_le_bytes(slice.try_into().unwrap()))
}

fn decode_scalars(
    bytes: &[u8],
    frame: u32,
    vertex_count: usize,
) -> FluidResult<Vec<(&'static str, Vec<f32>)>> {
    if bytes.len() < 20 || &bytes[..4] != SCALAR_MAGIC.as_slice() {
        return Err(invalid("not a liquid scalar cache"));
    }
    let mut offset = 4;
    let version = read_u32(bytes, &mut offset)?;
    let stored_frame = read_u32(bytes, &mut offset)?;
    let vertices = read_u32(bytes, &mut offset)? as usize;
    let columns = read_u32(bytes, &mut offset)? as usize;
    if version != SCALAR_VERSION {
        return Err(invalid(format!(
            "unsupported liquid scalar cache version {version}"
        )));
    }
    if stored_frame != frame {
        return Err(invalid(format!(
            "wrong liquid scalar frame {stored_frame}, expected {frame}"
        )));
    }
    if vertices != vertex_count {
        return Err(invalid(format!(
            "liquid scalar cache has {vertices} vertices, mesh has {vertex_count}"
        )));
    }
    if columns > MAX_SCALAR_COLUMNS {
        return Err(invalid("too many liquid scalar columns"));
    }
    let mut scalars = Vec::with_capacity(columns);
    let mut seen = BTreeMap::new();
    for _ in 0..columns {
        let name_len = read_u32(bytes, &mut offset)? as usize;
        let name_end = offset
            .checked_add(name_len)
            .ok_or_else(|| invalid("liquid scalar name length overflow"))?;
        let raw_name = bytes
            .get(offset..name_end)
            .ok_or_else(|| invalid("truncated liquid scalar name"))?;
        offset = name_end;
        let raw_name = std::str::from_utf8(raw_name)
            .map_err(|_| invalid("liquid scalar name is not UTF-8"))?;
        let name = liquid_scalar_name(raw_name)
            .ok_or_else(|| invalid(format!("unknown liquid scalar '{raw_name}'")))?;
        if seen.insert(name, ()).is_some() {
            return Err(invalid(format!("duplicate liquid scalar '{name}'")));
        }
        let value_bytes = vertex_count
            .checked_mul(4)
            .ok_or_else(|| invalid("liquid scalar value size overflow"))?;
        let value_end = offset
            .checked_add(value_bytes)
            .ok_or_else(|| invalid("liquid scalar value offset overflow"))?;
        let raw_values = bytes
            .get(offset..value_end)
            .ok_or_else(|| invalid("truncated liquid scalar values"))?;
        offset = value_end;
        let mut values = Vec::with_capacity(vertex_count);
        for chunk in raw_values.as_chunks::<4>().0 {
            let value = f32::from_le_bytes(*chunk);
            if !value.is_finite() {
                return Err(invalid(format!(
                    "liquid scalar '{name}' contains a non-finite value"
                )));
            }
            values.push(value);
        }
        scalars.push((name, values));
    }
    if offset != bytes.len() {
        return Err(invalid("trailing bytes in liquid scalar cache"));
    }
    validate_scalar_columns(vertex_count, &scalars)?;
    Ok(scalars)
}

pub type PointFields = Vec<(&'static str, Vec<f32>)>;

/// A playable surface, with the layer's scalar POINT attributes in vertex order.
#[derive(Debug, Default)]
pub struct Surface {
    pub mesh: FluidMesh,
    pub scalars: PointFields,
}

/// Precomputed unit-sphere template (42 vertices, 80 triangles, 8 meridians x 6 rings)
/// matching Blender's 2-subdivision IcoSphere budget while placing the six cardinal
/// poles at indices 0..6 (`+Z, -Z, +X, -X, +Y, -Y`).
struct DropletTemplate {
    verts: [[f32; 3]; Surface::DROPLET_VERTICES],
    faces: [[u32; 3]; Surface::DROPLET_TRIANGLES],
}

fn droplet_template() -> &'static DropletTemplate {
    use std::f32::consts::{PI, TAU};
    use std::sync::OnceLock;
    static TEMPLATE: OnceLock<DropletTemplate> = OnceLock::new();
    TEMPLATE.get_or_init(|| {
        const SEGS: usize = 8;
        const RINGS: usize = 6; // 5 interior latitude rings + 2 poles -> 42 verts, 80 tris
        let mut verts = [[0.0_f32; 3]; Surface::DROPLET_VERTICES];
        // Cardinal poles first so vertices 0..6 are +Z, -Z, +X, -X, +Y, -Y.
        verts[0] = [0.0, 0.0, 1.0];
        verts[1] = [0.0, 0.0, -1.0];
        verts[2] = [1.0, 0.0, 0.0];
        verts[3] = [-1.0, 0.0, 0.0];
        verts[4] = [0.0, 1.0, 0.0];
        verts[5] = [0.0, -1.0, 0.0];

        // Map (ring 1..=5, seg 0..8) -> vertex index in 0..42.
        // Equator is ring 3 (theta = pi/2): segs 0, 4, 2, 6 map to indices 2, 3, 4, 5.
        let mut ring_idx = [[0u32; SEGS]; RINGS + 1];
        let mut next = 6usize;
        for (r, ring) in ring_idx.iter_mut().enumerate().take(RINGS).skip(1) {
            let theta = PI * (r as f32) / (RINGS as f32);
            let sin_t = theta.sin();
            let cos_t = theta.cos();
            for (s, slot) in ring.iter_mut().enumerate() {
                if r == RINGS / 2 {
                    match s {
                        0 => {
                            *slot = 2;
                            continue;
                        }
                        2 => {
                            *slot = 4;
                            continue;
                        }
                        4 => {
                            *slot = 3;
                            continue;
                        }
                        6 => {
                            *slot = 5;
                            continue;
                        }
                        _ => {}
                    }
                }
                let phi = TAU * (s as f32) / (SEGS as f32);
                verts[next] = [sin_t * phi.cos(), sin_t * phi.sin(), cos_t];
                *slot = next as u32;
                next += 1;
            }
        }
        debug_assert_eq!(next, Surface::DROPLET_VERTICES);

        let mut faces = [[0u32; 3]; Surface::DROPLET_TRIANGLES];
        let mut f = 0usize;
        // North pole cap (ring 0 -> ring 1): outward winding [0, r1[s], r1[s+1]].
        for s in 0..SEGS {
            let s1 = (s + 1) % SEGS;
            faces[f] = [0, ring_idx[1][s], ring_idx[1][s1]];
            f += 1;
        }
        // Interior latitude bands (rings 1..RINGS-1).
        for r in 1..(RINGS - 1) {
            for s in 0..SEGS {
                let s1 = (s + 1) % SEGS;
                let a = ring_idx[r][s];
                let b = ring_idx[r + 1][s];
                let c = ring_idx[r + 1][s1];
                let d = ring_idx[r][s1];
                faces[f] = [a, b, c];
                f += 1;
                faces[f] = [a, c, d];
                f += 1;
            }
        }
        // South pole cap (ring RINGS-1 -> south pole 1): outward winding [r_last[s], 1, r_last[s+1]].
        for s in 0..SEGS {
            let s1 = (s + 1) % SEGS;
            faces[f] = [ring_idx[RINGS - 1][s], 1, ring_idx[RINGS - 1][s1]];
            f += 1;
        }
        debug_assert_eq!(f, Surface::DROPLET_TRIANGLES);
        DropletTemplate { verts, faces }
    })
}

impl Surface {
    /// Vertex count per tessellated smooth ellipsoidal spray droplet.
    pub const DROPLET_VERTICES: usize = 42;
    /// Triangle count per tessellated smooth ellipsoidal spray droplet (matches
    /// Blender's 2-subdivision IcoSphere budget).
    pub const DROPLET_TRIANGLES: usize = 80;

    /// Build a 1-point-per-droplet point cloud surface (0 triangles) carrying
    /// every whitewater particle's position, velocity and scalar attributes.
    pub fn spray_points(points: &[crate::GpuWhitewater]) -> FluidResult<Self> {
        let mut mesh = FluidMesh::default();
        let mut scalars = vec![
            ("radius", Vec::with_capacity(points.len())),
            ("age", Vec::with_capacity(points.len())),
            ("lifetime", Vec::with_capacity(points.len())),
            ("kind", Vec::with_capacity(points.len())),
            ("slot", Vec::with_capacity(points.len())),
        ];
        mesh.positions.reserve(points.len());
        mesh.velocities.reserve(points.len());
        for w in points {
            if w.meta[0] <= 0.0 || w.pos_life[3] <= 0.0 || w.pos_life[3] > w.meta[1] + 1e-5 {
                return Err(invalid("invalid spray radius or lifetime"));
            }
            let [x, y, z, life] = w.pos_life;
            let [vx, vy, vz, kind] = w.vel_kind;
            mesh.positions.push([x, y, z]);
            mesh.velocities.push([vx, vy, vz]);
            let values = [w.meta[0], w.meta[1] - life, w.meta[1], kind, w.meta[3]];
            for ((_, column), value) in scalars.iter_mut().zip(values) {
                column.push(value);
            }
        }
        Ok(Self { mesh, scalars })
    }

    /// Tessellate each spray droplet into a smooth, volume-preserving 80-triangle
    /// ellipsoid using `droplet_axes`. Fast airborne spray (`kind == 0`) stretches
    /// along its velocity vector while narrowing transversely to preserve exact
    /// sphere volume (`a * b * c == r^3`); foam (`kind == 1`) and air bubbles
    /// (`kind == 2`) remain spherical.
    pub fn droplets(points: &[crate::GpuWhitewater], _fps: f32) -> FluidResult<Self> {
        Self::droplets_with_limits(points, None, None)
    }

    /// Like [`Self::droplets`], applying per-particle `film_radius` and
    /// `wall_limit` clamps when available.
    pub fn droplets_with_limits(
        points: &[crate::GpuWhitewater],
        film_radii: Option<&[f32]>,
        wall_limits: Option<&[f32]>,
    ) -> FluidResult<Self> {
        let tpl = droplet_template();
        let mut mesh = FluidMesh::default();
        let mut scalars = vec![
            ("radius", Vec::with_capacity(points.len() * Self::DROPLET_VERTICES)),
            ("age", Vec::with_capacity(points.len() * Self::DROPLET_VERTICES)),
            ("lifetime", Vec::with_capacity(points.len() * Self::DROPLET_VERTICES)),
            ("kind", Vec::with_capacity(points.len() * Self::DROPLET_VERTICES)),
            ("slot", Vec::with_capacity(points.len() * Self::DROPLET_VERTICES)),
        ];
        mesh.positions.reserve(points.len() * Self::DROPLET_VERTICES);
        mesh.normals.reserve(points.len() * Self::DROPLET_VERTICES);
        mesh.velocities.reserve(points.len() * Self::DROPLET_VERTICES);
        mesh.indices.reserve(points.len() * Self::DROPLET_TRIANGLES * 3);
        for (idx, w) in points.iter().enumerate() {
            if w.meta[0] <= 0.0 || w.pos_life[3] <= 0.0 || w.pos_life[3] > w.meta[1] + 1e-5 {
                return Err(invalid("invalid spray radius or lifetime"));
            }
            let [x, y, z, life] = w.pos_life;
            let [vx, vy, vz, kind] = w.vel_kind;
            let radius = if kind == 1.0 {
                film_radii
                    .and_then(|col| col.get(idx).copied())
                    .filter(|&r| r > 0.0)
                    .unwrap_or(w.meta[0])
            } else {
                w.meta[0]
            };
            let cap = wall_limits
                .and_then(|col| col.get(idx).copied())
                .unwrap_or(f32::MAX);
            let velocity = glam::Vec3::new(vx, vy, vz);
            let speed = velocity.length();
            let direction = velocity.try_normalize().unwrap_or(glam::Vec3::Z);
            let [ax, ay, az] = droplet_axes(radius, kind, speed, cap);
            let helper = if direction.z.abs() < 0.9 {
                glam::Vec3::Z
            } else {
                glam::Vec3::X
            };
            let across = direction.cross(helper).normalize();
            let side = direction.cross(across);
            let center = glam::Vec3::new(x, y, z);
            let base = mesh.positions.len() as u32;
            let inv_ax = if ax > 1e-12 { 1.0 / ax } else { 0.0 };
            let inv_ay = if ay > 1e-12 { 1.0 / ay } else { 0.0 };
            let inv_az = if az > 1e-12 { 1.0 / az } else { 0.0 };
            for &[ux, uy, uz] in &tpl.verts {
                let offset = across * (ux * ax) + side * (uy * ay) + direction * (uz * az);
                mesh.positions.push((center + offset).to_array());
                let raw_n =
                    across * (ux * inv_ax) + side * (uy * inv_ay) + direction * (uz * inv_az);
                let unit_n = raw_n
                    .try_normalize()
                    .unwrap_or_else(|| (across * ux + side * uy + direction * uz).normalize());
                mesh.normals.push(unit_n.to_array());
                mesh.velocities.push([vx, vy, vz]);
            }
            for face in tpl.faces {
                mesh.indices.extend(face.map(|corner| base + corner));
            }
            let values = [w.meta[0], w.meta[1] - life, w.meta[1], kind, w.meta[3]];
            for ((_, column), value) in scalars.iter_mut().zip(values) {
                column.extend(std::iter::repeat_n(value, Self::DROPLET_VERTICES));
            }
        }
        Ok(Self { mesh, scalars })
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layer {
    Liquid,
    Spray,
    Wetting,
    ThinFilm,
    ShallowWater,
    Vdb,
}

impl Layer {
    pub fn name(self) -> &'static str {
        match self {
            Self::Liquid => "liquid",
            Self::Spray => "spray",
            Self::Wetting => "wetting",
            Self::ThinFilm => "thin_film",
            Self::ShallowWater => "shallow_water",
            Self::Vdb => "vdb",
        }
    }

    pub fn file(self, frame: u32) -> String {
        match self {
            Self::Liquid => format!("frame_{frame:04}.bfluid"),
            Self::Spray => format!("spray_{frame:04}.bfluid"),
            Self::Wetting | Self::ThinFilm | Self::ShallowWater => {
                format!("{}_{frame:04}.ba_mseq", self.name())
            }
            Self::Vdb => format!("frame_{frame:04}.vdb"),
        }
    }

    pub fn attributes(self) -> &'static [&'static str] {
        match self {
            Self::Liquid => &["custom_normal", "velocity"],
            Self::Spray => &["velocity", "radius", "age", "lifetime", "kind", "slot"],
            Self::Wetting => &[
                "custom_normal",
                "velocity",
                "thickness",
                "wet_mask",
                "receiver",
            ],
            Self::ThinFilm => &["custom_normal", "velocity", "thickness", "wet_mask"],
            Self::ShallowWater => &[
                "custom_normal",
                "velocity",
                "height",
                "thickness",
                "wet_mask",
                "foam",
            ],
            Self::Vdb => &[],
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Sidecar {
    Obj,
    Ply,
}

/// `stride` samples the output, never the solver time step. A sample holds
/// until the next one or the inclusive end of the requested range.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Output {
    pub layers: Option<Vec<Layer>>,
    pub preroll: u32,
    pub stride: u32,
    pub include_velocity: bool,
    pub no_mesh: bool,
    pub sidecar: Option<Sidecar>,
}

impl Default for Output {
    fn default() -> Self {
        Self {
            layers: None,
            preroll: 0,
            stride: 1,
            include_velocity: true,
            no_mesh: false,
            sidecar: None,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ScalarCache {
    bytes: usize,
    blake3: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Sample {
    pub frame: u32,
    pub vertices: usize,
    pub triangles: usize,
    pub bytes: usize,
    blake3: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    sidecar: Option<(usize, String)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scalars: Option<ScalarCache>,
}

impl Sample {
    /// Only indexed companion files are part of a portable sample.
    pub fn scalar_filename(&self, layer: Layer) -> Option<String> {
        self.scalars
            .as_ref()
            .map(|_| scalar_file(layer, self.frame))
    }
}

/// Scene binding at bake time. Importers choose their own target rather than
/// letting a file name an object to be overwritten.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct Binding {
    pub output_object: String,
    pub keyed: bool,
    pub materials: BTreeMap<Layer, String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Sequence {
    version: u32,
    pub recipe: String,
    pub frame_start: u32,
    pub frame_end: u32,
    pub output: Output,
    pub fps: f32,
    pub resolution: [u32; 3],
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    thin_film: Option<ThinFilmConfig>,
    shallow_water: Option<ShallowWaterConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binding: Option<Binding>,
    /// Optical archetype, independent of a caller's material datablock names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub look: Option<String>,
    /// Freeze optical overrides so a seek or import cannot silently revert
    /// to whichever version of the preset is installed on this machine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optics: Option<crate::materials::BeerLambertLiquidShader>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_material: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    receivers: Vec<Chart>,
    /// Surface component mixing is active for this solve.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mixed: bool,
    /// Per-phase scattering is enabled by a phase subsurface override.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub phase_sss: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    embedded_ballistic: bool,
    /// Frozen foam generator settings when foam is enabled under whitewater.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foam: Option<crate::FoamConfig>,
    pub layers: BTreeMap<Layer, Vec<Sample>>,
}

#[derive(Serialize, Deserialize)]
struct Index<T> {
    sequence: T,
    blake3: String,
}

fn invalid(message: impl Into<String>) -> FluidError {
    FluidError::InvalidGeometry(message.into())
}

fn digest(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

fn encode(value: &impl Serialize) -> FluidResult<Vec<u8>> {
    serde_json::to_vec(value).map_err(|e| invalid(e.to_string()))
}

fn publish(dir: &Path, name: &str, bytes: &[u8]) -> FluidResult<()> {
    let mut tmp = NamedTempFile::new_in(dir)?;
    tmp.write_all(bytes)?;
    tmp.persist(dir.join(name)).map_err(|e| e.error)?;
    Ok(())
}

// Cache filenames are derived from layer + frame, never taken from a manifest.
// In particular a cache under a script root cannot point out of it via symlinks.
fn read(dir: &Path, name: &str, limit: usize) -> FluidResult<Vec<u8>> {
    let path = dir.join(name);
    let meta = path
        .symlink_metadata()
        .map_err(|e| invalid(format!("{}: {e}", path.display())))?;
    if !meta.is_file() || meta.len() > limit as u64 {
        return Err(invalid(format!(
            "invalid or oversized cache file: {}",
            path.display()
        )));
    }
    Ok(fs::read(path)?)
}

impl Sequence {
    /// Resolve the selected layers and fingerprint the effective recipe, including
    /// explicit emitter windows, before the first GPU step.
    pub fn new(session: &FluidSession, start: u32, end: u32, output: Output) -> FluidResult<Self> {
        let domain = session
            .domain()
            .ok_or_else(|| FluidError::InvalidState("missing fluid domain".into()))?;
        let film = session.film_config();
        let water = session.water_config();
        let palette = crate::phase::Palette::new(domain, session.liquid_emitters())?;
        let mixed = palette.mixed();
        let foam = domain.liquid.uses_foam().then_some(domain.liquid.foam);
        if output
            .layers
            .as_ref()
            .is_some_and(|layers| layers.contains(&Layer::Wetting))
        {
            session.receiver_charts()?;
        }
        let receivers = if session.sheet_only() {
            &[][..]
        } else {
            session.receiver_charts()?
        };
        let mut layers = BTreeMap::new();
        for (layer, enabled) in [
            (
                Layer::Liquid,
                domain.mode != SolverMode::Gas && !session.sheet_only(),
            ),
            (
                Layer::Spray,
                domain.mode != SolverMode::Gas
                    && !session.sheet_only()
                    && domain.liquid.uses_whitewater()
                    && !output.no_mesh,
            ),
            (Layer::Wetting, !receivers.is_empty() && !output.no_mesh),
            (Layer::ThinFilm, film.is_some() && !output.no_mesh),
            (Layer::ShallowWater, water.is_some() && !output.no_mesh),
            (Layer::Vdb, domain.mode != SolverMode::Liquid),
        ] {
            if let Some(selected) = &output.layers {
                if !selected.contains(&layer) {
                    continue;
                }
                if !enabled || (output.no_mesh && layer != Layer::Vdb) {
                    return Err(FluidError::InvalidConfig(format!(
                        "layer '{}' is unavailable for this solve",
                        layer.name()
                    )));
                }
            } else if !enabled {
                continue;
            }
            layers.insert(layer, Vec::new());
        }
        if layers.is_empty()
            || output
                .layers
                .as_ref()
                .is_some_and(|l| l.len() != layers.len())
        {
            return Err(FluidError::InvalidConfig(
                "layers must be nonempty and unique".into(),
            ));
        }
        // Emitters/colliders may contain detailed meshes. Hash their description
        // incrementally rather than materializing another copy in the manifest.
        let mut recipe = blake3::Hasher::new();
        serde_json::to_writer(
            &mut recipe,
            &(
                VERSION,
                domain,
                session.liquid_emitters(),
                session.gas_emitters(),
                session.obstacles(),
                receivers,
                film,
                water,
                start,
                end,
                &output,
                mixed,
                foam,
            ),
        )
        .map_err(|e| invalid(e.to_string()))?;
        // V9 originally filled terrain pools with the ripple depth. The same
        // serialized inputs now mean head minus bed, even with explicit transport.
        if water.is_some_and(|w| {
            w.capillary
                .as_ref()
                .is_some_and(|c| c.head_filled_pool(&w.bed))
        }) || film
            .and_then(|f| f.capillary.as_ref())
            .is_some_and(|c| c.head_filled_pool(&[]))
        {
            recipe.update(b"terrain-pool:head-minus-bed:v1");
        }
        let optics = (domain.mode != SolverMode::Gas)
            .then(|| crate::LiquidRecipe::from_domain(domain).optics);
        let cache_only = output.no_mesh;
        let seq = Self {
            version: VERSION,
            recipe: recipe.finalize().to_hex().to_string(),
            frame_start: start,
            frame_end: end,
            output,
            fps: domain.fps,
            resolution: domain.resolution,
            domain_min: domain.domain_min,
            domain_max: domain.domain_max,
            thin_film: film.cloned(),
            shallow_water: water.cloned(),
            binding: None,
            look: optics.as_ref().map(|o| o.name.clone()),
            optics,
            auto_material: Some(true),
            receivers: receivers.to_vec(),
            mixed,
            phase_sss: palette.phase_sss,
            embedded_ballistic: domain.liquid.uses_whitewater() && foam.is_none() && cache_only,
            foam,
            layers,
        };
        seq.steps()?;
        Ok(seq)
    }

    pub fn fine_foam(&self) -> bool {
        self.version >= 8
    }

    pub fn filtered_drops(&self) -> bool {
        self.version >= 7 && self.foam.is_some()
    }

    fn drop_track(&self, layer: Layer) -> bool {
        self.filtered_drops()
            && (layer == Layer::Spray || (layer == Layer::Liquid && self.output.no_mesh))
    }
    pub fn legacy_foam(&self) -> bool {
        self.version < 5
    }
    fn scalar_track(&self) -> bool {
        self.version == 5
            || (self.version >= 6 && !self.output.no_mesh && (self.mixed || self.foam.is_some()))
    }
    /// Strided sequences hold the last authored sample between keys.
    pub fn sample_time(&self, frame: u32) -> f32 {
        let offset = frame.saturating_sub(self.frame_start);
        (offset - offset % self.output.stride) as f32 / self.fps.max(1e-5)
    }

    pub fn attributes(&self, layer: Layer) -> Vec<&'static str> {
        let mut attrs = layer.attributes().to_vec();
        if layer == Layer::Spray && self.drop_track(layer) {
            attrs.extend(DROP_FIELDS);
        }
        if layer == Layer::Liquid {
            if self.mixed {
                if self.phase_sss {
                    attrs.push("mix_subsurface");
                }
                attrs.extend([
                    "mix_color",
                    "mix_absorption",
                    "mix_roughness",
                    "mix_ior",
                    "mix_transmission",
                    "mix_metallic",
                ]);
            }
            if self.foam.is_some() {
                attrs.extend(["foam_density", "foam_edge", "foam_age", "foam", "edge_foam"]);
            }
        }
        if !matches!(layer, Layer::Vdb | Layer::Spray) {
            attrs.extend(["flow_a", "flow_b", "flow_mix", "ripple"]);
            if (layer != Layer::Liquid || self.legacy_foam()) && !attrs.contains(&"foam") {
                attrs.push("foam");
            }
        }
        if (layer == Layer::ThinFilm
            && self
                .thin_film
                .as_ref()
                .is_some_and(|c| c.capillary.is_some()))
            || (layer == Layer::ShallowWater
                && self
                    .shallow_water
                    .as_ref()
                    .is_some_and(|c| c.capillary.is_some()))
        {
            attrs.extend(["capillary", "bed"]);
        }
        attrs
    }

    pub fn steps(&self) -> FluidResult<u32> {
        if self.output.stride == 0 {
            return Err(FluidError::InvalidConfig("stride must be positive".into()));
        }
        self.frame_end
            .checked_sub(self.frame_start)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_add(self.output.preroll))
            .ok_or_else(|| {
                FluidError::InvalidConfig("invalid frame range including preroll".into())
            })
    }

    /// Convert zero-based solver time to a requested scene sample, if any.
    pub fn frame_at(&self, step: u32) -> Option<u32> {
        let offset = step.checked_sub(self.output.preroll)?;
        let frame = self.frame_start.checked_add(offset)?;
        (frame <= self.frame_end && offset.is_multiple_of(self.output.stride)).then_some(frame)
    }

    /// Capture a selected layer once. `None` for the directory extracts a live
    /// mesh without serializing it. Gas has no Blender mesh.
    pub fn capture(
        &mut self,
        session: &mut FluidSession,
        layer: Layer,
        frame: u32,
        dir: Option<&Path>,
    ) -> FluidResult<Option<Surface>> {
        if !self.layers.contains_key(&layer) {
            return Err(FluidError::InvalidConfig(format!(
                "unselected layer {}",
                layer.name()
            )));
        }
        let mut embedded_fields = None;
        let (surface, bytes) = match layer {
            Layer::Liquid => {
                let mesh = if self.output.no_mesh {
                    FluidMesh::default()
                } else {
                    session.extract_ordered_mesh(self.output.sidecar == Some(Sidecar::Obj))?
                };
                if mesh.vertex_overflow || mesh.triangle_overflow {
                    return Err(FluidError::InvalidConfig(format!(
                        "MC_OUTPUT_TRUNCATED F{frame}: increase meshing.max_vertices and meshing.max_triangles before publishing"
                    )));
                }
                let scalars = if self.output.no_mesh {
                    vec![]
                } else {
                    session.surface_attributes(&mesh)?
                };
                let cache = BfluidFrame {
                    frame,
                    mesh,
                    whitewater: if dir.is_some() && self.output.no_mesh {
                        if self.drop_track(layer) {
                            let (points, fields) = session.optical_drops()?;
                            embedded_fields = Some(Surface {
                                mesh: FluidMesh::default(),
                                scalars: fields,
                            });
                            points
                        } else {
                            session.read_whitewater()?
                        }
                    } else {
                        vec![]
                    },
                };
                let bytes = if dir.is_some() {
                    export::write_bfluid_bytes(&cache)?
                } else {
                    vec![]
                };
                (
                    Some(Surface {
                        mesh: cache.mesh,
                        scalars,
                    }),
                    bytes,
                )
            }
            Layer::Spray => {
                let (points, mut fields) = if self.drop_track(layer) {
                    session.optical_drops()?
                } else {
                    (session.read_whitewater()?, vec![])
                };
                let film_radii = fields
                    .iter()
                    .find(|(k, _)| *k == "film_radius")
                    .map(|(_, v)| v.as_slice());
                let wall_limits = fields
                    .iter()
                    .find(|(k, _)| *k == "wall_limit")
                    .map(|(_, v)| v.as_slice());
                let mut surface = Surface::droplets_with_limits(&points, film_radii, wall_limits)?;
                for (_, values) in &mut fields {
                    if values.len() == points.len() {
                        *values = values
                            .iter()
                            .flat_map(|&value| std::iter::repeat_n(value, Surface::DROPLET_VERTICES))
                            .collect::<Vec<_>>();
                    }
                }
                surface.scalars.extend(fields);
                let bytes = if dir.is_some() {
                    export::write_bfluid_bytes(&BfluidFrame {
                        frame,
                        whitewater: points,
                        ..Default::default()
                    })?
                } else {
                    vec![]
                };
                (Some(surface), bytes)
            }
            Layer::ThinFilm | Layer::ShallowWater | Layer::Wetting => {
                let cells = if layer == Layer::Wetting {
                    session.wetting_state()?
                } else {
                    session.render_fields(layer == Layer::ThinFilm)?
                };
                let surface = self.grid_surface(layer, frame, &cells)?;
                let bytes = if dir.is_some() {
                    encode_grid(self.header(layer, frame)?, &cells)?
                } else {
                    vec![]
                };
                (Some(surface), bytes)
            }
            Layer::Vdb => {
                let bytes = if dir.is_some() {
                    vdb_writer::write_vdb_bytes(
                        &session.extract_gas_frame(1e-3)?,
                        self.output.include_velocity,
                    )?
                } else {
                    vec![]
                };
                (None, bytes)
            }
        };
        if let Some(dir) = dir {
            self.record(
                dir,
                layer,
                frame,
                embedded_fields.as_ref().or(surface.as_ref()),
                &bytes,
            )?;
        }
        Ok(surface)
    }

    fn record(
        &mut self,
        dir: &Path,
        layer: Layer,
        frame: u32,
        surface: Option<&Surface>,
        bytes: &[u8],
    ) -> FluidResult<()> {
        let name = layer.file(frame);
        let scalar_cache = if self.drop_track(layer) {
            let fields = &surface
                .ok_or_else(|| invalid("missing spray surface"))?
                .scalars;
            let start = fields
                .len()
                .checked_sub(DROP_FIELDS.len())
                .ok_or_else(|| invalid("missing optical fields"))?;
            if !fields[start..].iter().map(|v| v.0).eq(DROP_FIELDS) {
                return Err(invalid("missing optical fields"));
            }
            let encoded = encode_scalars(frame, fields[start].1.len(), &fields[start..])?;
            Some((scalar_file(layer, frame), encoded))
        } else if layer == Layer::Liquid && self.scalar_track() {
            let surface = surface.ok_or_else(|| invalid("missing liquid surface"))?;
            let encoded = encode_scalars(frame, surface.mesh.vertex_count(), &surface.scalars)?;
            Some((scalar_file(layer, frame), encoded))
        } else {
            None
        };
        publish(dir, &name, bytes)?;
        let scalars = if let Some((scalar_name, encoded)) = scalar_cache {
            publish(dir, &scalar_name, &encoded)?;
            Some(ScalarCache {
                bytes: encoded.len(),
                blake3: digest(&encoded),
            })
        } else {
            None
        };
        let sidecar = if let (Some(kind), Some(surface)) = (self.output.sidecar, surface) {
            let temp = NamedTempFile::new_in(dir)?;
            let len = match kind {
                Sidecar::Obj => export::write_obj_file(temp.path(), &surface.mesh)?,
                Sidecar::Ply => {
                    export::write_ply_columns(temp.path(), &surface.mesh, &surface.scalars)?
                }
            };
            let hash = digest(&fs::read(temp.path())?);
            temp.persist(dir.join(&name).with_extension(kind.extension()))
                .map_err(|e| e.error)?;
            Some((len, hash))
        } else {
            None
        };
        self.layers
            .get_mut(&layer)
            .ok_or_else(|| invalid("unselected layer"))?
            .push(Sample {
                frame,
                vertices: surface.map_or(0, |s| s.mesh.vertex_count()),
                triangles: surface.map_or(0, |s| s.mesh.triangle_count()),
                bytes: bytes.len(),
                blake3: digest(bytes),
                sidecar,
                scalars,
            });
        Ok(())
    }

    fn header(&self, layer: Layer, frame: u32) -> FluidResult<[u32; 4]> {
        let (magic, [x, y]) = match layer {
            Layer::Wetting => (*b"WT01", [wetting::validate(&self.receivers)? as u32, 1]),
            Layer::ThinFilm => (
                *b"TF01",
                self.thin_film
                    .as_ref()
                    .ok_or_else(|| invalid("missing thin_film grid"))?
                    .resolution,
            ),
            Layer::ShallowWater => (
                *b"SW01",
                self.shallow_water
                    .as_ref()
                    .ok_or_else(|| invalid("missing shallow_water grid"))?
                    .resolution,
            ),
            _ => return Err(invalid("not a grid layer")),
        };
        // A capillary sample has two sets of four float planes: mobile
        // state, then wave displacement/rate, foam and the physical bed.
        let second = match layer {
            Layer::ThinFilm => self.thin_film.as_ref().unwrap().capillary.is_some(),
            Layer::ShallowWater => self.shallow_water.as_ref().unwrap().capillary.is_some(),
            _ => false,
        };
        let tag = if second {
            if layer == Layer::ThinFilm {
                *b"TC01"
            } else if self.version >= 9 && !self.shallow_water.as_ref().unwrap().staggered() {
                *b"SC02"
            } else {
                *b"SC01"
            }
        } else {
            magic
        };
        Ok([
            u32::from_le_bytes(tag),
            frame,
            x,
            if second { 2 * y } else { y },
        ])
    }

    fn grid_surface(&self, layer: Layer, frame: u32, cells: &[[f32; 4]]) -> FluidResult<Surface> {
        self.surface_from_grid(layer, self.header(layer, frame)?, cells)
    }

    fn surface_from_grid(
        &self,
        layer: Layer,
        [tag, frame, x, y]: [u32; 4],
        cells: &[[f32; 4]],
    ) -> FluidResult<Surface> {
        if cells.len() != x as usize * y as usize || !export::all_finite(cells.as_flattened()) {
            return Err(invalid("bad grid cell count or non-finite fluid state"));
        }
        let surface = match layer {
            Layer::Wetting => wetting::surface(
                &self.receivers,
                cells,
                frame - self.frame_start + self.output.preroll + 1,
                1.0 / self.fps,
            )?,
            Layer::ThinFilm => self.thin_film.as_ref().unwrap().surface(cells, 1e-6, 1.0),
            Layer::ShallowWater => {
                let water = self.shallow_water.as_ref().unwrap();
                let legacy = self.version < 9 && tag == u32::from_le_bytes(*b"SW01");
                let staggered = tag == u32::from_le_bytes(*b"SC01");
                let mut surface = if !legacy
                    && water.capillary.is_none()
                    && cells.iter().any(|s| s[0] <= 1e-7)
                {
                    // A dry, non-capillary shore needs cut-cell contouring and
                    // the film's smooth thickness/wetness channels. Build that
                    // same surface here so the auxiliary scalars it produces
                    // are retained instead of truncating to height and foam.
                    let patch = ThinFilmConfig {
                        origin: [
                            water.origin_xy[0],
                            water.origin_xy[1],
                            water.surface_z - water.base_depth_m,
                        ],
                        tangent_u: [1., 0., 0.],
                        tangent_v: [0., 1., 0.],
                        width_m: water.size_xy[0],
                        height_m: water.size_xy[1],
                        resolution: water.resolution,
                        ..Default::default()
                    };
                    let mut expanded = cells.to_vec();
                    expanded.extend(cells.iter().enumerate().map(|(i, _)| {
                        [0., 0., 0., water.bed.get(i).copied().unwrap_or(0.)]
                    }));
                    let mut surface = crate::capillary::surface(
                        &patch,
                        &expanded,
                        1e-7,
                        1.,
                        Some((water.base_depth_m, staggered)),
                    );
                    surface
                        .scalars
                        .retain(|(name, _)| !matches!(*name, "capillary" | "bed"));
                    surface
                } else if legacy {
                    water.regular_grid(cells)
                } else {
                    water.decode_surface(cells, staggered)
                };
                if !surface.scalars.iter().any(|(name, _)| *name == "thickness")
                    && surface.mesh.vertex_count() == cells.len()
                {
                    let thickness: Vec<f32> =
                        cells.iter().map(|cell| cell[0].max(0.0)).collect();
                    let wet: Vec<f32> = cells
                        .iter()
                        .map(|cell| (cell[0] * 3500.).clamp(0.0, 1.0))
                        .collect();
                    surface.scalars.push(("thickness", thickness));
                    surface.scalars.push(("wet_mask", wet));
                }
                surface
            }
            _ => unreachable!(),
        };
        export::validate_mesh(&surface.mesh)?;
        Ok(surface)
    }

    fn validate(&self) -> FluidResult<()> {
        if !matches!(self.version, 1 | 3 | 4 | 5 | 6 | 7 | 8 | VERSION) || self.layers.is_empty() {
            return Err(invalid("unknown or empty fluid sequence"));
        }
        if let Some(cfg) = &self.foam {
            cfg.validate()?;
        }
        self.steps()?;
        if let Some(look) = &self.optics {
            look.validate()?;
        }
        if self.layers.contains_key(&Layer::Wetting)
            && (wetting::validate(&self.receivers)? == 0
                || !self.fps.is_finite()
                || self.fps <= 0.0)
        {
            return Err(invalid("missing receiver atlas or invalid fps"));
        }
        if let Some(cfg) = &self.thin_film {
            cfg.validate()?;
        }
        if let Some(cfg) = &self.shallow_water {
            cfg.validate()?;
        }
        let count = (self.frame_end - self.frame_start) / self.output.stride + 1;
        for (layer, samples) in &self.layers {
            if samples.len() != count as usize
                || samples
                    .iter()
                    .enumerate()
                    .any(|(i, s)| s.frame != self.frame_start + i as u32 * self.output.stride)
            {
                return Err(invalid(format!(
                    "incomplete {} track: expected {count} samples",
                    layer.name()
                )));
            }
            for sample in samples {
                if let Some(cache) = &sample.scalars
                    && (cache.bytes < 20 || cache.blake3.len() != 64)
                {
                    return Err(invalid(format!(
                        "invalid liquid scalar cache metadata for frame {}",
                        sample.frame
                    )));
                }
            }
            if (self.scalar_track() && *layer == Layer::Liquid || self.drop_track(*layer))
                && samples.iter().any(|sample| sample.scalars.is_none())
            {
                return Err(invalid("missing liquid scalar track"));
            }
        }
        Ok(())
    }

    pub fn seal(&self, dir: &Path) -> FluidResult<()> {
        self.validate()?;
        let index = Index {
            sequence: self,
            blake3: digest(&encode(self)?),
        };
        publish(dir, MANIFEST, &encode(&index)?)
    }

    pub fn open(dir: &Path) -> FluidResult<Self> {
        // A wetting skin carries its refined mesh.
        let bytes = read(dir, MANIFEST, 256 << 20)?;
        let index: Index<Sequence> =
            serde_json::from_slice(&bytes).map_err(|e| invalid(format!("{MANIFEST}: {e}")))?;
        if digest(&encode(&index.sequence)?) != index.blake3 {
            return Err(invalid("fluid sequence manifest checksum mismatch"));
        }
        index.sequence.validate()?;
        Ok(index.sequence)
    }

    fn checked_bytes(dir: &Path, layer: Layer, sample: &Sample) -> FluidResult<Vec<u8>> {
        let name = layer.file(sample.frame);
        let bytes = read(dir, &name, sample.bytes)?;
        if bytes.len() != sample.bytes || digest(&bytes) != sample.blake3 {
            return Err(invalid(format!("fluid frame {name} checksum mismatch")));
        }
        Ok(bytes)
    }

    fn checked_scalar_bytes(
        &self,
        dir: &Path,
        layer: Layer,
        sample: &Sample,
    ) -> FluidResult<Option<Vec<u8>>> {
        let required = self.scalar_track() && layer == Layer::Liquid || self.drop_track(layer);
        let Some(cache) = &sample.scalars else {
            if required {
                return Err(invalid(format!(
                    "missing liquid scalar cache for frame {}",
                    sample.frame
                )));
            }
            return Ok(None);
        };
        let name = scalar_file(layer, sample.frame);
        let bytes = read(dir, &name, cache.bytes)?;
        if bytes.len() != cache.bytes || digest(&bytes) != cache.blake3 {
            return Err(invalid(format!("liquid scalar {name} checksum mismatch")));
        }
        Ok(Some(bytes))
    }

    /// Before skipping a bake or binding a whole sequence, check every file.
    /// A coupled solve may keep volumes in a different directory from meshes.
    pub fn verify(&self, dir: &Path, vdb_dir: Option<&Path>) -> FluidResult<()> {
        for (&layer, samples) in &self.layers {
            let root = if layer == Layer::Vdb {
                vdb_dir.unwrap_or(dir)
            } else {
                dir
            };
            for sample in samples {
                let data = Self::checked_bytes(root, layer, sample)?;
                if let Some(bytes) = self.checked_scalar_bytes(root, layer, sample)? {
                    let n = if self.drop_track(layer)
                        && self.output.no_mesh
                        && layer == Layer::Liquid
                    {
                        export::read_bfluid_bytes(&data)?.whitewater.len()
                    } else {
                        sample.vertices
                    };
                    decode_scalars(&bytes, sample.frame, n)?;
                }
                if let (Some((size, hash)), Some(kind)) = (&sample.sidecar, self.output.sidecar) {
                    let name = layer.file(sample.frame);
                    let path = Path::new(&name).with_extension(kind.extension());
                    let bytes = read(root, &path.to_string_lossy(), *size)?;
                    if bytes.len() != *size || digest(&bytes) != *hash {
                        return Err(invalid(format!("{} checksum mismatch", path.display())));
                    }
                }
            }
        }
        Ok(())
    }

    /// v1 stored spray at the end of the liquid payload. A v8 ballistic
    /// take predating the explicit flag can only have a header and drops
    /// in no-mesh mode. Load still authenticates and decodes the payload.
    pub fn embedded_spray(&self) -> bool {
        let Some(track) = self.layers.get(&Layer::Liquid) else {
            return false;
        };
        let embedded = self.version < 6
            || self.foam.is_some()
            || self.embedded_ballistic
            || track.iter().any(|s| s.bytes > export::BFLUID_HEADER_LEN);
        !self.layers.contains_key(&Layer::Spray)
            && (self.version == 1 || (self.output.no_mesh && embedded))
    }

    /// Seek without stepping the solver. An explicitly empty sample is a real
    /// frame; a missing or damaged one must never fall back to another surface.
    pub fn load(&self, dir: &Path, layer: Layer, frame: u32) -> FluidResult<Surface> {
        if !(self.frame_start..=self.frame_end).contains(&frame) || layer == Layer::Vdb {
            return Err(invalid(format!(
                "not a playable {} frame: {frame}",
                layer.name()
            )));
        }
        let idx = ((frame - self.frame_start) / self.output.stride) as usize;
        let embedded = layer == Layer::Spray && self.embedded_spray();
        let source = if embedded { Layer::Liquid } else { layer };
        let sample = self
            .layers
            .get(&source)
            .and_then(|track| track.get(idx))
            .ok_or_else(|| invalid(format!("no {} frame {frame}", layer.name())))?;
        let bytes = Self::checked_bytes(dir, source, sample)?;
        let surface = if matches!(layer, Layer::Liquid | Layer::Spray) {
            let cache = export::read_bfluid_bytes(&bytes)?;
            if cache.frame != sample.frame {
                return Err(invalid(format!("wrong liquid frame {}", cache.frame)));
            }
            if layer == Layer::Spray {
                let legacy_spray =
                    !embedded && sample.triangles == 0 && sample.vertices == cache.whitewater.len();
                let legacy_octa = !embedded
                    && !cache.whitewater.is_empty()
                    && sample.vertices == cache.whitewater.len() * 6
                    && sample.triangles == cache.whitewater.len() * 8;
                let extra_scalars = if self.drop_track(source)
                    && let Some(data) = self.checked_scalar_bytes(dir, source, sample)?
                {
                    let count = if embedded || legacy_spray {
                        cache.whitewater.len()
                    } else if legacy_octa {
                        cache.whitewater.len() * 6
                    } else {
                        cache.whitewater.len() * Surface::DROPLET_VERTICES
                    };
                    Some((decode_scalars(&data, sample.frame, count)?, count))
                } else {
                    None
                };
                let stride = if let Some((_, count)) = &extra_scalars
                    && !cache.whitewater.is_empty()
                {
                    count / cache.whitewater.len()
                } else {
                    1
                };
                let per_drop = |name: &str| -> Option<Vec<f32>> {
                    extra_scalars.as_ref().and_then(|(cols, _)| {
                        cols.iter().find(|(k, _)| *k == name).map(|(_, vals)| {
                            if stride <= 1 {
                                vals.clone()
                            } else {
                                vals.iter().step_by(stride).copied().collect()
                            }
                        })
                    })
                };
                let film_radii = per_drop("film_radius");
                let wall_limits = per_drop("wall_limit");
                let mut drops = Surface::droplets_with_limits(
                    &cache.whitewater,
                    film_radii.as_deref(),
                    wall_limits.as_deref(),
                )?;
                if let Some((mut scalars, count)) = extra_scalars {
                    if count == cache.whitewater.len() {
                        for (_, values) in &mut scalars {
                            *values = values
                                .iter()
                                .flat_map(|&value| {
                                    std::iter::repeat_n(value, Surface::DROPLET_VERTICES)
                                })
                                .collect();
                        }
                    } else if legacy_octa {
                        for (_, values) in &mut scalars {
                            *values = values
                                .iter()
                                .step_by(6)
                                .flat_map(|&value| {
                                    std::iter::repeat_n(value, Surface::DROPLET_VERTICES)
                                })
                                .collect();
                        }
                    }
                    drops.scalars.extend(scalars);
                }
                drops
            } else if self.output.no_mesh {
                Surface::default()
            } else {
                let scalars = match self.checked_scalar_bytes(dir, Layer::Liquid, sample)? {
                    Some(bytes) => decode_scalars(&bytes, sample.frame, cache.mesh.vertex_count())?,
                    None => vec![],
                };
                Surface {
                    mesh: cache.mesh,
                    scalars,
                }
            }
        } else {
            let mut header = self.header(layer, sample.frame)?;
            // The authenticated sample, not today's solver default, determines
            // V9 capillary transport. Keep all other header checks exact.
            if self.version >= 9
                && matches!(&header[0].to_le_bytes(), b"SC01" | b"SC02")
                && let Some(tag @ (b"SC01" | b"SC02")) = bytes.first_chunk::<4>()
            {
                header[0] = u32::from_le_bytes(*tag);
            }
            let cells = decode_grid(header, &bytes)?;
            self.surface_from_grid(layer, header, &cells)?
        };
        // A legacy grid is still fully authenticated and checked above.
        // Counts on those samples describe whole quads, not the new isoline.
        let old_grid = self.version < 4 && matches!(layer, Layer::ThinFilm | Layer::Wetting);
        let upgraded_spray = layer == Layer::Spray
            && surface.mesh.vertex_count().is_multiple_of(Surface::DROPLET_VERTICES)
            && {
                let drops = surface.mesh.vertex_count() / Surface::DROPLET_VERTICES;
                (sample.vertices == drops && sample.triangles == 0)
                    || (sample.vertices == drops * 6 && sample.triangles == drops * 8)
            };
        if !embedded
            && !old_grid
            && !upgraded_spray
            && (surface.mesh.vertex_count(), surface.mesh.triangle_count())
                != (sample.vertices, sample.triangles)
        {
            return Err(invalid(format!(
                "wrong topology in {} frame {frame}",
                layer.name()
            )));
        }
        Ok(surface)
    }

    /// Load a spray frame as raw 1-point-per-droplet cloud geometry (0 faces)
    /// for native `POINTCLOUD` spray proxies.
    pub fn load_spray_points(&self, dir: &Path, frame: u32) -> FluidResult<Surface> {
        if !(self.frame_start..=self.frame_end).contains(&frame) {
            return Err(invalid(format!("not a playable spray frame: {frame}")));
        }
        let idx = ((frame - self.frame_start) / self.output.stride) as usize;
        let embedded = self.embedded_spray();
        let source = if embedded { Layer::Liquid } else { Layer::Spray };
        let sample = self
            .layers
            .get(&source)
            .and_then(|track| track.get(idx))
            .ok_or_else(|| invalid(format!("no spray frame {frame}")))?;
        let bytes = Self::checked_bytes(dir, source, sample)?;
        let cache = export::read_bfluid_bytes(&bytes)?;
        if cache.frame != sample.frame {
            return Err(invalid(format!("wrong liquid frame {}", cache.frame)));
        }
        let mut cloud = Surface::spray_points(&cache.whitewater)?;
        if self.drop_track(source)
            && let Some(data) = self.checked_scalar_bytes(dir, source, sample)?
        {
            let drops = cache.whitewater.len();
            let count = if embedded || (sample.triangles == 0 && sample.vertices == drops) {
                drops
            } else if drops > 0 && sample.vertices == drops * 6 && sample.triangles == drops * 8 {
                drops * 6
            } else {
                drops * Surface::DROPLET_VERTICES
            };
            let mut scalars = decode_scalars(&data, sample.frame, count)?;
            if drops > 0 && count > drops {
                let stride = count / drops;
                for (_, values) in &mut scalars {
                    *values = values.iter().step_by(stride).copied().collect();
                }
            }
            cloud.scalars.extend(scalars);
        }
        Ok(cloud)
    }

    /// File count and bytes, excluding the index but including optional sidecars.
    pub fn file_totals(&self) -> (usize, usize) {
        self.layers
            .values()
            .flatten()
            .fold((0, 0), |(files, bytes), sample| {
                let extra = sample.sidecar.as_ref().map_or(0, |s| s.0)
                    + sample.scalars.as_ref().map_or(0, |s| s.bytes);
                (
                    files
                        + 1
                        + usize::from(sample.sidecar.is_some())
                        + usize::from(sample.scalars.is_some()),
                    bytes + sample.bytes + extra,
                )
            })
    }

    /// Bounded receipts, even for long bakes. Per-frame counts and hashes stay on disk.
    pub fn summary(&self) -> Value {
        let mut layers = json!({});
        for (&layer, samples) in &self.layers {
            let bytes: usize = samples.iter().map(|s| s.bytes).sum();
            layers[layer.name()] = json!({
                "frames": samples.len(), "bytes": bytes, "first": samples.first().map(|s| layer.file(s.frame)),
                "attributes": self.attributes(layer),
                "nonempty": samples.iter().filter(|s| s.vertices > 0 || layer == Layer::Vdb).count(),
            });
            if layer == Layer::Wetting {
                layers[layer.name()]["receivers"] = json!(self.receivers.len());
                layers[layer.name()]["texels"] =
                    json!(self.receivers.iter().map(Chart::cells).sum::<usize>());
            }
        }
        layers
    }
}

impl Sidecar {
    fn extension(self) -> &'static str {
        match self {
            Self::Obj => "obj",
            Self::Ply => "ply",
        }
    }
}

fn encode_grid(header: [u32; 4], cells: &[[f32; 4]]) -> FluidResult<Vec<u8>> {
    // Like components compress together; the thickness and wet mask are
    // contiguous float maps rather than interleaved particle records.
    let mut planes = Vec::with_capacity(4 * cells.len());
    for lane in 0..4 {
        planes.extend(cells.iter().map(|c| c[lane].to_bits().to_le()));
    }
    let src = bytemuck::cast_slice(&planes);
    let mut bytes = vec![0; 16 + zlib_rs::compress_bound(src.len())];
    bytes[..16].copy_from_slice(bytemuck::bytes_of(&header.map(u32::to_le)));
    let config = zlib_rs::DeflateConfig {
        level: 3,
        ..Default::default()
    };
    let (compressed, status) = zlib_rs::compress_slice(&mut bytes[16..], src, config);
    if status != zlib_rs::ReturnCode::Ok {
        return Err(invalid(format!("grid compression failed: {status:?}")));
    }
    let len = 16 + compressed.len();
    bytes.truncate(len);
    Ok(bytes)
}

fn decode_grid(header: [u32; 4], bytes: &[u8]) -> FluidResult<Vec<[f32; 4]>> {
    if bytes.len() < 16
        || !header
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .eq(bytes[..16].iter().copied())
    {
        return Err(invalid("wrong grid layer, version, dimensions or frame"));
    }
    // Dimensions are validated by the layer config before decompression.
    let count = header[2] as usize * header[3] as usize;
    let mut planes = vec![0u32; 4 * count];
    let mut decoder = Inflate::new(true, 15);
    let status = decoder
        .decompress(
            &bytes[16..],
            bytemuck::cast_slice_mut(&mut planes),
            InflateFlush::Finish,
        )
        .map_err(|e| invalid(format!("invalid grid data: {e:?}")))?;
    if status != Status::StreamEnd
        || decoder.total_in() != (bytes.len() - 16) as u64
        || decoder.total_out() != count as u64 * 16
    {
        return Err(invalid("truncated or oversized grid"));
    }
    Ok((0..count)
        .map(|i| std::array::from_fn(|lane| f32::from_bits(u32::from_le(planes[lane * count + i]))))
        .collect())
}

/// Tiny deterministic farm fixture using the real cache writers, without a GPU.
#[cfg(feature = "test-hooks")]
pub fn write_test_take(dir: &Path) -> FluidResult<()> {
    use crate::{
        DomainConfig, GpuWhitewater,
        wetting::{Face, Receiver},
    };
    let mut session = FluidSession::new();
    let mut domain = DomainConfig::default();
    domain.liquid.whitewater.enabled = true;
    domain.liquid.foam.enabled = true;
    session.init_domain(domain)?;
    session.add_obstacle(
        serde_json::from_value(json!({
            "id":"wall","shape":{"Box":{"center":[0.,0.,1.],"half_extents":[0.5,0.1,0.8]}},
            "linear_velocity":[0,0,0],"angular_velocity":[0,0,0],"enabled":true,"sticky":true
        }))
        .unwrap(),
    )?;
    session.set_receivers(&[Receiver {
        collider: "wall".into(),
        face: Face::PositiveY,
        resolution: [8; 2],
    }])?;
    session.attach_thin_film(ThinFilmConfig {
        resolution: [8; 2],
        ..Default::default()
    })?;
    session.attach_shallow_water(ShallowWaterConfig {
        resolution: [8; 2],
        ..Default::default()
    })?;
    let mut seq = Sequence::new(
        &session,
        1,
        4,
        Output {
            stride: 2,
            ..Default::default()
        },
    )?;
    for frame in [1, 3] {
        let x = frame as f32;
        let mesh = FluidMesh {
            positions: vec![[x, 0., 0.], [0., 1., 0.], [0., 0., 0.]],
            normals: vec![[0., 0., 1.]; 3],
            velocities: vec![[0.; 3]; 3],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        let liquid = BfluidFrame {
            frame,
            mesh,
            ..Default::default()
        };
        let bytes = export::write_bfluid_bytes(&liquid)?;
        let surface = Surface {
            mesh: liquid.mesh,
            scalars: vec![("foam_density", vec![x / 4.; 3])],
        };
        seq.record(dir, Layer::Liquid, frame, Some(&surface), &bytes)?;
        let spray = BfluidFrame {
            frame,
            whitewater: vec![GpuWhitewater {
                pos_life: [x, 0., 0., 1.],
                vel_kind: [0., 1., 0., 1.],
                meta: [0.01, 2., 0., 7.],
            }],
            ..Default::default()
        };
        let mut drops = Surface::droplets(&spray.whitewater, seq.fps)?;
        let spray_vertices = drops.mesh.vertex_count();
        drops
            .scalars
            .extend(DROP_FIELDS.map(|name| (name, vec![0.02; spray_vertices])));
        seq.record(
            dir,
            Layer::Spray,
            frame,
            Some(&drops),
            &export::write_bfluid_bytes(&spray)?,
        )?;
        for layer in [Layer::Wetting, Layer::ThinFilm, Layer::ShallowWater] {
            let cells = [[0.01 * x, 0., 0., 0.1]; 64];
            let surface = seq.grid_surface(layer, frame, &cells)?;
            let bytes = encode_grid(seq.header(layer, frame)?, &cells)?;
            seq.record(dir, layer, frame, Some(&surface), &bytes)?;
        }
    }
    seq.seal(dir)
}

#[cfg(test)]
mod tests {
    #[test]
    fn legacy_sw01_dry_cells_load_with_the_original_topology() {
        let layer = Layer::ShallowWater;
        let mut seq = Sequence::new(
            &fixture(),
            1,
            1,
            Output {
                layers: Some(vec![layer]),
                ..Default::default()
            },
        )
        .unwrap();
        let mut cells = [[0.; 4]; 64];
        cells[27][0] = 0.01;
        let current = seq.grid_surface(layer, 1, &cells).unwrap();
        assert_ne!(current.mesh.vertex_count(), 64);
        seq.version = 8;
        let header = seq.header(layer, 1).unwrap();
        assert_eq!(header[0].to_le_bytes(), *b"SW01");
        let dir = tempfile::tempdir().unwrap();
        let surface = seq.grid_surface(layer, 1, &cells).unwrap();
        seq.record(
            dir.path(),
            layer,
            1,
            Some(&surface),
            &encode_grid(header, &cells).unwrap(),
        )
        .unwrap();
        seq.seal(dir.path()).unwrap();
        let saved = Sequence::open(dir.path())
            .unwrap()
            .load(dir.path(), layer, 1)
            .unwrap();
        assert_eq!(saved.mesh.vertex_count(), 64);
        assert_eq!(saved.mesh.triangle_count(), 98);
        assert_eq!(saved.mesh.positions[27][2], 0.01);
    }

    #[test]
    fn explicit_pool_depth_uses_cell_momenta_before_and_after_bed_transfer() {
        use crate::capillary::{CapillaryConfig, Pool};
        let cfg = ShallowWaterConfig {
            resolution: [8, 8],
            bed: vec![0.1; 64],
            capillary: Some(CapillaryConfig {
                pool: Some(Pool {
                    center: [0.; 2],
                    radii: [1.; 2],
                    depth_m: None,
                }),
                depth_m: 0.0015,
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut transferred = cfg.clone();
        transferred.capillary.as_mut().unwrap().bed = std::mem::take(&mut transferred.bed);
        for cfg in [cfg, transferred] {
            let mut session = fixture();
            session.attach_shallow_water(cfg.clone()).unwrap();
            let layer = Layer::ShallowWater;
            let seq = Sequence::new(
                &session,
                1,
                1,
                Output {
                    layers: Some(vec![layer]),
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(seq.header(layer, 1).unwrap()[0].to_le_bytes(), *b"SC02");
            let mut cells = [[0.; 4]; 128];
            cells[..64].fill([0.0015, 0.0015, 0., 0.]);
            cells[1][1] = -0.0015;
            assert_eq!(cfg.velocity(&cells, 1), [-1., 0.]);
            assert_eq!(
                cfg.surface(&cells).mesh.velocities,
                seq.grid_surface(layer, 1, &cells).unwrap().mesh.velocities
            );
        }
    }

    #[test]
    fn v9_terrain_pool_seeks_stored_sc02_but_distinguishes_new_fills() {
        use crate::capillary::{CapillaryConfig, Pool};
        let layer = Layer::ShallowWater;
        let take = |local_depth_m| {
            let mut session = fixture();
            session
                .attach_shallow_water(ShallowWaterConfig {
                    resolution: [8, 8],
                    bed: vec![0.; 64],
                    base_depth_m: 0.002,
                    capillary: Some(CapillaryConfig {
                        pool: Some(Pool {
                            center: [0.; 2],
                            radii: [1.; 2],
                            depth_m: None,
                        }),
                        local_depth_m,
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .unwrap();
            Sequence::new(
                &session,
                1,
                1,
                Output {
                    layers: Some(vec![layer]),
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let mut head = take(None);
        let film = take(Some(0.0018));
        assert_ne!(head.recipe, film.recipe);
        assert_eq!(head.header(layer, 1).unwrap()[0].to_le_bytes(), *b"SC01");
        // v0.7.3 stored cell momenta even when local_depth_m was absent.
        // Alternating momenta would cancel if decoded as face discharges.
        let mut cells = [[0.; 4]; 128];
        for (i, c) in cells[..64].iter_mut().enumerate() {
            *c = [0.002, if i % 2 == 0 { 0.002 } else { -0.002 }, 0., 0.];
        }
        let stored = film.header(layer, 1).unwrap();
        assert_eq!(stored[0].to_le_bytes(), *b"SC02");
        let expected = film.grid_surface(layer, 1, &cells).unwrap();
        let dir = tempfile::tempdir().unwrap();
        head.record(
            dir.path(),
            layer,
            1,
            Some(&expected),
            &encode_grid(stored, &cells).unwrap(),
        )
        .unwrap();
        head.seal(dir.path()).unwrap();
        let loaded = Sequence::open(dir.path())
            .unwrap()
            .load(dir.path(), layer, 1)
            .unwrap();
        assert_eq!(loaded.mesh.velocities, expected.mesh.velocities);
    }

    #[test]
    fn legacy_sc01_decodes_face_discharge_not_centered_momentum() {
        let mut s = fixture();
        s.attach_shallow_water(ShallowWaterConfig {
            resolution: [8, 8],
            capillary: Some(Default::default()),
            ..Default::default()
        })
        .unwrap();
        let layer = Layer::ShallowWater;
        let mut seq = Sequence::new(
            &s,
            1,
            1,
            Output {
                layers: Some(vec![layer]),
                ..Default::default()
            },
        )
        .unwrap();
        let mut cells = vec![[0.; 4]; 128];
        for (i, col) in cells[..64].iter_mut().enumerate() {
            *col = [0.002, if i % 2 == 0 { 0.002 } else { -0.002 }, 0., 0.];
        }
        let modern = seq.header(layer, 1).unwrap();
        assert_eq!(modern[0].to_le_bytes(), *b"SC02");
        let current = seq.grid_surface(layer, 1, &cells).unwrap();
        seq.version = 8;
        let legacy = seq.header(layer, 1).unwrap();
        assert_eq!(legacy[0].to_le_bytes(), *b"SC01");
        let bytes = encode_grid(legacy, &cells).unwrap();
        assert!(decode_grid(modern, &bytes).is_err());
        let saved = seq
            .grid_surface(layer, 1, &decode_grid(legacy, &bytes).unwrap())
            .unwrap();
        assert!(current.mesh.velocities.iter().any(|v| v[0].abs() > 0.9));
        assert!(saved.mesh.velocities.iter().all(|v| v[0].abs() <= 0.50001));
    }

    use super::*;
    use crate::DomainConfig;
    use std::collections::HashMap;

    fn fixture() -> FluidSession {
        let mut session = FluidSession::new();
        session.init_domain(DomainConfig::default()).unwrap();
        session
            .attach_thin_film(ThinFilmConfig {
                resolution: [8, 8],
                ..Default::default()
            })
            .unwrap();
        session
            .attach_shallow_water(ShallowWaterConfig {
                resolution: [8, 8],
                ..Default::default()
            })
            .unwrap();
        session
    }

    #[test]
    fn film_closes_dry_rims_even_at_diagonal_contacts() {
        let cfg = ThinFilmConfig {
            resolution: [8, 8],
            ..Default::default()
        };
        let mut cells = [[0.0; 4]; 64];
        for (u, v) in [(0, 0), (2, 2), (4, 4), (4, 5), (5, 4)] {
            cells[u + 8 * v] = [0.0005, 0.0, -0.0001, 0.7];
        }
        let Surface { mesh, scalars } = cfg.surface(&cells, 1e-6, 1.0);
        assert!(mesh.triangle_count() > 40);
        assert!(scalars[0].1.contains(&0.0005));
        assert!(scalars[1].1.contains(&0.7));
        assert!(scalars.iter().all(|(_, v)| v.len() == mesh.vertex_count()));
        let mut edges = HashMap::new();
        for &[a, b, c] in mesh.indices.as_chunks::<3>().0 {
            for (p, q) in [(a, b), (b, c), (c, a)] {
                assert_ne!(mesh.positions[p as usize], mesh.positions[q as usize]);
                *edges.entry((p, q)).or_insert(0) += 1;
            }
        }
        for (&(a, b), &count) in &edges {
            assert_eq!(count, 1);
            assert_eq!(edges.get(&(b, a)), Some(&1));
        }
        assert!(
            mesh.normals
                .iter()
                .all(|n| (n.iter().map(|c| c * c).sum::<f32>() - 1.0).abs() < 1e-5)
        );
    }

    #[test]
    fn v3_whole_quad_counts_do_not_block_smooth_cache_playback() {
        let session = fixture();
        let mut seq = Sequence::new(
            &session,
            1,
            1,
            Output {
                layers: Some(vec![Layer::ThinFilm]),
                ..Output::default()
            },
        )
        .unwrap();
        seq.version = 3;
        let dir = tempfile::tempdir().unwrap();
        let mut cells = [[0.; 4]; 64];
        cells[27] = [0.0006, 0., 0., 1.];
        let bytes = encode_grid(seq.header(Layer::ThinFilm, 1).unwrap(), &cells).unwrap();
        seq.record(dir.path(), Layer::ThinFilm, 1, None, &bytes)
            .unwrap();
        // A single interior sample generated a 2×2 block: nine front/back
        // pairs, eight top, eight bottom and sixteen side triangles.
        let sample = &mut seq.layers.get_mut(&Layer::ThinFilm).unwrap()[0];
        sample.vertices = 18;
        sample.triangles = 32;
        seq.seal(dir.path()).unwrap();
        let loaded = Sequence::open(dir.path())
            .unwrap()
            .load(dir.path(), Layer::ThinFilm, 1)
            .unwrap();
        assert_ne!(loaded.mesh.triangle_count(), 32);
        assert_eq!(loaded.mesh.open_boundary_stats(), (0, 0));
        // New manifests must still enforce topology as well as the payload digest.
        seq.version = VERSION;
        seq.seal(dir.path()).unwrap();
        assert!(
            Sequence::open(dir.path())
                .unwrap()
                .load(dir.path(), Layer::ThinFilm, 1)
                .is_err()
        );
    }

    #[test]
    fn checked_grids_seek_holds_empties_and_deformed_waves_without_a_gpu() {
        let session = fixture();
        let output = Output {
            layers: Some(vec![Layer::ThinFilm, Layer::ShallowWater]),
            preroll: 3,
            stride: 2,
            ..Default::default()
        };
        let mut seq = Sequence::new(&session, 12, 17, output).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let frames: Vec<_> = (0..seq.steps().unwrap())
            .filter_map(|step| seq.frame_at(step))
            .collect();
        assert_eq!(frames, [12, 14, 16]);
        for frame in frames {
            let mut film = [[0.0; 4]; 64];
            if frame != 14 {
                film[frame as usize] = [0.001, 0.0, -0.0002, 0.9];
            }
            let mut waves = [[0.45, 0.0, 0.0, -0.45]; 64];
            waves[frame as usize][0] += 0.02;
            for (layer, cells) in [(Layer::ThinFilm, film), (Layer::ShallowWater, waves)] {
                let header = seq.header(layer, frame).unwrap();
                let bytes = encode_grid(header, &cells).unwrap();
                assert!(decode_grid(header, &bytes[..bytes.len() - 1]).is_err());
                assert!(decode_grid(seq.header(layer, frame + 1).unwrap(), &bytes).is_err());
                assert_eq!(decode_grid(header, &bytes).unwrap(), cells);
                let surface = seq.grid_surface(layer, frame, &cells).unwrap();
                seq.record(root, layer, frame, Some(&surface), &bytes)
                    .unwrap();
            }
        }
        seq.seal(root).unwrap();
        let reopened = Sequence::open(root).unwrap();
        reopened.verify(root, None).unwrap();
        let film = |f| reopened.load(root, Layer::ThinFilm, f).unwrap().mesh;
        assert_ne!(film(17).positions, film(12).positions);
        assert_eq!(film(12).positions, film(13).positions);
        assert!(film(15).is_empty());
        let wave = reopened.load(root, Layer::ShallowWater, 16).unwrap();
        assert_eq!(wave.mesh.vertex_count(), 64);
        assert!(wave.mesh.positions[16][2] > 0.01);
        assert!(wave.scalars[1].1[16] > 0.4);
        assert!(wave.mesh.normals[17][0] > 0.0);
        assert!(reopened.load(root, Layer::Liquid, 12).is_err());
        assert!(reopened.load(root, Layer::ThinFilm, 18).is_err());
        let path = root.join(Layer::ThinFilm.file(14));
        let mut bytes = fs::read(&path).unwrap();
        bytes[16] ^= 1;
        fs::write(&path, bytes).unwrap();
        assert!(reopened.verify(root, None).is_err());
        fs::remove_file(path).unwrap();
        assert!(
            reopened
                .load(root, Layer::ThinFilm, 15)
                .unwrap_err()
                .to_string()
                .contains("0014")
        );
    }

    #[test]
    fn a_partial_take_or_changed_recipe_cannot_be_reused() {
        let mut session = FluidSession::new();
        session.init_domain(DomainConfig::default()).unwrap();
        let mut seq = Sequence::new(&session, 1, 2, Output::default()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for frame in [1, 2] {
            assert!(seq.seal(root).is_err());
            let data = export::write_bfluid_bytes(&BfluidFrame {
                frame,
                ..Default::default()
            })
            .unwrap();
            for layer in [Layer::Liquid, Layer::Spray] {
                seq.record(root, layer, frame, Some(&Surface::default()), &data)
                    .unwrap();
            }
        }
        seq.seal(root).unwrap();
        let old = Sequence::open(root).unwrap();
        old.verify(root, None).unwrap();
        assert!(old.load(root, Layer::Liquid, 1).unwrap().mesh.is_empty());
        session
            .init_domain(DomainConfig {
                fps: 40.0,
                ..Default::default()
            })
            .unwrap();
        assert_ne!(
            old.recipe,
            Sequence::new(&session, 1, 2, Output::default())
                .unwrap()
                .recipe
        );
        let mut index: Value =
            serde_json::from_slice(&fs::read(root.join(MANIFEST)).unwrap()).unwrap();
        index["sequence"]["fps"] = json!(40);
        fs::write(root.join(MANIFEST), index.to_string()).unwrap();
        assert!(Sequence::open(root).is_err());
    }

    #[test]
    fn invalid_output_selection_fails_before_stepping() {
        let session = fixture();
        for output in [
            Output {
                layers: Some(vec![Layer::Vdb]),
                ..Default::default()
            },
            Output {
                layers: Some(vec![Layer::ThinFilm; 2]),
                ..Default::default()
            },
            Output {
                layers: Some(vec![]),
                ..Default::default()
            },
            Output {
                stride: 0,
                ..Default::default()
            },
            Output {
                preroll: u32::MAX,
                ..Default::default()
            },
        ] {
            assert!(Sequence::new(&session, 1, 3, output).is_err());
        }
    }
    #[test]
    fn wall_clipped_spray_keeps_volume() {
        let [x, y, z] = droplet_axes(1., 0., 6., 2.);
        assert_eq!(z, 2.);
        assert_eq!(x, y);
        assert!((x * y * z - 1.).abs() <= f32::EPSILON);
        assert_eq!(droplet_axes(1., 0., 6., 0.), [0.; 3]);
        assert_eq!(droplet_axes(1., 0., 6., 0.5), [0.5; 3]);
        for kind in [1., 2.] {
            assert_eq!(droplet_axes(1., kind, 6., 2.), [1.; 3]);
        }
    }

    #[test]
    fn smooth_droplets_are_closed_manifold_and_volume_preserving() {
        let r = 0.02_f32;
        let sphere = crate::GpuWhitewater {
            pos_life: [0.0, 0.0, 0.0, 0.5],
            vel_kind: [0.0, 0.0, 0.0, 0.0],
            meta: [r, 1.0, 0.0, 0.0],
        };
        let fast_air = crate::GpuWhitewater {
            pos_life: [0.0, 0.0, 0.0, 0.5],
            vel_kind: [0.0, 0.0, 8.0, 0.0],
            meta: [r, 1.0, 0.0, 0.0],
        };
        let fast_foam = crate::GpuWhitewater {
            pos_life: [0.0, 0.0, 0.0, 0.5],
            vel_kind: [0.0, 0.0, 8.0, 1.0],
            meta: [r, 1.0, 0.0, 0.0],
        };
        let fast_bubble = crate::GpuWhitewater {
            pos_life: [0.0, 0.0, 0.0, 0.5],
            vel_kind: [0.0, 0.0, 8.0, 2.0],
            meta: [r, 1.0, 0.0, 0.0],
        };

        let s_sphere = Surface::droplets(&[sphere], 24.0).unwrap();
        let s_air = Surface::droplets(&[fast_air], 24.0).unwrap();
        let s_foam = Surface::droplets(&[fast_foam], 24.0).unwrap();
        let s_bubble = Surface::droplets(&[fast_bubble], 24.0).unwrap();

        for surf in [&s_sphere, &s_air, &s_foam, &s_bubble] {
            assert_eq!(surf.mesh.vertex_count(), Surface::DROPLET_VERTICES);
            assert_eq!(surf.mesh.triangle_count(), Surface::DROPLET_TRIANGLES);
            assert_eq!(surf.mesh.normals.len(), Surface::DROPLET_VERTICES);
            // Watertight manifold: every directed half-edge has an opposite twin.
            let mut edges = std::collections::HashMap::<(u32, u32), usize>::new();
            for tri in surf.mesh.indices.as_chunks::<3>().0 {
                for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                    *edges.entry((a, b)).or_default() += 1;
                }
            }
            for (&(a, b), &count) in &edges {
                assert_eq!(count, 1, "non-manifold edge ({a}, {b})");
                assert_eq!(edges.get(&(b, a)), Some(&1), "open boundary ({a}, {b})");
            }
        }

        // Volume conservation: stretched airborne ellipsoid keeps the exact
        // discrete volume of the unstretched sphere (unlike 8-tri octahedra).
        let vol_sphere = s_sphere.mesh.signed_volume();
        let vol_air = s_air.mesh.signed_volume();
        let vol_foam = s_foam.mesh.signed_volume();
        let vol_bubble = s_bubble.mesh.signed_volume();
        assert!(vol_sphere > 0.0, "outward winding required: {vol_sphere}");
        assert!(
            ((vol_air / vol_sphere) - 1.0).abs() < 1e-4,
            "airborne ellipsoid must conserve volume: {vol_air} vs {vol_sphere}"
        );
        assert!(
            ((vol_foam / vol_sphere) - 1.0).abs() < 1e-4,
            "foam must remain spherical: {vol_foam} vs {vol_sphere}"
        );
        assert!(
            ((vol_bubble / vol_sphere) - 1.0).abs() < 1e-4,
            "bubble must remain spherical: {vol_bubble} vs {vol_sphere}"
        );
        // Airborne stretches along Z and narrows along X; foam & bubble stay spherical.
        let dist = |p: &[f32; 3], q: &[f32; 3]| {
            ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
        };
        let air_along = dist(&s_air.mesh.positions[0], &s_air.mesh.positions[1]);
        let air_across = dist(&s_air.mesh.positions[2], &s_air.mesh.positions[3]);
        assert!(air_along > air_across * 2.0, "{air_along} vs {air_across}");
        assert!(air_across < 2.0 * r, "transverse axis must narrow: {air_across}");
        let foam_along = dist(&s_foam.mesh.positions[0], &s_foam.mesh.positions[1]);
        let foam_across = dist(&s_foam.mesh.positions[2], &s_foam.mesh.positions[3]);
        assert!((foam_along - foam_across).abs() < 1e-6);
    }

    #[test]
    fn legacy_loose_vertex_spray_loads_visible_droplets_and_spray_points() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let mut session = FluidSession::new();
        session.init_domain(DomainConfig::default()).unwrap();
        let mut seq = Sequence::new(
            &session,
            1,
            1,
            Output {
                layers: Some(vec![Layer::Liquid, Layer::Spray]),
                ..Default::default()
            },
        )
        .unwrap();
        let drops = vec![
            crate::GpuWhitewater {
                pos_life: [0.1, 0.2, 0.3, 0.5],
                vel_kind: [1.0, 0.0, 2.0, 0.0],
                meta: [0.015, 1.0, 0.0, 0.0],
            },
            crate::GpuWhitewater {
                pos_life: [-0.2, 0.1, 0.4, 0.8],
                vel_kind: [0.0, 0.5, 0.0, 1.0],
                meta: [0.012, 1.0, 0.0, 0.0],
            },
        ];
        let liquid_bytes = export::write_bfluid_bytes(&BfluidFrame {
            frame: 1,
            ..Default::default()
        })
        .unwrap();
        seq.record(root, Layer::Liquid, 1, Some(&Surface::default()), &liquid_bytes)
            .unwrap();
        // Record a legacy loose-vertex (1 vert/drop, 0 tris) spray sample.
        let legacy_points = Surface::spray_points(&drops).unwrap();
        let spray_bytes = export::write_bfluid_bytes(&BfluidFrame {
            frame: 1,
            whitewater: drops.clone(),
            ..Default::default()
        })
        .unwrap();
        seq.record(root, Layer::Spray, 1, Some(&legacy_points), &spray_bytes)
            .unwrap();
        seq.seal(root).unwrap();

        let opened = Sequence::open(root).unwrap();
        let loaded = opened.load(root, Layer::Spray, 1).unwrap();
        assert_eq!(loaded.mesh.vertex_count(), drops.len() * Surface::DROPLET_VERTICES);
        assert_eq!(loaded.mesh.triangle_count(), drops.len() * Surface::DROPLET_TRIANGLES);

        let cloud = opened.load_spray_points(root, 1).unwrap();
        assert_eq!(cloud.mesh.vertex_count(), drops.len());
        assert_eq!(cloud.mesh.triangle_count(), 0);
        assert_eq!(cloud.mesh.positions[0], [0.1, 0.2, 0.3]);
        assert_eq!(cloud.mesh.positions[1], [-0.2, 0.1, 0.4]);
    }
}
