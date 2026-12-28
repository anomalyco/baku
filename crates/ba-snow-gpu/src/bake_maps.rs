//! CPU export bakes for snow surfaces: height, normal, delta, stain and soak maps.
//!
//! Height is the top-down snow surface height in metres, normal is an encoded
//! tangent- or world-space normal in 0..1, delta is signed height change from
//! the initial frame with a coverage mask in alpha, stain carries liquid
//! pigment RGBA, and soak carries pore state plus real melt depth in metres.
//! Row 0 is the top of the image: maximum Y for world-region projections and
//! V = 1 for target UV projections.

use crate::{SnowError, SnowMesh, SnowResult};

/// Normal space of the exported normal map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnowNormalSpace {
    Tangent,
    World,
}

/// One triangle of the target mesh in world space with its corner UVs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UvTargetTri {
    pub pos: [[f32; 3]; 3],
    pub normal: [[f32; 3]; 3],
    pub uv: [[f32; 2]; 3],
}

/// Projection from snow world space into the baked image.
#[derive(Debug, Clone, Copy)]
pub enum SnowProjection<'a> {
    /// Top-down orthographic projection over an axis-aligned world region.
    WorldRegion { min: [f32; 3], max: [f32; 3] },
    /// Rasterize the UV layout of a target mesh and query the snow below it.
    TargetUv { triangles: &'a [UvTargetTri] },
}

/// Parameters of one snow map bake.
#[derive(Debug, Clone, Copy)]
pub struct SnowBakeParams<'a> {
    pub width: u32,
    pub height: u32,
    pub projection: SnowProjection<'a>,
    pub normal_space: SnowNormalSpace,
    pub margin_px: u32,
}

/// Result of a snow map bake, one texel per index in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct BakedSnowMaps {
    pub width: u32,
    pub height: u32,
    pub covered: Vec<bool>,
    pub covered_count: u64,
    /// Texels with a baked value: covered texels plus any margin dilation.
    pub filled: Vec<bool>,
    pub height_m: Vec<f32>,
    pub height_min: f32,
    pub height_max: f32,
    /// Encoded normal in 0..1, n * 0.5 + 0.5.
    pub normal: Vec<[f32; 3]>,
    /// [signed delta, max(0, -delta), max(0, delta), mask].
    pub delta: Vec<[f32; 4]>,
    pub delta_max_abs: f32,
    /// [r, g, b, stain_amount].
    pub stain: Vec<[f32; 4]>,
    /// [stain_amount, wetness, melt_depth_m, glaze].
    pub soak: Vec<[f32; 4]>,
    pub melt_max: f32,
}

const BARY_EPS: f32 = 1e-5;
const EPS: f32 = 1e-20;

#[derive(Clone, Copy, Default)]
struct Sample {
    hit: bool,
    height: f32,
    normal: [f32; 3],
    surface: [f32; 4],
    stain: [f32; 4],
    glaze: f32,
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f32; 3]) -> Option<[f32; 3]> {
    let len_sq = dot3(v, v);
    if !len_sq.is_finite() || len_sq <= EPS {
        return None;
    }
    let inv = 1.0 / len_sq.sqrt();
    let n = scale3(v, inv);
    n.iter().all(|x| x.is_finite()).then_some(n)
}

fn geometric_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    normalize3(cross3(sub3(b, a), sub3(c, a))).unwrap_or([0.0, 0.0, 1.0])
}

fn encode_normal(n: [f32; 3]) -> [f32; 3] {
    let n = normalize3(n).unwrap_or([0.0, 0.0, 1.0]);
    [
        (n[0] * 0.5 + 0.5).clamp(0.0, 1.0),
        (n[1] * 0.5 + 0.5).clamp(0.0, 1.0),
        (n[2] * 0.5 + 0.5).clamp(0.0, 1.0),
    ]
}

fn validate_mesh(mesh: &SnowMesh, label: &str) -> SnowResult<()> {
    let vertices = mesh.positions.len();
    if mesh.normals.len() != vertices {
        return Err(SnowError::InvalidGeometry(format!(
            "{label} snow mesh has {} normals for {vertices} vertices",
            mesh.normals.len()
        )));
    }
    if mesh.surface.len() != vertices {
        return Err(SnowError::InvalidGeometry(format!(
            "{label} snow mesh has {} surface values for {vertices} vertices",
            mesh.surface.len()
        )));
    }
    if !mesh.stain.is_empty() && mesh.stain.len() != vertices {
        return Err(SnowError::InvalidGeometry(format!(
            "{label} snow mesh has {} stain values for {vertices} vertices",
            mesh.stain.len()
        )));
    }
    if !mesh.glaze.is_empty() && mesh.glaze.len() != vertices {
        return Err(SnowError::InvalidGeometry(format!(
            "{label} snow mesh has {} glaze values for {vertices} vertices",
            mesh.glaze.len()
        )));
    }
    if !mesh.indices.len().is_multiple_of(3) {
        return Err(SnowError::InvalidGeometry(format!(
            "{label} snow mesh index count {} is not a multiple of 3",
            mesh.indices.len()
        )));
    }
    if let Some(&index) = mesh
        .indices
        .iter()
        .find(|&&index| index as usize >= vertices)
    {
        return Err(SnowError::InvalidGeometry(format!(
            "{label} snow mesh index {index} is outside {vertices} vertices"
        )));
    }
    if mesh
        .positions
        .iter()
        .any(|p| p.iter().any(|v| !v.is_finite()))
    {
        return Err(SnowError::InvalidGeometry(format!(
            "{label} snow mesh has a non-finite position"
        )));
    }
    if mesh
        .normals
        .iter()
        .any(|n| n.iter().any(|v| !v.is_finite()))
    {
        return Err(SnowError::InvalidGeometry(format!(
            "{label} snow mesh has a non-finite normal"
        )));
    }
    if mesh
        .surface
        .iter()
        .any(|s| s.iter().any(|v| !v.is_finite()))
    {
        return Err(SnowError::InvalidGeometry(format!(
            "{label} snow mesh has a non-finite surface value"
        )));
    }
    if mesh.stain.iter().any(|s| s.iter().any(|v| !v.is_finite())) {
        return Err(SnowError::InvalidGeometry(format!(
            "{label} snow mesh has a non-finite stain value"
        )));
    }
    if mesh.glaze.iter().any(|v| !v.is_finite()) {
        return Err(SnowError::InvalidGeometry(format!(
            "{label} snow mesh has a non-finite glaze value"
        )));
    }
    Ok(())
}

fn interpolate(mesh: &SnowMesh, idx: [usize; 3], bary: [f32; 3], height: f32) -> Sample {
    let p = [
        mesh.positions[idx[0]],
        mesh.positions[idx[1]],
        mesh.positions[idx[2]],
    ];
    let mut normal = [0.0; 3];
    let mut surface = [0.0; 4];
    let has_stain = mesh.stain.len() == mesh.positions.len();
    let has_glaze = mesh.glaze.len() == mesh.positions.len();
    let mut stain = [0.0; 4];
    let mut glaze = 0.0;
    for (&weight, &i) in bary.iter().zip(&idx) {
        normal = add3(normal, scale3(mesh.normals[i], weight));
        for (channel, value) in mesh.surface[i].iter().enumerate() {
            surface[channel] += value * weight;
        }
        if has_stain {
            for (channel, value) in mesh.stain[i].iter().enumerate() {
                stain[channel] += value * weight;
            }
        }
        if has_glaze {
            glaze += mesh.glaze[i] * weight;
        }
    }
    let normal = normalize3(normal).unwrap_or_else(|| geometric_normal(p[0], p[1], p[2]));
    Sample {
        hit: true,
        height,
        normal,
        surface,
        stain,
        glaze,
    }
}

fn rasterize_world_region(
    mesh: &SnowMesh,
    width: usize,
    height: usize,
    min: [f32; 3],
    max: [f32; 3],
    out: &mut [Sample],
) {
    let dx = max[0] - min[0];
    let dy = max[1] - min[1];
    let wf = width as f32;
    let hf = height as f32;
    for tri in mesh.indices.as_chunks::<3>().0 {
        let idx = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let p0 = mesh.positions[idx[0]];
        let p1 = mesh.positions[idx[1]];
        let p2 = mesh.positions[idx[2]];
        let (x0, y0) = (p0[0], p0[1]);
        let (x1, y1) = (p1[0], p1[1]);
        let (x2, y2) = (p2[0], p2[1]);
        let denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if !denom.is_finite() || denom.abs() <= EPS {
            continue;
        }
        let px0 = (x0 - min[0]) / dx * wf - 0.5;
        let px1 = (x1 - min[0]) / dx * wf - 0.5;
        let px2 = (x2 - min[0]) / dx * wf - 0.5;
        let py0 = (max[1] - y0) / dy * hf - 0.5;
        let py1 = (max[1] - y1) / dy * hf - 0.5;
        let py2 = (max[1] - y2) / dy * hf - 0.5;
        let px_min = px0.min(px1).min(px2);
        let px_max = px0.max(px1).max(px2);
        let py_min = py0.min(py1).min(py2);
        let py_max = py0.max(py1).max(py2);
        if px_max < 0.0
            || py_max < 0.0
            || px_min > (width - 1) as f32
            || py_min > (height - 1) as f32
        {
            continue;
        }
        let col_lo = px_min.ceil().max(0.0) as usize;
        let col_hi = px_max.floor().min((width - 1) as f32) as usize;
        let row_lo = py_min.ceil().max(0.0) as usize;
        let row_hi = py_max.floor().min((height - 1) as f32) as usize;
        if col_lo > col_hi || row_lo > row_hi {
            continue;
        }
        for row in row_lo..=row_hi {
            let y = max[1] - (row as f32 + 0.5) / hf * dy;
            for col in col_lo..=col_hi {
                let x = min[0] + (col as f32 + 0.5) / wf * dx;
                let l0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / denom;
                let l1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / denom;
                let l2 = 1.0 - l0 - l1;
                if l0 < -BARY_EPS || l1 < -BARY_EPS || l2 < -BARY_EPS {
                    continue;
                }
                let sum = (l0.max(0.0) + l1.max(0.0) + l2.max(0.0)).max(EPS);
                let bary = [l0.max(0.0) / sum, l1.max(0.0) / sum, l2.max(0.0) / sum];
                let z = bary[0] * p0[2] + bary[1] * p1[2] + bary[2] * p2[2];
                let index = row * width + col;
                if !out[index].hit || z > out[index].height {
                    out[index] = interpolate(mesh, idx, bary, z);
                }
            }
        }
    }
}

struct TriData {
    idx: [usize; 3],
    denom: f32,
    min: [f32; 2],
    max: [f32; 2],
}

struct SnowAccel<'a> {
    mesh: &'a SnowMesh,
    tris: Vec<TriData>,
    min: [f32; 2],
    max: [f32; 2],
    side: usize,
    cells: Vec<Vec<u32>>,
}

impl<'a> SnowAccel<'a> {
    fn new(mesh: &'a SnowMesh) -> Self {
        let mut min = [f32::INFINITY; 2];
        let mut max = [f32::NEG_INFINITY; 2];
        for p in &mesh.positions {
            min[0] = min[0].min(p[0]);
            min[1] = min[1].min(p[1]);
            max[0] = max[0].max(p[0]);
            max[1] = max[1].max(p[1]);
        }
        let mut tris = Vec::new();
        for tri in mesh.indices.as_chunks::<3>().0 {
            let idx = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            let p0 = mesh.positions[idx[0]];
            let p1 = mesh.positions[idx[1]];
            let p2 = mesh.positions[idx[2]];
            let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
            if !denom.is_finite() || denom.abs() <= EPS {
                continue;
            }
            tris.push(TriData {
                idx,
                denom,
                min: [p0[0].min(p1[0]).min(p2[0]), p0[1].min(p1[1]).min(p2[1])],
                max: [p0[0].max(p1[0]).max(p2[0]), p0[1].max(p1[1]).max(p2[1])],
            });
        }
        if tris.is_empty() || max[0] <= min[0] || max[1] <= min[1] {
            return Self {
                mesh,
                tris: Vec::new(),
                min,
                max,
                side: 0,
                cells: Vec::new(),
            };
        }
        let side = (tris.len() as f64).sqrt().ceil().max(1.0) as usize;
        let mut cells = vec![Vec::new(); side * side];
        let width = max[0] - min[0];
        let height = max[1] - min[1];
        for (index, tri) in tris.iter().enumerate() {
            let cx0 = ((tri.min[0] - min[0]) / width * side as f32)
                .floor()
                .clamp(0.0, (side - 1) as f32) as usize;
            let cx1 = ((tri.max[0] - min[0]) / width * side as f32)
                .floor()
                .clamp(0.0, (side - 1) as f32) as usize;
            let cy0 = ((tri.min[1] - min[1]) / height * side as f32)
                .floor()
                .clamp(0.0, (side - 1) as f32) as usize;
            let cy1 = ((tri.max[1] - min[1]) / height * side as f32)
                .floor()
                .clamp(0.0, (side - 1) as f32) as usize;
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    cells[cy * side + cx].push(index as u32);
                }
            }
        }
        Self {
            mesh,
            tris,
            min,
            max,
            side,
            cells,
        }
    }

    fn query(&self, x: f32, y: f32) -> Option<Sample> {
        if self.tris.is_empty()
            || x < self.min[0]
            || x > self.max[0]
            || y < self.min[1]
            || y > self.max[1]
        {
            return None;
        }
        let width = self.max[0] - self.min[0];
        let height = self.max[1] - self.min[1];
        let cx = ((x - self.min[0]) / width * self.side as f32)
            .floor()
            .clamp(0.0, (self.side - 1) as f32) as usize;
        let cy = ((y - self.min[1]) / height * self.side as f32)
            .floor()
            .clamp(0.0, (self.side - 1) as f32) as usize;
        let mut best: Option<(f32, Sample)> = None;
        for &raw in &self.cells[cy * self.side + cx] {
            let tri = &self.tris[raw as usize];
            if x < tri.min[0] || x > tri.max[0] || y < tri.min[1] || y > tri.max[1] {
                continue;
            }
            let p0 = self.mesh.positions[tri.idx[0]];
            let p1 = self.mesh.positions[tri.idx[1]];
            let p2 = self.mesh.positions[tri.idx[2]];
            let (x0, y0) = (p0[0], p0[1]);
            let (x1, y1) = (p1[0], p1[1]);
            let (x2, y2) = (p2[0], p2[1]);
            let l0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / tri.denom;
            let l1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / tri.denom;
            let l2 = 1.0 - l0 - l1;
            if l0 < -BARY_EPS || l1 < -BARY_EPS || l2 < -BARY_EPS {
                continue;
            }
            let sum = (l0.max(0.0) + l1.max(0.0) + l2.max(0.0)).max(EPS);
            let bary = [l0.max(0.0) / sum, l1.max(0.0) / sum, l2.max(0.0) / sum];
            let z = bary[0] * p0[2] + bary[1] * p1[2] + bary[2] * p2[2];
            if best.is_none_or(|(best_z, _)| z > best_z) {
                best = Some((z, interpolate(self.mesh, tri.idx, bary, z)));
            }
        }
        best.map(|(_, sample)| sample)
    }
}

fn uv_frame(tri: &UvTargetTri) -> ([f32; 3], [f32; 3]) {
    let p0 = tri.pos[0];
    let p1 = tri.pos[1];
    let p2 = tri.pos[2];
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let du1 = tri.uv[1][0] - tri.uv[0][0];
    let dv1 = tri.uv[1][1] - tri.uv[0][1];
    let du2 = tri.uv[2][0] - tri.uv[0][0];
    let dv2 = tri.uv[2][1] - tri.uv[0][1];
    let det = du1 * dv2 - du2 * dv1;
    if det.abs() <= 1e-12 || !det.is_finite() {
        return (
            normalize3(e1).unwrap_or([1.0, 0.0, 0.0]),
            normalize3(e2).unwrap_or([0.0, 1.0, 0.0]),
        );
    }
    let inv = 1.0 / det;
    let dpdu = scale3(sub3(scale3(e1, dv2), scale3(e2, dv1)), inv);
    let dpdv = scale3(sub3(scale3(e2, du1), scale3(e1, du2)), inv);
    (dpdu, dpdv)
}

fn tangent_basis(
    normal: [f32; 3],
    dpdu: [f32; 3],
    dpdv: [f32; 3],
) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let n = normalize3(normal).unwrap_or([0.0, 0.0, 1.0]);
    let t_raw = sub3(dpdu, scale3(n, dot3(dpdu, n)));
    let t = normalize3(t_raw).unwrap_or_else(|| {
        let axis = if n[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        normalize3(cross3(n, axis)).unwrap_or([1.0, 0.0, 0.0])
    });
    let b_raw = sub3(
        sub3(dpdv, scale3(n, dot3(dpdv, n))),
        scale3(t, dot3(dpdv, t)),
    );
    let b =
        normalize3(b_raw).unwrap_or_else(|| normalize3(cross3(n, t)).unwrap_or([0.0, 1.0, 0.0]));
    (t, b, n)
}

fn world_to_tangent(n: [f32; 3], t: [f32; 3], b: [f32; 3], n_axis: [f32; 3]) -> [f32; 3] {
    let tangent = [dot3(n, t), dot3(n, b), dot3(n, n_axis)];
    normalize3(tangent).unwrap_or([0.0, 0.0, 1.0])
}

fn write_coverage(
    out: &mut BakedSnowMaps,
    idx: usize,
    cur: Option<&Sample>,
    init: Option<&Sample>,
    has_initial: bool,
    base_z: f32,
    normal: [f32; 3],
) {
    let Some(c) = cur else {
        let Some(i) = init else {
            return;
        };
        let height = base_z;
        let delta = base_z - i.height;
        let melt = (i.height - base_z).max(0.0);
        out.covered[idx] = true;
        out.filled[idx] = true;
        out.height_m[idx] = height;
        out.normal[idx] = encode_normal([0.0, 0.0, 1.0]);
        out.stain[idx] = [0.0; 4];
        out.delta[idx] = [delta, (-delta).max(0.0), delta.max(0.0), 1.0];
        out.soak[idx] = [0.0, 0.0, melt, 0.0];
        return;
    };
    let wet = c.surface[2];
    let melt_prog = c.surface[1].max(0.0);
    let stain_amt = c.stain[3];
    let (delta, melt) = match init {
        Some(i) => {
            let delta = c.height - i.height;
            let gate = melt_prog.max(if stain_amt > 0.0 || wet > 0.05 {
                1.0
            } else {
                0.0
            });
            (delta, (i.height - c.height).max(0.0) * gate)
        }
        None if has_initial => (c.height - base_z, 0.0),
        None => (0.0, melt_prog),
    };
    out.covered[idx] = true;
    out.filled[idx] = true;
    out.height_m[idx] = c.height;
    out.normal[idx] = encode_normal(normal);
    out.stain[idx] = c.stain;
    out.delta[idx] = if has_initial {
        [delta, (-delta).max(0.0), delta.max(0.0), 1.0]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };
    out.soak[idx] = [stain_amt, wet, melt, c.glaze];
}

fn finalize_metrics(out: &mut BakedSnowMaps) {
    let mut count = 0u64;
    let mut height_min = f32::INFINITY;
    let mut height_max = f32::NEG_INFINITY;
    let mut delta_max_abs = 0.0f32;
    let mut melt_max = 0.0f32;
    for (idx, &is_covered) in out.covered.iter().enumerate() {
        if !is_covered {
            continue;
        }
        count += 1;
        let height = out.height_m[idx];
        height_min = height_min.min(height);
        height_max = height_max.max(height);
        delta_max_abs = delta_max_abs.max(out.delta[idx][0].abs());
        melt_max = melt_max.max(out.soak[idx][2].max(0.0));
    }
    out.covered_count = count;
    out.height_min = if count == 0 { 0.0 } else { height_min };
    out.height_max = if count == 0 { 0.0 } else { height_max };
    out.delta_max_abs = delta_max_abs;
    out.melt_max = melt_max;
}

fn dilate_margin(out: &mut BakedSnowMaps, margin_px: u32) {
    let width = out.width as usize;
    let height = out.height as usize;
    let mut filled = out.covered.clone();
    let mut frontier: Vec<usize> = out
        .covered
        .iter()
        .enumerate()
        .filter_map(|(idx, &hit)| hit.then_some(idx))
        .collect();
    for _ in 0..margin_px {
        if frontier.is_empty() {
            break;
        }
        let mut next = Vec::new();
        for &src in &frontier {
            let row = src / width;
            let col = src % width;
            let height_val = out.height_m[src];
            let normal_val = out.normal[src];
            let delta_val = [out.delta[src][0], out.delta[src][1], out.delta[src][2]];
            let stain_val = out.stain[src];
            let soak_val = out.soak[src];
            for dr in -1i32..=1 {
                for dc in -1i32..=1 {
                    if dr == 0 && dc == 0 {
                        continue;
                    }
                    let nr = row as i32 + dr;
                    let nc = col as i32 + dc;
                    if nr < 0 || nc < 0 || nr >= height as i32 || nc >= width as i32 {
                        continue;
                    }
                    let dst = nr as usize * width + nc as usize;
                    if filled[dst] {
                        continue;
                    }
                    filled[dst] = true;
                    out.filled[dst] = true;
                    out.height_m[dst] = height_val;
                    out.normal[dst] = normal_val;
                    out.delta[dst][0] = delta_val[0];
                    out.delta[dst][1] = delta_val[1];
                    out.delta[dst][2] = delta_val[2];
                    out.stain[dst] = stain_val;
                    out.soak[dst] = soak_val;
                    next.push(dst);
                }
            }
        }
        frontier = next;
    }
}

fn mesh_min_z(current: &SnowMesh, initial: Option<&SnowMesh>) -> f32 {
    let mut min = f32::INFINITY;
    for mesh in std::iter::once(current).chain(initial) {
        for p in &mesh.positions {
            min = min.min(p[2]);
        }
    }
    if min.is_finite() { min } else { 0.0 }
}

/// Bake the requested snow maps from current and optional initial meshes.
pub fn bake_maps(
    current: &SnowMesh,
    initial: Option<&SnowMesh>,
    params: &SnowBakeParams<'_>,
) -> SnowResult<BakedSnowMaps> {
    if params.width == 0 || params.height == 0 {
        return Err(SnowError::InvalidConfig(format!(
            "snow bake dimensions must be non-zero, got {}x{}",
            params.width, params.height
        )));
    }
    validate_mesh(current, "current")?;
    if let Some(initial) = initial {
        validate_mesh(initial, "initial")?;
    }
    match params.projection {
        SnowProjection::WorldRegion { min, max } => {
            if !min.iter().chain(max.iter()).all(|v| v.is_finite()) {
                return Err(SnowError::InvalidConfig(
                    "snow bake region bounds must be finite".to_owned(),
                ));
            }
            if max[0] <= min[0] || max[1] <= min[1] {
                return Err(SnowError::InvalidConfig(format!(
                    "snow bake region needs max.x > min.x and max.y > min.y, got {min:?} to {max:?}"
                )));
            }
            if max[2] < min[2] {
                return Err(SnowError::InvalidConfig(format!(
                    "snow bake region max.z must be >= min.z, got {min:?} to {max:?}"
                )));
            }
        }
        SnowProjection::TargetUv { triangles } => {
            if triangles.is_empty() {
                return Err(SnowError::InvalidConfig(
                    "snow bake target UV projection has no triangles".to_owned(),
                ));
            }
            if triangles.iter().any(|tri| {
                tri.pos
                    .iter()
                    .flatten()
                    .chain(tri.normal.iter().flatten())
                    .chain(tri.uv.iter().flatten())
                    .any(|v| !v.is_finite())
            }) {
                return Err(SnowError::InvalidConfig(
                    "snow bake target UV triangle has a non-finite value".to_owned(),
                ));
            }
        }
    }
    let texels = (params.width as usize)
        .checked_mul(params.height as usize)
        .ok_or_else(|| SnowError::InvalidConfig("snow bake image size overflow".to_owned()))?;
    let mut out = BakedSnowMaps {
        width: params.width,
        height: params.height,
        covered: vec![false; texels],
        covered_count: 0,
        filled: vec![false; texels],
        height_m: vec![0.0; texels],
        height_min: 0.0,
        height_max: 0.0,
        normal: vec![[0.5, 0.5, 1.0]; texels],
        delta: vec![[0.0; 4]; texels],
        delta_max_abs: 0.0,
        stain: vec![[0.0; 4]; texels],
        soak: vec![[0.0; 4]; texels],
        melt_max: 0.0,
    };
    let width = params.width as usize;
    let height = params.height as usize;
    let has_initial = initial.is_some();
    match params.projection {
        SnowProjection::WorldRegion { min, max } => {
            let mut cur_buf = vec![Sample::default(); texels];
            let mut init_buf = vec![Sample::default(); texels];
            rasterize_world_region(current, width, height, min, max, &mut cur_buf);
            if let Some(initial) = initial {
                rasterize_world_region(initial, width, height, min, max, &mut init_buf);
            }
            for (idx, (cur_sample, init_sample)) in cur_buf.iter().zip(&init_buf).enumerate() {
                let cur = cur_sample.hit.then_some(cur_sample);
                let init = init_sample.hit.then_some(init_sample);
                if cur.is_none() && init.is_none() {
                    continue;
                }
                let normal = cur
                    .map(|sample| match params.normal_space {
                        SnowNormalSpace::World | SnowNormalSpace::Tangent => sample.normal,
                    })
                    .unwrap_or([0.0, 0.0, 1.0]);
                write_coverage(&mut out, idx, cur, init, has_initial, min[2], normal);
            }
        }
        SnowProjection::TargetUv { triangles } => {
            let cur_accel = SnowAccel::new(current);
            let init_accel = initial.map(SnowAccel::new);
            let base_z = mesh_min_z(current, initial);
            let wf = width as f32;
            let hf = height as f32;
            for tri in triangles {
                let u0 = tri.uv[0][0];
                let v0 = tri.uv[0][1];
                let u1 = tri.uv[1][0];
                let v1 = tri.uv[1][1];
                let u2 = tri.uv[2][0];
                let v2 = tri.uv[2][1];
                let denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2);
                if !denom.is_finite() || denom.abs() <= EPS {
                    continue;
                }
                let px0 = u0 * wf - 0.5;
                let px1 = u1 * wf - 0.5;
                let px2 = u2 * wf - 0.5;
                let py0 = (1.0 - v0) * hf - 0.5;
                let py1 = (1.0 - v1) * hf - 0.5;
                let py2 = (1.0 - v2) * hf - 0.5;
                let px_min = px0.min(px1).min(px2);
                let px_max = px0.max(px1).max(px2);
                let py_min = py0.min(py1).min(py2);
                let py_max = py0.max(py1).max(py2);
                if px_max < 0.0
                    || py_max < 0.0
                    || px_min > (width - 1) as f32
                    || py_min > (height - 1) as f32
                {
                    continue;
                }
                let col_lo = px_min.ceil().max(0.0) as usize;
                let col_hi = px_max.floor().min((width - 1) as f32) as usize;
                let row_lo = py_min.ceil().max(0.0) as usize;
                let row_hi = py_max.floor().min((height - 1) as f32) as usize;
                if col_lo > col_hi || row_lo > row_hi {
                    continue;
                }
                let (dpdu, dpdv) = uv_frame(tri);
                let face_normal = geometric_normal(tri.pos[0], tri.pos[1], tri.pos[2]);
                for row in row_lo..=row_hi {
                    let v = 1.0 - (row as f32 + 0.5) / hf;
                    for col in col_lo..=col_hi {
                        let u = (col as f32 + 0.5) / wf;
                        let l0 = ((v1 - v2) * (u - u2) + (u2 - u1) * (v - v2)) / denom;
                        let l1 = ((v2 - v0) * (u - u2) + (u0 - u2) * (v - v2)) / denom;
                        let l2 = 1.0 - l0 - l1;
                        if l0 < -BARY_EPS || l1 < -BARY_EPS || l2 < -BARY_EPS {
                            continue;
                        }
                        let sum = (l0.max(0.0) + l1.max(0.0) + l2.max(0.0)).max(EPS);
                        let bary = [l0.max(0.0) / sum, l1.max(0.0) / sum, l2.max(0.0) / sum];
                        let p = [
                            bary[0] * tri.pos[0][0]
                                + bary[1] * tri.pos[1][0]
                                + bary[2] * tri.pos[2][0],
                            bary[0] * tri.pos[0][1]
                                + bary[1] * tri.pos[1][1]
                                + bary[2] * tri.pos[2][1],
                            bary[0] * tri.pos[0][2]
                                + bary[1] * tri.pos[1][2]
                                + bary[2] * tri.pos[2][2],
                        ];
                        let cur = cur_accel.query(p[0], p[1]);
                        let init = init_accel
                            .as_ref()
                            .and_then(|accel| accel.query(p[0], p[1]));
                        if cur.is_none() && init.is_none() {
                            continue;
                        }
                        let normal = match (&cur, params.normal_space) {
                            (Some(sample), SnowNormalSpace::World) => sample.normal,
                            (Some(sample), SnowNormalSpace::Tangent) => {
                                let mut target_normal = [0.0; 3];
                                for (&weight, normal) in bary.iter().zip(&tri.normal) {
                                    target_normal = add3(target_normal, scale3(*normal, weight));
                                }
                                let target_normal =
                                    normalize3(target_normal).unwrap_or(face_normal);
                                let (t, b, n) = tangent_basis(target_normal, dpdu, dpdv);
                                world_to_tangent(sample.normal, t, b, n)
                            }
                            (None, _) => [0.0, 0.0, 1.0],
                        };
                        let idx = row * width + col;
                        write_coverage(
                            &mut out,
                            idx,
                            cur.as_ref(),
                            init.as_ref(),
                            has_initial,
                            base_z,
                            normal,
                        );
                    }
                }
            }
        }
    }
    finalize_metrics(&mut out);
    if params.margin_px > 0 && out.covered_count > 0 {
        dilate_margin(&mut out, params.margin_px);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_quad(
        mesh: &mut SnowMesh,
        corners: [[f32; 3]; 4],
        normal: [f32; 3],
        surface: [f32; 4],
        stain: Option<[f32; 4]>,
        glaze: Option<f32>,
    ) {
        let base = mesh.positions.len() as u32;
        for corner in corners {
            mesh.positions.push(corner);
            mesh.normals.push(normal);
            mesh.surface.push(surface);
            if let Some(stain) = stain {
                mesh.stain.push(stain);
            }
            if let Some(glaze) = glaze {
                mesh.glaze.push(glaze);
            }
        }
        mesh.indices
            .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    fn flat_mesh(
        z: f32,
        surface: [f32; 4],
        stain: Option<[f32; 4]>,
        glaze: Option<f32>,
    ) -> SnowMesh {
        let mut mesh = SnowMesh::default();
        push_quad(
            &mut mesh,
            [
                [-1.0, -1.0, z],
                [1.0, -1.0, z],
                [1.0, 1.0, z],
                [-1.0, 1.0, z],
            ],
            [0.0, 0.0, 1.0],
            surface,
            stain,
            glaze,
        );
        mesh
    }

    fn region_params(
        width: u32,
        height: u32,
        normal_space: SnowNormalSpace,
        margin_px: u32,
    ) -> SnowBakeParams<'static> {
        SnowBakeParams {
            width,
            height,
            projection: SnowProjection::WorldRegion {
                min: [-1.0, -1.0, 0.0],
                max: [1.0, 1.0, 2.0],
            },
            normal_space,
            margin_px,
        }
    }

    fn target_triangles(normal: [[f32; 3]; 3]) -> Vec<UvTargetTri> {
        vec![
            UvTargetTri {
                pos: [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0]],
                normal,
                uv: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            },
            UvTargetTri {
                pos: [[-1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
                normal,
                uv: [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            },
        ]
    }

    fn approx(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn flat_snow_with_indented_boot_print() {
        let mut current = SnowMesh::default();
        push_quad(
            &mut current,
            [
                [-1.0, -1.0, 1.0],
                [-0.5, -1.0, 1.0],
                [-0.5, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ],
            [0.0, 0.0, 1.0],
            [0.1, 0.0, 0.0, 1.0],
            None,
            None,
        );
        push_quad(
            &mut current,
            [
                [0.5, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.5, 1.0, 1.0],
            ],
            [0.0, 0.0, 1.0],
            [0.1, 0.0, 0.0, 1.0],
            None,
            None,
        );
        push_quad(
            &mut current,
            [
                [-0.5, 0.5, 1.0],
                [0.5, 0.5, 1.0],
                [0.5, 1.0, 1.0],
                [-0.5, 1.0, 1.0],
            ],
            [0.0, 0.0, 1.0],
            [0.1, 0.0, 0.0, 1.0],
            None,
            None,
        );
        push_quad(
            &mut current,
            [
                [-0.5, -1.0, 1.0],
                [0.5, -1.0, 1.0],
                [0.5, -0.5, 1.0],
                [-0.5, -0.5, 1.0],
            ],
            [0.0, 0.0, 1.0],
            [0.1, 0.0, 0.0, 1.0],
            None,
            None,
        );
        push_quad(
            &mut current,
            [
                [-0.5, -0.5, 0.8],
                [0.5, -0.5, 0.8],
                [0.5, 0.5, 0.8],
                [-0.5, 0.5, 0.8],
            ],
            [0.0, 0.0, 1.0],
            [0.5, 0.0, 0.0, 1.0],
            None,
            None,
        );
        let initial = flat_mesh(1.0, [0.0; 4], None, None);
        let params = region_params(8, 8, SnowNormalSpace::World, 0);
        let baked = bake_maps(&current, Some(&initial), &params).unwrap();
        assert_eq!(baked.covered_count, 64);
        assert!(approx(baked.height_min, 0.8, 1e-4));
        assert!(approx(baked.height_max, 1.0, 1e-4));
        assert!(approx(baked.delta_max_abs, 0.2, 1e-4));
        let center = 4 * 8 + 4;
        assert!(approx(baked.height_m[center], 0.8, 1e-4));
        let delta = baked.delta[center];
        assert!(approx(delta[0], -0.2, 1e-4));
        assert!(approx(delta[1], 0.2, 1e-4));
        assert!(approx(delta[2], 0.0, 1e-6));
        assert!(approx(delta[3], 1.0, 1e-6));
        assert!(approx(baked.soak[center][2], 0.0, 1e-6));
        let corner = 0;
        assert!(approx(baked.height_m[corner], 1.0, 1e-4));
        assert!(approx(baked.delta[corner][0], 0.0, 1e-6));
        assert!(approx(baked.normal[center][0], 0.5, 1e-5));
        assert!(approx(baked.normal[center][1], 0.5, 1e-5));
        assert!(approx(baked.normal[center][2], 1.0, 1e-5));
    }

    #[test]
    fn stained_wet_glazed_and_melted_cavity() {
        let current = flat_mesh(
            0.7,
            [0.2, 0.5, 0.8, 0.9],
            Some([0.8, 0.2, 0.1, 0.6]),
            Some(0.4),
        );
        let initial = flat_mesh(1.0, [0.0; 4], None, None);
        let params = region_params(4, 4, SnowNormalSpace::World, 0);
        let baked = bake_maps(&current, Some(&initial), &params).unwrap();
        assert_eq!(baked.covered_count, 16);
        assert!(approx(baked.height_min, 0.7, 1e-4));
        assert!(approx(baked.height_max, 0.7, 1e-4));
        assert!(approx(baked.delta_max_abs, 0.3, 1e-4));
        assert!(approx(baked.melt_max, 0.3, 1e-4));
        let idx = 5;
        assert!(approx(baked.delta[idx][0], -0.3, 1e-4));
        assert!(approx(baked.delta[idx][1], 0.3, 1e-4));
        let stain = baked.stain[idx];
        assert!(approx(stain[0], 0.8, 1e-5));
        assert!(approx(stain[1], 0.2, 1e-5));
        assert!(approx(stain[2], 0.1, 1e-5));
        assert!(approx(stain[3], 0.6, 1e-5));
        let soak = baked.soak[idx];
        assert!(approx(soak[0], 0.6, 1e-5));
        assert!(approx(soak[1], 0.8, 1e-5));
        assert!(approx(soak[2], 0.3, 1e-4));
        assert!(approx(soak[3], 0.4, 1e-5));

        // Dry boot print stays in delta without showing fluid melt depth.
        let dry = flat_mesh(0.7, [0.2, 0.0, 0.0, 0.9], None, None);
        let baked = bake_maps(&dry, Some(&initial), &params).unwrap();
        assert!(approx(baked.delta[idx][0], -0.3, 1e-4));
        assert!(approx(baked.delta[idx][3], 1.0, 1e-6));
        assert!(approx(baked.soak[idx][2], 0.0, 1e-6));
        assert!(approx(baked.melt_max, 0.0, 1e-6));
    }

    #[test]
    fn fully_melted_cavity_is_initial_only() {
        let initial = flat_mesh(1.0, [0.0; 4], None, None);
        let current = SnowMesh::default();
        let params = region_params(4, 4, SnowNormalSpace::World, 0);
        let baked = bake_maps(&current, Some(&initial), &params).unwrap();
        assert_eq!(baked.covered_count, 16);
        let idx = 3;
        assert!(approx(baked.height_m[idx], 0.0, 1e-6));
        assert!(approx(baked.delta[idx][0], -1.0, 1e-4));
        assert!(approx(baked.delta[idx][1], 1.0, 1e-4));
        assert!(approx(baked.delta[idx][2], 0.0, 1e-6));
        assert!(approx(baked.delta[idx][3], 1.0, 1e-6));
        assert!(approx(baked.soak[idx][2], 1.0, 1e-4));
        assert!(approx(baked.melt_max, 1.0, 1e-4));
        assert!(approx(baked.normal[idx][2], 1.0, 1e-5));
    }

    #[test]
    fn without_initial_delta_is_zero_and_melt_uses_surface() {
        let current = flat_mesh(0.6, [0.0, 0.35, 0.2, 1.0], None, None);
        let params = region_params(4, 4, SnowNormalSpace::World, 0);
        let baked = bake_maps(&current, None, &params).unwrap();
        let idx = 0;
        assert!(approx(baked.delta[idx][0], 0.0, 1e-6));
        assert!(approx(baked.delta[idx][1], 0.0, 1e-6));
        assert!(approx(baked.delta[idx][2], 0.0, 1e-6));
        assert!(approx(baked.delta[idx][3], 1.0, 1e-6));
        assert!(approx(baked.soak[idx][2], 0.35, 1e-5));
        assert!(approx(baked.melt_max, 0.35, 1e-5));
    }

    #[test]
    fn world_region_matches_target_uv_projection() {
        let current = flat_mesh(0.5, [0.1, 0.0, 0.0, 1.0], None, None);
        let initial = flat_mesh(0.8, [0.0; 4], None, None);
        let world_params = SnowBakeParams {
            width: 8,
            height: 8,
            projection: SnowProjection::WorldRegion {
                min: [-1.0, -1.0, 0.0],
                max: [1.0, 1.0, 2.0],
            },
            normal_space: SnowNormalSpace::World,
            margin_px: 0,
        };
        let world = bake_maps(&current, Some(&initial), &world_params).unwrap();
        let triangles = target_triangles([[0.0, 0.0, 1.0]; 3]);
        let uv_params = SnowBakeParams {
            width: 8,
            height: 8,
            projection: SnowProjection::TargetUv {
                triangles: &triangles,
            },
            normal_space: SnowNormalSpace::World,
            margin_px: 0,
        };
        let uv = bake_maps(&current, Some(&initial), &uv_params).unwrap();
        assert_eq!(uv.covered_count, world.covered_count);
        assert_eq!(uv.covered_count, 64);
        for (idx, &uv_height) in uv.height_m.iter().enumerate() {
            assert!(approx(uv_height, world.height_m[idx], 1e-4));
            assert!(approx(uv.delta[idx][0], world.delta[idx][0], 1e-4));
            assert!(approx(uv.delta[idx][3], world.delta[idx][3], 1e-6));
            for (uv_channel, world_channel) in uv.normal[idx].iter().zip(&world.normal[idx]) {
                assert!(approx(*uv_channel, *world_channel, 1e-4));
            }
        }
    }

    #[test]
    fn tangent_normal_uses_target_uv_basis() {
        let mut current = SnowMesh::default();
        push_quad(
            &mut current,
            [
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ],
            [0.0, 0.0, 1.0],
            [0.0; 4],
            None,
            None,
        );
        let target_normal = normalize3([0.6, 0.0, 0.8]).unwrap();
        let triangles = target_triangles([target_normal; 3]);
        let idx = 4 * 8 + 4;
        let tangent = bake_maps(
            &current,
            None,
            &SnowBakeParams {
                width: 8,
                height: 8,
                projection: SnowProjection::TargetUv {
                    triangles: &triangles,
                },
                normal_space: SnowNormalSpace::Tangent,
                margin_px: 0,
            },
        )
        .unwrap();
        assert!(approx(tangent.normal[idx][0], 0.2, 1e-4));
        assert!(approx(tangent.normal[idx][1], 0.5, 1e-4));
        assert!(approx(tangent.normal[idx][2], 0.9, 1e-4));
        let world = bake_maps(
            &current,
            None,
            &SnowBakeParams {
                width: 8,
                height: 8,
                projection: SnowProjection::TargetUv {
                    triangles: &triangles,
                },
                normal_space: SnowNormalSpace::World,
                margin_px: 0,
            },
        )
        .unwrap();
        assert!(approx(world.normal[idx][0], 0.5, 1e-4));
        assert!(approx(world.normal[idx][1], 0.5, 1e-4));
        assert!(approx(world.normal[idx][2], 1.0, 1e-4));
    }

    #[test]
    fn margin_dilates_8_neighbors_without_touching_coverage() {
        let mut current = SnowMesh::default();
        push_quad(
            &mut current,
            [
                [-0.2, -0.2, 0.7],
                [0.2, -0.2, 0.7],
                [0.2, 0.2, 0.7],
                [-0.2, 0.2, 0.7],
            ],
            [0.0, 0.0, 1.0],
            [0.0, 0.2, 0.3, 1.0],
            Some([0.4, 0.5, 0.6, 0.7]),
            Some(0.25),
        );
        let mut initial = SnowMesh::default();
        push_quad(
            &mut initial,
            [
                [-0.2, -0.2, 1.0],
                [0.2, -0.2, 1.0],
                [0.2, 0.2, 1.0],
                [-0.2, 0.2, 1.0],
            ],
            [0.0, 0.0, 1.0],
            [0.0; 4],
            None,
            None,
        );
        let params = SnowBakeParams {
            width: 9,
            height: 9,
            projection: SnowProjection::WorldRegion {
                min: [-1.0, -1.0, 0.0],
                max: [1.0, 1.0, 2.0],
            },
            normal_space: SnowNormalSpace::World,
            margin_px: 2,
        };
        let baked = bake_maps(&current, Some(&initial), &params).unwrap();
        let center = 4 * 9 + 4;
        assert_eq!(baked.covered_count, 1);
        assert!(baked.covered[center]);
        assert!(baked.filled[center]);
        assert!(approx(baked.height_m[center], 0.7, 1e-5));
        let near = 4 * 9 + 5;
        let diagonal = 5 * 9 + 5;
        for idx in [near, diagonal] {
            assert!(!baked.covered[idx]);
            assert!(baked.filled[idx]);
            assert!(approx(baked.height_m[idx], 0.7, 1e-5));
            assert!(approx(baked.delta[idx][0], -0.3, 1e-4));
            assert!(approx(baked.delta[idx][1], 0.3, 1e-4));
            assert!(approx(baked.delta[idx][3], 0.0, 1e-6));
            assert!(approx(baked.stain[idx][0], 0.4, 1e-5));
            assert!(approx(baked.soak[idx][2], 0.3, 1e-4));
            assert!(approx(baked.normal[idx][2], 1.0, 1e-5));
        }
        let beyond = 4 * 9 + 7;
        assert!(!baked.filled[beyond]);
        assert_eq!(baked.height_m[beyond], 0.0);
        assert_eq!(baked.delta[beyond], [0.0; 4]);
        assert_eq!(baked.stain[beyond], [0.0; 4]);
        assert_eq!(baked.soak[beyond], [0.0; 4]);
    }

    #[test]
    fn empty_mesh_produces_empty_maps() {
        let params = region_params(4, 4, SnowNormalSpace::World, 3);
        let baked = bake_maps(&SnowMesh::default(), None, &params).unwrap();
        assert_eq!(baked.covered_count, 0);
        assert_eq!(baked.height_min, 0.0);
        assert_eq!(baked.height_max, 0.0);
        assert_eq!(baked.delta_max_abs, 0.0);
        assert_eq!(baked.melt_max, 0.0);
        assert!(baked.covered.iter().all(|hit| !hit));
        assert_eq!(baked.height_m, vec![0.0; 16]);
        assert_eq!(baked.delta, vec![[0.0; 4]; 16]);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        let mesh = flat_mesh(0.0, [0.0; 4], None, None);
        let zero_width = SnowBakeParams {
            width: 0,
            height: 4,
            projection: SnowProjection::WorldRegion {
                min: [-1.0, -1.0, 0.0],
                max: [1.0, 1.0, 1.0],
            },
            normal_space: SnowNormalSpace::World,
            margin_px: 0,
        };
        assert!(matches!(
            bake_maps(&mesh, None, &zero_width),
            Err(SnowError::InvalidConfig(_))
        ));
        let inverted = SnowBakeParams {
            width: 4,
            height: 4,
            projection: SnowProjection::WorldRegion {
                min: [1.0, -1.0, 0.0],
                max: [1.0, 1.0, 1.0],
            },
            normal_space: SnowNormalSpace::World,
            margin_px: 0,
        };
        assert!(matches!(
            bake_maps(&mesh, None, &inverted),
            Err(SnowError::InvalidConfig(_))
        ));
        let nonfinite = SnowBakeParams {
            width: 4,
            height: 4,
            projection: SnowProjection::WorldRegion {
                min: [f32::NAN, -1.0, 0.0],
                max: [1.0, 1.0, 1.0],
            },
            normal_space: SnowNormalSpace::World,
            margin_px: 0,
        };
        assert!(matches!(
            bake_maps(&mesh, None, &nonfinite),
            Err(SnowError::InvalidConfig(_))
        ));
        let mut bad_index = mesh.clone();
        bad_index.indices[0] = 99;
        assert!(matches!(
            bake_maps(
                &bad_index,
                None,
                &region_params(4, 4, SnowNormalSpace::World, 0)
            ),
            Err(SnowError::InvalidGeometry(_))
        ));
        let mut bad_normals = mesh.clone();
        bad_normals.normals.pop();
        assert!(matches!(
            bake_maps(
                &bad_normals,
                None,
                &region_params(4, 4, SnowNormalSpace::World, 0)
            ),
            Err(SnowError::InvalidGeometry(_))
        ));
        let empty_target = SnowBakeParams {
            width: 4,
            height: 4,
            projection: SnowProjection::TargetUv { triangles: &[] },
            normal_space: SnowNormalSpace::World,
            margin_px: 0,
        };
        assert!(matches!(
            bake_maps(&mesh, None, &empty_target),
            Err(SnowError::InvalidConfig(_))
        ));
        let bad_target = vec![UvTargetTri {
            pos: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normal: [[0.0; 3]; 3],
            uv: [[0.0, 0.0], [1.0, 0.0], [f32::INFINITY, 1.0]],
        }];
        let bad_target_params = SnowBakeParams {
            width: 4,
            height: 4,
            projection: SnowProjection::TargetUv {
                triangles: &bad_target,
            },
            normal_space: SnowNormalSpace::World,
            margin_px: 0,
        };
        assert!(matches!(
            bake_maps(&mesh, None, &bad_target_params),
            Err(SnowError::InvalidConfig(_))
        ));
    }
}
