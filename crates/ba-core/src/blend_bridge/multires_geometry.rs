//! Multires modifier evaluation: real Catmull-Clark subdivision of the
//! authored cage followed by real `CD_MDISPS` tangent-space displacement
//! grids from the saved file.
//!
//! This module is included as a child module of `eval.rs` so it can reuse the
//! existing subdivision planner, limit projection and Blender vertex-order
//! restoration. It adds only the multires displacement layer on top.

use super::subdivision::{self, LimitTangents};
use super::{Step, evaluate};
use anyhow::Context;
use ba_data_abi::blend::multires::{DisplacementGrids, MultiresSettings};
use ba_data_abi::blend::{Blend, Value, mesh::Mesh, scene::ModifierSummary};
use ba_geonodes_gpu::{Modifier, Subsurf};
use glam::Vec3;
use std::collections::HashMap;

/// Decoded multires stage: settings from the modifier and, when present, the
/// real per-corner displacement grids from the source mesh.
#[derive(Debug, Clone)]
pub struct Multires {
    pub settings: MultiresSettings,
    pub grids: Option<DisplacementGrids>,
}

impl Multires {
    /// Decode a `MULTIRES` modifier summary. Returns `Ok(None)` for other
    /// modifier kinds. A missing `CD_MDISPS` layer is valid and preserves
    /// pure subdivision behavior.
    pub fn decode(
        file: &Blend<'_>,
        mesh: &Mesh,
        m: &ModifierSummary,
    ) -> anyhow::Result<Option<Self>> {
        if m.kind != "MULTIRES" {
            return Ok(None);
        }
        let v: Value<'_> = file.get(m.old).context("missing multires modifier")?;
        let settings = MultiresSettings::read(v).context("invalid multires modifier")?;
        anyhow::ensure!(
            settings.boundary_smooth == 0,
            "unsupported multires boundary smoothing"
        );
        // Bit 4 (eMultiresModifierFlag_UseSculptBaseMesh) only affects
        // interactive sculpt mode, not object/render evaluation.
        let flags = settings.flags;
        anyhow::ensure!(
            flags & (1 << 3) == 0,
            "unsupported multires custom normal flag"
        );
        let render = file.evaluation() == ba_data_abi::blend::scene::InstanceMode::Render;
        let grids = if settings.active_level(render) == 0 {
            None
        } else {
            file.multires_displacements(mesh)?
        };
        Ok(Some(Self { settings, grids }))
    }

    /// Active evaluation level for render or viewport.
    #[must_use]
    pub fn level(&self, render: bool) -> u32 {
        self.settings.active_level(render)
    }

    /// Evaluate at the modifier's render/viewport level.
    pub fn evaluate(
        &self,
        source: &Mesh,
        render: bool,
        remaining: &mut usize,
    ) -> anyhow::Result<Mesh> {
        self.evaluate_level(source, self.level(render), remaining)
    }

    /// Evaluate at an explicit level, clamped to `total_level` for
    /// displacement sampling. Level 0 returns the authored cage unchanged,
    /// matching Blender's `resolution < 3` multires fast path.
    pub fn evaluate_level(
        &self,
        source: &Mesh,
        level: u32,
        remaining: &mut usize,
    ) -> anyhow::Result<Mesh> {
        if level == 0 {
            super::charge(
                remaining,
                source.positions.len().max(source.corner_verts.len()),
            )?;
            return Ok(source.clone());
        }
        anyhow::ensure!(!source.corner_verts.is_empty(), "empty multires cage");
        let quality = self.settings.quality.clamp(1, 10);
        let steps = [Step::SubdivisionUv(
            Modifier::Subsurf(Subsurf {
                levels: level,
                simple: self.settings.simple,
            }),
            quality,
            self.settings.uv_smooth.clamp(0, 5) as u8,
            Vec::new(),
        )];
        subdivision::begin_limit_tangents();
        let evaluated = evaluate(source, &steps, remaining);
        let tangents = subdivision::take_limit_tangents();
        let mut output = evaluated?;
        if let Some(grids) = &self.grids
            && grids.grids.iter().any(Option::is_some)
        {
            apply_displacements(
                source,
                &mut output,
                grids,
                self.settings.total_level,
                level,
                tangents.as_ref(),
            )?;
        }
        subdivision::restore_loop_order(source, level, &mut output);
        if level == 1 {
            rebuild_level_one_edges(source, &mut output);
        }
        Ok(output)
    }
}

// Each source loop owns a contiguous block of final quads. Their base-4
// ordinals encode the rotated child at each level (as in restore_level_order).
// Reading the final corner indices avoids a second coarse-edge permutation.
fn center_weight(index: usize, arity: usize) -> f32 {
    if arity <= 1 {
        1.0
    } else if index <= 1 {
        0.5f32.powi((arity - 1) as i32)
    } else {
        0.5f32.powi((arity - index) as i32)
    }
}

fn apply_displacements(
    source: &Mesh,
    output: &mut Mesh,
    grids: &DisplacementGrids,
    total: u32,
    level: u32,
    tangents: Option<&LimitTangents>,
) -> anyhow::Result<()> {
    let corners = source.corner_verts.len();
    anyhow::ensure!(
        grids.len() == corners
            && total >= level
            && Some(grids.grid_size) == DisplacementGrids::side_for_level(total),
        "multires grid layout mismatch"
    );
    let mut corner_index = vec![0u32; corners];
    let mut face_arity = vec![0u32; corners];
    for fi in 0..source.face_count() {
        let face = source
            .face_verts(fi)
            .context("missing multires source face")?;
        let start = source.face_offsets[fi] as usize;
        let n = face.len();
        anyhow::ensure!(start + n <= corners, "multires corner layout mismatch");
        for c in 0..n {
            corner_index[start + c] = c as u32;
            face_arity[start + c] = n as u32;
        }
    }
    let last = 1usize << (level - 1);
    let step = 1usize << (total - level);
    let n = last + 1;
    let (quads, tail) = output.corner_verts.as_chunks::<4>();
    anyhow::ensure!(
        tail.is_empty() && quads.len() == corners * last * last,
        "multires subdivision layout mismatch"
    );
    let mut indices = vec![0; n * n];
    // Tangential and analytic-frame offsets, then the normals and heights
    // of charts without limit tangents, then the weight.
    let mut sums = vec![(Vec3::ZERO, Vec3::ZERO, 0f32, 0f32); output.positions.len()];
    let offset = |c: usize| (usize::from(c == 1 || c == 2), usize::from(c >= 2));
    for (corner, block) in quads.chunks_exact(last * last).enumerate() {
        for (ordinal, quad) in block.iter().enumerate() {
            let (mut start, mut u, mut v) = (0, 0, 0);
            for depth in (0..level - 1).rev() {
                start = (start + ((ordinal >> (2 * depth)) & 3)) & 3;
                let (du, dv) = offset(start);
                u = 2 * u + du;
                v = 2 * v + dv;
            }
            for (k, &id) in quad.iter().enumerate() {
                let (du, dv) = offset((start + k) & 3);
                // Grid (0,0) is the face center; X points toward the
                // outgoing edge, Y toward the preceding edge.
                indices[(last - u - du) * n + last - v - dv] = id as usize;
            }
        }
        let point = |x: usize, y: usize| Vec3::from(output.positions[indices[y * n + x]]);
        for y in 0..n {
            for x in 0..n {
                let id = indices[y * n + x];
                let [a, b, c] = grids.sample(corner, x * step, y * step);
                let old_dx = point((x + 1).min(last), y) - point(x.saturating_sub(1), y);
                let old_dy = point(x, (y + 1).min(last)) - point(x, y.saturating_sub(1));
                let vertex = id as u32;
                let limit_x = tangents.and_then(|t| {
                    if x + 1 < n {
                        t.lookup(vertex, indices[y * n + x + 1] as u32)
                    } else if x > 0 {
                        t.lookup(vertex, indices[y * n + x - 1] as u32).map(|v| -v)
                    } else {
                        None
                    }
                });
                let limit_y = tangents.and_then(|t| {
                    if y + 1 < n {
                        t.lookup(vertex, indices[(y + 1) * n + x] as u32)
                    } else if y > 0 {
                        t.lookup(vertex, indices[(y - 1) * n + x] as u32)
                            .map(|v| -v)
                    } else {
                        None
                    }
                });
                let analytic = limit_x.is_some() && limit_y.is_some();
                let dx = limit_x.unwrap_or(old_dx).normalize_or_zero();
                let dy = limit_y.unwrap_or(old_dy).normalize_or_zero();
                let normal = dy.cross(dx).normalize_or_zero();
                let weight = if x == 0 && y == 0 {
                    center_weight(
                        corner_index.get(corner).copied().unwrap_or(0) as usize,
                        face_arity.get(corner).copied().unwrap_or(4) as usize,
                    )
                } else {
                    1.0
                };
                let slot = &mut sums[id];
                slot.0 += (dx * a + dy * b) * weight;
                if analytic {
                    // Every chart at this vertex shares the limit plane.
                    slot.0 += normal * c * weight;
                } else {
                    // One-sided chords tilt per chart: an open boundary,
                    // a pinned junction or a very large fan. Average the
                    // frame normals before applying the height.
                    slot.1 += normal * weight;
                    slot.2 += c * weight;
                }
                slot.3 += weight;
            }
        }
    }
    for (p, (sum, normals, height, weight)) in output.positions.iter_mut().zip(sums) {
        if weight == 0.0 {
            continue;
        }
        let q = Vec3::from(*p) + (sum + normals.normalize_or_zero() * height) / weight;
        anyhow::ensure!(q.is_finite(), "non-finite multires position");
        *p = q.to_array();
    }
    Ok(())
}

// Blender's subdiv_to_mesh edge order: first the source edge chains in
// authored edge order, then per source face the center-to-edge links in
// corner order. Keep this topology available to a following modifier
// because restore_level_order depends on the authored edge order.
fn rebuild_level_one_edges(source: &Mesh, output: &mut Mesh) {
    let v = source.positions.len();
    let e = source.edges.len();
    let f = source.face_count();
    if output.positions.len() != v + e + f
        || output.face_offsets.len() != source.corner_verts.len() + 1
    {
        return;
    }
    let mut source_edges = HashMap::with_capacity(e);
    for (ei, &[a, b]) in source.edges.iter().enumerate() {
        if a < 0 || b < 0 {
            return;
        }
        source_edges.insert((a.min(b), a.max(b)), ei);
    }
    let mut edges = Vec::with_capacity(e * 2 + source.corner_verts.len());
    for (ei, &[a, b]) in source.edges.iter().enumerate() {
        let mid = (v + ei) as i32;
        edges.push([a, mid]);
        edges.push([mid, b]);
    }
    for fi in 0..f {
        let Some(face) = source.face_verts(fi) else {
            return;
        };
        let center = (v + e + fi) as i32;
        for c in 0..face.len() {
            let a = face[c];
            let b = face[(c + 1) % face.len()];
            let Some(&ei) = source_edges.get(&(a.min(b), a.max(b))) else {
                return;
            };
            edges.push([(v + ei) as i32, center]);
        }
    }
    let mut edge_ids = HashMap::with_capacity(edges.len());
    for (ei, &[a, b]) in edges.iter().enumerate() {
        if edge_ids.insert((a.min(b), a.max(b)), ei as i32).is_some() {
            return;
        }
    }
    let (quads, tail) = output.corner_verts.as_chunks::<4>();
    if !tail.is_empty() || quads.len() + 1 != output.face_offsets.len() {
        return;
    }
    let mut corner_edges = Vec::with_capacity(output.corner_verts.len());
    for quad in quads {
        for k in 0..4 {
            let a = quad[k];
            let b = quad[(k + 1) % 4];
            let Some(&ei) = edge_ids.get(&(a.min(b), a.max(b))) else {
                return;
            };
            corner_edges.push(ei);
        }
    }
    // Both halves of an authored sharp edge stay sharp. The links to a
    // face center are new and smooth.
    if source.sharp_edge.contains(&true) {
        let mut sharp = vec![false; edges.len()];
        for (ei, &flag) in source.sharp_edge.iter().enumerate().take(e) {
            sharp[2 * ei] = flag;
            sharp[2 * ei + 1] = flag;
        }
        output.sharp_edge = sharp;
    }
    output.edges = edges;
    output.corner_edges = corner_edges;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad_mesh() -> Mesh {
        Mesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            edges: vec![[0, 1], [1, 2], [2, 3], [3, 0]],
            corner_verts: vec![0, 1, 2, 3],
            corner_edges: vec![0, 1, 2, 3],
            face_offsets: vec![0, 4],
            material_indices: vec![0],
            sharp_face: vec![false],
            ..Mesh::default()
        }
    }

    fn settings(level: u32, total: u32) -> MultiresSettings {
        MultiresSettings {
            level,
            sculpt_level: level,
            render_level: level,
            total_level: total,
            quality: 4,
            flags: 1 | (1 << 2),
            boundary_smooth: 0,
            uv_smooth: 0,
            simple: false,
        }
    }

    #[test]
    fn subdivides_and_applies_constant_normal_displacement() {
        let source = quad_mesh();
        let grids = DisplacementGrids {
            grid_size: 2,
            grids: (0..4).map(|_| Some(vec![[0., 0., 1.]; 4])).collect(),
        };
        let stage = Multires {
            settings: settings(1, 1),
            grids: Some(grids),
        };
        let mut budget = 10_000;
        let out = stage.evaluate(&source, true, &mut budget).unwrap();
        assert_eq!(out.positions.len(), 9);
        assert_eq!(out.face_count(), 4);
        for p in out.positions {
            assert!((p[2] - 1.0).abs() < 1e-5, "p={p:?}");
        }
    }

    #[test]
    fn missing_grids_match_pure_catmull_clark_subdivision() {
        let source = quad_mesh();
        let stage = Multires {
            settings: settings(1, 1),
            grids: None,
        };
        let mut budget = 10_000;
        let out = stage.evaluate(&source, true, &mut budget).unwrap();
        assert_eq!(out.positions.len(), 9);
        assert_eq!(out.face_count(), 4);
        assert!(
            out.positions
                .iter()
                .any(|p| (p[0] - 0.5).abs() < 1e-5 && (p[1] - 0.5).abs() < 1e-5)
        );
        assert!(out.positions.iter().all(|p| p[2].abs() < 1e-6));
    }

    #[test]
    fn level_zero_returns_authored_cage() {
        let source = quad_mesh();
        let stage = Multires {
            settings: settings(0, 1),
            grids: None,
        };
        let mut budget = 10_000;
        let out = stage.evaluate(&source, true, &mut budget).unwrap();
        assert_eq!(out.positions, source.positions);
        assert_eq!(out.corner_verts, source.corner_verts);
    }
}
