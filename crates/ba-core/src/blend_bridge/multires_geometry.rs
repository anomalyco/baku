//! Multires modifier evaluation: real Catmull-Clark subdivision of the
//! authored cage followed by real `CD_MDISPS` tangent-space displacement
//! grids from the saved file.
//!
//! This module is included as a child module of `eval.rs` so it can reuse the
//! existing subdivision planner, limit projection and Blender vertex-order
//! restoration. It adds only the multires displacement layer on top.

use super::{Step, evaluate};
use anyhow::Context;
use ba_blend::multires::{DisplacementGrids, MultiresSettings};
use ba_blend::{Blend, Value, mesh::Mesh, scene::ModifierSummary};
use ba_geonodes_gpu::{Modifier, Subsurf};
use glam::Vec3;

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
            !settings.simple,
            "unsupported simple-subdivision multires modifier"
        );
        anyhow::ensure!(
            settings.boundary_smooth == 0,
            "unsupported multires boundary smoothing"
        );
        let flags = settings.flags;
        anyhow::ensure!(
            flags & ((1 << 3) | (1 << 4)) == 0,
            "unsupported multires custom normal or sculpt-base flag"
        );
        let render = file.evaluation() == ba_blend::scene::InstanceMode::Render;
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
        anyhow::ensure!(level <= 6, "multires level limit");
        if level == 0 {
            super::charge(
                remaining,
                source.positions.len().max(source.corner_verts.len()),
            )?;
            return Ok(source.clone());
        }
        anyhow::ensure!(!source.corner_verts.is_empty(), "empty multires cage");
        let quality = self.settings.quality.clamp(1, 10);
        let steps = [Step::Subdivision(
            Modifier::Subsurf(Subsurf {
                levels: level,
                simple: false,
            }),
            quality,
        )];
        let mut output = evaluate(source, &steps, remaining)?;
        if let Some(grids) = &self.grids
            && grids.grids.iter().any(Option::is_some)
        {
            apply_displacements(source, &mut output, grids, self.settings.total_level, level)?;
        }
        Ok(output)
    }
}

// Each source loop owns a contiguous block of final quads. Their base-4
// ordinals encode the rotated child at each level (as in restore_level_order).
// Reading the final corner indices avoids a second coarse-edge permutation.
fn apply_displacements(
    source: &Mesh,
    output: &mut Mesh,
    grids: &DisplacementGrids,
    total: u32,
    level: u32,
) -> anyhow::Result<()> {
    let corners = source.corner_verts.len();
    anyhow::ensure!(
        grids.len() == corners
            && total >= level
            && Some(grids.grid_size) == DisplacementGrids::side_for_level(total),
        "multires grid layout mismatch"
    );
    let last = 1usize << (level - 1);
    let step = 1usize << (total - level);
    let n = last + 1;
    let (quads, tail) = output.corner_verts.as_chunks::<4>();
    anyhow::ensure!(
        tail.is_empty() && quads.len() == corners * last * last,
        "multires subdivision layout mismatch"
    );
    let mut indices = vec![0; n * n];
    // Adjacent charts sample the same smooth limit normal. Accumulate
    // their frame normals before normalizing to avoid attenuating normal
    // displacement on low-resolution shared vertices.
    let mut sums = vec![(Vec3::ZERO, Vec3::ZERO, 0f32, 0u32); output.positions.len()];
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
                let [a, b, c] = grids.sample(corner, x * step, y * step);
                let dx = (point((x + 1).min(last), y) - point(x.saturating_sub(1), y))
                    .normalize_or_zero();
                let dy = (point(x, (y + 1).min(last)) - point(x, y.saturating_sub(1)))
                    .normalize_or_zero();
                let normal = dy.cross(dx).normalize_or_zero();
                let (sum, normals, height, count) = &mut sums[indices[y * n + x]];
                *sum += dx * a + dy * b;
                *normals += normal;
                *height += c;
                *count += 1;
            }
        }
    }
    for (p, (sum, normals, height, count)) in output.positions.iter_mut().zip(sums) {
        if count == 0 {
            continue;
        }
        let q = Vec3::from(*p) + (sum + normals.normalize_or_zero() * height) / count as f32;
        anyhow::ensure!(q.is_finite(), "non-finite multires position");
        *p = q.to_array();
    }
    Ok(())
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
