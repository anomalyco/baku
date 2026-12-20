//! Blender Multires (`CD_MDISPS`) displacement grids and modifier settings.
//!
//! MDisps stores one tangent-space displacement grid per mesh corner (or, in
//! older files, one combined grid per face that is split into corner grids).
//! Each grid is `grid_size * grid_size` float3 values, row-major with the
//! side `(1 << (level - 1)) + 1`. The data lives in legacy `CustomData`
//! (`corner_data` in 5.x, `ldata` in 2.7-4.x, or `fdata` in very old
//! files), not in the named attribute storage.

use crate::mesh::Mesh;
use crate::{Blend, Error, Result, Value};

const CD_MDISPS: i32 = 19;

/// Decoded `MultiresModifierData` fields needed for evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiresSettings {
    /// Viewport display level.
    pub level: u32,
    /// Sculpt level.
    pub sculpt_level: u32,
    /// Render level.
    pub render_level: u32,
    /// Highest stored displacement level.
    pub total_level: u32,
    /// Adaptive subdivision isolation quality.
    pub quality: u32,
    /// `MultiresModifierFlag` bits.
    pub flags: u32,
    /// Boundary smoothing mode (`SUBSURF_BOUNDARY_SMOOTH_ALL` is 0).
    pub boundary_smooth: i32,
    /// UV smoothing mode.
    pub uv_smooth: i32,
    /// Deprecated simple-subdivision flag.
    pub simple: bool,
}

impl MultiresSettings {
    /// Decode a `MultiresModifierData` block. Returns `None` for any other
    /// DNA type so callers can dispatch on the value.
    #[must_use]
    pub fn read(v: Value<'_>) -> Option<Self> {
        if v.ty() != "MultiresModifierData" {
            return None;
        }
        let level = v.int("lvl").clamp(0, 255) as u32;
        let sculpt_level = v.int("sculptlvl").clamp(0, 255) as u32;
        let render_level = v.int("renderlvl").clamp(0, 255) as u32;
        let total_level = v.int("totlvl").clamp(0, 255) as u32;
        let quality = if v.field("quality").is_some() {
            v.int("quality").clamp(1, 10) as u32
        } else {
            // Pre-OpenSubdiv files have no quality field. Match Blender's
            // missing-quality fallback used by the Subsurf decoder.
            render_level.clamp(1, 3)
        };
        let flags = v.int("flags").clamp(0, u32::MAX as i64) as u32;
        Some(Self {
            level,
            sculpt_level,
            render_level,
            total_level,
            quality,
            flags,
            boundary_smooth: v.int("boundary_smooth") as i32,
            uv_smooth: v.int("uv_smooth") as i32,
            simple: v.int("simple") != 0,
        })
    }

    /// Level used for render or viewport evaluation, clamped to the stored
    /// total level.
    #[must_use]
    pub fn active_level(&self, render: bool) -> u32 {
        let level = if render {
            self.render_level
        } else {
            self.level
        };
        level.min(self.total_level)
    }

    #[must_use]
    pub fn use_creases(&self) -> bool {
        self.flags & (1 << 2) != 0
    }

    #[must_use]
    pub fn control_edges(&self) -> bool {
        self.flags & 1 != 0
    }
}

/// Real `CD_MDISPS` displacement data extracted from a mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct DisplacementGrids {
    /// Side length of the stored grids (`sqrt(totdisp)`), zero if every grid
    /// is missing/null.
    pub grid_size: usize,
    /// One entry per source mesh corner (or face-split corner). Each nonempty
    /// grid has `grid_size * grid_size` tangent-space float3 values stored
    /// row-major at `y * grid_size + x`.
    pub grids: Vec<Option<Vec<[f32; 3]>>>,
}

impl DisplacementGrids {
    /// Grid side length for a multires level (1 => 2, 2 => 3, 3 => 5, 4 => 9).
    #[must_use]
    pub fn side_for_level(level: u32) -> Option<usize> {
        if !(1..=13).contains(&level) {
            return None;
        }
        Some((1usize << (level - 1)) + 1)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.grids.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.grids.is_empty()
    }

    /// Sample one tangent-space vector. Missing grids and out-of-range
    /// corners return zero, matching Blender's null `disps` handling.
    #[must_use]
    pub fn sample(&self, corner: usize, x: usize, y: usize) -> [f32; 3] {
        let Some(Some(grid)) = self.grids.get(corner) else {
            return [0.; 3];
        };
        if self.grid_size == 0 || x >= self.grid_size || y >= self.grid_size {
            return [0.; 3];
        }
        y.checked_mul(self.grid_size)
            .and_then(|i| i.checked_add(x))
            .and_then(|i| grid.get(i))
            .copied()
            .unwrap_or([0.; 3])
    }
}

fn grid_side(count: usize) -> Result<usize> {
    let side = count.isqrt();
    if side < 2 || !(side - 1).is_power_of_two() || side * side != count {
        return Err(Error::Invalid("invalid multires grid size"));
    }
    Ok(side)
}

impl Blend<'_> {
    /// Decode owner-scoped corner grids, including the old packed
    /// per-face form. Charge decoded samples even when pointers alias.
    pub fn multires_displacements(&self, mesh: &Mesh) -> Result<Option<DisplacementGrids>> {
        let id = self
            .get(mesh.old)
            .filter(|v| v.ty() == "Mesh")
            .ok_or(Error::Invalid("missing multires mesh ID"))?;
        let find = |field: &str| id.array(field).find(|v| v.int("type") == CD_MDISPS as i64);
        let (layer, per_face) =
            if let Some(layer) = find("corner_data.layers").or_else(|| find("ldata.layers")) {
                (layer, false)
            } else if let Some(layer) = find("fdata.layers") {
                (layer, true)
            } else {
                return Ok(None);
            };
        let corners = mesh.corner_verts.len();
        if corners > 2_000_000 {
            return Err(Error::Invalid("multires corner limit"));
        }
        let entries = if per_face { mesh.face_count() } else { corners };
        let mut remaining = 8_000_000usize;
        let mut grids = Vec::with_capacity(corners);
        let mut grid_size = 0;
        let endian = self.header().endian;
        let mut records = layer.array("data");
        for index in 0..entries {
            let record = records
                .next()
                .filter(|v| v.ty() == "MDisps")
                .ok_or(Error::Invalid("missing MDisps record"))?;
            let copies = if per_face {
                mesh.face_verts(index)
                    .ok_or(Error::Invalid("missing multires face"))?
                    .len()
            } else {
                1
            };
            if copies == 0 || grids.len() + copies > corners {
                return Err(Error::Invalid("invalid multires face size"));
            }
            let count = usize::try_from(record.int("totdisp"))
                .map_err(|_| Error::Invalid("negative multires grid size"))?;
            if count == 0 || record.ptr("disps") == 0 {
                grids.extend(std::iter::repeat_n(None, copies));
                continue;
            }
            remaining = remaining
                .checked_sub(count)
                .ok_or(Error::Invalid("multires sample limit"))?;
            if !count.is_multiple_of(copies) {
                return Err(Error::Invalid("multires grid count mismatch"));
            }
            let side = grid_side(count / copies)?;
            if grid_size != 0 && grid_size != side {
                return Err(Error::Invalid("inconsistent multires grid sizes"));
            }
            grid_size = side;
            let data = record
                .data("disps")
                .and_then(|v| v.get(..count * 12))
                .ok_or(Error::Invalid("truncated multires displacement grid"))?;
            for chunk in data.chunks_exact(12 * side * side) {
                let mut grid = Vec::with_capacity(side * side);
                for bytes in chunk.as_chunks::<12>().0 {
                    let p = std::array::from_fn(|i| {
                        endian.f32(bytes[i * 4..i * 4 + 4].try_into().unwrap())
                    });
                    if !p.iter().all(|x| x.is_finite()) {
                        return Err(Error::Invalid("non-finite multires displacement"));
                    }
                    grid.push(p);
                }
                grids.push(Some(grid));
            }
        }
        if grids.len() != corners || records.next().is_some() {
            return Err(Error::Invalid("multires layer length mismatch"));
        }
        Ok(Some(DisplacementGrids { grid_size, grids }))
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_side_matches_blender_totdisp_table() {
        assert_eq!(DisplacementGrids::side_for_level(0), None);
        assert_eq!(DisplacementGrids::side_for_level(1), Some(2));
        assert_eq!(DisplacementGrids::side_for_level(2), Some(3));
        assert_eq!(DisplacementGrids::side_for_level(3), Some(5));
        assert_eq!(DisplacementGrids::side_for_level(4), Some(9));
        assert_eq!(DisplacementGrids::side_for_level(13), Some(4097));
        assert_eq!(DisplacementGrids::side_for_level(14), None);
        assert_eq!(grid_side(81).unwrap(), 9);
        assert!(grid_side(8).is_err());
    }

    #[test]
    fn sample_returns_zero_for_missing_grids() {
        let grids = DisplacementGrids {
            grid_size: 2,
            grids: vec![
                None,
                Some(vec![[0., 0., 0.], [1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]),
            ],
        };
        assert_eq!(grids.sample(0, 1, 1), [0.; 3]);
        assert_eq!(grids.sample(1, 1, 0), [1., 2., 3.]);
        assert_eq!(grids.sample(1, 0, 1), [4., 5., 6.]);
        assert_eq!(grids.sample(1, 1, 1), [7., 8., 9.]);
        assert_eq!(grids.sample(1, 2, 0), [0.; 3]);
        assert_eq!(grids.len(), 2);
    }
}
