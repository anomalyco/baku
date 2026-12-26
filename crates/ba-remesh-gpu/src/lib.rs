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
    fn validate_structure(&self) -> Result<()> {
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
        }
        Ok(())
    }

    fn is_non_degenerate(&self, tri: [u32; 3]) -> bool {
        let [a, b, c] = tri.map(|i| glam::DVec3::from(self.positions[i as usize].map(f64::from)));
        (b - a).cross(c - a).length_squared() > 0.
    }

    pub fn validate(&self) -> Result<()> {
        self.validate_structure()?;
        for &tri in &self.triangles {
            ensure!(self.is_non_degenerate(tri), "degenerate triangle");
        }
        Ok(())
    }

    /// Validate structure and repair zero-area degenerate triangles
    /// topologically without punching cracks into closed manifold meshes:
    /// 1. Weld coincident vertices (collapsing zero-length edges) and cancel
    ///    exact opposite-winding duplicate fins.
    /// 2. Flip collinear cap triangles across their longest edge against their
    ///    adjacent opposite-half-edge neighbor (interpolating corner UVs along
    ///    the split edge and preserving the neighbor's material). Collinear
    ///    caps whose longest edge lies on an open boundary are peeled cleanly.
    ///
    /// Returns `Cow::Borrowed(self)` when the input has no degenerate
    /// triangles. Fails with `"degenerate triangle"` if zero non-degenerate
    /// triangles remain or an unrepairable degenerate triangle persists.
    pub fn repair_degenerates(&self) -> Result<std::borrow::Cow<'_, Mesh>> {
        use std::collections::HashMap;
        self.validate_structure()?;
        if self
            .triangles
            .iter()
            .all(|&tri| self.is_non_degenerate(tri))
        {
            return Ok(std::borrow::Cow::Borrowed(self));
        }
        let has_materials = !self.materials.is_empty();
        let has_uvs = !self.uvs.is_empty();

        // 1. Weld coincident vertices (exact zero-length edge collapse).
        let mut pos_map = HashMap::<[u32; 3], u32>::with_capacity(self.positions.len());
        let mut remap = Vec::with_capacity(self.positions.len());
        let mut positions = Vec::with_capacity(self.positions.len());
        for &p in &self.positions {
            let key = p.map(|v| if v == 0.0 { 0u32 } else { v.to_bits() });
            let id = *pos_map.entry(key).or_insert_with(|| {
                let idx = positions.len() as u32;
                positions.push(p);
                idx
            });
            remap.push(id);
        }
        let mut triangles = Vec::with_capacity(self.triangles.len());
        let mut materials = if has_materials {
            Vec::with_capacity(self.materials.len())
        } else {
            Vec::new()
        };
        let mut uvs = if has_uvs {
            Vec::with_capacity(self.uvs.len())
        } else {
            Vec::new()
        };
        for (i, &tri) in self.triangles.iter().enumerate() {
            let [a, b, c] = tri.map(|v| remap[v as usize]);
            if a == b || b == c || c == a {
                continue;
            }
            triangles.push([a, b, c]);
            if has_materials {
                materials.push(self.materials[i]);
            }
            if has_uvs {
                uvs.push(self.uvs[i]);
            }
        }

        let mut alive = vec![true; triangles.len()];
        let canon = |t: [u32; 3]| -> [u32; 3] {
            if t[0] <= t[1] && t[0] <= t[2] {
                t
            } else if t[1] <= t[2] {
                [t[1], t[2], t[0]]
            } else {
                [t[2], t[0], t[1]]
            }
        };
        // Cancel exact opposite-winding duplicate pairs created by collapsing a 3-cycle.
        let mut seen_faces: HashMap<[u32; 3], Vec<usize>> = HashMap::with_capacity(triangles.len());
        for (i, &tri) in triangles.iter().enumerate() {
            let rev = canon([tri[0], tri[2], tri[1]]);
            if let Some(list) = seen_faces.get_mut(&rev)
                && let Some(other) = list.pop()
            {
                alive[other] = false;
                alive[i] = false;
            } else {
                seen_faces.entry(canon(tri)).or_default().push(i);
            }
        }

        let area_sq = |pos: &[[f32; 3]], tri: [u32; 3]| -> f64 {
            let [a, b, c] = tri.map(|i| glam::DVec3::from(pos[i as usize].map(f64::from)));
            (b - a).cross(c - a).length_squared()
        };

        // 2. Flip collinear cap triangles across their longest edge.
        let mut half_edges: HashMap<(u32, u32), Vec<usize>> =
            HashMap::with_capacity(triangles.len() * 3);
        let add_tri = |map: &mut HashMap<(u32, u32), Vec<usize>>, idx: usize, t: [u32; 3]| {
            for e in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                map.entry(e).or_default().push(idx);
            }
        };
        let remove_tri = |map: &mut HashMap<(u32, u32), Vec<usize>>, idx: usize, t: [u32; 3]| {
            for e in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                if let Some(list) = map.get_mut(&e) {
                    list.retain(|&x| x != idx);
                }
            }
        };
        for (i, &tri) in triangles.iter().enumerate() {
            if alive[i] {
                add_tri(&mut half_edges, i, tri);
            }
        }

        let mut degenerate: Vec<usize> = (0..triangles.len())
            .filter(|&i| alive[i] && area_sq(&positions, triangles[i]) == 0.)
            .collect();
        while !degenerate.is_empty() {
            let mut progressed = false;
            let mut remaining = Vec::new();
            for ti in degenerate {
                if !alive[ti] || area_sq(&positions, triangles[ti]) > 0. {
                    continue;
                }
                let tri = triangles[ti];
                let p = tri.map(|v| glam::DVec3::from(positions[v as usize].map(f64::from)));
                // Rotate so (c, a) is the longest edge and b is the interior collinear vertex.
                let d01 = p[0].distance_squared(p[1]);
                let d12 = p[1].distance_squared(p[2]);
                let d20 = p[2].distance_squared(p[0]);
                let (a, b, c, pa, pb, pc, len_sq) = if d20 >= d01 && d20 >= d12 {
                    (tri[0], tri[1], tri[2], p[0], p[1], p[2], d20)
                } else if d01 >= d12 {
                    (tri[1], tri[2], tri[0], p[1], p[2], p[0], d01)
                } else {
                    (tri[2], tri[0], tri[1], p[2], p[0], p[1], d12)
                };
                if len_sq == 0. {
                    remaining.push(ti);
                    continue;
                }
                let neighbor = half_edges
                    .get(&(a, c))
                    .and_then(|list| list.iter().copied().find(|&j| j != ti && alive[j]));
                let Some(nj) = neighbor else {
                    // Longest edge (c, a) has no opposite half-edge: open boundary cap.
                    // Peeling it replaces boundary edge (c, a) with collinear (c, b), (b, a).
                    let same_dir_other = half_edges
                        .get(&(c, a))
                        .is_some_and(|list| list.iter().any(|&j| j != ti && alive[j]));
                    if !same_dir_other {
                        remove_tri(&mut half_edges, ti, tri);
                        alive[ti] = false;
                        progressed = true;
                    } else {
                        remaining.push(ti);
                    }
                    continue;
                };
                let ntri = triangles[nj];
                let k = if ntri[0] == a && ntri[1] == c {
                    0
                } else if ntri[1] == a && ntri[2] == c {
                    1
                } else {
                    2
                };
                let d = ntri[(k + 2) % 3];
                if d == b {
                    remove_tri(&mut half_edges, ti, tri);
                    remove_tri(&mut half_edges, nj, ntri);
                    alive[ti] = false;
                    alive[nj] = false;
                    progressed = true;
                    continue;
                }
                let t1 = [a, b, d];
                let t2 = [b, c, d];
                if area_sq(&positions, t1) > 0. && area_sq(&positions, t2) > 0. {
                    remove_tri(&mut half_edges, ti, tri);
                    remove_tri(&mut half_edges, nj, ntri);
                    triangles[ti] = t1;
                    triangles[nj] = t2;
                    if has_materials {
                        let mat = materials[nj];
                        materials[ti] = mat;
                    }
                    if has_uvs {
                        let nuv = uvs[nj];
                        let uv_a = nuv[k];
                        let uv_c = nuv[(k + 1) % 3];
                        let uv_d = nuv[(k + 2) % 3];
                        let t = ((pb - pa).dot(pc - pa) / len_sq).clamp(0.0, 1.0) as f32;
                        let uv_b = [
                            uv_a[0] + (uv_c[0] - uv_a[0]) * t,
                            uv_a[1] + (uv_c[1] - uv_a[1]) * t,
                        ];
                        uvs[ti] = [uv_a, uv_b, uv_d];
                        uvs[nj] = [uv_b, uv_c, uv_d];
                    }
                    add_tri(&mut half_edges, ti, t1);
                    add_tri(&mut half_edges, nj, t2);
                    progressed = true;
                } else {
                    remaining.push(ti);
                }
            }
            if !progressed {
                break;
            }
            degenerate = remaining;
        }

        let mut out_tris = Vec::with_capacity(triangles.len());
        let mut out_mats = if has_materials {
            Vec::with_capacity(materials.len())
        } else {
            Vec::new()
        };
        let mut out_uvs = if has_uvs {
            Vec::with_capacity(uvs.len())
        } else {
            Vec::new()
        };
        for (i, &tri) in triangles.iter().enumerate() {
            if !alive[i] {
                continue;
            }
            out_tris.push(tri);
            if has_materials {
                out_mats.push(materials[i]);
            }
            if has_uvs {
                out_uvs.push(uvs[i]);
            }
        }
        ensure!(!out_tris.is_empty(), "degenerate triangle");
        let repaired = Mesh {
            positions,
            triangles: out_tris,
            materials: out_mats,
            uvs: out_uvs,
        };
        repaired.validate()?;
        Ok(std::borrow::Cow::Owned(repaired))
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
    let a = a.repair_degenerates()?;
    compute(
        device,
        queue,
        &a,
        None,
        settings,
        adaptivity,
        preserve_sharp,
    )
}
pub fn boolean(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    a: &Mesh,
    b: &Mesh,
    op: Op,
    settings: Settings,
) -> Result<Mesh> {
    let a = a.repair_degenerates()?;
    let b = b.repair_degenerates()?;
    compute(device, queue, &a, Some((&b, op)), settings, 0., true)
}

mod gpu;
mod scene;
use gpu::compute;
pub use scene::sampled_chamfer;

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_cube() -> Mesh {
        let positions = vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [1., 0., 1.],
            [1., 1., 1.],
            [0., 1., 1.],
        ];
        let triangles = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ];
        let materials = (0..triangles.len() as u32).collect();
        let uvs = vec![[[0., 0.], [1., 0.], [0., 1.]]; triangles.len()];
        let mesh = Mesh {
            positions,
            triangles,
            materials,
            uvs,
        };
        check_closed(&mesh).unwrap();
        mesh
    }

    #[test]
    fn repair_degenerates_preserves_closed_manifold_for_coincident_and_collinear() {
        let clean = unit_cube();
        // Clean mesh borrows with zero copy.
        assert!(matches!(
            clean.repair_degenerates().unwrap(),
            std::borrow::Cow::Borrowed(_)
        ));

        // 1. Coincident vertex (zero-length edge) splitting edge (4, 5) at v8 == v4:
        //    replaces [4, 5, 6] with [4, 8, 6] (degenerate) + [8, 5, 6], and
        //    [0, 1, 5] / [0, 5, 4] -> [0, 5, 8] + [0, 8, 4] (degenerate).
        let mut coincident = unit_cube();
        let v8 = coincident.positions.len() as u32;
        coincident.positions.push(coincident.positions[4]);
        // Replace tri 2 ([4, 5, 6]) and tri 5 ([0, 5, 4]).
        coincident.triangles[2] = [8, 5, 6];
        coincident.triangles.push([4, v8, 6]);
        coincident.materials.push(99);
        coincident.uvs.push([[0.5, 0.5]; 3]);
        coincident.triangles[5] = [0, 5, v8];
        coincident.triangles.push([0, v8, 4]);
        coincident.materials.push(98);
        coincident.uvs.push([[0.5, 0.5]; 3]);
        assert!(check_closed(&coincident).is_err());

        let repaired = coincident.repair_degenerates().unwrap();
        assert_eq!(repaired.triangles.len(), 12);
        assert_eq!(repaired.materials.len(), 12);
        assert_eq!(repaired.uvs.len(), 12);
        assert!(!repaired.materials.contains(&99) && !repaired.materials.contains(&98));
        check_closed(&repaired).expect("welded cube must remain watertight and manifold");

        // 2. Collinear cap triangle on a closed cube: split edge (4, 5) on the
        //    top face [4, 5, 6] into [4, 8, 6] + [8, 5, 6] with v8 = midpoint(4, 5),
        //    and insert a zero-area collinear cap [5, 8, 4] sharing (4, 5) with
        //    the front face [0, 5, 4] (so [0, 5, 4] stays unsplit before repair).
        let mut collinear = unit_cube();
        let mid = collinear.positions.len() as u32;
        collinear.positions.push([0.5, 0.0, 1.0]);
        collinear.triangles[2] = [4, mid, 6];
        collinear.triangles.push([mid, 5, 6]);
        collinear.materials.push(2);
        collinear.uvs.push([[0.5, 0.0], [1.0, 0.0], [0.0, 1.0]]);
        // Set distinct UVs on neighbor tri 5 = [0, 5, 4] to verify interpolation.
        collinear.materials[5] = 42;
        collinear.uvs[5] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        // Collinear cap [5, mid, 4] has directed edge (4, 5), opposite to (5, 4) in tri 5!
        let cap_idx = collinear.triangles.len();
        collinear.triangles.push([5, mid, 4]);
        collinear.materials.push(77);
        collinear.uvs.push([[0.0, 0.0]; 3]);
        assert!(check_closed(&collinear).is_err());

        let repaired = collinear.repair_degenerates().unwrap();
        assert_eq!(repaired.triangles.len(), 14, "edge flip preserves face count");
        assert_eq!(repaired.materials[cap_idx], 42);
        assert_eq!(repaired.materials[5], 42);
        // Midpoint UV between uv(5)=[1,0] and uv(4)=[0,1] is [0.5, 0.5].
        assert_eq!(repaired.uvs[cap_idx], [[1.0, 0.0], [0.5, 0.5], [0.0, 0.0]]);
        assert_eq!(repaired.uvs[5], [[0.5, 0.5], [0.0, 1.0], [0.0, 0.0]]);
        check_closed(&repaired).expect("flipped cube must remain watertight and manifold");

        // 3. All-degenerate mesh still errors.
        let all_bad = Mesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            triangles: vec![[0, 1, 2], [0, 0, 1]],
            materials: vec![1, 2],
            uvs: Vec::new(),
        };
        let err = all_bad.repair_degenerates().unwrap_err().to_string();
        assert!(err.contains("degenerate triangle"), "{err}");
    }
}
