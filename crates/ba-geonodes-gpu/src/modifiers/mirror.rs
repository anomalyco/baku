use crate::det::DetHashMap;

use crate::{Engine, Mesh, Result, Topology, Vec2, Vec4, anyhow, check_size, ensure, gather};

#[derive(Clone, Debug)]
pub struct Mirror {
    pub axes: [bool; 3],
    pub bisect: bool,
    pub merge: Option<f32>,
}

impl Mirror {
    pub(crate) fn requires_coordinates(&self) -> bool {
        self.axes.iter().any(|&a| a) && (self.bisect || self.merge.is_some())
    }

    pub fn apply(&self, e: &Engine, m: &Mesh) -> Result<Mesh> {
        m.validate()?;
        if let Some(t) = self.merge {
            ensure!(
                t.is_finite() && t >= 0.0,
                "mirror merge threshold must be finite and non-negative"
            );
        }

        let active: Vec<usize> = self
            .axes
            .iter()
            .enumerate()
            .filter_map(|(i, &on)| on.then_some(i))
            .collect();
        if active.is_empty() {
            return Ok(m.clone());
        }

        let vcount = m.vertex_count();
        if vcount == 0 {
            return Ok(m.clone());
        }
        let ncopies = 1usize << active.len();

        if self.requires_coordinates() || !e.is_gpu() {
            ensure!(
                !e.is_gpu(),
                "mirror bisect/merge requires CPU coordinate planning"
            );
            self.apply_cpu_planned(e, m, &active, ncopies)
        } else {
            self.apply_gpu(e, m, &active, ncopies)
        }
    }

    fn apply_gpu(&self, e: &Engine, m: &Mesh, active: &[usize], ncopies: usize) -> Result<Mesh> {
        let vcount = m.vertex_count();
        let total = vcount
            .checked_mul(ncopies)
            .ok_or_else(|| anyhow!("mirror vertex count overflow"))?;
        check_size(total)?;
        let idx_len = m
            .topology
            .indices
            .len()
            .checked_mul(ncopies)
            .ok_or_else(|| anyhow!("mirror index count overflow"))?;
        ensure!(
            idx_len <= 32_000_000,
            "mirror output topology exceeds 32M indices"
        );

        let signs_vec: Vec<Vec4> = (0..ncopies)
            .map(|copy| {
                let mut s = [1.0f32; 3];
                for (bit, &ax) in active.iter().enumerate() {
                    if (copy >> bit) & 1 == 1 {
                        s[ax] = -1.0;
                    }
                }
                Vec4::new(s[0], s[1], s[2], 1.0)
            })
            .collect();
        let signs = e.upload(&signs_vec)?;
        let out_positions = e.alloc::<Vec4>(total)?;
        let vc = vcount as u32;
        let total_u = total as u32;
        let wgsl = format!(
            r#"
@group(0) @binding(0) var<storage, read> src_pos: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> sign_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_pos: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= {total_u}u) {{ return; }}
    let vc = {vc}u;
    let copy = i / vc;
    let src_i = i - copy * vc;
    let s = sign_buf[copy].xyz;
    let p = src_pos[src_i];
    dst_pos[i] = vec4<f32>(p.x * s.x, p.y * s.y, p.z * s.z, p.w);
}}
"#
        );
        e.dispatch(
            "mirror positions",
            &wgsl,
            total,
            &[&m.positions, &signs, &out_positions],
        )?;

        let mut vid_ids = Vec::with_capacity(total);
        for _ in 0..ncopies {
            for i in 0..vc {
                vid_ids.push(i);
            }
        }
        let out_uvs = gather(e, &m.uvs, &vid_ids)?;

        let face_count = m.topology.face_count();
        let mut topo = Topology::default();
        let mut face_ids = Vec::with_capacity(face_count * ncopies);
        for copy in 0..ncopies {
            let odd = copy.count_ones() % 2 == 1;
            let base = (copy * vcount) as u32;
            for (fi, face) in m.topology.faces().enumerate() {
                face_ids.push(fi as u32);
                if odd {
                    let mapped: Vec<u32> = face.iter().rev().map(|&v| base + v).collect();
                    topo.push(&mapped);
                } else {
                    let mapped: Vec<u32> = face.iter().map(|&v| base + v).collect();
                    topo.push(&mapped);
                }
            }
        }

        let (out_materials, out_smooth) = if face_count == 0 {
            (e.upload::<u32>(&[])?, e.upload::<u32>(&[])?)
        } else {
            (
                gather(e, &m.materials, &face_ids)?,
                gather(e, &m.smooth, &face_ids)?,
            )
        };

        Mesh::from_parts(e, out_positions, out_uvs, topo, out_materials, out_smooth)
    }

    fn apply_cpu_planned(
        &self,
        e: &Engine,
        m: &Mesh,
        active: &[usize],
        ncopies: usize,
    ) -> Result<Mesh> {
        let mut pos: Vec<Vec4> = m.positions.cpu()?.to_vec();
        let mut uv: Vec<Vec2> = m.uvs.cpu()?.to_vec();
        let mut faces: Vec<Vec<u32>> = m.topology.faces().map(|f| f.to_vec()).collect();
        let mut mats: Vec<u32> = m.materials.cpu()?.to_vec();
        let mut smooth: Vec<u32> = m.smooth.cpu()?.to_vec();

        ensure!(
            uv.len() == pos.len(),
            "mirror input UV count does not match vertices"
        );
        ensure!(
            mats.len() == faces.len() && smooth.len() == faces.len(),
            "mirror input face attributes do not match faces"
        );

        if self.bisect {
            for &ax in active {
                let (nf, nm, ns) = clip_axis(&mut pos, &mut uv, &faces, &mats, &smooth, ax);
                faces = nf;
                mats = nm;
                smooth = ns;
            }
        }

        if self.bisect {
            let mut remap = vec![u32::MAX; pos.len()];
            let mut compact = Vec::new();
            let mut compact_uv = Vec::new();
            for (i, &p) in pos.iter().enumerate() {
                if active.iter().all(|&axis| coord(p, axis) >= 0.) {
                    remap[i] = compact.len() as u32;
                    compact.push(p);
                    compact_uv.push(uv[i]);
                }
            }
            for v in faces.iter_mut().flatten() {
                *v = remap[*v as usize];
            }
            pos = compact;
            uv = compact_uv;
        }
        let base_v = pos.len();
        let total = base_v
            .checked_mul(ncopies)
            .ok_or_else(|| anyhow!("mirror vertex count overflow"))?;
        check_size(total)?;
        let base_idx: usize = faces.iter().map(Vec::len).sum();
        let idx_len = base_idx
            .checked_mul(ncopies)
            .ok_or_else(|| anyhow!("mirror index count overflow"))?;
        ensure!(
            idx_len <= 32_000_000,
            "mirror output topology exceeds 32M indices"
        );

        let mut out_pos = Vec::with_capacity(total);
        let mut out_uv = Vec::with_capacity(total);
        let mut out_faces = Vec::with_capacity(faces.len().saturating_mul(ncopies));
        let mut out_mats = Vec::with_capacity(mats.len().saturating_mul(ncopies));
        let mut out_smooth = Vec::with_capacity(smooth.len().saturating_mul(ncopies));

        for copy in 0..ncopies {
            let mut signs = [1.0f32; 3];
            for (bit, &ax) in active.iter().enumerate() {
                if (copy >> bit) & 1 == 1 {
                    signs[ax] = -1.0;
                }
            }
            for &p in &pos {
                out_pos.push(Vec4::new(
                    p.x * signs[0],
                    p.y * signs[1],
                    p.z * signs[2],
                    p.w,
                ));
            }
            out_uv.extend_from_slice(&uv);

            let odd = copy.count_ones() % 2 == 1;
            let base = (copy * base_v) as u32;
            for (fi, face) in faces.iter().enumerate() {
                let mapped: Vec<u32> = if odd {
                    face.iter().rev().map(|&v| base + v).collect()
                } else {
                    face.iter().map(|&v| base + v).collect()
                };
                out_faces.push(mapped);
                out_mats.push(mats[fi]);
                out_smooth.push(smooth[fi]);
            }
        }

        if let Some(threshold) = self.merge {
            snap_and_weld(
                &mut out_pos,
                &mut out_uv,
                &mut out_faces,
                &mut out_mats,
                &mut out_smooth,
                active,
                threshold,
            );
        }

        let mut topo = Topology::default();
        for face in &out_faces {
            topo.push(face);
        }

        if out_pos.is_empty() {
            return Mesh::from_parts(
                e,
                e.upload::<Vec4>(&[])?,
                e.upload::<Vec2>(&[])?,
                topo,
                e.upload::<u32>(&[])?,
                e.upload::<u32>(&[])?,
            );
        }

        Mesh::from_parts(
            e,
            e.upload(&out_pos)?,
            e.upload(&out_uv)?,
            topo,
            e.upload(&out_mats)?,
            e.upload(&out_smooth)?,
        )
    }
}

fn coord(p: Vec4, axis: usize) -> f32 {
    match axis {
        0 => p.x,
        1 => p.y,
        _ => p.z,
    }
}

fn with_coord(p: Vec4, axis: usize, v: f32) -> Vec4 {
    Vec4::new(
        if axis == 0 { v } else { p.x },
        if axis == 1 { v } else { p.y },
        if axis == 2 { v } else { p.z },
        p.w,
    )
}

#[allow(clippy::too_many_arguments)]
fn clip_axis(
    pos: &mut Vec<Vec4>,
    uv: &mut Vec<Vec2>,
    faces: &[Vec<u32>],
    mats: &[u32],
    smooth: &[u32],
    axis: usize,
) -> (Vec<Vec<u32>>, Vec<u32>, Vec<u32>) {
    let mut edge_map: DetHashMap<(u32, u32), u32> = DetHashMap::default();
    let mut out_faces = Vec::with_capacity(faces.len());
    let mut out_mats = Vec::with_capacity(mats.len());
    let mut out_smooth = Vec::with_capacity(smooth.len());

    for (fi, face) in faces.iter().enumerate() {
        let n = face.len();
        if n < 3 {
            continue;
        }
        let mut poly: Vec<u32> = Vec::with_capacity(n + 2);
        for i in 0..n {
            let a = face[i];
            let b = face[(i + 1) % n];
            let da = coord(pos[a as usize], axis);
            let db = coord(pos[b as usize], axis);

            if da >= 0.0 {
                poly.push(a);
            }
            if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
                let key = if a < b { (a, b) } else { (b, a) };
                let id = if let Some(&id) = edge_map.get(&key) {
                    id
                } else {
                    let (lo, hi) = key;
                    let pl = pos[lo as usize];
                    let ph = pos[hi as usize];
                    let dl = coord(pl, axis);
                    let dh = coord(ph, axis);
                    let t = dl / (dl - dh);
                    let p = with_coord(pl + (ph - pl) * t, axis, 0.0);
                    let u = uv[lo as usize] + (uv[hi as usize] - uv[lo as usize]) * t;
                    let new_id = pos.len() as u32;
                    pos.push(p);
                    uv.push(u);
                    edge_map.insert(key, new_id);
                    new_id
                };
                poly.push(id);
            }
        }

        let mut cleaned: Vec<u32> = Vec::with_capacity(poly.len());
        for v in poly {
            if cleaned.last().copied() != Some(v) {
                cleaned.push(v);
            }
        }
        if cleaned.len() > 1 && cleaned.first() == cleaned.last() {
            cleaned.pop();
        }
        if cleaned.len() >= 3 {
            out_faces.push(cleaned);
            out_mats.push(mats[fi]);
            out_smooth.push(smooth[fi]);
        }
    }

    (out_faces, out_mats, out_smooth)
}

#[allow(clippy::too_many_arguments)]
fn snap_and_weld(
    pos: &mut Vec<Vec4>,
    uv: &mut Vec<Vec2>,
    faces: &mut Vec<Vec<u32>>,
    mats: &mut Vec<u32>,
    smooth: &mut Vec<u32>,
    active: &[usize],
    threshold: f32,
) {
    let mut seam = vec![false; pos.len()];
    for (i, p) in pos.iter_mut().enumerate() {
        let mut is_seam = false;
        for &ax in active {
            if coord(*p, ax).abs() <= threshold {
                *p = with_coord(*p, ax, 0.0);
                is_seam = true;
            }
        }
        seam[i] = is_seam;
    }

    let mut key_map: DetHashMap<[u32; 4], u32> = DetHashMap::default();
    let mut remap: Vec<u32> = (0..pos.len() as u32).collect();
    for i in 0..pos.len() {
        if seam[i] {
            let key = pos_key(pos[i]);
            if let Some(&r) = key_map.get(&key) {
                remap[i] = r;
            } else {
                key_map.insert(key, i as u32);
            }
        }
    }

    let mut new_faces = Vec::with_capacity(faces.len());
    let mut new_mats = Vec::with_capacity(mats.len());
    let mut new_smooth = Vec::with_capacity(smooth.len());
    let mut seen = vec![0u32; pos.len()];
    let mut generation = 0u32;
    for (fi, face) in faces.iter().enumerate() {
        generation = generation.wrapping_add(1);
        let mut out = Vec::with_capacity(face.len());
        for &v in face {
            let r = remap[v as usize];
            if seen[r as usize] != generation {
                seen[r as usize] = generation;
                out.push(r);
            }
        }
        if out.len() > 1 && out.first() == out.last() {
            out.pop();
        }
        if out.len() >= 3 {
            new_faces.push(out);
            new_mats.push(mats[fi]);
            new_smooth.push(smooth[fi]);
        }
    }

    let mut used = vec![u32::MAX; pos.len()];
    let mut new_pos = Vec::new();
    let mut new_uv = Vec::new();
    for (old, &root) in remap.iter().enumerate() {
        if old == root as usize {
            used[old] = new_pos.len() as u32;
            new_pos.push(pos[old]);
            new_uv.push(uv[old]);
        }
    }
    for v in new_faces.iter_mut().flatten() {
        *v = used[*v as usize];
    }
    *pos = new_pos;
    *uv = new_uv;
    *faces = new_faces;
    *mats = new_mats;
    *smooth = new_smooth;
}

fn norm_bits(x: f32) -> u32 {
    if x == 0.0 {
        0.0f32.to_bits()
    } else {
        x.to_bits()
    }
}

fn pos_key(p: Vec4) -> [u32; 4] {
    [
        norm_bits(p.x),
        norm_bits(p.y),
        norm_bits(p.z),
        norm_bits(p.w),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Engine, Mesh, Topology, Vec3};

    fn single_tri(points: [Vec3; 3]) -> (Engine, Mesh) {
        let e = Engine::cpu();
        let mut topo = Topology::default();
        topo.push(&[0, 1, 2]);
        let m = Mesh::new(&e, &points, topo, &[]).unwrap();
        (e, m)
    }

    #[test]
    fn mirror_non_welding_duplicates_and_flips_winding() {
        let (e, m) = single_tri([
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
        ]);
        let mirror = Mirror {
            axes: [true, false, false],
            bisect: false,
            merge: None,
        };
        let out = mirror.apply(&e, &m).unwrap();
        assert_eq!(out.vertex_count(), 6);
        assert_eq!(out.topology.face_count(), 2);
        let p = out.positions.cpu().unwrap();
        assert!((p[0].x - 1.0).abs() < 1e-6);
        assert!((p[3].x + 1.0).abs() < 1e-6);
        let faces: Vec<&[u32]> = out.topology.faces().collect();
        assert_eq!(faces[0], &[0, 1, 2]);
        assert_eq!(faces[1], &[5, 4, 3]);
    }

    #[test]
    fn mirror_bisect_merge_welds_seam() {
        let (e, m) = single_tri([
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
        ]);
        let mirror = Mirror {
            axes: [true, false, false],
            bisect: true,
            merge: Some(1e-4),
        };
        let out = mirror.apply(&e, &m).unwrap();
        assert_eq!(out.vertex_count(), 4);
        assert_eq!(out.topology.face_count(), 2);
        let p = out.positions.cpu().unwrap();
        assert!(p.iter().filter(|v| v.x.abs() < 1e-6).count() == 2);
    }
}

#[cfg(test)]
mod equivalence_tests {
    use super::*;

    fn reference_snap(
        pos: &mut Vec<Vec4>,
        uv: &mut Vec<Vec2>,
        faces: &mut Vec<Vec<u32>>,
        mats: &mut Vec<u32>,
        smooth: &mut Vec<u32>,
        active: &[usize],
        threshold: f32,
    ) {
        let mut seam = vec![false; pos.len()];
        for (i, p) in pos.iter_mut().enumerate() {
            let mut is_seam = false;
            for &ax in active {
                if coord(*p, ax).abs() <= threshold {
                    *p = with_coord(*p, ax, 0.0);
                    is_seam = true;
                }
            }
            seam[i] = is_seam;
        }
        let mut key_map: std::collections::HashMap<[u32; 4], u32> =
            std::collections::HashMap::new();
        let mut remap: Vec<u32> = (0..pos.len() as u32).collect();
        for i in 0..pos.len() {
            if seam[i] {
                let key = pos_key(pos[i]);
                if let Some(&r) = key_map.get(&key) {
                    remap[i] = r;
                } else {
                    key_map.insert(key, i as u32);
                }
            }
        }
        let mut new_faces = Vec::new();
        let mut new_mats = Vec::new();
        let mut new_smooth = Vec::new();
        for (fi, face) in faces.iter().enumerate() {
            let mut out = Vec::with_capacity(face.len());
            for &v in face {
                let r = remap[v as usize];
                if !out.contains(&r) {
                    out.push(r);
                }
            }
            if out.len() > 1 && out.first() == out.last() {
                out.pop();
            }
            if out.len() >= 3 {
                new_faces.push(out);
                new_mats.push(mats[fi]);
                new_smooth.push(smooth[fi]);
            }
        }
        let mut used = vec![u32::MAX; pos.len()];
        let mut new_pos = Vec::new();
        let mut new_uv = Vec::new();
        for (old, &root) in remap.iter().enumerate() {
            if old == root as usize {
                used[old] = new_pos.len() as u32;
                new_pos.push(pos[old]);
                new_uv.push(uv[old]);
            }
        }
        for v in new_faces.iter_mut().flatten() {
            *v = used[*v as usize];
        }
        *pos = new_pos;
        *uv = new_uv;
        *faces = new_faces;
        *mats = new_mats;
        *smooth = new_smooth;
    }

    #[test]
    fn snap_and_weld_matches_reference() {
        let mut state = 0x0fed_cba9_8765_4321u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) % 9) as f32 * 0.125 - 0.5
        };
        for case in 0..32 {
            let n = (case % 6) + 4;
            let mut pos: Vec<Vec4> = (0..n)
                .map(|_| Vec4::new(next(), next(), next(), 1.0))
                .collect();
            for (i, p) in pos.iter_mut().enumerate() {
                if case % 3 == 0 {
                    p.x = 0.0;
                } else if i % 4 == 0 {
                    p.x = 0.05;
                }
            }
            let uv: Vec<Vec2> = (0..n).map(|i| Vec2::new(i as f32 * 0.1, 1.0)).collect();
            let mut faces = vec![(0..n as u32).collect::<Vec<_>>()];
            faces.push(vec![0, 1, 2, 1, 3]);
            let mats = vec![3u32; faces.len()];
            let smooth = vec![1u32; faces.len()];
            let mut want = (
                pos.clone(),
                uv.clone(),
                faces.clone(),
                mats.clone(),
                smooth.clone(),
            );
            let mut got = (
                pos.clone(),
                uv.clone(),
                faces.clone(),
                mats.clone(),
                smooth.clone(),
            );
            let active = if case % 2 == 0 { vec![0] } else { vec![0, 1] };
            reference_snap(
                &mut want.0,
                &mut want.1,
                &mut want.2,
                &mut want.3,
                &mut want.4,
                &active,
                0.125,
            );
            snap_and_weld(
                &mut got.0, &mut got.1, &mut got.2, &mut got.3, &mut got.4, &active, 0.125,
            );
            assert_eq!(got, want);
        }
    }

    #[test]
    fn snap_and_weld_large_ngon_is_linear() {
        let n = 4096usize;
        let mut pos: Vec<Vec4> = (0..n).map(|i| Vec4::new(0.0, i as f32, 0.0, 1.0)).collect();
        let mut uv: Vec<Vec2> = (0..n).map(|i| Vec2::new(i as f32, 0.0)).collect();
        let face: Vec<u32> = (0..n as u32).collect();
        let mut faces = vec![face.clone()];
        let mut mats = vec![1u32];
        let mut smooth = vec![0u32];
        snap_and_weld(
            &mut pos,
            &mut uv,
            &mut faces,
            &mut mats,
            &mut smooth,
            &[0],
            0.25,
        );
        assert_eq!(pos.len(), n);
        assert_eq!(faces, vec![face]);
    }
}
