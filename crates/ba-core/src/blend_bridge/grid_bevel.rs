//! Circular edge profiles on rectangular grids. A subdivision along a
//! crease has a single profile shared by both strips, not a pair of caps.
//! Build that profile from the incident edges (never by spatial welding).
use super::selective_bevel::bevel_geometry::{BevelGeometryOptions, BevelProfile};
use ba_data_abi::blend::mesh::{Mesh, MeshDomain};
use glam::{DVec3, Vec2, Vec3};
use std::collections::HashMap;

fn uv_layers(src: &Mesh, corners: usize) -> Vec<usize> {
    src.uv_maps
        .iter()
        .enumerate()
        .filter(|(_, layer)| layer.domain == MeshDomain::Corner && layer.values.len() == corners)
        .map(|(i, _)| i)
        .collect()
}

fn layer_value(src: &Mesh, layer: usize, active: bool, i: usize) -> [f32; 2] {
    if active {
        src.uvs[i]
    } else {
        src.uv_maps[layer].values[i]
    }
}

fn contig_across(src: &Mesh, layers: &[usize], active: bool, a: Side, b: Side) -> bool {
    if !active && layers.is_empty() {
        return true;
    }
    let check = |layer: usize| {
        let p = layer_value(src, layer, active, a.start);
        let q = layer_value(src, layer, active, b.end);
        if p[0].to_bits() != q[0].to_bits() || p[1].to_bits() != q[1].to_bits() {
            return false;
        }
        let p = layer_value(src, layer, active, a.end);
        let q = layer_value(src, layer, active, b.start);
        p[0].to_bits() == q[0].to_bits() && p[1].to_bits() == q[1].to_bits()
    };
    if active {
        check(0)
    } else {
        layers.iter().all(|&layer| check(layer))
    }
}

fn face_pts(src: &Mesh, face: usize) -> Option<[DVec3; 4]> {
    let start = face.checked_mul(4)?;
    let mut pts = [DVec3::ZERO; 4];
    for (k, p) in pts.iter_mut().enumerate() {
        let v = *src.corner_verts.get(start + k)?;
        let pos = src.positions.get(usize::try_from(v).ok()?)?;
        *p = DVec3::new(pos[0] as f64, pos[1] as f64, pos[2] as f64);
    }
    Some(pts)
}

fn face_center_bounds(pts: &[DVec3; 4]) -> [f64; 3] {
    let mut lo = pts[0];
    let mut hi = pts[0];
    for &p in &pts[1..] {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    ((lo + hi) * 0.5).to_array()
}

fn mean_value_weights(pts: &[[f64; 2]; 4], co: [f64; 2]) -> [f64; 4] {
    let mut maxv = 0.0_f64;
    for p in pts {
        maxv = maxv.max((p[0] - co[0]).abs()).max((p[1] - co[1]).abs());
    }
    let eps = 16.0 * f64::from(f32::EPSILON) * maxv;
    let eps_sq = eps * eps;
    let dv = |i: usize| [pts[i][0] - co[0], pts[i][1] - co[1]];
    let len = |d: [f64; 2]| (d[0] * d[0] + d[1] * d[1]).sqrt();
    let ht = |dc: [f64; 2], dn: [f64; 2]| {
        let area = dc[0] * dn[1] - dc[1] * dn[0];
        if area != 0.0 {
            let dot = dc[0] * dn[0] + dc[1] * dn[1];
            let r = (len(dc) * len(dn) - dot) / area;
            if r.is_finite() {
                return r;
            }
        }
        0.0
    };
    let mut w = [0.0_f64; 4];
    let mut ic = 3usize;
    let mut inext = 0usize;
    let mut dcurr = dv(2);
    let mut dnext = dv(3);
    let mut ht_prev = ht(dcurr, dnext);
    let mut flag = 0u8;
    while inext < 4 {
        if len(dnext) < eps {
            flag = 1;
            break;
        }
        let a = pts[ic];
        let b = pts[inext];
        let ab = [b[0] - a[0], b[1] - a[1]];
        let ap = [co[0] - a[0], co[1] - a[1]];
        let ab2 = ab[0] * ab[0] + ab[1] * ab[1];
        let t = if ab2 > 0.0 {
            ((ap[0] * ab[0] + ap[1] * ab[1]) / ab2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dx = co[0] - (a[0] + ab[0] * t);
        let dy = co[1] - (a[1] + ab[1] * t);
        if dx * dx + dy * dy < eps_sq {
            flag = 2;
            break;
        }
        dcurr = dnext;
        dnext = dv(inext);
        let h = ht(dcurr, dnext);
        let l = len(dcurr);
        w[ic] = if l == 0.0 { 0.0 } else { (ht_prev + h) / l };
        ic = inext;
        inext += 1;
        ht_prev = h;
    }
    if flag != 0 {
        w = [0.0; 4];
        if flag & 1 != 0 {
            w[ic] = 1.0;
        } else {
            let a = pts[ic];
            let b = pts[inext % 4];
            let ab = [b[0] - a[0], b[1] - a[1]];
            let ap = [co[0] - a[0], co[1] - a[1]];
            let ab2 = ab[0] * ab[0] + ab[1] * ab[1];
            let fac = if ab2 > 0.0 {
                ((ap[0] * ab[0] + ap[1] * ab[1]) / ab2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            w[ic] = 1.0 - fac;
            w[inext % 4] = fac;
        }
    } else {
        let tot: f64 = w.iter().sum();
        if tot != 0.0 {
            for x in &mut w {
                *x /= tot;
            }
        }
    }
    w
}

fn interp_uv(
    src: &Mesh,
    active: bool,
    layer: usize,
    face: usize,
    co: DVec3,
    snap: Option<(usize, usize)>,
) -> Option<[f32; 2]> {
    let mut co = co;
    if let Some((a, b)) = snap {
        let pa = src.positions.get(a)?;
        let pb = src.positions.get(b)?;
        let a = DVec3::new(pa[0] as f64, pa[1] as f64, pa[2] as f64);
        let b = DVec3::new(pb[0] as f64, pb[1] as f64, pb[2] as f64);
        let ab = b - a;
        let ab2 = ab.length_squared();
        let t = if ab2 > 0.0 {
            ((co - a).dot(ab) / ab2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        co = a + ab * t;
    }
    let pts = face_pts(src, face)?;
    let normal = (pts[1] - pts[0])
        .cross(pts[2] - pts[0])
        .try_normalize()
        .unwrap_or(DVec3::Z);
    let a = if normal.x.abs() < 0.9 {
        DVec3::X
    } else {
        DVec3::Y
    };
    let u = normal.cross(a).try_normalize()?;
    let v = normal.cross(u);
    let mut pts2 = [[0.0_f64; 2]; 4];
    for (i, p) in pts.iter().enumerate() {
        pts2[i] = [p.dot(u), p.dot(v)];
    }
    let co2 = [co.dot(u), co.dot(v)];
    let w = mean_value_weights(&pts2, co2);
    let start = face * 4;
    let mut out = [0.0_f64; 2];
    for (k, weight) in w.into_iter().enumerate() {
        let uv = layer_value(src, layer, active, start + k);
        out[0] += weight * uv[0] as f64;
        out[1] += weight * uv[1] as f64;
    }
    Some([out[0] as f32, out[1] as f32])
}

fn swap_components(comp: &mut [usize], a: usize, b: usize) {
    if a == b {
        return;
    }
    for c in comp.iter_mut() {
        if *c == a {
            *c = b;
        } else if *c == b {
            *c = a;
        }
    }
}

fn face_graph(
    src: &Mesh,
    sides: &[[Option<Side>; 2]],
    layers: &[usize],
    active: bool,
) -> (Vec<usize>, Vec<bool>) {
    let faces = src.face_count();
    let mut seam = vec![false; sides.len()];
    let mut adj = vec![Vec::new(); faces];
    for (eid, pair) in sides.iter().enumerate() {
        let [Some(a), Some(b)] = *pair else {
            seam[eid] = true;
            continue;
        };
        let ok = contig_across(src, layers, active, a, b);
        seam[eid] = !ok;
        if ok {
            adj[a.face].push(b.face);
            adj[b.face].push(a.face);
        }
    }
    let mut comp = vec![usize::MAX; faces];
    let mut count = 0usize;
    let mut stack = Vec::new();
    for f in 0..faces {
        if comp[f] != usize::MAX {
            continue;
        }
        let id = count;
        count += 1;
        stack.push(f);
        while let Some(x) = stack.pop() {
            if comp[x] != usize::MAX {
                continue;
            }
            comp[x] = id;
            for &y in &adj[x] {
                if comp[y] == usize::MAX {
                    stack.push(y);
                }
            }
        }
    }
    if count > 1 {
        let mut centers = vec![[0.0_f64; 3]; faces];
        let mut top = 0usize;
        let mut bot = 0usize;
        let mut top_z = f64::NEG_INFINITY;
        let mut bot_z = f64::INFINITY;
        for (f, c) in centers.iter_mut().enumerate() {
            if let Some(pts) = face_pts(src, f) {
                *c = face_center_bounds(&pts);
            }
            if c[2] > top_z {
                top_z = c[2];
                top = f;
            }
            if c[2] < bot_z {
                bot_z = c[2];
                bot = f;
            }
        }
        let tc = comp[top];
        let mut bc = comp[bot];
        let c0 = comp[0];
        swap_components(&mut comp, c0, tc);
        if bc != tc {
            if bc == 0 {
                bc = tc;
            }
            // BMesh bevel uses face_component[1], not the literal
            // component ID 1 (bmesh_bevel.cc:1556 in Blender 5.3).
            let c1 = comp[1];
            swap_components(&mut comp, c1, bc);
        }
    }
    (comp, seam)
}

fn choose_rep(
    faces: &[usize],
    comp: &[usize],
    centers: &[[f64; 3]],
    materials: &[i32],
) -> Option<usize> {
    // Compare components, slots, then Z/X/Y centroid coordinates.
    let rank = |f: usize| {
        let [x, y, z] = centers.get(f).copied().unwrap_or_default();
        (
            comp.get(f).copied().unwrap_or(0),
            materials.get(f).copied().unwrap_or(0),
            z,
            x,
            y,
        )
    };
    faces.iter().copied().min_by(|&a, &b| {
        rank(a)
            .partial_cmp(&rank(b))
            .unwrap_or(std::cmp::Ordering::Equal)
    })
}

fn base_corner_of(src: &Mesh, face: usize, v: usize) -> Option<usize> {
    let start = face.checked_mul(4)?;
    for k in 0..4 {
        let cv = *src.corner_verts.get(start + k)?;
        if usize::try_from(cv).ok()? == v {
            return Some(start + k);
        }
    }
    None
}

fn pair_edge_id(
    v: usize,
    f1: usize,
    f2: usize,
    sides: &[[Option<Side>; 2]],
    incident: &[Vec<usize>],
) -> Option<usize> {
    for &eid in incident.get(v)? {
        if let [Some(a), Some(b)] = *sides.get(eid)?
            && ((a.face == f1 && b.face == f2) || (a.face == f2 && b.face == f1))
        {
            return Some(eid);
        }
    }
    None
}

fn grid_uvs(
    src: &Mesh,
    out: &Mesh,
    sides: &[[Option<Side>; 2]],
    disks: &[Disk],
    selected: &[bool],
    orig_vertex: &[usize],
    segments: usize,
) -> Option<Vec<[f32; 2]>> {
    let corners = src.corner_verts.len();
    if segments != 3 || corners == 0 || src.uvs.len() != corners {
        return None;
    }
    if src.face_offsets.len() != src.face_count() + 1
        || src.face_offsets.windows(2).any(|w| w[1] - w[0] != 4)
        || out.corner_verts.len() != out.face_offsets.last().copied()? as usize
    {
        return None;
    }
    let layers = uv_layers(src, corners);
    let active = layers.is_empty();
    let (comp, edge_seam) = face_graph(src, sides, &layers, active);
    let face_count = src.face_count();
    let mut centers = vec![[0.0_f64; 3]; face_count];
    for (f, c) in centers.iter_mut().enumerate() {
        *c = face_center_bounds(&face_pts(src, f)?);
    }
    let materials = &src.material_indices;
    let mut incident = vec![Vec::new(); src.positions.len()];
    for (eid, edge) in src.edges.iter().enumerate() {
        for &v in edge {
            if let Ok(v) = usize::try_from(v)
                && let Some(list) = incident.get_mut(v)
            {
                list.push(eid);
            }
        }
    }
    let mut corner_bucket = vec![0u32; corners];
    let mut buckets: Vec<Vec<(u32, [f32; 2])>> = vec![Vec::new(); src.positions.len()];
    let mut next_bucket = 0u32;
    for (c, bucket) in corner_bucket.iter_mut().enumerate() {
        let v = usize::try_from(*src.corner_verts.get(c)?).ok()?;
        let uv = src.uvs[c];
        let list = buckets.get_mut(v)?;
        let mut found = None;
        for &(id, rep) in list.iter() {
            if (uv[0] - rep[0]).abs() < 0.0001 && (uv[1] - rep[1]).abs() < 0.0001 {
                found = Some(id);
                break;
            }
        }
        let id = if let Some(id) = found {
            id
        } else {
            let id = next_bucket;
            next_bucket += 1;
            list.push((id, uv));
            id
        };
        *bucket = id;
    }
    let mut pre: Vec<[f32; 2]> = Vec::with_capacity(out.corner_verts.len());
    let mut keys: Vec<(u32, u32)> = Vec::with_capacity(out.corner_verts.len());
    let mut cursor = 0usize;
    {
        let mut add_loop = |face: &[i32],
                            li: usize,
                            src_face: usize,
                            att_face: usize,
                            snap: Option<(usize, usize)>|
         -> Option<()> {
            let vid = usize::try_from(*face.get(li)?).ok()?;
            let ov = *orig_vertex.get(vid)?;
            let p = *out.positions.get(vid)?;
            let uv = interp_uv(
                src,
                true,
                0,
                src_face,
                DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64),
                snap,
            )?;
            let base = base_corner_of(src, att_face, ov)?;
            pre.push(uv);
            keys.push((vid as u32, *corner_bucket.get(base)?));
            Some(())
        };
        // Original faces are emitted first, in source order.
        for f in 0..face_count {
            let face = out.face_verts(cursor)?;
            if face.len() != 4 {
                return None;
            }
            for li in 0..4 {
                add_loop(face, li, f, f, None)?;
            }
            cursor += 1;
        }
        // Bevel strips for every selected edge.
        for (eid, pair) in sides.iter().enumerate() {
            if !selected[eid] {
                continue;
            }
            let [Some(a), Some(b)] = *pair else {
                return None;
            };
            let f1 = a.face;
            let f2 = b.face;
            let is_seam = *edge_seam.get(eid)?;
            let edge_pts = Some((
                usize::try_from(*src.corner_verts.get(a.start)?).ok()?,
                usize::try_from(*src.corner_verts.get(a.end)?).ok()?,
            ));
            let fch = if is_seam {
                choose_rep(&[f1, f2], &comp, &centers, materials)?
            } else {
                f1
            };
            let cak = if fch == f1 { 3usize } else { 1usize };
            for k in 0..segments {
                let face = out.face_verts(cursor)?;
                if face.len() != 4 {
                    return None;
                }
                let mut snaps: [Option<(usize, usize)>; 4] = [None; 4];
                let (srcs, atts): ([usize; 4], [usize; 4]) = if is_seam {
                    let kb = k + 1;
                    if kb == 2 {
                        if fch == f1 {
                            snaps[2] = edge_pts;
                            snaps[3] = edge_pts;
                        } else {
                            snaps[0] = edge_pts;
                            snaps[1] = edge_pts;
                        }
                        ([fch; 4], [fch; 4])
                    } else if kb == cak {
                        let (src, snap_lo, snap_hi) = if kb == 1 {
                            (f1, 2usize, 3usize)
                        } else {
                            (f2, 0usize, 1usize)
                        };
                        snaps[snap_lo] = edge_pts;
                        snaps[snap_hi] = edge_pts;
                        ([src; 4], [src; 4])
                    } else {
                        let src = if kb <= 1 { f1 } else { f2 };
                        ([src; 4], [src; 4])
                    }
                } else if k == 0 {
                    ([f1; 4], [f1; 4])
                } else if k == segments - 1 {
                    ([f2; 4], [f2; 4])
                } else {
                    ([f1, f1, f2, f2], [f1; 4])
                };
                for li in 0..4 {
                    add_loop(face, li, srcs[li], atts[li], snaps[li])?;
                }
                cursor += 1;
            }
        }
        // Corner patches, in the same order as the geometry pass.
        for (v, disk) in disks.iter().enumerate() {
            if disk.offsets.len() != 3 {
                continue;
            }
            let owners = &disk.owners;
            if owners.len() != 3 {
                return None;
            }
            let reps = [owners[0], owners[1], owners[2]];
            let mut edge_ok = [false; 3];
            let mut edge_snaps: [Option<(usize, usize)>; 3] = [None; 3];
            for i in 0..3 {
                let f1 = reps[i];
                let f2 = reps[(i + 1) % 3];
                if let Some(eid) = pair_edge_id(v, f1, f2, sides, &incident) {
                    let ok = *edge_seam.get(eid).unwrap_or(&false);
                    edge_ok[i] = ok;
                    if ok {
                        let [a, b] = src.edges.get(eid).copied()?;
                        edge_snaps[i] = Some((usize::try_from(a).ok()?, usize::try_from(b).ok()?));
                    }
                }
            }
            let any_seam = edge_ok.iter().any(|&x| x);
            let mut beats = [false; 3];
            for i in 0..3 {
                beats[i] = choose_rep(&[reps[i], reps[(i + 1) % 3]], &comp, &centers, materials)
                    == Some(reps[i]);
            }
            let cfrep = if any_seam {
                let mut cand = Vec::new();
                let mut any = None;
                for i in 0..3 {
                    let bmf =
                        choose_rep(&[reps[i], reps[(i + 1) % 3]], &comp, &centers, materials)?;
                    any.get_or_insert(bmf);
                    if !cand.contains(&bmf) {
                        cand.push(bmf);
                    }
                }
                choose_rep(&cand, &comp, &centers, materials).or(any)
            } else {
                None
            };
            let center_snap = |i: usize| -> Option<(usize, usize)> {
                let previ = (i + 2) % 3;
                let nexti = (i + 1) % 3;
                if beats[previ] && Some(reps[previ]) == cfrep {
                    return edge_snaps[previ];
                }
                if !beats[i] && Some(reps[nexti]) == cfrep {
                    return edge_snaps[i];
                }
                None
            };
            for si in 0..3 {
                let previ = (si + 2) % 3;
                let nexti = (si + 1) % 3;
                // Quad adjacent to this boundvert.
                {
                    let face = out.face_verts(cursor)?;
                    if face.len() != 4 {
                        return None;
                    }
                    let mut snaps: [Option<(usize, usize)>; 4] = [None; 4];
                    if any_seam {
                        if !beats[si] {
                            snaps[1] = edge_snaps[si];
                        }
                        snaps[2] = center_snap(si);
                        if beats[previ] {
                            snaps[3] = edge_snaps[previ];
                        }
                    }
                    for (li, snap) in snaps.into_iter().enumerate() {
                        add_loop(face, li, reps[si], reps[si], snap)?;
                    }
                    cursor += 1;
                }
                // Quad between this boundvert and the next.
                {
                    let face = out.face_verts(cursor)?;
                    if face.len() != 4 {
                        return None;
                    }
                    let fi_face = reps[si];
                    let fnext = reps[nexti];
                    let e = edge_ok[si];
                    let (srcs, atts) = if e {
                        let fc = if beats[si] { fi_face } else { fnext };
                        ([fc; 4], [fc; 4])
                    } else {
                        ([fi_face, fnext, fnext, fi_face], [fi_face; 4])
                    };
                    let mut snaps: [Option<(usize, usize)>; 4] = [None; 4];
                    if any_seam {
                        if !beats[si] {
                            snaps[0] = edge_snaps[si];
                        }
                        if beats[si] {
                            snaps[1] = edge_snaps[si];
                        }
                        snaps[2] = center_snap(nexti);
                        snaps[3] = center_snap(si);
                    }
                    for li in 0..4 {
                        add_loop(face, li, srcs[li], atts[li], snaps[li])?;
                    }
                    cursor += 1;
                }
            }
            // Center triangle.
            {
                let face = out.face_verts(cursor)?;
                if face.len() != 3 {
                    return None;
                }
                let mut snaps: [Option<(usize, usize)>; 3] = [None; 3];
                let (srcs, atts) = if any_seam {
                    let c = cfrep?;
                    for (i, s) in snaps.iter_mut().enumerate() {
                        *s = center_snap(i);
                    }
                    ([c; 3], [c; 3])
                } else {
                    ([reps[0], reps[1], reps[2]], [reps[0]; 3])
                };
                for li in 0..3 {
                    add_loop(face, li, srcs[li], atts[li], snaps[li])?;
                }
                cursor += 1;
            }
        }
    }
    if cursor != out.face_count() || pre.len() != out.corner_verts.len() {
        return None;
    }
    let mut sums: HashMap<(u32, u32), ([f64; 2], u32)> = HashMap::with_capacity(keys.len());
    for (uv, &key) in pre.iter().zip(keys.iter()) {
        let entry = sums.entry(key).or_insert(([0.0; 2], 0));
        entry.0[0] += uv[0] as f64;
        entry.0[1] += uv[1] as f64;
        entry.1 += 1;
    }
    let mut out_uv = vec![[0.0_f32; 2]; pre.len()];
    for (i, key) in keys.iter().enumerate() {
        let (sum, count) = sums.get(key)?;
        out_uv[i] = [
            (sum[0] / f64::from(*count)) as f32,
            (sum[1] / f64::from(*count)) as f32,
        ];
    }
    Some(out_uv)
}

#[derive(Default)]
struct Disk {
    edges: Vec<Vec3>,
    offsets: Vec<Vec3>,
    normal: Vec3,
    first: i32,
    owners: Vec<usize>,
}

impl Disk {
    fn path(&self, from: usize, to: usize, segments: usize) -> Option<[i32; 4]> {
        if from == to {
            return None;
        }
        let mut ids = match (self.offsets.len(), segments) {
            (2, 2) => [0, 2, 1, 0],
            (2, 3) => [0, 2, 3, 1],
            (3, 2) => [[0, 3, 1, 0], [1, 5, 2, 0], [2, 6, 0, 0]]
                [if to == (from + 1) % 3 { from } else { to }],
            (3, 3) => [[0, 3, 7, 1], [1, 6, 10, 2], [2, 9, 4, 0]]
                [if to == (from + 1) % 3 { from } else { to }],
            _ => return None,
        };
        if ids[0] != from as i32 {
            ids[..=segments].reverse();
        }
        Some(ids.map(|i| i + self.first))
    }
}

#[derive(Clone, Copy)]
struct Side {
    face: usize,
    start: usize,
    end: usize,
    normal: Vec3,
}

// Blender builds a unit octant, refines its two-segment control mesh
// once and projects the resampled patch onto x^r + y^r + z^r = 1.
// Symmetry leaves only two distinct points for each corner orientation.
fn octant(profile: f32, segments: usize) -> Option<(Vec2, Vec2)> {
    let r = super::selective_bevel::bevel_geometry::profile_exponent(profile).ok()?;
    if !(1.0..10000.).contains(&r) {
        return None;
    }
    let inv = r.recip();
    let half = 0.5f32.powf(inv);
    if segments == 2 {
        return Some((Vec2::splat(half), Vec2::splat(3f32.powf(-inv))));
    }
    let project = |p: Vec3| {
        let q = p / (p.x.powf(r) + p.y.powf(r) + p.z.powf(r)).powf(inv);
        Vec2::new(q.x, q.y)
    };
    let basis = [Vec3::X, Vec3::Y, Vec3::Z];
    let mid = [0, 1, 2].map(|i| (basis[i] + basis[(i + 1) % 3]) * half);
    let adjusted = [0, 1, 2].map(|i| mid[i] + (2. * mid[i] - basis[i] - basis[(i + 1) % 3]) / 6.);
    let control = Vec3::splat(if r > 1.5 { 1.4 } else { 1.0 }) / 3f32.sqrt();
    let face = [0, 1, 2].map(|i| (basis[i] + adjusted[i] + adjusted[(i + 2) % 3] + control) * 0.25);
    let edge = [0, 1, 2].map(|i| (adjusted[i] + control + face[i] + face[(i + 1) % 3]) * 0.25);
    let center = (edge[0] + edge[1] + edge[2]) / 3.
        + 0.065_247_58 * (control - (face[0] + face[1] + face[2]) / 3.);
    // Equal-chord profiles place the first third 1/3 along the
    // second interval of the four-segment boundary.
    let q = BevelProfile::new(profile, 4).ok()?.xy(1);
    let boundary = project(Vec3::new(q.y, q.x, 0.).lerp(mid[0], 1. / 3.));
    let interior = project((4. * face[0] + 2. * (edge[0] + edge[2]) + center) / 9.);
    (boundary.is_finite() && interior.is_finite()).then_some((boundary, interior))
}

pub(super) fn apply(src: &Mesh, width: f32, segments: usize, angle: f32) -> Option<Mesh> {
    apply_with_options(
        src,
        width,
        segments,
        angle,
        &BevelGeometryOptions::default(),
    )
}

pub(super) fn apply_with_options(
    src: &Mesh,
    width: f32,
    segments: usize,
    angle: f32,
    options: &BevelGeometryOptions,
) -> Option<Mesh> {
    let n = src.corner_verts.len();
    if options.validate().is_err()
        || !(2..=3).contains(&segments)
        || !(0.001..1.57).contains(&angle)
        || !width.is_finite()
        || width <= 0.
        || src.corner_edges.len() != n
        || src.edges.len() > n
        || src.positions.len() > n
        || src.face_offsets.windows(2).any(|w| w[1] - w[0] != 4)
        || src.edges.is_empty()
    {
        return None;
    }
    let vertex = |i: usize| src.corner_verts[i] as usize;
    let pos = |v: usize| Vec3::from(src.positions[v]);
    let point = |i: usize| pos(vertex(i));
    let mut sides = vec![[None; 2]; src.edges.len()];
    for (face, start) in (0..n).step_by(4).enumerate() {
        let mut normal = Vec3::ZERO;
        for i in 0..4 {
            let a = start + i;
            let b = start + (i + 1) % 4;
            let c = start + (i + 3) % 4;
            let dir = (point(b) - point(a)).try_normalize()?;
            let other = (point(c) - point(a)).try_normalize()?;
            if dir.dot(other).abs() > 1e-5 {
                return None;
            }
            let cross = dir.cross(other);
            if i == 0 {
                normal = cross;
            }
            if !cross.abs_diff_eq(normal, 1e-5) {
                return None;
            }
            let edge = src.corner_edges[a] as usize;
            let [x, y] = *src.edges.get(edge)?;
            let [u, v] = [src.corner_verts[a], src.corner_verts[b]];
            if [x, y] != [u, v] && [y, x] != [u, v] {
                return None;
            }
            let pair = &mut sides[edge];
            if pair[1].is_some() {
                return None;
            }
            pair[usize::from(pair[0].is_some())] = Some(Side {
                face,
                start: a,
                end: b,
                normal,
            });
        }
    }
    let mut disks: Vec<Disk> = (0..src.positions.len()).map(|_| Disk::default()).collect();
    let mut selected = vec![false; sides.len()];
    for (i, pair) in sides.iter().enumerate() {
        let a = pair[0]?;
        let Some(b) = pair[1] else { continue };
        if vertex(a.start) != vertex(b.end) || vertex(a.end) != vertex(b.start) {
            return None;
        }
        let dot = a.normal.dot(b.normal);
        if dot > 0.99999 {
            continue;
        }
        if dot.abs() > 1e-5 {
            return None;
        }
        selected[i] = true;
        let [v, w] = src.edges[i].map(|v| v as usize);
        let d = pos(w) - pos(v);
        if d.length() <= 1e-9 || (options.clamp_overlap && d.length() <= width * 2.) {
            return None;
        }
        disks[v].edges.push(d.normalize());
        disks[w].edges.push(-d.normalize());
    }
    if !selected.contains(&true) {
        return None;
    }
    let profile = BevelProfile::new(options.profile, segments).ok()?;
    let shape = octant(options.profile, segments);
    let mut out = Mesh {
        face_offsets: vec![0],
        ..Default::default()
    };
    let mut out_orig_vertex = Vec::new();
    let mut corner_uv = src.uvs.to_vec();
    let mut delta = vec![Vec3::ZERO; n];
    for (i, d) in delta.iter_mut().enumerate() {
        let disk = &mut disks[vertex(i)];
        if disk.edges.is_empty() {
            continue;
        }
        for (next, prev) in [(1, 3), (3, 1)] {
            let peer = i / 4 * 4 + (i + next) % 4;
            let other = i / 4 * 4 + (i + prev) % 4;
            let edge = src.corner_edges[if next == 1 { i } else { peer }] as usize;
            if selected[edge] {
                let axis = point(other) - point(i);
                if axis.length() <= 1e-9 || (options.clamp_overlap && axis.length() <= 2. * width) {
                    return None;
                }
                *d += axis.normalize();
                if !corner_uv.is_empty() {
                    let uv = Vec2::from(corner_uv[i])
                        + (Vec2::from(src.uvs[other]) - Vec2::from(src.uvs[i]))
                            * (width / axis.length());
                    corner_uv[i] = uv.to_array();
                }
            }
        }
        if !disk.offsets.iter().any(|o| d.abs_diff_eq(*o, 1e-5)) {
            disk.offsets.push(*d);
            disk.owners.push(i / 4);
            let p = point(i);
            disk.normal += (point(i / 4 * 4 + (i + 1) % 4) - p)
                .cross(point(i / 4 * 4 + (i + 3) % 4) - p)
                .normalize();
        }
    }
    for (i, disk) in disks.iter_mut().enumerate() {
        if disk.edges.is_empty() {
            disk.first = out.positions.len() as i32;
            out.positions.push(src.positions[i]);
            out_orig_vertex.push(i);
        }
    }
    for (i, disk) in disks.iter_mut().enumerate() {
        if disk.edges.is_empty() {
            continue;
        }
        disk.first = out.positions.len() as i32;
        let p = pos(i);
        let offsets = &mut disk.offsets;
        let mut add = |delta: Vec3| {
            out.positions.push((p + width * delta).to_array());
            out_orig_vertex.push(i);
        };
        match (disk.edges.as_slice(), offsets.len()) {
            ([a, b], 2) if a.dot(*b) > -0.99999 => return None,
            ([_] | [_, _], 2) => {
                if offsets[0].dot(offsets[1]).abs() > 1e-5
                    || offsets
                        .iter()
                        .any(|o| (o.length_squared() - 1.).abs() > 1e-5)
                {
                    return None;
                }
                if offsets[1].cross(offsets[0]).dot(disk.edges[0]) < 0. {
                    offsets.swap(0, 1);
                    disk.owners.swap(0, 1);
                }
                let (a, b) = (offsets[0], offsets[1]);
                add(a);
                add(b);
                for j in 1..segments {
                    let q = profile.xy(j);
                    add((1. - q.x) * a + (1. - q.y) * b);
                }
            }
            ([a, b, c], 3) => {
                let (boundary, inner) = shape?;
                let center = *a + *b + *c;
                let mut axes = [-*b, -*a, -*c];
                if axes[0].cross(axes[1]).dot(disk.normal) < 0. {
                    axes.swap(1, 2);
                }
                for (j, axis) in axes.iter().enumerate() {
                    let target = center + *axis;
                    if !offsets[j..].iter().any(|d| d.abs_diff_eq(target, 1e-5)) {
                        return None;
                    }
                    let k = offsets[j..]
                        .iter()
                        .position(|d| d.abs_diff_eq(target, 1e-5))?;
                    offsets.swap(j, j + k);
                    disk.owners.swap(j, j + k);
                    add(target);
                }
                if segments == 2 {
                    for j in 0..3 {
                        add(center + (axes[j] + axes[(j + 1) % 3]) * boundary.x);
                        if j == 0 {
                            add(center * (1. - inner.x));
                        }
                    }
                } else {
                    // Unit-octant adjacent patch, as in trihedral::refine.
                    for j in 0..3 {
                        let (d, s, t) = (axes[j], axes[(j + 1) % 3], axes[(j + 2) % 3]);
                        add(center + boundary.x * d + boundary.y * s);
                        add(center + boundary.x * d + boundary.y * t);
                        add(center + inner.x * d + inner.y * (s + t));
                    }
                }
            }
            _ => return None,
        }
    }
    let local = |i: usize| {
        let disk = &disks[vertex(i)];
        if disk.edges.is_empty() {
            Some(0)
        } else {
            disk.offsets
                .iter()
                .position(|o| o.abs_diff_eq(delta[i], 1e-5))
        }
    };
    let mut uv = Vec::new();
    let mut emit = |indices: &[i32], owner: usize, values: &[[f32; 2]]| {
        out.corner_verts.extend_from_slice(indices);
        out.face_offsets.push(out.corner_verts.len() as i32);
        out.sharp_face
            .push(src.sharp_face.get(owner).copied().unwrap_or(false));
        out.material_indices
            .push(src.material_indices.get(owner).copied().unwrap_or(0));
        if !corner_uv.is_empty() {
            uv.extend_from_slice(&values[..indices.len()]);
        }
    };
    let tex = |i: usize| corner_uv.get(i).copied().unwrap_or_default();
    let mut patch_uv = vec![[[0.; 2]; 3]; disks.len()];
    for (f, start) in (0..n).step_by(4).enumerate() {
        let mut face = [0; 4];
        for (j, index) in face.iter_mut().enumerate() {
            let i = start + j;
            let v = vertex(i);
            let k = local(i)?;
            *index = disks[v].first + k as i32;
            patch_uv[v][k] = tex(i);
        }
        emit(
            &face,
            f,
            &std::array::from_fn::<_, 4, _>(|j| tex(start + j)),
        );
    }
    // Use the same arithmetic for a strip traversed in either direction.
    // Otherwise a one-ULP discrepancy creates an artificial UV seam.
    let blend = |a: [f32; 2], b: [f32; 2], k: usize| {
        std::array::from_fn(|i| {
            ((f64::from(a[i]) * (segments - k) as f64 + f64::from(b[i]) * k as f64)
                / segments as f64) as f32
        })
    };
    for (edge, pair) in sides.iter().enumerate() {
        if !selected[edge] {
            continue;
        }
        let [Some(a), Some(b)] = *pair else {
            return None;
        };
        let start = disks[vertex(a.start)].path(local(a.start)?, local(b.end)?, segments)?;
        let end = disks[vertex(a.end)].path(local(a.end)?, local(b.start)?, segments)?;
        let at = |i, j, k: usize| blend(tex(i), tex(j), k);
        for k in 0..segments {
            emit(
                &[end[k], start[k], start[k + 1], end[k + 1]],
                if k < segments.div_ceil(2) {
                    a.face
                } else {
                    b.face
                },
                &[
                    at(a.end, b.start, k),
                    at(a.start, b.end, k),
                    at(a.start, b.end, k + 1),
                    at(a.end, b.start, k + 1),
                ],
            );
        }
    }
    for (v, disk) in disks.iter().enumerate() {
        if disk.offsets.len() != 3 {
            continue;
        }
        let values = patch_uv[v].map(Vec2::from);
        let center = ((values[0] + values[1] + values[2]) / 3.).to_array();
        let mut boundary = [center; 12];
        for j in 0..3 {
            let next = (j + 1) % 3;
            let ids = disk.path(j, next, segments)?;
            for k in 0..segments {
                boundary[(ids[k] - disk.first) as usize] =
                    blend(patch_uv[v][j], patch_uv[v][next], k);
            }
        }
        let mut patch = |face: &[i32]| {
            let ids: Vec<_> = face.iter().map(|&i| disk.first + i).collect();
            let mut attr = [center; 4];
            for (k, &i) in face.iter().enumerate() {
                attr[k] = boundary[i as usize];
            }
            let sector = match face[0] {
                0..=2 => face[0] as usize,
                i => (i as usize - 3) / 3,
            };
            emit(&ids, disk.owners[sector], &attr);
        };
        if segments == 2 {
            for f in [[0, 3, 4, 6], [1, 5, 4, 3], [2, 6, 4, 5]] {
                patch(&f);
            }
        } else {
            for f in [
                [0, 3, 5, 4],
                [3, 7, 8, 5],
                [1, 6, 8, 7],
                [6, 10, 11, 8],
                [2, 9, 11, 10],
                [9, 4, 5, 11],
            ] {
                patch(&f);
            }
            patch(&[5, 8, 11]);
        }
    }
    out.uvs = uv.into();
    if segments == 3
        && !src.uvs.is_empty()
        && let Some(uv) = grid_uvs(
            src,
            &out,
            &sides,
            &disks,
            &selected,
            &out_orig_vertex,
            segments,
        )
    {
        out.uvs = uv.into();
    }
    if out.sharp_face.iter().all(|&x| x) {
        // Suppress round-off seams where successive flat strips meet.
        // Blender's glTF exporter identifies normals at four decimal places.
        // Keep a unit, full-precision representative for each direction.
        let mut directions = std::collections::HashMap::new();
        let normals = (0..out.face_count())
            .map(|f| super::nonmesh::polygon_caps::normal(&out, out.face_verts(f).unwrap()))
            .map(|n| {
                *directions
                    .entry(n.map(|c| (c * 10_000.).round_ties_even() as i32))
                    .or_insert(n)
            })
            .collect();
        out.custom_normals = Some(ba_data_abi::blend::mesh::CustomNormals::Float(
            ba_data_abi::blend::mesh::MeshDomain::Face,
            normals,
        ));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn superellipse_and_overlap_options_are_safe_on_grids() {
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
        let faces = [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [3, 7, 6, 2],
            [0, 4, 7, 3],
            [1, 2, 6, 5],
        ];
        let mut mesh = Mesh {
            positions,
            face_offsets: vec![0],
            ..Mesh::default()
        };
        let mut edge_ids = std::collections::HashMap::new();
        let mut edges: Vec<[i32; 2]> = Vec::new();
        for face in faces {
            for k in 0..4 {
                let u = face[k];
                let v = face[(k + 1) % 4];
                let key = (u.min(v), u.max(v));
                let id = *edge_ids.entry(key).or_insert_with(|| {
                    let id = edges.len() as i32;
                    edges.push([u, v]);
                    id
                });
                mesh.corner_verts.push(u);
                mesh.corner_edges.push(id);
            }
            mesh.face_offsets.push(mesh.corner_verts.len() as i32);
            mesh.sharp_face.push(false);
            mesh.material_indices.push(0);
        }
        mesh.edges = edges;

        let angle = 30.0_f32.to_radians();
        assert!(apply(&mesh, 0.1, 2, angle).is_some());
        let shaped = apply_with_options(
            &mesh,
            0.1,
            2,
            angle,
            &BevelGeometryOptions {
                profile: 0.7,
                clamp_overlap: true,
            },
        );
        let shaped = shaped.unwrap();
        assert_eq!(shaped.positions.len(), 56);
        assert!(shaped.positions.iter().flatten().all(|v| v.is_finite()));
        assert!(apply(&mesh, 0.6, 2, angle).is_none());
        let overlap_off = apply_with_options(
            &mesh,
            0.6,
            2,
            angle,
            &BevelGeometryOptions {
                profile: 0.5,
                clamp_overlap: false,
            },
        );
        assert!(overlap_off.is_some());
    }
}
