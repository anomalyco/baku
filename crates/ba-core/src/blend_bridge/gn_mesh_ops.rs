//! Mesh topology, primitive, boolean, transform, element-extraction, and
//! instance-transform operations for the Geometry Nodes interpreter.

use super::gn_curves::CurvesGeo;
use super::gn_volume::build_edges_from_faces;
use super::mesh_nodes::{Attr, Data, Domain, Geo, Instances, Storage};
use anyhow::{Result, bail, ensure};
use glam::{Mat3, Mat4, Quat, Vec3};
use manifold_rust::{
    manifold::Manifold,
    types::{Error as ManifoldError, MeshGL, OpType},
};
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::rc::Rc;

/// Internal attribute name carrying resolved custom split normals in `Geo`.
pub(super) const CUSTOM_NORMAL_ATTR: &str = ".ba_custom_normal";

/// Transform all components of `geo` by `mat` (`GeometryNodeTransform`).
pub(super) fn transform_geo(geo: &mut Geo, mat: Mat4) {
    let lin = Mat3::from_mat4(mat);
    let det = lin.determinant();
    let nmat = if det.abs() > 1e-12 {
        lin.inverse().transpose()
    } else {
        lin
    };
    for p in &mut geo.positions {
        *p = mat.transform_point3(Vec3::from_array(*p)).to_array();
    }
    if let Some(attr) = geo.attrs.iter_mut().find(|a| a.name == CUSTOM_NORMAL_ATTR)
        && let Data::Vector(ns) = &mut attr.data
    {
        for n in ns {
            *n = (nmat * Vec3::from_array(*n)).normalize_or_zero().to_array();
        }
    }
    if det < 0.0 && geo.face_count() > 0 {
        let all = vec![true; geo.face_count()];
        flip_faces_in_place(geo, &all, false);
    }
    if let Some(curves) = &mut geo.curves {
        curves.transform(mat);
    }
    if let Some(instances) = &mut geo.instances {
        for t in &mut instances.transforms {
            *t = mat * *t;
        }
    }
    if let Some(vol) = &mut geo.volume {
        for (_, g) in &mut vol.grids {
            let mut copy = (**g).clone();
            copy.transform = mat * copy.transform;
            *g = Rc::new(copy);
        }
    }
}

/// Flip the winding of selected faces, preserving corner attributes and
/// optionally negating custom normals on flipped faces.
pub(super) fn flip_faces_in_place(geo: &mut Geo, selection: &[bool], negate_custom_normals: bool) {
    let mut corner_order: Vec<usize> = (0..geo.corner_verts.len()).collect();
    let mut any = false;
    for (f, &sel) in selection.iter().enumerate().take(geo.face_count()) {
        if !sel {
            continue;
        }
        any = true;
        let r = geo.face(f);
        let n = r.len();
        if n < 3 {
            continue;
        }
        // Keep corner 0 anchored and reverse 1..n (matches Blender `flip_faces`).
        geo.corner_verts[r.start + 1..r.end].reverse();
        geo.corner_edges[r.start..r.end].reverse();
        corner_order[r.start + 1..r.end].reverse();
    }
    if !any {
        return;
    }
    let nf = geo.face_count();
    for attr in &mut geo.attrs {
        if attr.domain == Domain::Corner {
            attr.data = attr.data.gather(&corner_order);
        }
        if negate_custom_normals
            && attr.name == CUSTOM_NORMAL_ATTR
            && let Data::Vector(ns) = &mut attr.data
        {
            match attr.domain {
                Domain::Corner => {
                    for (f, &sel) in selection.iter().enumerate().take(nf) {
                        if sel {
                            let start = geo.face_offsets[f] as usize;
                            let end = geo.face_offsets[f + 1] as usize;
                            for n in &mut ns[start..end] {
                                *n = [-n[0], -n[1], -n[2]];
                            }
                        }
                    }
                }
                Domain::Face => {
                    for (f, &sel) in selection.iter().enumerate().take(ns.len()) {
                        if sel {
                            ns[f] = [-ns[f][0], -ns[f][1], -ns[f][2]];
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// `GeometryNodeSplitEdges`: splits selected edges so adjacent faces no longer
/// share them, duplicating vertices wherever a vertex's incident faces become
/// disconnected across split edges.
pub(super) fn split_edges(geo: &Geo, selection: &[bool]) -> Result<Geo> {
    if geo.positions.is_empty() || geo.edges.is_empty() || !selection.iter().any(|&s| s) {
        return Ok(geo.clone());
    }
    let nv = geo.positions.len();
    let ne = geo.edges.len();
    let nf = geo.face_count();
    let nc = geo.corner_verts.len();

    // Map each corner to its face and its two incident edges (prev_edge, curr_edge).
    let mut corner_prev_edge = vec![0usize; nc];
    let mut edge_to_corners: Vec<Vec<usize>> = vec![Vec::new(); ne];
    let mut vert_to_corners: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for f in 0..nf {
        let r = geo.face(f);
        let n = r.len();
        for i in 0..n {
            let c = r.start + i;
            let cp = r.start + (i + n - 1) % n;
            let e = geo.corner_edges[c] as usize;
            let ep = geo.corner_edges[cp] as usize;
            corner_prev_edge[c] = ep;
            edge_to_corners[e].push(c);
            vert_to_corners[geo.corner_verts[c] as usize].push(c);
        }
    }

    // Union-find over corners sharing a vertex across an *unsplit* edge.
    let mut parent: Vec<usize> = (0..nc).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let union = |p: &mut [usize], a: usize, b: usize| {
        let ra = find(p, a);
        let rb = find(p, b);
        if ra != rb {
            p[rb] = ra;
        }
    };

    // For each unsplit edge, connect corners at the same endpoint vertex.
    for e in 0..ne {
        if selection.get(e).copied().unwrap_or(false) {
            continue;
        }
        let cs = &edge_to_corners[e];
        if cs.len() < 2 {
            continue;
        }
        // Each corner `c` in `edge_to_corners[e]` uses edge `e` from `c` to `next(c)`.
        let mut by_v: Vec<(i32, usize)> = Vec::with_capacity(cs.len() * 2);
        for &c in cs {
            by_v.push((geo.corner_verts[c], c));
        }
        // Also find the `next(c)` corners whose `prev_edge == e`.
        for &c in cs {
            // Find face containing c? Use the vertex's corner list below (O(deg)).
            let ev = geo.edges[e];
            let other = if ev[0] == geo.corner_verts[c] {
                ev[1]
            } else {
                ev[0]
            };
            for &oc in &vert_to_corners[other as usize] {
                if corner_prev_edge[oc] == e {
                    by_v.push((other, oc));
                }
            }
        }
        let ev = geo.edges[e];
        for target_v in ev {
            let mut first = None;
            for &(v, c) in &by_v {
                if v == target_v {
                    if let Some(f0) = first {
                        union(&mut parent, f0, c);
                    } else {
                        first = Some(c);
                    }
                }
            }
        }
    }

    // Assign new vertex indices: keep original vertex for the first fan (or loose vertex).
    let mut new_positions = geo.positions.clone();
    let mut vert_src: Vec<usize> = (0..nv).collect();
    let mut new_corner_verts = geo.corner_verts.clone();
    let mut root_to_vert: HashMap<usize, i32> = HashMap::new();
    for (v, cs) in vert_to_corners.iter().enumerate() {
        if cs.is_empty() {
            continue;
        }
        root_to_vert.clear();
        for &c in cs {
            let r = find(&mut parent, c);
            let assigned = if let Some(&id) = root_to_vert.get(&r) {
                id
            } else {
                let id = if root_to_vert.is_empty() {
                    v as i32
                } else {
                    let nid = new_positions.len() as i32;
                    new_positions.push(geo.positions[v]);
                    vert_src.push(v);
                    nid
                };
                root_to_vert.insert(r, id);
                id
            };
            new_corner_verts[c] = assigned;
        }
    }

    // Rebuild edges: split edges get one edge per incident corner; unsplit edges stay shared.
    let mut new_edges = Vec::with_capacity(ne);
    let mut edge_src = Vec::with_capacity(ne);
    let mut new_corner_edges = vec![0i32; nc];
    let mut unsplit_map = vec![-1i32; ne];
    for f in 0..nf {
        let r = geo.face(f);
        let n = r.len();
        for i in 0..n {
            let c = r.start + i;
            let cn = r.start + (i + 1) % n;
            let oe = geo.corner_edges[c] as usize;
            let a = new_corner_verts[c];
            let b = new_corner_verts[cn];
            if selection.get(oe).copied().unwrap_or(false) {
                let id = new_edges.len() as i32;
                new_edges.push([a, b]);
                edge_src.push(oe);
                new_corner_edges[c] = id;
            } else if unsplit_map[oe] >= 0 {
                new_corner_edges[c] = unsplit_map[oe];
            } else {
                let id = new_edges.len() as i32;
                new_edges.push([a, b]);
                edge_src.push(oe);
                unsplit_map[oe] = id;
                new_corner_edges[c] = id;
            }
        }
    }
    // Preserve loose edges (not used by any face).
    for (e, &ev) in geo.edges.iter().enumerate() {
        if edge_to_corners[e].is_empty() {
            new_edges.push(ev);
            edge_src.push(e);
        }
    }

    let mut attrs = Vec::with_capacity(geo.attrs.len());
    for a in &geo.attrs {
        let data = match a.domain {
            Domain::Point => a.data.gather(&vert_src),
            Domain::Edge => a.data.gather(&edge_src),
            Domain::Face | Domain::Corner => a.data.clone(),
            _ => continue,
        };
        attrs.push(Attr {
            name: a.name.clone(),
            domain: a.domain,
            data,
            storage: Storage::Array,
        });
    }
    let weights = if geo.weights.is_empty() {
        Vec::new()
    } else {
        vert_src.iter().map(|&s| geo.weights[s].clone()).collect()
    };
    let out = Geo {
        positions: new_positions,
        edges: new_edges,
        corner_verts: new_corner_verts,
        corner_edges: new_corner_edges,
        face_offsets: geo.face_offsets.clone(),
        attrs,
        groups: geo.groups.clone(),
        weights,
        materials: geo.materials.clone(),
        complete: geo.complete,
        unmodeled: geo.unmodeled.clone(),
        active_uv: geo.active_uv.clone(),
        custom_normals: geo.custom_normals,
        ..Geo::default()
    };
    out.check()?;
    Ok(out)
}

/// `GeometryNodeDualMesh`.
pub(super) fn dual_mesh(geo: &Geo, keep_boundaries: bool) -> Result<Geo> {
    let nf = geo.face_count();
    let nv = geo.positions.len();
    let ne = geo.edges.len();
    if nf == 0 || nv == 0 {
        return Ok(Geo::default());
    }
    // 1. Face centroids become dual vertices 0..nf.
    let mut positions = Vec::with_capacity(nf + if keep_boundaries { ne } else { 0 });
    for f in 0..nf {
        let r = geo.face(f);
        let mut sum = Vec3::ZERO;
        for c in r.clone() {
            sum += Vec3::from_array(geo.positions[geo.corner_verts[c] as usize]);
        }
        positions.push((sum / r.len() as f32).to_array());
    }

    // Build edge -> incident faces and vertex -> incident (face, prev_edge, next_edge).
    let mut edge_faces: Vec<Vec<usize>> = vec![Vec::new(); ne];
    let mut vert_corners: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); nv];
    for f in 0..nf {
        let r = geo.face(f);
        let n = r.len();
        for i in 0..n {
            let c = r.start + i;
            let cp = r.start + (i + n - 1) % n;
            let v = geo.corner_verts[c] as usize;
            let e_next = geo.corner_edges[c] as usize;
            let e_prev = geo.corner_edges[cp] as usize;
            edge_faces[e_next].push(f);
            vert_corners[v].push((f, e_prev, e_next));
        }
    }

    let mut boundary_edge_vert = vec![-1i32; ne];
    let mut boundary_vert_id = vec![-1i32; nv];
    if keep_boundaries {
        for e in 0..ne {
            if edge_faces[e].len() == 1 {
                let [a, b] = geo.edges[e];
                let mid = (Vec3::from_array(geo.positions[a as usize])
                    + Vec3::from_array(geo.positions[b as usize]))
                    * 0.5;
                boundary_edge_vert[e] = positions.len() as i32;
                positions.push(mid.to_array());
            }
        }
    }

    let mut corner_verts = Vec::new();
    let mut face_offsets = vec![0i32];
    for (v, fan) in vert_corners.iter().enumerate() {
        if fan.is_empty() {
            continue;
        }
        // Check if all incident edges are manifold (2 faces) or boundary (1 face).
        let is_non_manifold = fan
            .iter()
            .any(|&(_, ep, en)| edge_faces[ep].len() > 2 || edge_faces[en].len() > 2);
        if is_non_manifold {
            continue;
        }
        let boundary_start = fan.iter().position(|&(_, _, en)| edge_faces[en].len() == 1);
        if let Some(start_idx) = boundary_start {
            if !keep_boundaries {
                continue;
            }
            // Walk open fan from boundary edge `en` to boundary edge `ep`.
            let mut ring = Vec::with_capacity(fan.len() + 3);
            let (f0, mut cur_ep, first_en) = fan[start_idx];
            ring.push(boundary_edge_vert[first_en]);
            ring.push(f0 as i32);
            let mut visited = 1usize;
            while edge_faces[cur_ep].len() == 2 && visited < fan.len() {
                let Some(&(nf_id, nep, _)) = fan.iter().find(|&&(_, _, en)| en == cur_ep) else {
                    break;
                };
                ring.push(nf_id as i32);
                cur_ep = nep;
                visited += 1;
            }
            if edge_faces[cur_ep].len() == 1 {
                ring.push(boundary_edge_vert[cur_ep]);
                // Keep corner vertex if only 1 face touches it (or sharp boundary).
                if fan.len() == 1 {
                    if boundary_vert_id[v] < 0 {
                        boundary_vert_id[v] = positions.len() as i32;
                        positions.push(geo.positions[v]);
                    }
                    ring.push(boundary_vert_id[v]);
                }
            }
            ring.dedup();
            if ring.len() >= 3 && ring.first() != ring.last() {
                corner_verts.extend_from_slice(&ring);
                face_offsets.push(corner_verts.len() as i32);
            }
        } else {
            // Closed fan around interior vertex (ordered CCW matching original face normal).
            let mut ring = Vec::with_capacity(fan.len());
            let (f0, mut cur_ep, _) = fan[0];
            ring.push(f0 as i32);
            while ring.len() < fan.len() {
                let Some(&(nf_id, nep, _)) = fan.iter().find(|&&(_, _, en)| en == cur_ep) else {
                    break;
                };
                if nf_id == f0 {
                    break;
                }
                ring.push(nf_id as i32);
                cur_ep = nep;
            }
            if ring.len() >= 3 {
                corner_verts.extend_from_slice(&ring);
                face_offsets.push(corner_verts.len() as i32);
            }
        }
    }

    if corner_verts.is_empty() {
        return Ok(Geo::default());
    }
    let (edges, corner_edges) = build_edges_from_faces(&corner_verts, &face_offsets);
    let out = Geo {
        positions,
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        materials: geo.materials.clone(),
        complete: true,
        ..Geo::default()
    };
    out.check()?;
    Ok(out)
}

/// `GeometryNodeScaleElements` on `Domain::Face` or `Domain::Edge`.
pub(super) fn scale_elements(
    geo: &mut Geo,
    domain: Domain,
    selection: &[bool],
    scales: &[f32],
    centers: &[[f32; 3]],
    single_axis: bool,
    axes: &[[f32; 3]],
) -> Result<()> {
    let nv = geo.positions.len();
    if nv == 0 {
        return Ok(());
    }
    let scale_pt = |p: Vec3, center: Vec3, s: f32, axis: Vec3| -> Vec3 {
        let d = p - center;
        if single_axis {
            let a = axis.normalize_or_zero();
            let proj = a * d.dot(a);
            center + (d - proj) + proj * s
        } else {
            center + d * s
        }
    };
    // Build connected islands of selected elements sharing vertices (matches Blender's `scale_faces` / `scale_edges`).
    let mut parent: Vec<usize> = (0..nv).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let union = |p: &mut [usize], a: usize, b: usize| {
        let ra = find(p, a);
        let rb = find(p, b);
        if ra != rb {
            p[rb] = ra;
        }
    };
    let mut elem_verts: Vec<(usize, Vec<usize>)> = Vec::new();
    match domain {
        Domain::Face => {
            for f in 0..geo.face_count() {
                if !selection.get(f).copied().unwrap_or(false) {
                    continue;
                }
                let vs: Vec<usize> = geo.corner_verts[geo.face(f)]
                    .iter()
                    .map(|&v| v as usize)
                    .collect();
                for w in vs.windows(2) {
                    union(&mut parent, w[0], w[1]);
                }
                elem_verts.push((f, vs));
            }
        }
        Domain::Edge => {
            for (e, &[a, b]) in geo.edges.iter().enumerate() {
                if !selection.get(e).copied().unwrap_or(false) {
                    continue;
                }
                union(&mut parent, a as usize, b as usize);
                elem_verts.push((e, vec![a as usize, b as usize]));
            }
        }
        _ => bail!("unsupported scale elements domain"),
    }
    if elem_verts.is_empty() {
        return Ok(());
    }
    // Accumulate average center, scale, axis per island.
    struct Island {
        center: Vec3,
        scale: f32,
        axis: Vec3,
        count: usize,
        verts: Vec<usize>,
    }
    let mut islands: HashMap<usize, Island> = HashMap::new();
    let mut seen_vert = vec![false; nv];
    for (ei, vs) in elem_verts {
        let root = find(&mut parent, vs[0]);
        let isl = islands.entry(root).or_insert(Island {
            center: Vec3::ZERO,
            scale: 0.0,
            axis: Vec3::ZERO,
            count: 0,
            verts: Vec::new(),
        });
        isl.center += Vec3::from_array(centers[ei]);
        isl.scale += scales[ei];
        isl.axis += Vec3::from_array(axes[ei]);
        isl.count += 1;
        for v in vs {
            if !seen_vert[v] {
                seen_vert[v] = true;
                isl.verts.push(v);
            }
        }
    }
    for isl in islands.values() {
        let inv = 1.0 / isl.count as f32;
        let c = isl.center * inv;
        let s = isl.scale * inv;
        let a = isl.axis * inv;
        for &v in &isl.verts {
            let p = Vec3::from_array(geo.positions[v]);
            geo.positions[v] = scale_pt(p, c, s, a).to_array();
        }
    }
    Ok(())
}

fn geo_to_manifold(geo: &Geo) -> Result<Option<Manifold>> {
    if geo.positions.is_empty() || geo.face_count() == 0 {
        return Ok(None);
    }
    let mut vert_properties = Vec::with_capacity(geo.positions.len() * 3);
    for p in &geo.positions {
        vert_properties.extend_from_slice(p);
    }
    let mut tri_verts = Vec::with_capacity(geo.face_count() * 6);
    let mut face_tris = Vec::new();
    for f in 0..geo.face_count() {
        let vs = &geo.corner_verts[geo.face(f)];
        if vs.len() == 3 {
            tri_verts.extend_from_slice(&[vs[0] as u32, vs[1] as u32, vs[2] as u32]);
        } else {
            crate::triangulate::triangles(
                vs.len(),
                |i| geo.positions[vs[i] as usize],
                &mut face_tris,
            )?;
            for &[a, b, c] in &face_tris {
                tri_verts.extend_from_slice(&[vs[a] as u32, vs[b] as u32, vs[c] as u32]);
            }
        }
    }
    if tri_verts.is_empty() {
        return Ok(None);
    }
    let gl = MeshGL {
        num_prop: 3,
        vert_properties,
        tri_verts,
        ..Default::default()
    };
    let solid = Manifold::from_mesh_gl(&gl);
    ensure!(
        solid.status() == ManifoldError::NoError,
        "mesh boolean requires manifold input: {}",
        solid.status()
    );
    Ok(Some(solid))
}

/// `GeometryNodeMeshBoolean`. `op`: 0 = INTERSECT, 1 = UNION, 2 = DIFFERENCE.
pub(super) fn mesh_boolean(
    op: i32,
    mesh1: Option<&Geo>,
    mesh2s: &[&Geo],
) -> Result<Geo> {
    let result: Option<Manifold> = match op {
        // INTERSECT
        0 => {
            let mut acc: Option<Manifold> = None;
            let mut started = false;
            for g in mesh2s {
                let Some(s) = geo_to_manifold(g)? else {
                    return Ok(Geo::default());
                };
                acc = Some(if let Some(cur) = acc {
                    let r = cur.boolean(&s, OpType::Intersect);
                    ensure!(r.status() == ManifoldError::NoError, "boolean intersect failed");
                    r
                } else {
                    s
                });
                started = true;
            }
            if !started {
                return Ok(Geo::default());
            }
            acc
        }
        // UNION
        1 => {
            let mut acc: Option<Manifold> = None;
            for g in mesh2s {
                let Some(s) = geo_to_manifold(g)? else {
                    continue;
                };
                acc = Some(if let Some(cur) = acc {
                    let r = cur.boolean(&s, OpType::Add);
                    ensure!(r.status() == ManifoldError::NoError, "boolean union failed");
                    r
                } else {
                    s
                });
            }
            acc
        }
        // DIFFERENCE
        _ => {
            let Some(m1) = mesh1 else {
                return Ok(Geo::default());
            };
            let Some(mut acc) = geo_to_manifold(m1)? else {
                return Ok(Geo::default());
            };
            for g in mesh2s {
                let Some(s) = geo_to_manifold(g)? else {
                    continue;
                };
                acc = acc.boolean(&s, OpType::Subtract);
                ensure!(acc.status() == ManifoldError::NoError, "boolean difference failed");
            }
            Some(acc)
        }
    };
    let Some(solid) = result else {
        return Ok(Geo::default());
    };
    if solid.is_empty() {
        return Ok(Geo::default());
    }
    let gl = solid.get_mesh_gl(-1);
    let stride = gl.num_prop.max(3) as usize;
    let nv = gl.vert_properties.len() / stride;
    let mut positions = Vec::with_capacity(nv);
    for i in 0..nv {
        let b = i * stride;
        positions.push([
            gl.vert_properties[b],
            gl.vert_properties[b + 1],
            gl.vert_properties[b + 2],
        ]);
    }
    let nt = gl.tri_verts.len() / 3;
    let mut corner_verts = Vec::with_capacity(nt * 3);
    let mut face_offsets = Vec::with_capacity(nt + 1);
    face_offsets.push(0);
    for t in gl.tri_verts.as_chunks::<3>().0 {
        if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
            continue;
        }
        corner_verts.extend_from_slice(&[t[0] as i32, t[1] as i32, t[2] as i32]);
        face_offsets.push(corner_verts.len() as i32);
    }
    if corner_verts.is_empty() {
        return Ok(Geo::default());
    }
    let (edges, corner_edges) = build_edges_from_faces(&corner_verts, &face_offsets);
    let materials = mesh1
        .or_else(|| mesh2s.first().copied())
        .map(|g| g.materials.clone())
        .unwrap_or_default();
    let out = Geo {
        positions,
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        materials,
        complete: true,
        ..Geo::default()
    };
    out.check()?;
    Ok(out)
}

/// `GeometryNodeTriangulate`.
pub(super) fn triangulate_mesh(geo: &Geo, selection: &[bool]) -> Result<Geo> {
    if geo.face_count() == 0 {
        return Ok(geo.clone());
    }
    let mut corner_verts = Vec::with_capacity(geo.corner_verts.len() * 2);
    let mut face_offsets = vec![0i32];
    let mut face_src = Vec::new();
    let mut corner_src = Vec::new();
    let mut tris = Vec::new();
    for f in 0..geo.face_count() {
        let r = geo.face(f);
        let n = r.len();
        if n == 3 || !selection.get(f).copied().unwrap_or(true) {
            for c in r {
                corner_verts.push(geo.corner_verts[c]);
                corner_src.push(c);
            }
            face_offsets.push(corner_verts.len() as i32);
            face_src.push(f);
        } else {
            crate::triangulate::triangles(
                n,
                |i| geo.positions[geo.corner_verts[r.start + i] as usize],
                &mut tris,
            )?;
            for &[a, b, c] in &tris {
                for k in [a, b, c] {
                    let ci = r.start + k;
                    corner_verts.push(geo.corner_verts[ci]);
                    corner_src.push(ci);
                }
                face_offsets.push(corner_verts.len() as i32);
                face_src.push(f);
            }
        }
    }
    let (edges, corner_edges) = build_edges_from_faces(&corner_verts, &face_offsets);
    let mut attrs = Vec::new();
    for a in &geo.attrs {
        let data = match a.domain {
            Domain::Point => a.data.clone(),
            Domain::Face => a.data.gather(&face_src),
            Domain::Corner => a.data.gather(&corner_src),
            _ => continue,
        };
        attrs.push(Attr {
            name: a.name.clone(),
            domain: a.domain,
            data,
            storage: Storage::Array,
        });
    }
    let out = Geo {
        positions: geo.positions.clone(),
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        attrs,
        groups: geo.groups.clone(),
        weights: geo.weights.clone(),
        materials: geo.materials.clone(),
        complete: geo.complete,
        active_uv: geo.active_uv.clone(),
        custom_normals: geo.custom_normals,
        ..Geo::default()
    };
    out.check()?;
    Ok(out)
}

/// Extract a single element `idx` from `geo` on `domain` (used by For-Each Element Zone).
pub(super) fn extract_single_element(geo: &Geo, domain: Domain, idx: usize) -> Result<Geo> {
    match domain {
        Domain::Point => {
            if let Some(curves) = &geo.curves
                && geo.positions.is_empty()
            {
                let p = curves.positions[idx];
                return Ok(Geo {
                    positions: vec![p],
                    cloud: true,
                    complete: true,
                    ..Geo::default()
                });
            }
            let mut attrs = Vec::new();
            for a in &geo.attrs {
                if a.domain == Domain::Point {
                    attrs.push(Attr {
                        name: a.name.clone(),
                        domain: Domain::Point,
                        data: a.data.gather(&[idx]),
                        storage: Storage::Single,
                    });
                }
            }
            Ok(Geo {
                positions: vec![geo.positions[idx]],
                cloud: geo.cloud,
                attrs,
                complete: geo.complete,
                ..Geo::default()
            })
        }
        Domain::Edge => {
            let [a, b] = geo.edges[idx];
            let mut attrs = Vec::new();
            for attr in &geo.attrs {
                match attr.domain {
                    Domain::Point => attrs.push(Attr {
                        name: attr.name.clone(),
                        domain: Domain::Point,
                        data: attr.data.gather(&[a as usize, b as usize]),
                        storage: Storage::Array,
                    }),
                    Domain::Edge => attrs.push(Attr {
                        name: attr.name.clone(),
                        domain: Domain::Edge,
                        data: attr.data.gather(&[idx]),
                        storage: Storage::Single,
                    }),
                    _ => {}
                }
            }
            Ok(Geo {
                positions: vec![geo.positions[a as usize], geo.positions[b as usize]],
                edges: vec![[0, 1]],
                attrs,
                complete: geo.complete,
                ..Geo::default()
            })
        }
        Domain::Face => {
            let r = geo.face(idx);
            let n = r.len();
            let v_src: Vec<usize> = r.clone().map(|c| geo.corner_verts[c] as usize).collect();
            let e_src: Vec<usize> = r.clone().map(|c| geo.corner_edges[c] as usize).collect();
            let c_src: Vec<usize> = r.collect();
            let positions = v_src.iter().map(|&v| geo.positions[v]).collect();
            let edges = (0..n).map(|i| [i as i32, ((i + 1) % n) as i32]).collect();
            let corner_verts = (0..n as i32).collect();
            let corner_edges = (0..n as i32).collect();
            let mut attrs = Vec::new();
            for attr in &geo.attrs {
                let data = match attr.domain {
                    Domain::Point => attr.data.gather(&v_src),
                    Domain::Edge => attr.data.gather(&e_src),
                    Domain::Face => attr.data.gather(&[idx]),
                    Domain::Corner => attr.data.gather(&c_src),
                    _ => continue,
                };
                attrs.push(Attr {
                    name: attr.name.clone(),
                    domain: attr.domain,
                    data,
                    storage: Storage::Array,
                });
            }
            Ok(Geo {
                positions,
                edges,
                corner_verts,
                corner_edges,
                face_offsets: vec![0, n as i32],
                attrs,
                materials: geo.materials.clone(),
                complete: geo.complete,
                custom_normals: geo.custom_normals,
                ..Geo::default()
            })
        }
        Domain::Corner => {
            let v = geo.corner_verts[idx] as usize;
            Ok(Geo {
                positions: vec![geo.positions[v]],
                complete: geo.complete,
                ..Geo::default()
            })
        }
        Domain::Curve => {
            let Some(curves) = &geo.curves else {
                return Ok(Geo::default());
            };
            let mut keep = vec![false; curves.curve_count()];
            if idx < keep.len() {
                keep[idx] = true;
            }
            Ok(Geo {
                curves: Some(curves.extract_curves(&keep)),
                complete: true,
                ..Geo::default()
            })
        }
        Domain::Instance => {
            let Some(inst) = &geo.instances else {
                return Ok(Geo::default());
            };
            let attrs = inst
                .attrs
                .iter()
                .map(|a| Attr {
                    name: a.name.clone(),
                    domain: a.domain,
                    data: a.data.gather(&[idx]),
                    storage: Storage::Single,
                })
                .collect();
            Ok(Geo {
                instances: Some(Instances {
                    references: inst.references.clone(),
                    handles: vec![inst.handles[idx]],
                    transforms: vec![inst.transforms[idx]],
                    attrs,
                }),
                complete: true,
                ..Geo::default()
            })
        }
    }
}

/// `GeometryNodeDuplicateElements`.
pub(super) fn duplicate_elements(
    geo: &Geo,
    domain: Domain,
    selection: &[bool],
    amounts: &[i32],
    dup_attr_name: &str,
    budget: &mut usize,
) -> Result<Geo> {
    let mut parts = Vec::new();
    let mut dup_indices = Vec::new();
    let count = geo.domain_size(domain);
    for i in 0..count {
        if !selection.get(i).copied().unwrap_or(false) {
            continue;
        }
        let amt = amounts.get(i).copied().unwrap_or(1).max(0) as usize;
        if amt == 0 {
            continue;
        }
        let elem = extract_single_element(geo, domain, i)?;
        for d in 0..amt {
            parts.push(elem.clone());
            dup_indices.push(d as i32);
        }
    }
    if parts.is_empty() {
        return Ok(Geo::default());
    }
    let refs: Vec<&Geo> = parts.iter().collect();
    let mut out = Geo::join(&refs, budget)?;
    if domain == Domain::Curve {
        if let Some(c) = &mut out.curves {
            c.set_attr(dup_attr_name, Domain::Curve, Data::Int(dup_indices), Storage::Array);
        }
    } else if domain == Domain::Instance {
        if let Some(inst) = &mut out.instances {
            inst.attrs.push(Attr {
                name: dup_attr_name.to_owned(),
                domain: Domain::Point,
                data: Data::Int(dup_indices),
                storage: Storage::Array,
            });
        }
    } else if out.domain_size(domain) == dup_indices.len() {
        out.set_attr(dup_attr_name, domain, Data::Int(dup_indices), Storage::Array);
    }
    Ok(out)
}

/// `GeometryNodeTranslateInstances`.
pub(super) fn translate_instances(
    inst: &mut Instances,
    selection: &[bool],
    translations: &[[f32; 3]],
    local_space: &[bool],
) {
    for (i, t) in inst.transforms.iter_mut().enumerate() {
        if !selection.get(i).copied().unwrap_or(true) {
            continue;
        }
        let tr = Mat4::from_translation(Vec3::from_array(translations[i]));
        if local_space.get(i).copied().unwrap_or(true) {
            *t *= tr;
        } else {
            *t = tr * *t;
        }
    }
}

/// `GeometryNodeRotateInstances`.
pub(super) fn rotate_instances(
    inst: &mut Instances,
    selection: &[bool],
    rotations: &[Quat],
    pivots: &[[f32; 3]],
    local_space: &[bool],
) {
    for (i, t) in inst.transforms.iter_mut().enumerate() {
        if !selection.get(i).copied().unwrap_or(true) {
            continue;
        }
        let rot = Mat4::from_quat(rotations[i]);
        let piv = Vec3::from_array(pivots[i]);
        let xform = Mat4::from_translation(piv) * rot * Mat4::from_translation(-piv);
        if local_space.get(i).copied().unwrap_or(true) {
            *t *= xform;
        } else {
            *t = xform * *t;
        }
    }
}

/// `GeometryNodeScaleInstances`.
pub(super) fn scale_instances(
    inst: &mut Instances,
    selection: &[bool],
    scales: &[[f32; 3]],
    centers: &[[f32; 3]],
    local_space: &[bool],
) {
    for (i, t) in inst.transforms.iter_mut().enumerate() {
        if !selection.get(i).copied().unwrap_or(true) {
            continue;
        }
        let sc = Mat4::from_scale(Vec3::from_array(scales[i]));
        let ctr = Vec3::from_array(centers[i]);
        let xform = Mat4::from_translation(ctr) * sc * Mat4::from_translation(-ctr);
        if local_space.get(i).copied().unwrap_or(true) {
            *t *= xform;
        } else {
            *t = xform * *t;
        }
    }
}

/// `GeometryNodeBoundBox`: returns `(box_geo, min, max)`.
pub(super) fn bound_box(geo: &Geo, use_radius: bool) -> Result<(Geo, [f32; 3], [f32; 3])> {
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    let radii = if use_radius {
        geo.attr("radius").and_then(|a| match &a.data {
            Data::Float(v) if a.domain == Domain::Point => Some(v.as_slice()),
            _ => None,
        })
    } else {
        None
    };
    for (i, p) in geo.positions.iter().enumerate() {
        let v = Vec3::from_array(*p);
        let r = radii.and_then(|rs| rs.get(i).copied()).unwrap_or(0.0).max(0.0);
        mn = mn.min(v - Vec3::splat(r));
        mx = mx.max(v + Vec3::splat(r));
    }
    if let Some(c) = &geo.curves {
        for (i, p) in c.positions.iter().enumerate() {
            let v = Vec3::from_array(*p);
            let r = if use_radius { c.radii[i].max(0.0) } else { 0.0 };
            mn = mn.min(v - Vec3::splat(r));
            mx = mx.max(v + Vec3::splat(r));
        }
    }
    if let Some(vol) = &geo.volume {
        for (_, g) in &vol.grids {
            if let Some((a, b)) = g.world_bounds() {
                mn = mn.min(a);
                mx = mx.max(b);
            }
        }
    }
    if !mn.is_finite() {
        return Ok((Geo::default(), [0.0; 3], [0.0; 3]));
    }
    let size = (mx - mn).to_array();
    let center = (mn + mx) * 0.5;
    let mut cube = mesh_cube(size, 2, 2, 2, None)?;
    for p in &mut cube.positions {
        p[0] += center.x;
        p[1] += center.y;
        p[2] += center.z;
    }
    Ok((cube, mn.to_array(), mx.to_array()))
}

/// `GeometryNodeMeshCube`.
pub(super) fn mesh_cube(
    size: [f32; 3],
    vx: i32,
    vy: i32,
    vz: i32,
    uv_name: Option<&str>,
) -> Result<Geo> {
    let nx = vx.max(2) as usize;
    let ny = vy.max(2) as usize;
    let nz = vz.max(2) as usize;
    let hx = size[0] * 0.5;
    let hy = size[1] * 0.5;
    let hz = size[2] * 0.5;
    if nx == 2 && ny == 2 && nz == 2 {
        // Exact Blender 5.3 `GeometryNodeMeshCube` vertex, edge, and face order.
        let positions = vec![
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [-hx, hy, -hz],
            [hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [-hx, hy, hz],
            [hx, hy, hz],
        ];
        let edges = vec![
            [0, 1], [0, 2], [2, 3], [1, 3],
            [0, 4], [1, 5], [4, 5], [4, 6],
            [5, 7], [6, 7], [2, 6], [3, 7],
        ];
        let quads = [
            [0, 2, 3, 1], // -Z
            [0, 1, 5, 4], // -Y
            [4, 5, 7, 6], // +Z
            [2, 6, 7, 3], // +Y
            [0, 4, 6, 2], // -X
            [1, 3, 7, 5], // +X
        ];
        let mut corner_verts = Vec::with_capacity(24);
        let mut corner_edges = Vec::with_capacity(24);
        let mut face_offsets = vec![0i32];
        let mut uvs = Vec::with_capacity(24);
        for q in quads {
            corner_verts.extend_from_slice(&q);
            for i in 0..4 {
                let (a, b) = (q[i], q[(i + 1) % 4]);
                let ei = edges
                    .iter()
                    .position(|&e| e == [a, b] || e == [b, a])
                    .unwrap() as i32;
                corner_edges.push(ei);
            }
            face_offsets.push(corner_verts.len() as i32);
            uvs.extend_from_slice(&[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ]);
        }
        let mut attrs = Vec::new();
        if let Some(name) = uv_name {
            attrs.push(Attr {
                name: name.to_owned(),
                domain: Domain::Corner,
                data: Data::Vector(uvs),
                storage: Storage::Array,
            });
        }
        return Ok(Geo {
            positions,
            edges,
            corner_verts,
            corner_edges,
            face_offsets,
            attrs,
            complete: true,
            ..Geo::default()
        });
    }
    // General subdivided box: deduplicate vertices by integer (ix, iy, iz) on the boundary.
    let mut vmap: HashMap<(usize, usize, usize), i32> = HashMap::new();
    let mut positions = Vec::new();
    let mut get_v = |ix: usize, iy: usize, iz: usize| -> i32 {
        *vmap.entry((ix, iy, iz)).or_insert_with(|| {
            let x = -hx + size[0] * (ix as f32 / (nx - 1) as f32);
            let y = -hy + size[1] * (iy as f32 / (ny - 1) as f32);
            let z = -hz + size[2] * (iz as f32 / (nz - 1) as f32);
            let id = positions.len() as i32;
            positions.push([x, y, z]);
            id
        })
    };
    let mut corner_verts = Vec::new();
    let mut face_offsets = vec![0i32];
    let mut push_q = |q: [i32; 4]| {
        corner_verts.extend_from_slice(&q);
        face_offsets.push(corner_verts.len() as i32);
    };
    // -Z and +Z
    for iy in 0..ny - 1 {
        for ix in 0..nx - 1 {
            push_q([
                get_v(ix, iy, 0),
                get_v(ix, iy + 1, 0),
                get_v(ix + 1, iy + 1, 0),
                get_v(ix + 1, iy, 0),
            ]);
            push_q([
                get_v(ix, iy, nz - 1),
                get_v(ix + 1, iy, nz - 1),
                get_v(ix + 1, iy + 1, nz - 1),
                get_v(ix, iy + 1, nz - 1),
            ]);
        }
    }
    // -Y and +Y
    for iz in 0..nz - 1 {
        for ix in 0..nx - 1 {
            push_q([
                get_v(ix, 0, iz),
                get_v(ix + 1, 0, iz),
                get_v(ix + 1, 0, iz + 1),
                get_v(ix, 0, iz + 1),
            ]);
            push_q([
                get_v(ix, ny - 1, iz),
                get_v(ix, ny - 1, iz + 1),
                get_v(ix + 1, ny - 1, iz + 1),
                get_v(ix + 1, ny - 1, iz),
            ]);
        }
    }
    // -X and +X
    for iz in 0..nz - 1 {
        for iy in 0..ny - 1 {
            push_q([
                get_v(0, iy, iz),
                get_v(0, iy, iz + 1),
                get_v(0, iy + 1, iz + 1),
                get_v(0, iy + 1, iz),
            ]);
            push_q([
                get_v(nx - 1, iy, iz),
                get_v(nx - 1, iy + 1, iz),
                get_v(nx - 1, iy + 1, iz + 1),
                get_v(nx - 1, iy, iz + 1),
            ]);
        }
    }
    let (edges, corner_edges) = build_edges_from_faces(&corner_verts, &face_offsets);
    let mut attrs = Vec::new();
    if let Some(name) = uv_name {
        attrs.push(Attr {
            name: name.to_owned(),
            domain: Domain::Corner,
            data: Data::Vector(vec![[0.0; 3]; corner_verts.len()]),
            storage: Storage::Array,
        });
    }
    Ok(Geo {
        positions,
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        attrs,
        complete: true,
        ..Geo::default()
    })
}

/// `GeometryNodeMeshGrid`.
pub(super) fn mesh_grid(
    size_x: f32,
    size_y: f32,
    vx: i32,
    vy: i32,
    uv_name: Option<&str>,
) -> Geo {
    let nx = vx.max(1) as usize;
    let ny = vy.max(1) as usize;
    let mut positions = Vec::with_capacity(nx * ny);
    for ix in 0..nx {
        let x = if nx == 1 {
            0.0
        } else {
            -0.5 * size_x + size_x * (ix as f32 / (nx - 1) as f32)
        };
        for iy in 0..ny {
            let y = if ny == 1 {
                0.0
            } else {
                -0.5 * size_y + size_y * (iy as f32 / (ny - 1) as f32)
            };
            positions.push([x, y, 0.0]);
        }
    }
    let mut corner_verts = Vec::new();
    let mut face_offsets = vec![0i32];
    let mut uvs = Vec::new();
    if nx >= 2 && ny >= 2 {
        for ix in 0..nx - 1 {
            for iy in 0..ny - 1 {
                let v00 = (ix * ny + iy) as i32;
                let v10 = ((ix + 1) * ny + iy) as i32;
                let v11 = ((ix + 1) * ny + iy + 1) as i32;
                let v01 = (ix * ny + iy + 1) as i32;
                corner_verts.extend_from_slice(&[v00, v10, v11, v01]);
                face_offsets.push(corner_verts.len() as i32);
                if uv_name.is_some() {
                    let u0 = ix as f32 / (nx - 1) as f32;
                    let u1 = (ix + 1) as f32 / (nx - 1) as f32;
                    let v0 = iy as f32 / (ny - 1) as f32;
                    let v1 = (iy + 1) as f32 / (ny - 1) as f32;
                    uvs.extend_from_slice(&[
                        [u0, v0, 0.0],
                        [u1, v0, 0.0],
                        [u1, v1, 0.0],
                        [u0, v1, 0.0],
                    ]);
                }
            }
        }
    }
    let (edges, corner_edges) = if corner_verts.is_empty() {
        let mut es = Vec::new();
        for i in 0..positions.len().saturating_sub(1) {
            es.push([i as i32, i as i32 + 1]);
        }
        (es, Vec::new())
    } else {
        build_edges_from_faces(&corner_verts, &face_offsets)
    };
    let mut attrs = Vec::new();
    if let Some(name) = uv_name {
        attrs.push(Attr {
            name: name.to_owned(),
            domain: Domain::Corner,
            data: Data::Vector(uvs),
            storage: Storage::Array,
        });
    }
    Geo {
        positions,
        edges,
        corner_verts: corner_verts.clone(),
        corner_edges,
        face_offsets: if corner_verts.is_empty() {
            Vec::new()
        } else {
            face_offsets
        },
        attrs,
        complete: true,
        ..Geo::default()
    }
}

/// `GeometryNodeMeshLine`. `mode`: 0 = END_POINTS, 1 = OFFSET. `count_mode`: 0 = TOTAL, 1 = RESOLUTION.
pub(super) fn mesh_line(
    mode: i64,
    count_mode: i64,
    count: i32,
    resolution: f32,
    start: [f32; 3],
    offset: [f32; 3],
) -> Geo {
    let s = Vec3::from_array(start);
    let o = Vec3::from_array(offset);
    let (n, step) = if mode == 1 {
        (count.max(1) as usize, o)
    } else if count_mode == 1 {
        let len = (o - s).length();
        let r = resolution.max(1e-5);
        let segs = (len / r).floor().max(1.0) as usize;
        (segs + 1, (o - s) / segs as f32)
    } else {
        let n = count.max(1) as usize;
        let step = if n > 1 { (o - s) / (n - 1) as f32 } else { Vec3::ZERO };
        (n, step)
    };
    let positions: Vec<[f32; 3]> = (0..n).map(|i| (s + step * i as f32).to_array()).collect();
    let edges: Vec<[i32; 2]> = (0..n.saturating_sub(1))
        .map(|i| [i as i32, i as i32 + 1])
        .collect();
    Geo {
        positions,
        edges,
        complete: true,
        ..Geo::default()
    }
}

/// `GeometryNodeMeshCircle`. `fill_type`: 0 = NONE, 1 = NGON, 2 = TRIANGLE_FAN.
pub(super) fn mesh_circle(vertices: i32, radius: f32, fill_type: i64) -> Geo {
    let n = vertices.max(3) as usize;
    let mut positions: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            let a = (i as f32 / n as f32) * TAU;
            [a.cos() * radius, a.sin() * radius, 0.0]
        })
        .collect();
    match fill_type {
        1 => {
            let corner_verts: Vec<i32> = (0..n as i32).collect();
            let face_offsets = vec![0, n as i32];
            let (edges, corner_edges) = build_edges_from_faces(&corner_verts, &face_offsets);
            Geo {
                positions,
                edges,
                corner_verts,
                corner_edges,
                face_offsets,
                complete: true,
                ..Geo::default()
            }
        }
        2 => {
            let center = positions.len() as i32;
            positions.push([0.0; 3]);
            let mut corner_verts = Vec::with_capacity(n * 3);
            let mut face_offsets = vec![0i32];
            for i in 0..n {
                corner_verts.extend_from_slice(&[i as i32, ((i + 1) % n) as i32, center]);
                face_offsets.push(corner_verts.len() as i32);
            }
            let (edges, corner_edges) = build_edges_from_faces(&corner_verts, &face_offsets);
            Geo {
                positions,
                edges,
                corner_verts,
                corner_edges,
                face_offsets,
                complete: true,
                ..Geo::default()
            }
        }
        _ => {
            let edges = (0..n).map(|i| [i as i32, ((i + 1) % n) as i32]).collect();
            Geo {
                positions,
                edges,
                complete: true,
                ..Geo::default()
            }
        }
    }
}

/// `GeometryNodeMeshCone` / `GeometryNodeMeshCylinder`.
#[allow(clippy::too_many_arguments)]
pub(super) fn mesh_cone(
    vertices: i32,
    side_segments: i32,
    radius_top: f32,
    radius_bottom: f32,
    depth: f32,
    fill_type: i64,
    anon_prefix: Option<&str>,
) -> Geo {
    let n = vertices.max(3) as usize;
    let segs = side_segments.max(1) as usize;
    let hz = depth * 0.5;
    let mut positions = Vec::new();
    let mut corner_verts = Vec::new();
    let mut face_offsets = vec![0i32];
    let mut top_sel = Vec::new();
    let mut side_sel = Vec::new();
    let mut bot_sel = Vec::new();

    let top_apex = radius_top.abs() <= 1e-8;
    let bot_apex = radius_bottom.abs() <= 1e-8;
    let mut ring_start = Vec::with_capacity(segs + 1);
    for s in 0..=segs {
        let t = s as f32 / segs as f32;
        let z = -hz + depth * t;
        let r = radius_bottom + (radius_top - radius_bottom) * t;
        let is_apex = (s == 0 && bot_apex) || (s == segs && top_apex);
        ring_start.push((positions.len() as i32, is_apex));
        if is_apex {
            positions.push([0.0, 0.0, z]);
        } else {
            for i in 0..n {
                let a = (i as f32 / n as f32) * TAU;
                positions.push([a.cos() * r, a.sin() * r, z]);
            }
        }
    }
    for s in 0..segs {
        let (b0, a0) = ring_start[s];
        let (b1, a1) = ring_start[s + 1];
        if a0 && a1 {
            continue;
        }
        for i in 0..n {
            let inx = (i + 1) % n;
            if a0 {
                corner_verts.extend_from_slice(&[b0, b1 + inx as i32, b1 + i as i32]);
            } else if a1 {
                corner_verts.extend_from_slice(&[b0 + i as i32, b0 + inx as i32, b1]);
            } else {
                corner_verts.extend_from_slice(&[
                    b0 + i as i32,
                    b0 + inx as i32,
                    b1 + inx as i32,
                    b1 + i as i32,
                ]);
            }
            face_offsets.push(corner_verts.len() as i32);
            top_sel.push(false);
            side_sel.push(true);
            bot_sel.push(false);
        }
    }
    if fill_type != 0 {
        if !bot_apex {
            let b0 = ring_start[0].0;
            if fill_type == 2 {
                let c = positions.len() as i32;
                positions.push([0.0, 0.0, -hz]);
                for i in 0..n {
                    corner_verts.extend_from_slice(&[b0 + ((i + 1) % n) as i32, b0 + i as i32, c]);
                    face_offsets.push(corner_verts.len() as i32);
                    top_sel.push(false);
                    side_sel.push(false);
                    bot_sel.push(true);
                }
            } else {
                for i in (0..n).rev() {
                    corner_verts.push(b0 + i as i32);
                }
                face_offsets.push(corner_verts.len() as i32);
                top_sel.push(false);
                side_sel.push(false);
                bot_sel.push(true);
            }
        }
        if !top_apex {
            let b1 = ring_start[segs].0;
            if fill_type == 2 {
                let c = positions.len() as i32;
                positions.push([0.0, 0.0, hz]);
                for i in 0..n {
                    corner_verts.extend_from_slice(&[b1 + i as i32, b1 + ((i + 1) % n) as i32, c]);
                    face_offsets.push(corner_verts.len() as i32);
                    top_sel.push(true);
                    side_sel.push(false);
                    bot_sel.push(false);
                }
            } else {
                for i in 0..n {
                    corner_verts.push(b1 + i as i32);
                }
                face_offsets.push(corner_verts.len() as i32);
                top_sel.push(true);
                side_sel.push(false);
                bot_sel.push(false);
            }
        }
    }
    let (edges, corner_edges) = build_edges_from_faces(&corner_verts, &face_offsets);
    let mut attrs = Vec::new();
    if let Some(prefix) = anon_prefix {
        attrs.push(Attr {
            name: format!("{prefix}Top"),
            domain: Domain::Face,
            data: Data::Bool(top_sel),
            storage: Storage::Array,
        });
        attrs.push(Attr {
            name: format!("{prefix}Side"),
            domain: Domain::Face,
            data: Data::Bool(side_sel),
            storage: Storage::Array,
        });
        attrs.push(Attr {
            name: format!("{prefix}Bottom"),
            domain: Domain::Face,
            data: Data::Bool(bot_sel),
            storage: Storage::Array,
        });
    }
    Geo {
        positions,
        edges,
        corner_verts: corner_verts.clone(),
        corner_edges,
        face_offsets: if corner_verts.is_empty() {
            Vec::new()
        } else {
            face_offsets
        },
        attrs,
        complete: true,
        ..Geo::default()
    }
}

/// `GeometryNodeMeshIcoSphere`.
pub(super) fn mesh_ico_sphere(radius: f32, subdivisions: i32) -> Geo {
    let phi = (1.0 + 5.0f32.sqrt()) * 0.5;
    let raw = [
        [-1.0, phi, 0.0], [1.0, phi, 0.0], [-1.0, -phi, 0.0], [1.0, -phi, 0.0],
        [0.0, -1.0, phi], [0.0, 1.0, phi], [0.0, -1.0, -phi], [0.0, 1.0, -phi],
        [phi, 0.0, -1.0], [phi, 0.0, 1.0], [-phi, 0.0, -1.0], [-phi, 0.0, 1.0],
    ];
    let mut verts: Vec<Vec3> = raw.iter().map(|&p| Vec3::from_array(p).normalize()).collect();
    let mut tris: Vec<[i32; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    let subs = (subdivisions.max(1) - 1) as usize;
    for _ in 0..subs {
        let mut mid_cache: HashMap<u64, i32> = HashMap::new();
        let mut next = Vec::with_capacity(tris.len() * 4);
        let mut mid = |a: i32, b: i32, verts: &mut Vec<Vec3>| -> i32 {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let key = ((lo as u32 as u64) << 32) | (hi as u32 as u64);
            *mid_cache.entry(key).or_insert_with(|| {
                let m = (verts[a as usize] + verts[b as usize]).normalize();
                let id = verts.len() as i32;
                verts.push(m);
                id
            })
        };
        for [a, b, c] in tris {
            let ab = mid(a, b, &mut verts);
            let bc = mid(b, c, &mut verts);
            let ca = mid(c, a, &mut verts);
            next.extend_from_slice(&[[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        tris = next;
    }
    let positions: Vec<[f32; 3]> = verts.into_iter().map(|v| (v * radius).to_array()).collect();
    let mut corner_verts = Vec::with_capacity(tris.len() * 3);
    let mut face_offsets = Vec::with_capacity(tris.len() + 1);
    face_offsets.push(0);
    for t in tris {
        corner_verts.extend_from_slice(&t);
        face_offsets.push(corner_verts.len() as i32);
    }
    let (edges, corner_edges) = build_edges_from_faces(&corner_verts, &face_offsets);
    Geo {
        positions,
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        complete: true,
        ..Geo::default()
    }
}

/// `GeometryNodeInputMeshEdgeAngle`: `(unsigned, signed)` per edge.
pub(super) fn mesh_edge_angles(geo: &Geo) -> (Vec<f32>, Vec<f32>) {
    let ne = geo.edges.len();
    let mut ef: Vec<[i32; 2]> = vec![[-1, -1]; ne];
    let mut ec = vec![0u8; ne];
    for f in 0..geo.face_count() {
        for c in geo.face(f) {
            let e = geo.corner_edges[c] as usize;
            if ec[e] < 2 {
                ef[e][ec[e] as usize] = f as i32;
            }
            ec[e] = ec[e].saturating_add(1);
        }
    }
    let fnrms = geo.face_normals();
    let mut unsigned = vec![0.0f32; ne];
    let mut signed = vec![0.0f32; ne];
    for e in 0..ne {
        if ec[e] != 2 {
            continue;
        }
        let f0 = ef[e][0] as usize;
        let f1 = ef[e][1] as usize;
        let n0 = Vec3::from_array(fnrms[f0]);
        let n1 = Vec3::from_array(fnrms[f1]);
        let ang = n0.dot(n1).clamp(-1.0, 1.0).acos();
        unsigned[e] = ang;
        let [va, vb] = geo.edges[e];
        let edge_vec = Vec3::from_array(geo.positions[vb as usize])
            - Vec3::from_array(geo.positions[va as usize]);
        let s = if n0.cross(n1).dot(edge_vec) < 0.0 {
            -ang
        } else {
            ang
        };
        signed[e] = s;
    }
    (unsigned, signed)
}

/// `GeometryNodeInputMeshFaceArea`.
pub(super) fn mesh_face_areas(geo: &Geo) -> Vec<f32> {
    (0..geo.face_count())
        .map(|f| {
            let r = geo.face(f);
            if r.len() < 3 {
                return 0.0;
            }
            let p0 = Vec3::from_array(geo.positions[geo.corner_verts[r.start] as usize]);
            let mut sum = Vec3::ZERO;
            for c in (r.start + 1)..(r.end - 1) {
                let p1 = Vec3::from_array(geo.positions[geo.corner_verts[c] as usize]);
                let p2 = Vec3::from_array(geo.positions[geo.corner_verts[c + 1] as usize]);
                sum += (p1 - p0).cross(p2 - p0);
            }
            0.5 * sum.length()
        })
        .collect()
}

/// `GeometryNodeInputMeshIsland`: `(island_index_per_vert, island_count)`.
pub(super) fn mesh_islands(geo: &Geo) -> (Vec<i32>, i32) {
    let nv = geo.positions.len();
    if nv == 0 {
        return (Vec::new(), 0);
    }
    let mut parent: Vec<usize> = (0..nv).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for &[a, b] in &geo.edges {
        let ra = find(&mut parent, a as usize);
        let rb = find(&mut parent, b as usize);
        if ra != rb {
            parent[rb] = ra;
        }
    }
    let mut remap = vec![-1i32; nv];
    let mut out = vec![0i32; nv];
    let mut count = 0i32;
    for (v, slot) in out.iter_mut().enumerate() {
        let r = find(&mut parent, v);
        if remap[r] < 0 {
            remap[r] = count;
            count += 1;
        }
        *slot = remap[r];
    }
    (out, count)
}

/// Simple wildcard matcher (`*` and `?`) for `GeometryNodeRemoveAttribute`.
pub(super) fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star = None;
    let mut star_t = 0usize;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            star_t = ti;
            pi += 1;
        } else if let Some(sp) = star {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Helper to wrap a `CurvesGeo` into a `Geo`.
pub(super) fn geo_from_curves(curves: CurvesGeo) -> Geo {
    if curves.is_empty() {
        return Geo::default();
    }
    Geo {
        curves: Some(curves),
        complete: true,
        ..Geo::default()
    }
}