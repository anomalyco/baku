//! Face construction of `bmesh_bevel.cc`: representative faces, corner data
//! interpolation, vertex meshes, edge strips and rebuilt original faces.
use super::*;

const UV_CONNECT_LIMIT: f32 = 0.0001;

fn axis_dominant(normal: V3) -> [V3; 2] {
    let f = normal[0] * normal[0] + normal[1] * normal[1];
    if f > f32::EPSILON {
        let d = 1. / f.sqrt();
        let n1 = [normal[1] * d, -normal[0] * d, 0.];
        let n2 = [
            -normal[2] * n1[1],
            normal[2] * n1[0],
            normal[0] * n1[1] - normal[1] * n1[0],
        ];
        [n1, n2]
    } else {
        [
            [if normal[2] < 0. { -1. } else { 1. }, 0., 0.],
            [0., 1., 0.],
        ]
    }
}

fn project(axes: &[V3; 2], co: V3) -> [f32; 2] {
    [dot(axes[0], co), dot(axes[1], co)]
}

fn closest_on_segment_v2(p: [f32; 2], l1: [f32; 2], l2: [f32; 2]) -> [f32; 2] {
    let u = [l2[0] - l1[0], l2[1] - l1[1]];
    let h = [p[0] - l1[0], p[1] - l1[1]];
    let denom = u[0] * u[0] + u[1] * u[1];
    if denom == 0. {
        return l1;
    }
    let lambda = (u[0] * h[0] + u[1] * h[1]) / denom;
    if lambda <= 0. {
        l1
    } else if lambda >= 1. {
        l2
    } else {
        [l1[0] + u[0] * lambda, l1[1] + u[1] * lambda]
    }
}

/// interp_weights_poly_v2: mean value coordinates of co in polygon v.
fn interp_weights_poly(v: &[[f32; 2]], co: [f32; 2]) -> Vec<f32> {
    let n = v.len();
    let mut w = vec![0f32; n];
    let mut max_value = 0f32;
    for p in v {
        max_value = max_value.max((p[0] - co[0]).abs());
        max_value = max_value.max((p[1] - co[1]).abs());
    }
    let eps = 16.0 * f32::EPSILON * max_value;
    let eps_sq = eps * eps;
    let dir = |a: [f32; 2]| {
        let d = [a[0] as f64 - co[0] as f64, a[1] as f64 - co[1] as f64];
        (d, (d[0] * d[0] + d[1] * d[1]).sqrt())
    };
    let half_tan = |a: &([f64; 2], f64), b: &([f64; 2], f64)| {
        let area = a.0[0] * b.0[1] - a.0[1] * b.0[0];
        if area != 0. {
            let result = (a.1 * b.1 - (a.0[0] * b.0[0] + a.0[1] * b.0[1])) / area;
            if result.is_finite() {
                return result;
            }
        }
        0.
    };
    let mut i_curr = n - 1;
    let mut i_next = 0;
    let mut d_curr = dir(v[(2 * n - 2) % n]);
    let mut d_next = dir(v[n - 1]);
    let mut ht_prev = half_tan(&d_curr, &d_next);
    let mut totweight = 0f32;
    while i_next < n {
        let (v_curr, v_next) = (v[i_curr], v[i_next]);
        if d_next.1 < eps as f64 {
            w.fill(0.);
            w[i_curr] = 1.;
            return w;
        }
        let closest = closest_on_segment_v2(co, v_curr, v_next);
        let (dx, dy) = (closest[0] - co[0], closest[1] - co[1]);
        if dx * dx + dy * dy < eps_sq {
            w.fill(0.);
            let u = [v_next[0] - v_curr[0], v_next[1] - v_curr[1]];
            let h = [co[0] - v_curr[0], co[1] - v_curr[1]];
            let len = u[0] * u[0] + u[1] * u[1];
            let fac = if len > 0. {
                ((u[0] * h[0] + u[1] * h[1]) / len).clamp(0., 1.)
            } else {
                0.
            };
            w[i_curr] = 1. - fac;
            w[i_next] = fac;
            return w;
        }
        d_curr = d_next;
        d_next = dir(v_next);
        let ht = half_tan(&d_curr, &d_next);
        w[i_curr] = if d_curr.1 == 0. {
            0.
        } else {
            ((ht_prev + ht) / d_curr.1) as f32
        };
        totweight += w[i_curr];
        i_curr = i_next;
        i_next += 1;
        ht_prev = ht;
    }
    if totweight != 0. {
        for x in &mut w {
            *x /= totweight;
        }
    }
    w
}

impl Bevel {
    fn mat(&self, f: u32) -> i32 {
        self.bm.faces.items[f as usize].mat
    }

    pub(super) fn face_center_bounds(&self, f: u32) -> V3 {
        let mut min = [f32::MAX; 3];
        let mut max = [f32::MIN; 3];
        for l in self.bm.loops_of_face(f) {
            let co = self.co(self.bm.loops.items[l as usize].v);
            for i in 0..3 {
                min[i] = min[i].min(co[i]);
                max[i] = max[i].max(co[i]);
            }
        }
        mid(min, max)
    }

    /// choose_rep_face: unique minimum of UV component, selection (selected
    /// first), material and the z, x, y of the bounds centre, tried in
    /// that order.
    pub(super) fn choose_rep_face(&self, face: &[u32]) -> u32 {
        let nfaces = face.len();
        let mut value_vecs = vec![[0f32; 6]; nfaces];
        let mut still_viable = vec![false; nfaces];
        let mut num_viable = 0;
        for (f, &bmf) in face.iter().enumerate() {
            if bmf == NIL {
                continue;
            }
            still_viable[f] = true;
            num_viable += 1;
            let index = self.bm.faces.items[bmf as usize].index as usize;
            let cent = self.face_center_bounds(bmf);
            value_vecs[f] = [
                self.face_component.get(index).map_or(0., |&c| c as f32),
                if self.selected.get(index) == Some(&true) {
                    0.
                } else {
                    1.
                },
                self.mat(bmf).max(0) as f32,
                cent[2],
                cent[0],
                cent[1],
            ];
        }
        let mut best_f = NONE;
        let value = |f: usize, k: usize| value_vecs[f][k];
        for value_index in 0..6 {
            if num_viable <= 1 {
                break;
            }
            for f in 0..nfaces {
                if !still_viable[f] || f == best_f {
                    continue;
                }
                if best_f == NONE {
                    best_f = f;
                    continue;
                }
                if value(f, value_index) < value(best_f, value_index) {
                    best_f = f;
                    for i in (0..f).rev() {
                        if still_viable[i] {
                            still_viable[i] = false;
                            num_viable -= 1;
                        }
                    }
                } else if value(f, value_index) > value(best_f, value_index) {
                    still_viable[f] = false;
                    num_viable -= 1;
                }
            }
        }
        face[if best_f == NONE { 0 } else { best_f }]
    }

    /// boundvert_rep_face: the face whose attributes a BoundVert's faces take.
    fn boundvert_rep_face(&self, v: BV) -> u32 {
        let b = &self.bnd[v];
        if b.ebev != NONE {
            self.eh[b.ebev].fprev
        } else if b.efirst != NONE {
            let (first, last) = (&self.eh[b.efirst], &self.eh[b.elast]);
            if first.fprev != NIL {
                first.fprev
            } else if first.fnext != NIL {
                first.fnext
            } else {
                last.fprev
            }
        } else if self.bnd[b.prev].elast != NONE {
            let frep = self.eh[self.bnd[b.prev].elast].fnext;
            let next_first = self.bnd[b.next].efirst;
            if next_first != NONE && frep == NIL {
                self.eh[next_first].fprev
            } else {
                frep
            }
        } else {
            NIL
        }
    }

    fn face_cos_2d(&self, f: u32) -> ([V3; 2], Vec<[f32; 2]>, Vec<u32>) {
        let axes = axis_dominant(self.fno(f));
        let loops = self.bm.loops_of_face(f);
        let cos = loops
            .iter()
            .map(|&l| project(&axes, self.co(self.bm.loops.items[l as usize].v)))
            .collect();
        (axes, cos, loops)
    }

    /// BM_loop_interp_from_face for the float2 corner layers.
    fn loop_interp_from_face(&mut self, l: u32, f_src: u32, co: V3) {
        if self.bm.uv.is_empty() {
            return;
        }
        let (axes, cos, loops) = self.face_cos_2d(f_src);
        let w = interp_weights_poly(&cos, project(&axes, co));
        for layer in 0..self.bm.uv.len() {
            let mut mix = [0f32; 2];
            for (&src, &weight) in loops.iter().zip(&w) {
                let uv = self.bm.uv[layer][src as usize];
                mix[0] += uv[0] * weight;
                mix[1] += uv[1] * weight;
            }
            self.bm.set_uv(layer, l, mix);
        }
    }

    fn update_uv_vert_map(
        &mut self,
        f: u32,
        attached_frep: u32,
        bv: u32,
        nv_bv_map: Option<&HashMap<u32, u32>>,
    ) {
        if attached_frep == NIL {
            return;
        }
        for layer in 0..self.uv_vert_maps.len() {
            for l in self.bm.loops_of_face(f) {
                let lv = self.bm.loops.items[l as usize].v;
                if let std::collections::hash_map::Entry::Vacant(slot) =
                    self.uv_vert_maps[layer].entry(lv)
                {
                    slot.insert(vec![vec![l]]);
                    continue;
                }
                let orig_v = nv_bv_map.and_then(|m| m.get(&lv).copied()).unwrap_or(bv);
                let orig_l = self.bm.face_vert_share_loop(attached_frep, orig_v);
                let mut found = false;
                for l2 in self.bm.loops_of_vert(lv) {
                    if l == l2 {
                        continue;
                    }
                    let f2 = self.bm.loops.items[l2 as usize].f;
                    let Some(&frep2) = self.uv_faces.get(&f2) else {
                        continue;
                    };
                    if frep2 == NIL {
                        continue;
                    }
                    let orig_l2 = self.bm.face_vert_share_loop(frep2, orig_v);
                    let connected = self.uv_vert_maps[layer].get(&orig_v).is_some_and(|b| {
                        b.iter()
                            .any(|bucket| bucket.contains(&orig_l) && bucket.contains(&orig_l2))
                    });
                    if attached_frep == frep2 || connected {
                        let buckets = self.uv_vert_maps[layer].get_mut(&lv).unwrap();
                        if let Some(bucket) = buckets.iter_mut().find(|b| b.contains(&l2)) {
                            if !bucket.contains(&l) {
                                bucket.push(l);
                            }
                            found = true;
                        }
                    }
                    if found {
                        break;
                    }
                }
                if !found {
                    self.uv_vert_maps[layer].get_mut(&lv).unwrap().push(vec![l]);
                }
            }
        }
    }

    pub(super) fn determine_uv_vert_connectivity(&mut self, v: u32) {
        let loops = self.bm.loops_of_vert(v);
        for layer in 0..self.uv_vert_maps.len() {
            let mut buckets: Vec<Vec<u32>> = Vec::new();
            for &l in &loops {
                let luv = self.bm.uv[layer][l as usize];
                let near = |l2: &u32| {
                    let luv2 = self.bm.uv[layer][*l2 as usize];
                    (luv[0] - luv2[0]).abs() <= UV_CONNECT_LIMIT
                        && (luv[1] - luv2[1]).abs() <= UV_CONNECT_LIMIT
                };
                match buckets.iter_mut().find(|b| b.iter().any(near)) {
                    Some(bucket) => bucket.push(l),
                    None => buckets.push(vec![l]),
                }
            }
            self.uv_vert_maps[layer].insert(v, buckets);
        }
    }

    pub(super) fn bevel_merge_uvs(&mut self) {
        for layer in 0..self.uv_vert_maps.len() {
            for buckets in self.uv_vert_maps[layer].values() {
                for bucket in buckets.iter().filter(|b| b.len() > 1) {
                    let mut uv = [0f32; 2];
                    for &l in bucket {
                        let luv = self.bm.uv[layer][l as usize];
                        uv[0] += luv[0];
                        uv[1] += luv[1];
                    }
                    let scale = 1. / bucket.len() as f32;
                    uv = [uv[0] * scale, uv[1] * scale];
                    for &l in bucket {
                        self.bm.uv[layer][l as usize] = uv;
                    }
                }
            }
        }
    }

    /// bev_create_ngon: every new face; attributes from facerep or the first
    /// face of face_arr, corner data interpolated per corner.
    #[allow(clippy::too_many_arguments)]
    fn bev_create_ngon(
        &mut self,
        verts: &[u32],
        face_arr: Option<&[u32]>,
        facerep: u32,
        snap_edge_arr: Option<&[u32]>,
        bv: u32,
        nv_bv_map: Option<&HashMap<u32, u32>>,
        mat_nr: i32,
    ) -> u32 {
        let f = self.bm.face_create_verts(verts);
        if bv != NIL {
            self.bm.faces.items[f as usize].fkind = 3;
        }
        let source = if facerep != NIL {
            facerep
        } else {
            face_arr.map_or(NIL, |a| a[0])
        };
        if source != NIL {
            let (no, mat, smooth) = {
                let s = &self.bm.faces.items[source as usize];
                (s.no, s.mat, s.smooth)
            };
            let face = &mut self.bm.faces.items[f as usize];
            face.no = no;
            face.mat = mat;
            face.smooth = smooth;
            for (i, l) in self.bm.loops_of_face(f).into_iter().enumerate() {
                let interp_f = face_arr.map_or(facerep, |a| a[i]);
                if interp_f == NIL {
                    continue;
                }
                let mut co = self.co(verts[i]);
                let bme = snap_edge_arr.map_or(NIL, |a| a[i]);
                if bme != NIL {
                    let [v1, v2] = self.ends(bme);
                    co = closest_to_line_segment(co, self.co(v1), self.co(v2));
                }
                self.loop_interp_from_face(l, interp_f, co);
            }
        }
        if mat_nr >= 0 {
            self.bm.faces.items[f as usize].mat = mat_nr;
        }
        let attached = match face_arr {
            Some(a) if a[0] != NIL => a[0],
            _ => facerep,
        };
        self.uv_faces.insert(f, attached);
        self.update_uv_vert_map(f, attached, bv, nv_bv_map);
        f
    }

    fn get_incident_edges(&self, f: u32, v: u32) -> [u32; 2] {
        let mut out = [NIL; 2];
        if f == NIL {
            return out;
        }
        for l in self.bm.loops_of_face(f) {
            let e = self.bm.loops.items[l as usize].e;
            if self.ends(e).contains(&v) {
                if out[0] == NIL {
                    out[0] = e;
                } else if out[1] == NIL {
                    out[1] = e;
                }
            }
        }
        out
    }

    fn find_closer_edge(&self, co: V3, e1: u32, e2: u32) -> u32 {
        let d = |e: u32| {
            let [a, b] = self.ends(e);
            len_sq(sub(closest_to_line_segment(co, self.co(a), self.co(b)), co))
        };
        if d(e1) < d(e2) { e1 } else { e2 }
    }

    fn find_face_internal_boundverts(&self, bv: usize, f: u32) -> [BV; 3] {
        let mut out = [NONE; 3];
        if f == NIL {
            return out;
        }
        let (axes, cos, _) = self.face_cos_2d(f);
        let start = self.bvs[bv].vmesh.boundstart;
        let mut n = 0;
        let mut v = start;
        loop {
            let pt = project(&axes, self.bnd[v].co);
            let mut inside = false;
            let mut j = cos.len() - 1;
            for i in 0..cos.len() {
                if (cos[i][1] > pt[1]) != (cos[j][1] > pt[1])
                    && pt[0]
                        < (cos[j][0] - cos[i][0]) * (pt[1] - cos[i][1]) / (cos[j][1] - cos[i][1])
                            + cos[i][0]
                {
                    inside = !inside;
                }
                j = i;
            }
            if inside {
                out[n] = v;
                n += 1;
                if n == 3 {
                    break;
                }
            }
            v = self.bnd[v].next;
            if v == start {
                break;
            }
        }
        out
    }

    fn is_bad_uv_poly(&self, bv: usize, f: u32) -> bool {
        let axes = axis_dominant(self.fno(f));
        let [e1, e2] = self.get_incident_edges(f, self.bvs[bv].v);
        let unsnapped = self.find_face_internal_boundverts(bv, f);
        let start = self.bvs[bv].vmesh.boundstart;
        let mut proj = Vec::new();
        let mut v = start;
        loop {
            let co = self.co(self.bnd[v].v);
            if unsnapped.contains(&v) {
                proj.push(project(&axes, co));
            } else {
                let snap = |e: u32| {
                    let [a, b] = self.ends(e);
                    closest_to_line_segment(co, self.co(a), self.co(b))
                };
                let (snap1, snap2) = (snap(e1), snap(e2));
                proj.push(project(
                    &axes,
                    if len_sq(sub(snap1, co)) <= len_sq(sub(snap2, co)) {
                        snap1
                    } else {
                        snap2
                    },
                ));
            }
            v = self.bnd[v].next;
            if v == start {
                break;
            }
        }
        let mut cross = 0f32;
        let mut prev = proj[proj.len() - 1];
        for &cur in &proj {
            cross += (prev[0] - cur[0]) * (cur[1] + prev[1]);
            prev = cur;
        }
        (0.5 * cross).abs() < EPSILON_BIG
    }

    fn frep_for_center_poly(&self, bv: usize) -> u32 {
        let b = &self.bvs[bv];
        let consider_all_faces = b.selcount == 1;
        let mut fchoices = Vec::new();
        let mut any_bmf = NIL;
        for e in b.edges..b.edges + b.edgecount {
            if !self.eh[e].is_bev && !consider_all_faces {
                continue;
            }
            let bmf = self.choose_rep_face(&[self.eh[e].fprev, self.eh[e].fnext]);
            if bmf == NIL {
                continue;
            }
            if any_bmf == NIL {
                any_bmf = bmf;
            }
            if !fchoices.contains(&bmf) {
                if !self.bm.uv.is_empty() && self.is_bad_uv_poly(bv, bmf) {
                    continue;
                }
                fchoices.push(bmf);
            }
        }
        if fchoices.is_empty() {
            any_bmf
        } else {
            self.choose_rep_face(&fchoices)
        }
    }

    fn create_mesh_bmvert(&mut self, bv: usize, i: usize, j: usize, k: usize) {
        let at = self.bvs[bv].vmesh.at(i, j, k);
        let co = self.bvs[bv].vmesh.mesh[at].co;
        let v = self.bm.vert_create(co, self.bvs[bv].v);
        self.bvs[bv].vmesh.mesh[at].v = v;
    }

    fn copy_mesh_vert(&mut self, bv: usize, to: [usize; 3], from: [usize; 3]) {
        let vm = &mut self.bvs[bv].vmesh;
        let value = vm.mesh[vm.at(from[0], from[1], from[2])];
        let at = vm.at(to[0], to[1], to[2]);
        vm.mesh[at] = value;
    }

    fn vm_vert(&self, bv: usize, i: usize, j: usize, k: usize) -> u32 {
        let vm = &self.bvs[bv].vmesh;
        vm.mesh[vm.at(i, j, k)].v
    }

    fn snap_edge_for_center(
        i: usize,
        n_bndv: usize,
        eprev: u32,
        enext: u32,
        bndv_rep_faces: &[u32],
        center_frep: u32,
        frep_beats_next: &[bool],
    ) -> u32 {
        let previ = (i + n_bndv - 1) % n_bndv;
        let nexti = (i + 1) % n_bndv;
        if frep_beats_next[previ] && bndv_rep_faces[previ] == center_frep {
            eprev
        } else if !frep_beats_next[i] && bndv_rep_faces[nexti] == center_frep {
            enext
        } else {
            NIL
        }
    }

    /// bevel_build_rings: the M_ADJ pattern's verts and quads (and centre).
    fn bevel_build_rings(&mut self, bv: usize, vpipe: BV) {
        let mat_nr = self.p.mat_nr;
        let n_bndv = self.bvs[bv].vmesh.count;
        let ns = self.bvs[bv].vmesh.seg;
        let ns2 = ns / 2;
        let odd = ns % 2;
        let bmv = self.bvs[bv].v;
        let vm1 = if self.pro_super_r == PRO_SQUARE_R
            && self.bvs[bv].selcount >= 3
            && odd == 0
            && self.extra.custom_profile.is_none()
        {
            self.square_out_adj_vmesh(bv)
        } else if vpipe != NONE {
            self.pipe_adj_vmesh(bv, vpipe)
        } else if self.tri_corner_test(bv) == 1 {
            let vm1 = self.tri_corner_adj_vmesh(bv);
            if self.pro_super_r == PRO_SQUARE_IN_R && self.extra.custom_profile.is_none() {
                self.build_square_in_vmesh(bv, &vm1);
                return;
            }
            vm1
        } else {
            self.adj_vmesh(bv)
        };
        for i in 0..n_bndv {
            for j in 0..=ns2 {
                for k in 0..=ns {
                    if (j == 0 && (k == 0 || k == ns)) || !self.bvs[bv].vmesh.is_canon(i, j, k) {
                        continue;
                    }
                    let at = self.bvs[bv].vmesh.at(i, j, k);
                    self.bvs[bv].vmesh.mesh[at].co = vm1.mesh[vm1.at(i, j, k)].co;
                    self.create_mesh_bmvert(bv, i, j, k);
                }
            }
        }
        self.bvs[bv].vmesh.copy_equiv_verts();
        let start = self.bvs[bv].vmesh.boundstart;
        let mut bndv_rep_faces = vec![NIL; n_bndv];
        let mut bndv = start;
        loop {
            bndv_rep_faces[self.bnd[bndv].index] = self.boundvert_rep_face(bndv);
            bndv = self.bnd[bndv].next;
            if bndv == start {
                break;
            }
        }
        let mut center_verts = vec![NIL; n_bndv];
        let mut center_edge_snaps = vec![NIL; n_bndv];
        let mut center_face_interps = vec![NIL; n_bndv];
        let mut frep_beats_next = vec![false; n_bndv];
        let mut center_frep = NIL;
        if odd == 1 {
            center_frep = self.frep_for_center_poly(bv);
            for i in 0..n_bndv {
                let inext = (i + 1) % n_bndv;
                let fwinner = self.choose_rep_face(&[bndv_rep_faces[i], bndv_rep_faces[inext]]);
                frep_beats_next[i] = fwinner == bndv_rep_faces[i];
            }
        }
        let any_seam = self.bvs[bv].any_seam;
        let mut bndv = start;
        loop {
            let i = self.bnd[bndv].index;
            let inext = self.bnd[self.bnd[bndv].next].index;
            let f = bndv_rep_faces[i];
            let f2 = bndv_rep_faces[inext];
            let fc = if frep_beats_next[i] { f } else { f2 };
            let e = self.bnd[bndv].ebev;
            let eprev = self.bnd[self.bnd[bndv].prev].ebev;
            let enext = self.bnd[self.bnd[bndv].next].ebev;
            let edge = |s: &Self, e: EH| if e == NONE { NIL } else { s.eh[e].e };
            let seam = |s: &Self, e: EH| e != NONE && s.eh[e].is_seam;
            let (bme, bmeprev, bmenext) = (edge(self, e), edge(self, eprev), edge(self, enext));
            for j in 0..ns2 {
                for k in 0..ns2 + odd {
                    let bmvs = [
                        self.vm_vert(bv, i, j, k),
                        self.vm_vert(bv, i, j, k + 1),
                        self.vm_vert(bv, i, j + 1, k + 1),
                        self.vm_vert(bv, i, j + 1, k),
                    ];
                    let mut fr = [f; 4];
                    let mut se = [NIL; 4];
                    if odd == 1 {
                        let b1 = if seam(self, eprev) { bmeprev } else { NIL };
                        let b2 = if seam(self, e) { bme } else { NIL };
                        let b3 = if seam(self, enext) { bmenext } else { NIL };
                        let previ = (i + n_bndv - 1) % n_bndv;
                        for (corner, snap) in se.iter_mut().enumerate() {
                            let jj = if corner < 2 { j } else { j + 1 };
                            let kk = if corner == 0 || corner == 3 { k } else { k + 1 };
                            *snap = if jj < ns2 && kk == ns2 {
                                if frep_beats_next[i] { NIL } else { b2 }
                            } else if jj < ns2 && kk == ns2 + 1 {
                                if frep_beats_next[i] { b2 } else { NIL }
                            } else if jj == ns2 && kk < ns2 {
                                if frep_beats_next[previ] { b1 } else { NIL }
                            } else if jj == ns2 && kk == ns2 {
                                Self::snap_edge_for_center(
                                    i,
                                    n_bndv,
                                    b1,
                                    b2,
                                    &bndv_rep_faces,
                                    center_frep,
                                    &frep_beats_next,
                                )
                            } else if jj == ns2 && kk == ns2 + 1 {
                                Self::snap_edge_for_center(
                                    (i + 1) % n_bndv,
                                    n_bndv,
                                    b2,
                                    b3,
                                    &bndv_rep_faces,
                                    center_frep,
                                    &frep_beats_next,
                                )
                            } else {
                                NIL
                            };
                        }
                        if k == ns2 {
                            if e == NONE || self.eh[e].is_seam {
                                fr = [fc; 4];
                            } else {
                                fr = [f, f2, f2, f];
                            }
                            if j == ns2 - 1 {
                                center_verts[i] = bmvs[3];
                                center_edge_snaps[i] = se[3];
                                center_face_interps[i] = if any_seam { center_frep } else { f };
                            }
                        }
                    } else {
                        if k == ns2 - 1 {
                            se[1] = bme;
                        }
                        if j == ns2 - 1 && eprev != NONE {
                            se[3] = bmeprev;
                        }
                        se[2] = if se[1] != NIL { se[1] } else { se[3] };
                    }
                    self.bev_create_ngon(&bmvs, Some(&fr), NIL, Some(&se), bmv, None, mat_nr);
                }
            }
            bndv = self.bnd[bndv].next;
            if bndv == start {
                break;
            }
        }
        if odd == 1 {
            let frep = if any_seam {
                self.frep_for_center_poly(bv)
            } else {
                NIL
            };
            self.bev_create_ngon(
                &center_verts,
                Some(&center_face_interps),
                frep,
                Some(&center_edge_snaps),
                bmv,
                None,
                mat_nr,
            );
        }
    }

    /// build_square_in_vmesh: the profile-0 three-way welded corner.
    fn build_square_in_vmesh(&mut self, bv: usize, vm1: &VMesh) {
        let n = self.bvs[bv].vmesh.count;
        let ns = self.bvs[bv].vmesh.seg;
        let ns2 = ns / 2;
        let odd = ns % 2;
        for i in 0..n {
            for k in 1..ns {
                let co = vm1.mesh[vm1.at(i, 0, k)].co;
                let at = self.bvs[bv].vmesh.at(i, 0, k);
                self.bvs[bv].vmesh.mesh[at].co = co;
                let v = if i > 0 && k <= ns2 {
                    let from = self.bvs[bv].vmesh.at(i - 1, 0, ns - k);
                    self.bvs[bv].vmesh.mesh[from].v
                } else if i == n - 1 && k > ns2 {
                    let from = self.bvs[bv].vmesh.at(0, 0, ns - k);
                    self.bvs[bv].vmesh.mesh[from].v
                } else {
                    self.create_mesh_bmvert(bv, i, 0, k);
                    self.bvs[bv].vmesh.mesh[at].v
                };
                self.bvs[bv].vmesh.mesh[at].v = v;
            }
        }
        if odd == 1 {
            for i in 0..n {
                let from = self.bvs[bv].vmesh.mesh[self.bvs[bv].vmesh.at(i, 0, ns2)].v;
                let at = self.bvs[bv].vmesh.at(i, ns2, ns2);
                self.bvs[bv].vmesh.mesh[at].v = from;
            }
            self.build_center_ngon(bv);
        }
    }

    fn build_center_ngon(&mut self, bv: usize) {
        let ns2 = self.bvs[bv].vmesh.seg / 2;
        let (frep, [e1, e2], unsnapped) = if self.bvs[bv].any_seam {
            let frep = self.frep_for_center_poly(bv);
            (
                frep,
                self.get_incident_edges(frep, self.bvs[bv].v),
                self.find_face_internal_boundverts(bv, frep),
            )
        } else {
            (NIL, [NIL; 2], [NONE; 3])
        };
        let mut bmverts = Vec::new();
        let mut bmfaces = Vec::new();
        let mut bmedges = Vec::new();
        let start = self.bvs[bv].vmesh.boundstart;
        let mut v = start;
        loop {
            let i = self.bnd[v].index;
            let vmv = self.vm_vert(bv, i, ns2, ns2);
            bmverts.push(vmv);
            if frep != NIL {
                bmfaces.push(frep);
                bmedges.push(if unsnapped.contains(&v) {
                    NIL
                } else {
                    self.find_closer_edge(self.co(vmv), e1, e2)
                });
            } else {
                bmfaces.push(self.boundvert_rep_face(v));
                bmedges.push(NIL);
            }
            v = self.bnd[v].next;
            if v == start {
                break;
            }
        }
        let bmv = self.bvs[bv].v;
        let mat_nr = self.p.mat_nr;
        self.bev_create_ngon(
            &bmverts,
            Some(&bmfaces),
            frep,
            Some(&bmedges),
            bmv,
            None,
            mat_nr,
        );
    }

    /// bevel_build_poly: one polygon through the boundary and its profiles.
    fn bevel_build_poly(&mut self, bv: usize) -> u32 {
        let bmv = self.bvs[bv].v;
        let (repface, [e1, e2], unsnapped) = if self.bvs[bv].any_seam {
            let repface = self.frep_for_center_poly(bv);
            (
                repface,
                self.get_incident_edges(repface, bmv),
                self.find_face_internal_boundverts(bv, repface),
            )
        } else {
            (NIL, [NIL; 2], [NONE; 3])
        };
        let mut bmverts = Vec::new();
        let mut bmedges = Vec::new();
        let mut bmfaces = Vec::new();
        let start = self.bvs[bv].vmesh.boundstart;
        let mut bndv = start;
        loop {
            let v = self.bnd[bndv].v;
            bmverts.push(v);
            if repface != NIL {
                bmfaces.push(repface);
                bmedges.push(if unsnapped.contains(&bndv) {
                    NIL
                } else {
                    self.find_closer_edge(self.co(v), e1, e2)
                });
            } else {
                bmfaces.push(self.boundvert_rep_face(bndv));
                bmedges.push(NIL);
            }
            let ebev = self.bnd[bndv].ebev;
            if ebev != NONE && self.eh[ebev].seg > 1 {
                let seg = self.eh[ebev].seg;
                for k in 1..seg {
                    let v = self.vm_vert(bv, self.bnd[bndv].index, 0, k);
                    bmverts.push(v);
                    if repface != NIL {
                        bmfaces.push(repface);
                        bmedges.push(if k < seg / 2 {
                            NIL
                        } else {
                            self.find_closer_edge(self.co(v), e1, e2)
                        });
                    } else {
                        bmfaces.push(self.boundvert_rep_face(bndv));
                        bmedges.push(NIL);
                    }
                }
            }
            bndv = self.bnd[bndv].next;
            if bndv == start {
                break;
            }
        }
        if bmverts.len() > 2 {
            self.bev_create_ngon(
                &bmverts,
                Some(&bmfaces),
                repface,
                Some(&bmedges),
                bmv,
                None,
                self.p.mat_nr,
            )
        } else {
            NIL
        }
    }

    /// bevel_build_trifan: the polygon split into a fan from its last corner.
    fn bevel_build_trifan(&mut self, bv: usize) {
        let mut f = self.bevel_build_poly(bv);
        if f == NIL {
            return;
        }
        let first = self.bm.faces.items[f as usize].l_first;
        let mut l_fan = self.bm.loops.items[first as usize].prev;
        let v_fan = self.bm.loops.items[l_fan as usize].v;
        let around = |bm: &BMesh, l: u32| {
            let lp = &bm.loops.items[l as usize];
            [l, lp.next, lp.prev]
                .into_iter()
                .find(|&c| bm.loops.items[c as usize].v == v_fan)
                .unwrap_or(l)
        };
        while self.bm.faces.items[f as usize].len > 3 {
            let next = self.bm.loops.items[l_fan as usize].next;
            let across = self.bm.loops.items[next as usize].next;
            let (f_new, l_new) = self.bm.face_split(f, l_fan, across);
            if self.bm.faces.items[f_new as usize].len > self.bm.faces.items[f as usize].len {
                f = f_new;
                l_fan = around(&self.bm, l_new);
            } else {
                l_fan = around(&self.bm, l_fan);
            }
        }
    }

    /// build_vmesh: BMVerts for the boundary and the interior, then faces.
    pub(super) fn build_vmesh(&mut self, bv: usize) {
        let n = self.bvs[bv].vmesh.count;
        let ns = self.bvs[bv].vmesh.seg;
        self.bvs[bv].vmesh.mesh = vec![
            NewVert {
                v: NIL,
                co: [0.; 3]
            };
            n * (ns / 2 + 1) * (ns + 1)
        ];
        let weld = self.bvs[bv].selcount == 2 && n == 2;
        let (mut weld1, mut weld2) = (NONE, NONE);
        let start = self.bvs[bv].vmesh.boundstart;
        let mut bndv = start;
        loop {
            let i = self.bnd[bndv].index;
            let at = self.bvs[bv].vmesh.at(i, 0, 0);
            self.bvs[bv].vmesh.mesh[at].co = self.bnd[bndv].co;
            self.create_mesh_bmvert(bv, i, 0, 0);
            self.bnd[bndv].v = self.bvs[bv].vmesh.mesh[at].v;
            if weld && self.bnd[bndv].ebev != NONE {
                if weld1 == NONE {
                    weld1 = bndv;
                } else {
                    weld2 = bndv;
                    self.set_profile_params(bv, weld1);
                    self.set_profile_params(bv, weld2);
                    self.move_weld_profile_planes(bv, weld1, weld2);
                }
            }
            bndv = self.bnd[bndv].next;
            if bndv == start {
                break;
            }
        }
        self.calculate_vm_profiles(bv);
        let mut bndv = start;
        loop {
            let i = self.bnd[bndv].index;
            let next_index = self.bnd[self.bnd[bndv].next].index;
            self.copy_mesh_vert(bv, [i, 0, ns], [next_index, 0, 0]);
            if self.bvs[bv].vmesh.kind != MeshKind::Adj {
                for k in 1..ns {
                    if self.bnd[bndv].ebev != NONE {
                        let co = self.get_profile_point(&self.bnd[bndv].profile, k, ns);
                        let at = self.bvs[bv].vmesh.at(i, 0, k);
                        self.bvs[bv].vmesh.mesh[at].co = co;
                        if !weld {
                            self.create_mesh_bmvert(bv, i, 0, k);
                        }
                    } else if n == 2 {
                        self.copy_mesh_vert(bv, [i, 0, k], [1 - i, 0, ns - k]);
                    }
                }
            }
            bndv = self.bnd[bndv].next;
            if bndv == start {
                break;
            }
        }
        if weld {
            self.bvs[bv].vmesh.kind = MeshKind::None;
            let (i1, i2) = (self.bnd[weld1].index, self.bnd[weld2].index);
            let (r1, r2) = (
                self.bnd[weld1].profile.super_r,
                self.bnd[weld2].profile.super_r,
            );
            for k in 1..ns {
                let vm = &self.bvs[bv].vmesh;
                let v_weld1 = vm.mesh[vm.at(i1, 0, k)].co;
                let v_weld2 = vm.mesh[vm.at(i2, 0, ns - k)].co;
                let co = if r1 == PRO_LINE_R && r2 != PRO_LINE_R {
                    v_weld2
                } else if r2 == PRO_LINE_R && r1 != PRO_LINE_R {
                    v_weld1
                } else {
                    mid(v_weld1, v_weld2)
                };
                let at = vm.at(i1, 0, k);
                self.bvs[bv].vmesh.mesh[at].co = co;
                self.create_mesh_bmvert(bv, i1, 0, k);
            }
            for k in 1..ns {
                self.copy_mesh_vert(bv, [i2, 0, ns - k], [i1, 0, k]);
            }
        }
        let mut vpipe = NONE;
        if (n == 3 || n == 4) && self.p.seg > 1 {
            vpipe = self.pipe_test(bv);
            if vpipe != NONE {
                self.bvs[bv].vmesh.kind = MeshKind::Adj;
            }
        }
        match self.bvs[bv].vmesh.kind {
            MeshKind::None => {}
            MeshKind::Poly => {
                self.bevel_build_poly(bv);
            }
            MeshKind::Adj => self.bevel_build_rings(bv, vpipe),
            MeshKind::TriFan => self.bevel_build_trifan(bv),
        }
    }

    fn copy_edge_attrs(&mut self, from: u32, to: u32) {
        let (smooth, seam, weight) = {
            let e = &self.bm.edges.items[from as usize];
            (e.smooth, e.seam, e.weight)
        };
        let e = &mut self.bm.edges.items[to as usize];
        e.smooth = smooth;
        e.seam = seam;
        e.weight = weight;
    }

    fn bevvert_is_weld_cross(&self, bv: usize) -> bool {
        let b = &self.bvs[bv];
        b.edgecount == 4
            && b.selcount == 2
            && ((self.eh[b.edges].is_bev && self.eh[b.edges + 2].is_bev)
                || (self.eh[b.edges + 1].is_bev && self.eh[b.edges + 3].is_bev))
    }

    fn weld_cross_attrs_copy(&mut self, bv: usize, vmindex: usize, e: EH) {
        let first = self.bvs[bv].edges;
        let i = e - first;
        let bme_prev = self.eh[first + (i + 3) % 4].e;
        let bme_next = self.eh[first + (i + 1) % 4].e;
        let (prev, next) = (
            self.bm.edges.items[bme_prev as usize].clone(),
            self.bm.edges.items[bme_next as usize].clone(),
        );
        let disable_seam = prev.seam != next.seam;
        let enable_smooth = prev.smooth != next.smooth;
        for i in 0..self.eh[e].seg {
            let bme = self.bm.edge_exists(
                self.vm_vert(bv, vmindex, 0, i),
                self.vm_vert(bv, vmindex, 0, i + 1),
            );
            if bme == NIL {
                continue;
            }
            self.copy_edge_attrs(bme_prev, bme);
            if disable_seam {
                self.bm.edges.items[bme as usize].seam = false;
            }
            if enable_smooth {
                self.bm.edges.items[bme as usize].smooth = true;
            }
        }
    }

    /// bevel_build_edge_polygons: the strip of quads along one beveled edge.
    pub(super) fn bevel_build_edge_polygons(&mut self, bme: u32) {
        let mat_nr = self.p.mat_nr;
        if self.bm.edge_face_count(bme) != 2 {
            return;
        }
        let [ev1, ev2] = self.ends(bme);
        let (Some(&bv1), Some(&bv2)) = (self.vert_hash.get(&ev1), self.vert_hash.get(&ev2)) else {
            return;
        };
        let e1 = self.find_edge_half(bv1, bme);
        let e2 = self.find_edge_half(bv2, bme);
        let nseg = self.eh[e1].seg;
        let bmv1 = self.bnd[self.eh[e1].leftv].v;
        let bmv4 = self.bnd[self.eh[e1].rightv].v;
        let bmv2 = self.bnd[self.eh[e2].rightv].v;
        let bmv3 = self.bnd[self.eh[e2].leftv].v;
        let f1 = self.eh[e1].fprev;
        let f2 = self.eh[e1].fnext;
        let faces = [f1, f1, f2, f2];
        let i1 = self.bnd[self.eh[e1].leftv].index;
        let i2 = self.bnd[self.eh[e2].leftv].index;
        let mut verts = [bmv1, bmv2, NIL, NIL];
        let mut nv_bv_map = HashMap::new();
        nv_bv_map.entry(verts[0]).or_insert(ev1);
        nv_bv_map.entry(verts[1]).or_insert(ev2);
        let odd = nseg % 2 == 1;
        let midk = nseg / 2;
        let is_seam = self.eh[e1].is_seam;
        let mut f_choice = NIL;
        let mut center_adj_k = NONE;
        if odd && is_seam {
            f_choice = self.choose_rep_face(&[f1, f2]);
            if nseg > 1 {
                center_adj_k = if f_choice == f1 { midk + 2 } else { midk };
            }
        }
        for k in 1..=nseg {
            verts[3] = self.vm_vert(bv1, i1, 0, k);
            verts[2] = self.vm_vert(bv2, i2, 0, nseg - k);
            nv_bv_map.entry(verts[3]).or_insert(ev1);
            nv_bv_map.entry(verts[2]).or_insert(ev2);
            let low = [NIL, NIL, bme, bme];
            let high = [bme, bme, NIL, NIL];
            let (face_arr, frep, edges) = if odd && k == midk + 1 {
                if is_seam {
                    let edges = if f_choice == f1 { low } else { high };
                    (None, f_choice, Some(edges))
                } else {
                    (Some(faces), f_choice, None)
                }
            } else if odd && k == center_adj_k && is_seam {
                if k == midk {
                    (None, f1, Some(low))
                } else {
                    (None, f2, Some(high))
                }
            } else if !odd && k == midk {
                (None, f1, Some(low))
            } else if !odd && k == midk + 1 {
                (None, f2, Some(high))
            } else {
                (None, if k <= midk { f1 } else { f2 }, None)
            };
            let f_edge = self.bev_create_ngon(
                &verts,
                face_arr.as_ref().map(|a| a.as_slice()),
                frep,
                edges.as_ref().map(|a| a.as_slice()),
                NIL,
                Some(&nv_bv_map),
                mat_nr,
            );
            self.bm.faces.items[f_edge as usize].fkind = 2;
            let l0 = self.bm.faces.items[f_edge as usize].l_first;
            let l1 = self.bm.loops.items[l0 as usize].next;
            let l2 = self.bm.loops.items[l1 as usize].next;
            self.bm.loops.items[l0 as usize].long_tag = true;
            self.bm.loops.items[l2 as usize].long_tag = true;
            verts[0] = verts[3];
            verts[1] = verts[2];
        }
        let bme1 = self.bm.edge_exists(bmv1, bmv2);
        let bme2 = self.bm.edge_exists(bmv3, bmv4);
        if bme1 != NIL {
            self.copy_edge_attrs(bme, bme1);
        }
        if bme2 != NIL {
            self.copy_edge_attrs(bme, bme2);
        }
        if self.bevvert_is_weld_cross(bv1) {
            self.weld_cross_attrs_copy(bv1, i1, e1);
        }
        if self.bevvert_is_weld_cross(bv2) {
            self.weld_cross_attrs_copy(bv2, i2, e2);
        }
    }

    fn count_ccw_edges_between(&self, e1: EH, e2: EH) -> usize {
        let mut count = 0;
        let mut e = e1;
        loop {
            if e == e2 {
                break;
            }
            e = self.eh[e].next;
            count += 1;
            if e == e1 {
                break;
            }
        }
        count
    }

    /// bev_rebuild_polygon: face f with its beveled corners replaced by the
    /// boundary and profile verts facing it.
    pub(super) fn bev_rebuild_polygon(&mut self, f: u32) -> bool {
        let mut do_rebuild = false;
        let mut vv = Vec::new();
        let mut ee = Vec::new();
        let mut nv_bv_map = HashMap::new();
        for l in self.bm.loops_of_face(f) {
            let (lv, le, lprev) = {
                let lp = &self.bm.loops.items[l as usize];
                (lp.v, lp.e, lp.prev)
            };
            let bv = match self.vert_hash.get(&lv) {
                Some(&bv) if self.bm.verts.items[lv as usize].tag => bv,
                _ => {
                    vv.push(lv);
                    ee.push(le);
                    nv_bv_map.entry(lv).or_insert(lv);
                    continue;
                }
            };
            let e = self.find_edge_half(bv, le);
            let eprev = self.find_edge_half(bv, self.bm.loops.items[lprev as usize].e);
            let go_ccw = if self.eh[e].prev == eprev {
                if self.eh[eprev].prev == e {
                    self.eh[e].fnext != f
                } else {
                    true
                }
            } else if self.eh[eprev].prev == e {
                false
            } else {
                self.count_ccw_edges_between(eprev, e) < self.count_ccw_edges_between(e, eprev)
            };
            let mut on_profile_start = false;
            let (mut vstart, vend);
            if go_ccw {
                vstart = self.eh[eprev].rightv;
                vend = self.eh[e].leftv;
                if self.eh[e].profile_index > 0 {
                    vstart = self.bnd[vstart].prev;
                    on_profile_start = true;
                }
            } else {
                vstart = self.eh[eprev].leftv;
                vend = self.eh[e].rightv;
                if self.eh[eprev].profile_index > 0 {
                    vstart = self.bnd[vstart].next;
                    on_profile_start = true;
                }
            }
            let seg = self.bvs[bv].vmesh.seg;
            let mut v = vstart;
            if !on_profile_start {
                vv.push(self.bnd[v].v);
                ee.push(le);
                nv_bv_map.entry(self.bnd[v].v).or_insert(lv);
            }
            while v != vend {
                let ks: Vec<usize> = if go_ccw {
                    let kstart = if on_profile_start {
                        self.eh[e].profile_index
                    } else {
                        1
                    };
                    let kend = if self.eh[eprev].rightv == v && self.eh[eprev].profile_index > 0 {
                        self.eh[eprev].profile_index
                    } else {
                        seg
                    };
                    (kstart..=kend).collect()
                } else {
                    let kstart = if on_profile_start {
                        self.eh[eprev].profile_index
                    } else {
                        seg - 1
                    };
                    let kend =
                        if self.eh[e].rightv == self.bnd[v].prev && self.eh[e].profile_index > 0 {
                            self.eh[e].profile_index
                        } else {
                            0
                        };
                    (kend..=kstart).rev().collect()
                };
                on_profile_start = false;
                let i = if go_ccw {
                    self.bnd[v].index
                } else {
                    self.bnd[self.bnd[v].prev].index
                };
                for k in ks {
                    let bmv = self.vm_vert(bv, i, 0, k);
                    if bmv != NIL {
                        vv.push(bmv);
                        ee.push(le);
                        nv_bv_map.entry(bmv).or_insert(lv);
                    }
                }
                v = if go_ccw {
                    self.bnd[v].next
                } else {
                    self.bnd[v].prev
                };
            }
            do_rebuild = true;
        }
        if !do_rebuild {
            return false;
        }
        let n = vv.len();
        let f_new = self.bev_create_ngon(&vv, None, f, None, NIL, Some(&nv_bv_map), -1);
        self.bm.faces.items[f_new as usize].fkind = 1;
        let mut bme_prev = ee[n - 1];
        for k in 0..n {
            let bme_new = self.bm.edge_exists(vv[k], vv[(k + 1) % n]);
            if bme_new == NIL || ee[k] == bme_new {
                continue;
            }
            self.copy_edge_attrs(ee[k], bme_new);
            if k < n - 1 && ee[k] == ee[k + 1] {
                let old = self.bm.edges.items[ee[k] as usize].clone();
                let prev = self.bm.edges.items[bme_prev as usize].clone();
                if old.seam && !prev.seam {
                    self.bm.edges.items[bme_new as usize].seam = false;
                }
                if !old.smooth && prev.smooth {
                    self.bm.edges.items[bme_new as usize].smooth = true;
                }
            } else {
                bme_prev = ee[k];
            }
        }
        let _ = f_new;
        true
    }

    pub(super) fn harden_normals(&mut self, had_custom_normals: bool) {
        if !self.extra.harden_normals || self.p.offset == 0.0 {
            return;
        }
        let norm3 = |mut v: V3| {
            normalize(&mut v);
            v
        };
        // BM_mesh_normals_update: recalculate face normals and angle-weighted
        // vertex normals on the final BMesh.
        let mut v_acc = vec![[0.0f32; 3]; self.bm.verts.len()];
        for f in 0..self.bm.faces.len() {
            if !self.bm.faces.alive[f] {
                continue;
            }
            let loops = self.bm.loops_of_face(f as u32);
            let mut n = [0.0f32; 3];
            let len = loops.len();
            if len >= 3 {
                let mut a =
                    self.bm.verts.items[self.bm.loops.items[loops[len - 1] as usize].v as usize].co;
                for &li in &loops {
                    let b = self.bm.verts.items[self.bm.loops.items[li as usize].v as usize].co;
                    n[0] += (a[1] - b[1]) * (a[2] + b[2]);
                    n[1] += (a[2] - b[2]) * (a[0] + b[0]);
                    n[2] += (a[0] - b[0]) * (a[1] + b[1]);
                    a = b;
                }
            }
            let fno = norm3(n);
            self.bm.faces.items[f].no = fno;
            for (k, &li) in loops.iter().enumerate() {
                let vi = self.bm.loops.items[li as usize].v as usize;
                let vp = self.bm.loops.items[loops[(k + len - 1) % len] as usize].v as usize;
                let vn = self.bm.loops.items[loops[(k + 1) % len] as usize].v as usize;
                let p = self.bm.verts.items[vi].co;
                let dp = norm3(sub(self.bm.verts.items[vp].co, p));
                let dn = norm3(sub(self.bm.verts.items[vn].co, p));
                let ang = dot(dp, dn).clamp(-1.0, 1.0).acos();
                v_acc[vi] = madd(v_acc[vi], fno, ang);
            }
        }
        for (vi, acc) in v_acc.into_iter().enumerate() {
            if self.bm.verts.alive[vi] {
                self.bm.verts.items[vi].no = norm3(acc);
            }
        }

        // bevel_edges_sharp_boundary: when the input had no custom normal
        // layer, mark edges between smooth F_RECON (1) and F_EDGE (2) /
        // F_VERT (3) sharp so F_ORIG/F_RECON keep their own smooth fans.
        if !had_custom_normals {
            for f in 0..self.bm.faces.len() {
                if !self.bm.faces.alive[f]
                    || !self.bm.faces.items[f].smooth
                    || self.bm.faces.items[f].fkind != 1
                {
                    continue;
                }
                for l in self.bm.loops_of_face(f as u32) {
                    let lother = self.bm.loops.items[l as usize].radial_next;
                    if lother != NIL && lother != l {
                        let fother = self.bm.loops.items[lother as usize].f as usize;
                        if matches!(self.bm.faces.items[fother].fkind, 2 | 3) {
                            let e = self.bm.loops.items[l as usize].e as usize;
                            self.bm.edges.items[e].smooth = false;
                        }
                    }
                }
            }
        }

        // BM_vert_step_fan_loop(l, &e_step): steps across the OTHER edge of `l`
        // (ignoring edge smoothness, matching Blender's bmesh_queries.cc).
        let step_fan = |bm: &BMesh, l: u32, e_step: u32| -> Option<u32> {
            let lp = &bm.loops.items[l as usize];
            let prev_l = lp.prev;
            let l_next = if lp.e == e_step {
                prev_l
            } else if bm.loops.items[prev_l as usize].e == e_step {
                l
            } else {
                return None;
            };
            let mate = bm.loops.items[l_next as usize].radial_next;
            if mate == NIL || mate == l_next || bm.loops.items[mate as usize].radial_next != l_next
            {
                return None;
            }
            let v = lp.v;
            if bm.loops.items[mate as usize].v == v {
                Some(mate)
            } else {
                let mn = bm.loops.items[mate as usize].next;
                (bm.loops.items[mn as usize].v == v).then_some(mn)
            }
        };

        let face_count = self.bm.faces.len();
        let mut updates: Vec<(u32, V3)> = Vec::new();
        for f in 0..face_count {
            if !self.bm.faces.alive[f] {
                continue;
            }
            let fkind = self.bm.faces.items[f].fkind;
            // F_ORIG (0) and F_RECON (1) are left unset (clnor = [0, 0]) so
            // they retain their smooth-fan normal after boundary sharpening.
            if fkind <= 1 {
                continue;
            }
            let fno = self.bm.faces.items[f].no;
            let loops = self.bm.loops_of_face(f as u32);
            for &l in &loops {
                let lp = &self.bm.loops.items[l as usize];
                let e_prev = self.bm.loops.items[lp.prev as usize].e;
                let lprev = step_fan(&self.bm, l, e_prev);
                let lnext = step_fan(&self.bm, l, lp.e);
                let fprevkind = lprev.map_or(255, |pl| {
                    self.bm.faces.items[self.bm.loops.items[pl as usize].f as usize].fkind
                });
                let fnextkind = lnext.map_or(255, |nl| {
                    self.bm.faces.items[self.bm.loops.items[nl as usize].f as usize].fkind
                });
                let fno_of =
                    |li: u32| self.bm.faces.items[self.bm.loops.items[li as usize].f as usize].no;

                let mut pnorm: Option<V3> = None;
                if fkind == 2 {
                    if fprevkind == 2 && lp.long_tag {
                        pnorm = Some(norm3(add(fno, fno_of(lprev.unwrap()))));
                    } else if fnextkind == 2
                        && self.bm.loops.items[lnext.unwrap() as usize].long_tag
                    {
                        pnorm = Some(norm3(add(fno, fno_of(lnext.unwrap()))));
                    } else if fprevkind == 1 && lp.long_tag {
                        pnorm = Some(fno_of(lprev.unwrap()));
                    } else if fnextkind == 1 && self.bm.loops.items[lp.prev as usize].long_tag {
                        pnorm = Some(fno_of(lnext.unwrap()));
                    }
                } else if fkind == 3 {
                    if fprevkind == 3 && fnextkind == 3 {
                        pnorm = Some(self.bm.verts.items[lp.v as usize].no);
                    } else if fprevkind == 1 {
                        pnorm = Some(fno_of(lprev.unwrap()));
                    } else if fnextkind == 1 {
                        pnorm = Some(fno_of(lnext.unwrap()));
                    } else {
                        let lprevprev = lprev.and_then(|pl| {
                            let ep = self.bm.loops.items[self.bm.loops.items[pl as usize].prev as usize].e;
                            step_fan(&self.bm, pl, ep)
                        });
                        let lnextnext = lnext.and_then(|nl| {
                            let en = self.bm.loops.items[nl as usize].e;
                            step_fan(&self.bm, nl, en)
                        });
                        let fppk = lprevprev.map_or(255, |l2| {
                            self.bm.faces.items[self.bm.loops.items[l2 as usize].f as usize].fkind
                        });
                        let fnnk = lnextnext.map_or(255, |l2| {
                            self.bm.faces.items[self.bm.loops.items[l2 as usize].f as usize].fkind
                        });
                        if fprevkind == 2 && fppk == 1 {
                            pnorm = Some(fno_of(lprevprev.unwrap()));
                        } else if fprevkind == 2 && fnextkind == 3 && fppk == 2 {
                            pnorm = Some(norm3(add(
                                fno_of(lprev.unwrap()),
                                fno_of(lprevprev.unwrap()),
                            )));
                        } else if fnextkind == 2 && fprevkind == 3 && fnnk == 2 {
                            pnorm = Some(norm3(add(
                                fno_of(lnext.unwrap()),
                                fno_of(lnextnext.unwrap()),
                            )));
                        }
                    }
                }
                if let Some(pn) = pnorm {
                    updates.push((l, pn));
                }
            }
        }
        for (l, n) in updates {
            self.bm.loops.items[l as usize].custom_no = Some(n);
        }
    }
}