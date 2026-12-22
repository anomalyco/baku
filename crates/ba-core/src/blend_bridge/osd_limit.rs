//! Exact OpenSubdiv 3.7.0 adaptive Catmull-Clark limit evaluator (`RefineAdaptive` +
//! `StencilTableFactory` + `ENDCAP_GREGORY_BASIS` `EvalStencils`/`EvalPatches`)
//! for closed manifold cages with `levels <= quality`.
#![allow(clippy::needless_range_loop)]
use anyhow::Result;
use ba_geonodes_gpu::{Engine, Mesh as Cage};
use glam::Vec4;

#[derive(Clone, Default)]
struct Stencil {
    ids: Vec<u32>,
    w: Vec<f32>,
}

impl Stencil {
    fn add_atom(&mut self, id: u32, weight: f32) {
        for (i, &existing) in self.ids.iter().enumerate() {
            if existing == id {
                self.w[i] += weight;
                return;
            }
        }
        self.ids.push(id);
        self.w.push(weight);
    }

    fn add(&mut self, other: &Self, weight: f32) {
        for (&id, &ow) in other.ids.iter().zip(&other.w) {
            self.add_atom(id, ow * weight);
        }
    }

    fn eval(&self, coarse: &[Vec4]) -> [f32; 3] {
        let (mut x, mut y, mut z) = (0.0f32, 0.0f32, 0.0f32);
        for (&id, &wi) in self.ids.iter().zip(&self.w) {
            let p = coarse[id as usize];
            x += p.x * wi;
            y += p.y * wi;
            z += p.z * wi;
        }
        [x, y, z]
    }
}

struct Level {
    nv: usize,
    faces: Vec<Vec<u32>>,
    edges: Vec<[u32; 2]>,
    face_edges: Vec<Vec<u32>>,
    edge_faces: Vec<Vec<u32>>,
    vert_faces: Vec<Vec<u32>>,
    vert_edges: Vec<Vec<u32>>,
    stencils: Vec<Stencil>,
    pos: Vec<[f32; 3]>,
    child_face_offsets: Vec<usize>,
}

impl Level {
    fn vert_is_regular(&self, v: u32) -> bool {
        let vi = v as usize;
        let nf = self.vert_faces[vi].len();
        let ne = self.vert_edges[vi].len();
        nf == 4 && ne == 4
    }
}

fn build_level0(coarse: &[Vec4], cage: &Cage) -> Option<Level> {
    let nv = coarse.len();
    if nv == 0 {
        return None;
    }
    let faces: Vec<Vec<u32>> = cage.topology.faces().map(<[u32]>::to_vec).collect();
    if faces.is_empty() {
        return None;
    }
    let mut vert_faces = vec![Vec::<u32>::new(); nv];
    let mut vert_edges = vec![Vec::<u32>::new(); nv];
    let mut edges = Vec::<[u32; 2]>::new();
    let mut edge_faces = Vec::<Vec<u32>>::new();
    let mut face_edges = Vec::with_capacity(faces.len());
    let mut child_face_offsets = Vec::with_capacity(faces.len() + 1);
    let mut off = 0usize;
    for (f_idx, fv) in faces.iter().enumerate() {
        let m = fv.len();
        if m < 3 {
            return None;
        }
        child_face_offsets.push(off);
        off = off.checked_add(m)?;
        let mut fe = Vec::with_capacity(m);
        for k in 0..m {
            let a = fv[k];
            let b = fv[(k + 1) % m];
            if a == b || a as usize >= nv || b as usize >= nv {
                return None;
            }
            if vert_faces[a as usize].contains(&(f_idx as u32)) {
                return None;
            }
            vert_faces[a as usize].push(f_idx as u32);
            let mut found = None;
            for &e in &vert_edges[a as usize] {
                let ev = edges[e as usize];
                if (ev[0] == a && ev[1] == b) || (ev[0] == b && ev[1] == a) {
                    found = Some(e);
                    break;
                }
            }
            let ei = match found {
                Some(e) => e,
                None => {
                    let e = u32::try_from(edges.len()).ok()?;
                    edges.push([a, b]);
                    edge_faces.push(Vec::with_capacity(2));
                    vert_edges[a as usize].push(e);
                    vert_edges[b as usize].push(e);
                    e
                }
            };
            fe.push(ei);
            edge_faces[ei as usize].push(f_idx as u32);
        }
        face_edges.push(fe);
    }
    child_face_offsets.push(off);

    // Closed manifold check: every edge shared by 2 oppositely oriented faces,
    // and every vertex has a single closed 1-ring (or loose unreferenced vertex? decline).
    for ef in &edge_faces {
        if ef.len() != 2 {
            return None;
        }
    }
    for v in 0..nv {
        let nf = vert_faces[v].len();
        let ne = vert_edges[v].len();
        if nf != ne || nf < 3 {
            return None;
        }
    }

    let mut stencils = Vec::with_capacity(nv);
    let mut pos = Vec::with_capacity(nv);
    for (v, p) in coarse.iter().enumerate() {
        let mut st = Stencil::default();
        st.add_atom(v as u32, 1.0);
        stencils.push(st);
        pos.push([p.x, p.y, p.z]);
    }
    let lvl = Level {
        nv,
        faces,
        edges,
        face_edges,
        edge_faces,
        vert_faces,
        vert_edges,
        stencils,
        pos,
        child_face_offsets,
    };
    // Verify every vertex has a valid single closed oriented 1-ring.
    for v in 0..nv as u32 {
        order_interior_ring(&lvl, v)?;
    }
    Some(lvl)
}

fn order_interior_ring(lvl: &Level, v: u32) -> Option<(Vec<u32>, Vec<u32>)> {
    let vi = v as usize;
    let nf = lvl.vert_faces[vi].len();
    if nf != lvl.vert_edges[vi].len() || nf < 3 {
        return None;
    }
    let mut ring_edges = Vec::with_capacity(nf);
    let mut ring_faces = Vec::with_capacity(nf);
    let start_f = lvl.vert_faces[vi][0];
    let mut f = start_f;
    for _ in 0..nf {
        let fv = &lvl.faces[f as usize];
        let m = fv.len();
        let k = fv.iter().position(|&x| x == v)?;
        let e_out = lvl.face_edges[f as usize][k];
        let e_in = lvl.face_edges[f as usize][(k + m - 1) % m];
        ring_edges.push(e_out);
        ring_faces.push(f);
        let ef = &lvl.edge_faces[e_in as usize];
        if ef.len() != 2 {
            return None;
        }
        let next_f = if ef[0] == f {
            ef[1]
        } else if ef[1] == f {
            ef[0]
        } else {
            return None;
        };
        // Check consistent orientation across e_in: in next_f, v must have e_in as its outgoing edge.
        let nfv = &lvl.faces[next_f as usize];
        let nk = nfv.iter().position(|&x| x == v)?;
        if lvl.face_edges[next_f as usize][nk] != e_in {
            return None;
        }
        f = next_f;
    }
    (f == start_f).then_some((ring_edges, ring_faces))
}

fn subdivide_uniform(parent: &Level, coarse: &[Vec4]) -> Option<Level> {
    let v_num = parent.nv;
    let f_num = parent.faces.len();
    let e_num = parent.edges.len();
    let c_nv = v_num.checked_add(f_num)?.checked_add(e_num)?;

    let mut fp_st = Vec::with_capacity(f_num);
    for fv in &parent.faces {
        let wf = 1.0f32 / fv.len() as f32;
        let mut st = Stencil::default();
        for &v in fv {
            st.add(&parent.stencils[v as usize], wf);
        }
        fp_st.push(st);
    }

    let mut ep_st = Vec::with_capacity(e_num);
    for (e, &[a, b]) in parent.edges.iter().enumerate() {
        let ef = &parent.edge_faces[e];
        if ef.len() != 2 {
            return None;
        }
        let mut st = Stencil::default();
        st.add(&parent.stencils[a as usize], 0.25);
        st.add(&parent.stencils[b as usize], 0.25);
        st.add(&fp_st[ef[0] as usize], 0.25);
        st.add(&fp_st[ef[1] as usize], 0.25);
        ep_st.push(st);
    }

    let mut vp_st = Vec::with_capacity(v_num);
    for v in 0..v_num as u32 {
        let (re, rf) = order_interior_ring(parent, v)?;
        let n = rf.len() as f32;
        let inv_n2 = 1.0f32 / (n * n);
        let mut st = Stencil::default();
        for &f in &rf {
            st.add(&fp_st[f as usize], inv_n2);
        }
        for &e in &re {
            let [a, b] = parent.edges[e as usize];
            let o = if a == v { b } else { a };
            st.add(&parent.stencils[o as usize], inv_n2);
        }
        st.add(&parent.stencils[v as usize], (n - 2.0) / n);
        vp_st.push(st);
    }

    let mut stencils = Vec::with_capacity(c_nv);
    stencils.extend(vp_st);
    stencils.extend(fp_st);
    stencils.extend(ep_st);
    let pos: Vec<[f32; 3]> = stencils.iter().map(|s| s.eval(coarse)).collect();

    let f_off = &parent.child_face_offsets;
    let total_c_faces = *f_off.last()?;
    let mut c_faces = Vec::with_capacity(total_c_faces);
    for (f, fv) in parent.faces.iter().enumerate() {
        let fe = &parent.face_edges[f];
        let fp = (v_num + f) as u32;
        let m = fv.len();
        if m == 4 {
            let (v0, v1, v2, v3) = (fv[0], fv[1], fv[2], fv[3]);
            let ep0 = (v_num + f_num + fe[0] as usize) as u32;
            let ep1 = (v_num + f_num + fe[1] as usize) as u32;
            let ep2 = (v_num + f_num + fe[2] as usize) as u32;
            let ep3 = (v_num + f_num + fe[3] as usize) as u32;
            c_faces.push(vec![v0, ep0, fp, ep3]);
            c_faces.push(vec![ep0, v1, ep1, fp]);
            c_faces.push(vec![fp, ep1, v2, ep2]);
            c_faces.push(vec![ep3, fp, ep2, v3]);
        } else {
            for k in 0..m {
                let ep_prev = (v_num + f_num + fe[(k + m - 1) % m] as usize) as u32;
                let ep_cur = (v_num + f_num + fe[k] as usize) as u32;
                c_faces.push(vec![fv[k], ep_cur, fp, ep_prev]);
            }
        }
    }

    // Child edges: first interior face edges (fp, ep_k), then split parent edges (ep, a), (ep, b).
    let total_c_edges = total_c_faces.checked_add(2 * e_num)?;
    let mut c_edges = Vec::with_capacity(total_c_edges);
    let mut c_edge_faces = Vec::with_capacity(total_c_edges);
    let mut edge_lookup =
        std::collections::HashMap::<(u32, u32), u32>::with_capacity(total_c_edges);

    for (f, fe) in parent.face_edges.iter().enumerate() {
        let fp = (v_num + f) as u32;
        let m = fe.len();
        let base = f_off[f] as u32;
        for (k, &pe) in fe.iter().enumerate() {
            let ep = (v_num + f_num + pe as usize) as u32;
            let ei = c_edges.len() as u32;
            c_edges.push([fp, ep]);
            c_edge_faces.push(vec![base + k as u32, base + ((k + 1) % m) as u32]);
            let key = if fp < ep { (fp, ep) } else { (ep, fp) };
            edge_lookup.insert(key, ei);
        }
    }

    for (e, &[a, b]) in parent.edges.iter().enumerate() {
        let ep = (v_num + f_num + e) as u32;
        for end_v in [a, b] {
            let ei = c_edges.len() as u32;
            c_edges.push([ep, end_v]);
            let mut ef = Vec::with_capacity(2);
            for &pf in &parent.edge_faces[e] {
                let pfi = pf as usize;
                for c in f_off[pfi]..f_off[pfi + 1] {
                    let q = &c_faces[c];
                    if q.contains(&ep) && q.contains(&end_v) {
                        ef.push(c as u32);
                        break;
                    }
                }
            }
            if ef.len() != 2 {
                return None;
            }
            c_edge_faces.push(ef);
            let key = if ep < end_v { (ep, end_v) } else { (end_v, ep) };
            edge_lookup.insert(key, ei);
        }
    }

    let mut c_face_edges = Vec::with_capacity(total_c_faces);
    let mut c_vert_edges = vec![Vec::<u32>::new(); c_nv];
    for q in &c_faces {
        let mut fe = Vec::with_capacity(4);
        for k in 0..4 {
            let a = q[k];
            let b = q[(k + 1) % 4];
            let key = if a < b { (a, b) } else { (b, a) };
            let ei = *edge_lookup.get(&key)?;
            fe.push(ei);
            if !c_vert_edges[a as usize].contains(&ei) {
                c_vert_edges[a as usize].push(ei);
            }
            if !c_vert_edges[b as usize].contains(&ei) {
                c_vert_edges[b as usize].push(ei);
            }
        }
        c_face_edges.push(fe);
    }

    let mut seed_face = vec![u32::MAX; c_nv];
    for v in 0..v_num {
        if let Some(&pf) = parent.vert_faces[v].first() {
            let pfi = pf as usize;
            for c in f_off[pfi]..f_off[pfi + 1] {
                if c_faces[c].contains(&(v as u32)) {
                    seed_face[v] = c as u32;
                    break;
                }
            }
        }
    }
    for f in 0..f_num {
        seed_face[v_num + f] = f_off[f] as u32;
    }
    for e in 0..e_num {
        let ep = v_num + f_num + e;
        if let Some(&pf) = parent.edge_faces[e].first() {
            let pfi = pf as usize;
            let fp = (v_num + pfi) as u32;
            'outer: for c in f_off[pfi]..f_off[pfi + 1] {
                let q = &c_faces[c];
                for k in 0..4 {
                    if q[k] == ep as u32 && q[(k + 1) % 4] != fp {
                        seed_face[ep] = c as u32;
                        break 'outer;
                    }
                }
            }
        }
    }

    let mut c_vert_faces = vec![Vec::<u32>::new(); c_nv];
    for (v, &sf) in seed_face.iter().enumerate() {
        if sf != u32::MAX {
            c_vert_faces[v].push(sf);
        }
    }
    for (cf, q) in c_faces.iter().enumerate() {
        let cfu = cf as u32;
        for &a in q {
            if !c_vert_faces[a as usize].contains(&cfu) {
                c_vert_faces[a as usize].push(cfu);
            }
        }
    }

    let child_face_offsets: Vec<usize> = (0..=total_c_faces).map(|i| i * 4).collect();
    Some(Level {
        nv: c_nv,
        faces: c_faces,
        edges: c_edges,
        face_edges: c_face_edges,
        edge_faces: c_edge_faces,
        vert_faces: c_vert_faces,
        vert_edges: c_vert_edges,
        stencils,
        pos,
        child_face_offsets,
    })
}

fn eval_bspline_1d(t: f32) -> [f32; 4] {
    let one6th = 1.0f32 / 6.0f32;
    let t2 = t * t;
    let t3 = t * t2;
    [
        one6th * (1.0 - 3.0 * (t - t2) - t3),
        one6th * (4.0 - 6.0 * t2 + 3.0 * t3),
        one6th * (1.0 + 3.0 * (t + t2 - t3)),
        one6th * t3,
    ]
}

fn opp_quad(lvl: &Level, f: usize, k: usize) -> Option<(usize, usize)> {
    if lvl.faces.get(f)?.len() != 4 {
        return None;
    }
    let e = *lvl.face_edges.get(f)?.get(k)? as usize;
    let ef = lvl.edge_faces.get(e)?;
    if ef.len() != 2 {
        return None;
    }
    let af = if ef[0] as usize == f {
        ef[1] as usize
    } else {
        ef[0] as usize
    };
    if lvl.faces.get(af)?.len() != 4 {
        return None;
    }
    let b = lvl.faces[f][(k + 1) % 4];
    let j = lvl.faces[af].iter().position(|&x| x == b)?;
    Some((af, j))
}

fn gather_regular_16(lvl: &Level, qf: usize) -> Option<[usize; 16]> {
    let fv = &lvl.faces[qf];
    let mut cv = [0usize; 16];
    cv[5] = fv[0] as usize;
    cv[6] = fv[1] as usize;
    cv[9] = fv[3] as usize;
    cv[10] = fv[2] as usize;

    let (fb, jb) = opp_quad(lvl, qf, 0)?;
    cv[1] = lvl.faces[fb][(jb + 2) % 4] as usize;
    cv[2] = lvl.faces[fb][(jb + 3) % 4] as usize;

    let (fr, jr) = opp_quad(lvl, qf, 1)?;
    cv[7] = lvl.faces[fr][(jr + 2) % 4] as usize;
    cv[11] = lvl.faces[fr][(jr + 3) % 4] as usize;

    let (ft, jt) = opp_quad(lvl, qf, 2)?;
    cv[14] = lvl.faces[ft][(jt + 2) % 4] as usize;
    cv[13] = lvl.faces[ft][(jt + 3) % 4] as usize;

    let (fl, jl) = opp_quad(lvl, qf, 3)?;
    cv[8] = lvl.faces[fl][(jl + 2) % 4] as usize;
    cv[4] = lvl.faces[fl][(jl + 3) % 4] as usize;

    let (fbl, jbl) = opp_quad(lvl, fb, (jb + 1) % 4)?;
    cv[0] = lvl.faces[fbl][(jbl + 3) % 4] as usize;

    let (fbr, jbr) = opp_quad(lvl, fr, (jr + 1) % 4)?;
    cv[3] = lvl.faces[fbr][(jbr + 3) % 4] as usize;

    let (ftr, jtr) = opp_quad(lvl, ft, (jt + 1) % 4)?;
    cv[15] = lvl.faces[ftr][(jtr + 3) % 4] as usize;

    let (ftl, jtl) = opp_quad(lvl, fl, (jl + 1) % 4)?;
    cv[12] = lvl.faces[ftl][(jtl + 3) % 4] as usize;
    Some(cv)
}

fn eval_corner_limit(lvl: &Level, qf: usize, corner: usize, coarse: &[Vec4]) -> Option<[f32; 3]> {
    let qfv = lvl.faces.get(qf)?;
    if qfv.len() != 4 {
        return None;
    }
    let vc = *qfv.get(corner)?;
    let nf = lvl.vert_faces.get(vc as usize)?.len();
    let n = nf as f32;
    let denom = n * (n + 5.0);
    let wv = (n * n) / denom;
    let we = 4.0 / denom;
    let wd = 1.0 / denom;
    let mut st = Stencil::default();
    st.add(&lvl.stencils[vc as usize], wv);
    let mut f = qf;
    for _ in 0..nf {
        let fv = lvl.faces.get(f)?;
        if fv.len() != 4 {
            return None;
        }
        let k = fv.iter().position(|&x| x == vc)?;
        let e_next = fv[(k + 1) % 4];
        let diag = fv[(k + 2) % 4];
        st.add(&lvl.stencils[e_next as usize], we);
        st.add(&lvl.stencils[diag as usize], wd);
        let e_in = lvl.face_edges[f][(k + 3) % 4] as usize;
        let ef = &lvl.edge_faces[e_in];
        f = if ef[0] as usize == f {
            ef[1] as usize
        } else {
            ef[0] as usize
        };
    }
    Some(st.eval(coarse))
}

fn eval_adaptive_point(
    lvls: &[Level],
    quality: usize,
    mut d: usize,
    mut qf: usize,
    mut s: f32,
    mut t: f32,
    coarse: &[Vec4],
) -> Option<[f32; 3]> {
    while d < quality {
        let fv = lvls.get(d)?.faces.get(qf)?;
        let reg = fv.len() == 4
            && fv.iter().all(|&x| lvls[d].vert_is_regular(x))
            && (d > 0 || gather_regular_16(&lvls[0], qf).is_some());
        if reg {
            break;
        }
        let cu = usize::from(s >= 0.5);
        let cv = usize::from(t >= 0.5);
        s = s * 2.0 - cu as f32;
        t = t * 2.0 - cv as f32;
        const CHILD_MAP: [usize; 4] = [0, 1, 3, 2];
        qf = lvls[d].child_face_offsets[qf] + CHILD_MAP[cv * 2 + cu];
        d += 1;
    }
    let fv = lvls.get(d)?.faces.get(qf)?;
    if fv.len() == 4
        && fv.iter().all(|&x| lvls[d].vert_is_regular(x))
        && (d > 0 || gather_regular_16(&lvls[0], qf).is_some())
    {
        let cv16 = gather_regular_16(&lvls[d], qf)?;
        let ws = eval_bspline_1d(s);
        let wt = eval_bspline_1d(t);
        let mut p = [0.0f32; 3];
        for r in 0..4 {
            for c in 0..4 {
                let w = ws[c] * wt[r];
                let pt = lvls[d].pos[cv16[r * 4 + c]];
                p[0] += pt[0] * w;
                p[1] += pt[1] * w;
                p[2] += pt[2] * w;
            }
        }
        Some(p)
    } else if (s == 0.0 || s == 1.0) && (t == 0.0 || t == 1.0) {
        let corner = match (s == 1.0, t == 1.0) {
            (false, false) => 0,
            (true, false) => 1,
            (true, true) => 2,
            (false, true) => 3,
        };
        eval_corner_limit(&lvls[d], qf, corner, coarse)
    } else {
        None
    }
}

fn corner_offset(corner: u32) -> (u32, u32) {
    match corner & 3 {
        0 => (0, 0),
        1 => (1, 0),
        2 => (1, 1),
        _ => (0, 1),
    }
}

pub(super) fn try_project(
    engine: &Engine,
    coarse_cage: &Cage,
    mesh: &mut Cage,
    levels: u32,
    quality: u32,
) -> Result<bool> {
    if levels == 0 || levels > quality {
        return Ok(false);
    }
    let Some(_) = 4usize
        .checked_pow(quality)
        .and_then(|f| coarse_cage.topology.indices.len().checked_mul(f))
    else {
        return Ok(false);
    };
    let coarse_pos = coarse_cage.positions.cpu()?;
    let Some(l0) = build_level0(coarse_pos, coarse_cage) else {
        return Ok(false);
    };
    let has_non_quad = l0.faces.iter().any(|f| f.len() != 4);
    let q = quality as usize + usize::from(has_non_quad);
    let mut lvls = Vec::with_capacity(q + 1);
    lvls.push(l0);
    for d in 0..q {
        let Some(next_lvl) = subdivide_uniform(&lvls[d], coarse_pos) else {
            return Ok(false);
        };
        lvls.push(next_lvl);
    }

    let vcount = mesh.vertex_count();
    let per_corner = 4usize.pow(levels - 1);
    let (quads, tail) = mesh.topology.indices.as_chunks::<4>();
    if !tail.is_empty()
        || coarse_cage.topology.indices.len().checked_mul(per_corner) != Some(quads.len())
    {
        return Ok(false);
    }
    let max = 1u32 << levels;
    let half = max / 2;
    let inv_max = 1.0f32 / max as f32;
    let inv_half = if half > 0 { 1.0f32 / half as f32 } else { 1.0 };

    let mut seen = vec![false; vcount];
    let mut out = vec![Vec4::ZERO; vcount];
    let mut blocks = quads.chunks_exact(per_corner);
    for (fi, face) in lvls[0].faces.iter().enumerate() {
        let is_quad = face.len() == 4;
        for loop_index in 0..face.len() {
            let Some(block) = blocks.next() else {
                return Ok(false);
            };
            for (ordinal, quad) in block.iter().enumerate() {
                let (patch, mut start, mut x, mut y) = if is_quad {
                    let corner = loop_index as u32;
                    let (dx, dy) = corner_offset(corner);
                    (0usize, corner, dx, dy)
                } else {
                    (loop_index, 0u32, 0u32, 0u32)
                };
                for depth in (0..levels - 1).rev() {
                    let child = ((ordinal >> (2 * depth)) & 3) as u32;
                    start = (start + child) & 3;
                    let (dx, dy) = corner_offset(start);
                    x = 2 * x + dx;
                    y = 2 * y + dy;
                }
                for (pos, &vid) in quad.iter().enumerate() {
                    let vi = vid as usize;
                    if vi >= vcount {
                        return Ok(false);
                    }
                    if seen[vi] {
                        continue;
                    }
                    let (dx, dy) = corner_offset((start + pos as u32) & 3);
                    let (ix, iy) = (x + dx, y + dy);
                    let pt = if is_quad {
                        eval_adaptive_point(
                            &lvls,
                            q,
                            0,
                            fi,
                            ix as f32 * inv_max,
                            iy as f32 * inv_max,
                            coarse_pos,
                        )
                    } else {
                        if levels < 1 {
                            return Ok(false);
                        }
                        let qf1 = lvls[0].child_face_offsets[fi] + patch;
                        eval_adaptive_point(
                            &lvls,
                            q,
                            1,
                            qf1,
                            ix as f32 * inv_half,
                            iy as f32 * inv_half,
                            coarse_pos,
                        )
                    };
                    let Some(p) = pt else {
                        return Ok(false);
                    };
                    if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                        return Ok(false);
                    }
                    seen[vi] = true;
                    out[vi] = Vec4::new(p[0], p[1], p[2], 1.0);
                }
            }
        }
    }
    if seen.contains(&false) {
        return Ok(false);
    }
    *mesh = mesh.with_positions(engine, engine.upload_owned(out)?)?;
    Ok(true)
}
