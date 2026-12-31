//! The M_ADJ vertex mesh of `bmesh_bevel.cc`: canonical indexing, cubic
//! subdivision, interpolation to the segment count and the cube-corner and
//! pipe special cases.
use super::profile::{make_unit_cube_map, make_unit_square_map, snap_to_superellipsoid};
use super::*;

impl VMesh {
    pub(super) fn new_adj(count: usize, seg: usize, bounds: BV) -> Self {
        Self {
            mesh: vec![
                NewVert {
                    v: NIL,
                    co: [0.; 3]
                };
                count * (1 + seg / 2) * (1 + seg)
            ],
            boundstart: bounds,
            count,
            seg,
            kind: MeshKind::Adj,
        }
    }

    /// mesh_vert_canon: the stored vertex that (i, j, k) is equivalent to.
    pub(super) fn canon(&self, i: usize, j: usize, k: usize) -> usize {
        let n = self.count;
        let ns = self.seg;
        let ns2 = ns / 2;
        let odd = ns % 2;
        if odd == 0 && j == ns2 && k == ns2 {
            self.at(0, j, k)
        } else if j < ns2 + odd && k <= ns2 {
            self.at(i, j, k)
        } else if k <= ns2 {
            self.at((i + n - 1) % n, k, ns - j)
        } else {
            self.at((i + 1) % n, ns - k, j)
        }
    }

    pub(super) fn is_canon(&self, i: usize, j: usize, k: usize) -> bool {
        let ns2 = self.seg / 2;
        if self.seg % 2 == 1 {
            j <= ns2 && k <= ns2
        } else {
            (j < ns2 && k <= ns2) || (j == ns2 && k == ns2 && i == 0)
        }
    }

    pub(super) fn copy_equiv_verts(&mut self) {
        let ns = self.seg;
        for i in 0..self.count {
            for j in 0..=ns / 2 {
                for k in 0..=ns {
                    if !self.is_canon(i, j, k) {
                        let from = self.mesh[self.canon(i, j, k)];
                        let to = self.at(i, j, k);
                        self.mesh[to] = from;
                    }
                }
            }
        }
    }

    fn center(&self) -> V3 {
        let ns2 = self.seg / 2;
        if self.seg % 2 == 1 {
            let mut cent = [0.; 3];
            for i in 0..self.count {
                cent = add(cent, self.mesh[self.at(i, ns2, ns2)].co);
            }
            mul(cent, 1. / self.count as f32)
        } else {
            self.mesh[self.at(0, ns2, ns2)].co
        }
    }

    fn co(&self, i: usize, j: usize, k: usize) -> V3 {
        self.mesh[self.at(i, j, k)].co
    }

    fn canon_co(&self, i: usize, j: usize, k: usize) -> V3 {
        self.mesh[self.canon(i, j, k)].co
    }

    fn set(&mut self, i: usize, j: usize, k: usize, co: V3) {
        let at = self.at(i, j, k);
        self.mesh[at].co = co;
    }

    fn fill_fracs(&self, i: usize) -> Vec<f32> {
        let ns = self.seg;
        let mut frac = vec![0f32; ns + 1];
        let mut total = 0f32;
        for k in 0..ns {
            total += dist(self.co(i, 0, k), self.co(i, 0, k + 1));
            frac[k + 1] = total;
        }
        if total > 0. {
            for f in &mut frac[1..] {
                *f /= total;
            }
        } else {
            frac[ns] = 1.;
        }
        frac
    }
}

fn avg4(a: V3, b: V3, c: V3, d: V3) -> V3 {
    mul(add(add(add(a, b), c), d), 0.25)
}

fn sabin_gamma(n: usize) -> f32 {
    match n {
        0..=2 => 0.,
        3 => 0.065_247_58,
        4 => 0.25,
        5 => 0.401_983_44,
        6 => 0.523_423_25,
        _ => {
            let k = (std::f64::consts::PI / n as f64).cos();
            let k2 = k * k;
            let k4 = k2 * k2;
            let k6 = k4 * k2;
            let y = (3f64.sqrt() * (64.0 * k6 - 144.0 * k4 + 135.0 * k2 - 27.0).sqrt() + 9.0 * k)
                .powf(1.0 / 3.0);
            let x = 0.480749856769136 * y - (0.231120424783545 * (12.0 * k2 - 9.0)) / y;
            ((k * x + 2.0 * k2 - 1.0) / (x * x * (k * x + 1.0))) as f32
        }
    }
}

fn interp_range(frac: &[f32], n: usize, f: f32) -> (usize, f32) {
    for i in 0..n {
        if f <= frac[i + 1] {
            let rest = f - frac[i];
            let rest = if rest == 0. {
                0.
            } else {
                rest / (frac[i + 1] - frac[i])
            };
            if i == n - 1 && rest == 1. {
                return (n, 0.);
            }
            return (i, rest);
        }
    }
    (n, 0.)
}

fn invert_affine(m: &[[f32; 4]; 4]) -> Option<[[f32; 4]; 4]> {
    let a = |c: usize, r: usize| m[c][r] as f64;
    let det = a(0, 0) * (a(1, 1) * a(2, 2) - a(2, 1) * a(1, 2))
        - a(1, 0) * (a(0, 1) * a(2, 2) - a(2, 1) * a(0, 2))
        + a(2, 0) * (a(0, 1) * a(1, 2) - a(1, 1) * a(0, 2));
    if det == 0. || !det.is_finite() {
        return None;
    }
    let mut out = [[0f32; 4]; 4];
    let mut inv = [[0f64; 3]; 3];
    for c in 0..3 {
        for r in 0..3 {
            let (c1, c2) = ((r + 1) % 3, (r + 2) % 3);
            let (r1, r2) = ((c + 1) % 3, (c + 2) % 3);
            inv[c][r] = (a(c1, r1) * a(c2, r2) - a(c1, r2) * a(c2, r1)) / det;
            out[c][r] = inv[c][r] as f32;
        }
    }
    for r in 0..3 {
        out[3][r] = -(inv[0][r] * a(3, 0) + inv[1][r] * a(3, 1) + inv[2][r] * a(3, 2)) as f32;
    }
    out[3][3] = 1.;
    Some(out)
}

impl Bevel {
    fn fill_profile_fracs(&self, bndv: BV, ns: usize) -> Vec<f32> {
        let mut frac = vec![0f32; ns + 1];
        let mut total = 0f32;
        let mut co = self.bnd[bndv].co;
        for k in 0..ns {
            let nextco = self.get_profile_point(&self.bnd[bndv].profile, k + 1, ns);
            total += dist(co, nextco);
            frac[k + 1] = total;
            co = nextco;
        }
        if total > 0. {
            for f in &mut frac[1..] {
                *f /= total;
            }
        } else {
            frac[ns] = 1.;
        }
        frac
    }

    /// interp_vmesh: resample a power-of-two vmesh to nseg profile segments.
    fn interp_vmesh(&self, vm_in: &VMesh, nseg: usize) -> VMesh {
        let n_bndv = vm_in.count;
        let ns_in = vm_in.seg;
        let nseg2 = nseg / 2;
        let odd = nseg % 2;
        let mut vm_out = VMesh::new_adj(n_bndv, nseg, vm_in.boundstart);
        let mut prev_frac = vm_in.fill_fracs(n_bndv - 1);
        let mut bndv = vm_in.boundstart;
        let mut prev_new_frac = self.fill_profile_fracs(self.bnd[bndv].prev, nseg);
        for i in 0..n_bndv {
            let frac = vm_in.fill_fracs(i);
            let new_frac = self.fill_profile_fracs(bndv, nseg);
            for j in 0..nseg2 + odd {
                for (k, &fraction) in new_frac.iter().enumerate().take(nseg2 + 1) {
                    let (k_in, restk) = interp_range(&frac, ns_in, fraction);
                    let (k_in_prev, restkprev) =
                        interp_range(&prev_frac, ns_in, prev_new_frac[nseg - j]);
                    let mut j_in = ns_in - k_in_prev;
                    let mut restj = -restkprev;
                    if restj > -EPSILON {
                        restj = 0.;
                    } else {
                        j_in -= 1;
                        restj += 1.;
                    }
                    let co = if restj < EPSILON && restk < EPSILON {
                        vm_in.canon_co(i, j_in, k_in)
                    } else {
                        let j0inc = usize::from(!(restj < EPSILON || j_in == ns_in));
                        let k0inc = usize::from(!(restk < EPSILON || k_in == ns_in));
                        let q0 = vm_in.canon_co(i, j_in, k_in);
                        let q1 = vm_in.canon_co(i, j_in, k_in + k0inc);
                        let q2 = vm_in.canon_co(i, j_in + j0inc, k_in + k0inc);
                        let q3 = vm_in.canon_co(i, j_in + j0inc, k_in);
                        let (u, v) = (restk, restj);
                        let mut res = mul(q0, (1. - u) * (1. - v));
                        res = add(res, mul(q1, u * (1. - v)));
                        res = add(res, mul(q2, u * v));
                        add(res, mul(q3, (1. - u) * v))
                    };
                    vm_out.set(i, j, k, co);
                }
            }
            bndv = self.bnd[bndv].next;
            prev_frac = frac;
            prev_new_frac = new_frac;
        }
        if odd == 0 {
            vm_out.set(0, nseg2, nseg2, vm_in.center());
        }
        vm_out.copy_equiv_verts();
        vm_out
    }

    /// cubic_subdiv: one Catmull-Clark step with Levin's boundary rules.
    fn cubic_subdiv(&self, vm_in: &mut VMesh) -> VMesh {
        let n_boundary = vm_in.count;
        let ns_in = vm_in.seg;
        let ns_in2 = ns_in / 2;
        let ns_out = 2 * ns_in;
        let mut vm_out = VMesh::new_adj(n_boundary, ns_out, vm_in.boundstart);
        let smooth = |co: V3, co1: V3, co2: V3| {
            let acc = madd(add(co1, co2), co, -2.);
            madd(co, acc, -1. / 6.)
        };
        for i in 0..n_boundary {
            vm_out.set(i, 0, 0, vm_in.co(i, 0, 0));
            for k in 1..ns_in {
                let co = smooth(
                    vm_in.co(i, 0, k),
                    vm_in.co(i, 0, k - 1),
                    vm_in.co(i, 0, k + 1),
                );
                let at = vm_out.canon(i, 0, 2 * k);
                vm_out.mesh[at].co = co;
            }
        }
        let mut bndv = vm_out.boundstart;
        for i in 0..n_boundary {
            for k in (1..ns_out).step_by(2) {
                let co = self.get_profile_point(&self.bnd[bndv].profile, k, ns_out);
                let co = smooth(
                    co,
                    vm_out.canon_co(i, 0, k - 1),
                    vm_out.canon_co(i, 0, k + 1),
                );
                let at = vm_out.canon(i, 0, k);
                vm_out.mesh[at].co = co;
            }
            bndv = self.bnd[bndv].next;
        }
        vm_out.copy_equiv_verts();
        for i in 0..n_boundary {
            for k in 0..ns_in {
                vm_in.set(i, 0, k, vm_out.co(i, 0, 2 * k));
            }
        }
        vm_in.copy_equiv_verts();
        for i in 0..n_boundary {
            for j in 0..ns_in2 {
                for k in 0..ns_in2 {
                    let co = avg4(
                        vm_in.co(i, j, k),
                        vm_in.co(i, j, k + 1),
                        vm_in.co(i, j + 1, k),
                        vm_in.co(i, j + 1, k + 1),
                    );
                    vm_out.set(i, 2 * j + 1, 2 * k + 1, co);
                }
            }
        }
        for i in 0..n_boundary {
            for j in 0..ns_in2 {
                for k in 1..=ns_in2 {
                    let co = avg4(
                        vm_in.co(i, j, k),
                        vm_in.co(i, j + 1, k),
                        vm_out.canon_co(i, 2 * j + 1, 2 * k - 1),
                        vm_out.canon_co(i, 2 * j + 1, 2 * k + 1),
                    );
                    vm_out.set(i, 2 * j + 1, 2 * k, co);
                }
            }
        }
        for i in 0..n_boundary {
            for j in 1..ns_in2 {
                for k in 0..ns_in2 {
                    let co = avg4(
                        vm_in.co(i, j, k),
                        vm_in.co(i, j, k + 1),
                        vm_out.canon_co(i, 2 * j - 1, 2 * k + 1),
                        vm_out.canon_co(i, 2 * j + 1, 2 * k + 1),
                    );
                    vm_out.set(i, 2 * j, 2 * k + 1, co);
                }
            }
        }
        let gamma = 0.25f32;
        let beta = -gamma;
        for i in 0..n_boundary {
            for j in 1..ns_in2 {
                for k in 1..=ns_in2 {
                    let co1 = avg4(
                        vm_out.canon_co(i, 2 * j, 2 * k - 1),
                        vm_out.canon_co(i, 2 * j, 2 * k + 1),
                        vm_out.canon_co(i, 2 * j - 1, 2 * k),
                        vm_out.canon_co(i, 2 * j + 1, 2 * k),
                    );
                    let co2 = avg4(
                        vm_out.canon_co(i, 2 * j - 1, 2 * k - 1),
                        vm_out.canon_co(i, 2 * j + 1, 2 * k - 1),
                        vm_out.canon_co(i, 2 * j - 1, 2 * k + 1),
                        vm_out.canon_co(i, 2 * j + 1, 2 * k + 1),
                    );
                    let co = madd(madd(co1, co2, beta), vm_in.co(i, j, k), gamma);
                    vm_out.set(i, 2 * j, 2 * k, co);
                }
            }
        }
        vm_out.copy_equiv_verts();
        let gamma = sabin_gamma(n_boundary);
        let beta = -gamma;
        let mut co1 = [0.; 3];
        let mut co2 = [0.; 3];
        for i in 0..n_boundary {
            co1 = add(co1, vm_out.co(i, ns_in, ns_in - 1));
            co2 = add(co2, vm_out.co(i, ns_in - 1, ns_in - 1));
            co2 = add(co2, vm_out.co(i, ns_in - 1, ns_in + 1));
        }
        let mut co = mul(co1, 1. / n_boundary as f32);
        co = madd(co, co2, beta / (2. * n_boundary as f32));
        co = madd(co, vm_in.co(0, ns_in2, ns_in2), gamma);
        for i in 0..n_boundary {
            vm_out.set(i, ns_in, ns_in, co);
        }
        let mut bndv = vm_out.boundstart;
        for i in 0..n_boundary {
            let inext = (i + 1) % n_boundary;
            for k in 0..=ns_out {
                let co = self.get_profile_point(&self.bnd[bndv].profile, k, ns_out);
                vm_out.set(i, 0, k, co);
                if k >= ns_in && k < ns_out {
                    vm_out.set(inext, ns_out - k, 0, co);
                }
            }
            bndv = self.bnd[bndv].next;
        }
        vm_out
    }

    /// make_cube_corner_adj_vmesh: the unit sphere octant pattern.
    fn make_cube_corner_adj_vmesh(&mut self) -> VMesh {
        let nseg = self.p.seg;
        let r = self.pro_super_r;
        if self.extra.custom_profile.is_none() {
            if r == PRO_SQUARE_R {
                return self.make_cube_corner_square(nseg);
            }
            if r == PRO_SQUARE_IN_R {
                return self.make_cube_corner_square_in(nseg);
            }
        }
        let mut vm0 = VMesh::new_adj(3, 2, NONE);
        vm0.count = 0;
        for i in 0..3 {
            let mut co = [0.; 3];
            co[i] = 1.;
            Self::add_new_bound_vert(&mut self.bnd, &mut vm0, co);
        }
        let mut bndv = vm0.boundstart;
        for i in 0..3 {
            let mut coc = [0.; 3];
            coc[i] = 1.;
            coc[(i + 1) % 3] = 1.;
            let next = self.bnd[bndv].next;
            let start = self.bnd[bndv].co;
            let end = self.bnd[next].co;
            let mut pro = std::mem::take(&mut self.bnd[bndv].profile);
            pro.super_r = r;
            pro.start = start;
            pro.end = end;
            pro.middle = coc;
            pro.plane_co = start;
            pro.plane_no = cross(start, end);
            pro.proj_dir = pro.plane_no;
            self.calculate_profile(bndv, &mut pro);
            vm0.set(i, 0, 0, start);
            vm0.set(i, 0, 1, self.get_profile_point(&pro, 1, 2));
            self.bnd[bndv].profile = pro;
            bndv = next;
        }
        let mut co = [(1.0f64 / 3.0f64.sqrt()) as f32; 3];
        if nseg > 2 {
            if r > 1.5 {
                co = mul(co, 1.4);
            } else if r < 0.75 {
                co = mul(co, 0.6);
            }
        }
        vm0.set(0, 1, 1, co);
        vm0.copy_equiv_verts();
        let mut vm1 = vm0;
        while vm1.seg < nseg {
            vm1 = self.cubic_subdiv(&mut vm1);
        }
        if vm1.seg != nseg {
            vm1 = self.interp_vmesh(&vm1, nseg);
        }
        for v in &mut vm1.mesh {
            v.co = snap_to_superellipsoid(v.co, r);
        }
        vm1
    }

    /// Special case for cube corner with r == PRO_SQUARE_R (straight sides).
    fn make_cube_corner_square(&mut self, nseg: usize) -> VMesh {
        let ns2 = nseg / 2;
        let mut vm = VMesh::new_adj(3, nseg, NONE);
        vm.count = 0;
        for i in 0..3 {
            let mut co = [0.; 3];
            co[i] = 1.;
            Self::add_new_bound_vert(&mut self.bnd, &mut vm, co);
        }
        for i in 0..3 {
            for j in 0..=ns2 {
                for k in 0..=ns2 {
                    if !vm.is_canon(i, j, k) {
                        continue;
                    }
                    let mut co = [0.; 3];
                    co[i] = 1.;
                    co[(i + 1) % 3] = k as f32 * 2. / nseg as f32;
                    co[(i + 2) % 3] = j as f32 * 2. / nseg as f32;
                    vm.set(i, j, k, co);
                }
            }
        }
        vm.copy_equiv_verts();
        vm
    }

    /// Special case for cube corner with r == PRO_SQUARE_IN_R (inward sides).
    fn make_cube_corner_square_in(&mut self, nseg: usize) -> VMesh {
        let ns2 = nseg / 2;
        let odd = nseg % 2;
        let mut vm = VMesh::new_adj(3, nseg, NONE);
        vm.count = 0;
        for i in 0..3 {
            let mut co = [0.; 3];
            co[i] = 1.;
            Self::add_new_bound_vert(&mut self.bnd, &mut vm, co);
        }
        let b = if odd != 0 {
            2. / (2. * ns2 as f32 + std::f32::consts::SQRT_2)
        } else {
            2. / nseg as f32
        };
        for i in 0..3 {
            for k in 0..=ns2 {
                let f = 1. - k as f32 * b;
                let mut co = [0.; 3];
                co[i] = f;
                vm.set(i, 0, k, co);
                let mut co = [0.; 3];
                co[(i + 1) % 3] = f;
                vm.set(i, 0, nseg - k, co);
            }
        }
        vm
    }

    fn edge_face_angle_signed(&self, e: u32) -> f32 {
        let loops = self.bm.loops_of_edge(e);
        if loops.len() != 2 {
            return 0.;
        }
        let l1 = &self.bm.loops.items[loops[0] as usize];
        let l2 = &self.bm.loops.items[loops[1] as usize];
        let (n1, n2) = (self.fno(l1.f), self.fno(l2.f));
        let a = angle_normalized(n1, n2);
        let convex = n1 == n2 || {
            let next = self.bm.loops.items[l1.next as usize].v;
            dot(sub(self.co(next), self.co(l1.v)), cross(n1, n2)) > 0.
        };
        if convex { a } else { -a }
    }

    /// tri_corner_test: 1 for a cube-like corner, 0 for a near one, else -1.
    pub(super) fn tri_corner_test(&self, bv: usize) -> i32 {
        let b = &self.bvs[bv];
        // The superellipse snapping of this case is not helpful with custom
        // profiles enabled, and vertex bevels never use it.
        if self.extra.affect_vertices || self.extra.custom_profile.is_some() {
            return -1;
        }
        if b.vmesh.count != 3 {
            return 0;
        }
        let mut in_plane_e = 0;
        let offset = self.eh[b.edges].offset_l;
        let mut totang = 0f32;
        for e in b.edges..b.edges + b.edgecount {
            let ang = self.edge_face_angle_signed(self.eh[e].e);
            let absang = ang.abs();
            if absang as f64 <= std::f64::consts::FRAC_PI_4 {
                in_plane_e += 1;
            } else if absang >= 3. * (std::f64::consts::FRAC_PI_4 as f32) {
                return -1;
            }
            if self.eh[e].is_bev && (self.eh[e].offset_l - offset).abs() > EPSILON {
                return -1;
            }
            totang += ang;
        }
        if in_plane_e + 3 != b.edgecount {
            return -1;
        }
        let angdiff = (totang.abs() - 3. * (std::f64::consts::FRAC_PI_2 as f32)).abs();
        let square_angdiff =
            self.pro_super_r == PRO_SQUARE_R && angdiff > std::f32::consts::PI / 16.;
        if square_angdiff || angdiff as f64 > std::f64::consts::FRAC_PI_4 {
            return -1;
        }
        if b.edgecount != 3 || b.selcount != 3 {
            return 0;
        }
        1
    }

    pub(super) fn tri_corner_adj_vmesh(&mut self, bv: usize) -> VMesh {
        let b0 = self.bvs[bv].vmesh.boundstart;
        let b1 = self.bnd[b0].next;
        let b2 = self.bnd[b1].next;
        let mat = make_unit_cube_map(
            self.bnd[b0].co,
            self.bnd[b1].co,
            self.bnd[b2].co,
            self.co(self.bvs[bv].v),
        );
        let mut vm = self.make_cube_corner_adj_vmesh();
        for v in &mut vm.mesh {
            v.co = mul_m4_v3(&mat, v.co);
        }
        vm
    }

    /// adj_vmesh: the vertex mesh bounded by the profiles around bv.
    pub(super) fn adj_vmesh(&mut self, bv: usize) -> VMesh {
        let n_bndv = self.bvs[bv].vmesh.count;
        if n_bndv == 3
            && !self.extra.affect_vertices
            && self.tri_corner_test(bv) != -1
            && self.pro_super_r != PRO_SQUARE_IN_R
        {
            return self.tri_corner_adj_vmesh(bv);
        }
        let nseg = self.bvs[bv].vmesh.seg;
        let mut vm0 = VMesh::new_adj(n_bndv, 2, self.bvs[bv].vmesh.boundstart);
        let mut bndv = vm0.boundstart;
        let mut boundverts_center = [0.; 3];
        for i in 0..n_bndv {
            vm0.set(i, 0, 0, self.bnd[bndv].co);
            vm0.set(
                i,
                0,
                1,
                self.get_profile_point(&self.bnd[bndv].profile, 1, 2),
            );
            boundverts_center = add(boundverts_center, self.bnd[bndv].co);
            bndv = self.bnd[bndv].next;
        }
        boundverts_center = mul(boundverts_center, 1. / n_bndv as f32);
        let original_vertex = self.co(self.bvs[bv].v);
        let center_direction = sub(original_vertex, boundverts_center);
        let center = if len_sq(center_direction) > EPSILON_SQ {
            madd(boundverts_center, center_direction, self.spacing.fullness)
        } else {
            boundverts_center
        };
        vm0.set(0, 1, 1, center);
        vm0.copy_equiv_verts();
        let mut vm1 = vm0;
        loop {
            vm1 = self.cubic_subdiv(&mut vm1);
            if vm1.seg >= nseg {
                break;
            }
        }
        if vm1.seg != nseg {
            vm1 = self.interp_vmesh(&vm1, nseg);
        }
        vm1
    }

    /// square_out_adj_vmesh: the profile-1 corner mesh for 3+ beveled edges
    /// and an even segment count; the straight profile lies on the original
    /// corner's faces and edges.
    #[allow(clippy::needless_range_loop, clippy::explicit_counter_loop)]
    pub(super) fn square_out_adj_vmesh(&self, bv: usize) -> VMesh {
        let n_bndv = self.bvs[bv].vmesh.count;
        let ns = self.bvs[bv].vmesh.seg;
        let ns2 = ns / 2;
        let odd = ns % 2;
        let mut ns2inv = 1. / ns2 as f32;
        let mut vm = VMesh::new_adj(n_bndv, ns, self.bvs[bv].vmesh.boundstart);
        let stride = ns2 + 1;
        let mut centerline = vec![[0f32; 3]; n_bndv * stride];
        let mut cset = vec![false; n_bndv];
        let vco = self.co(self.bvs[bv].v);

        // Find where each offset line meets the adjacent edges, keeping the
        // point closest to the original vertex.
        let mut bndv = vm.boundstart;
        let mut i = 0;
        while i < n_bndv {
            let bndco = self.bnd[bndv].co;
            let e1 = self.bnd[bndv].efirst;
            let e2 = self.bnd[bndv].elast;
            let ang_kind = if e1 != NONE && e2 != NONE {
                self.edges_angle_kind(e1, e2, self.bvs[bv].v)
            } else {
                AngleKind::Straight
            };
            if self.bnd[bndv].is_patch_start {
                let next = self.bnd[bndv].next;
                centerline[i * stride] = mid(bndco, self.bnd[next].co);
                cset[i] = true;
                bndv = next;
                i += 1;
                let next = self.bnd[bndv].next;
                centerline[i * stride] = mid(self.bnd[bndv].co, self.bnd[next].co);
                cset[i] = true;
                bndv = next;
                i += 1;
            } else if self.bnd[bndv].is_arc_start {
                centerline[i * stride] = self.bnd[bndv].profile.middle;
                bndv = self.bnd[bndv].next;
                cset[i] = true;
                i += 1;
            } else if ang_kind == AngleKind::Smaller {
                let [a1, b1] = self.ends(self.eh[e1].e);
                let [a2, b2] = self.ends(self.eh[e2].e);
                let (p1, q1) = (self.co(a1), self.co(b1));
                let (p2, q2) = (self.co(a2), self.co(b2));
                let dir1 = sub(p1, q1);
                let dir2 = sub(p2, q2);
                let co1 = add(bndco, dir1);
                let co2 = add(bndco, dir2);
                let (ikind, v1co, _) = isect_line_line(p1, q1, bndco, co2);
                let v1set = ikind != 0;
                let (ikind, v2co, _) = isect_line_line(p2, q2, bndco, co1);
                let v2set = ikind != 0;
                let iprev = if i == 0 { n_bndv - 1 } else { i - 1 };
                if v2set {
                    if cset[i] {
                        let cur = centerline[i * stride];
                        if len_sq(sub(cur, vco)) > len_sq(sub(v2co, vco)) {
                            centerline[i * stride] = v2co;
                        }
                    } else {
                        centerline[i * stride] = v2co;
                        cset[i] = true;
                    }
                }
                if v1set {
                    if cset[iprev] {
                        let cur = centerline[iprev * stride];
                        if len_sq(sub(cur, vco)) > len_sq(sub(v1co, vco)) {
                            centerline[iprev * stride] = v1co;
                        }
                    } else {
                        centerline[iprev * stride] = v1co;
                        cset[iprev] = true;
                    }
                }
            }
            bndv = self.bnd[bndv].next;
            i += 1;
        }
        // Fill any centerline points not set by the first pass.
        let mut bndv = vm.boundstart;
        for i in 0..n_bndv {
            if !cset[i] {
                let next = self.bnd[bndv].next;
                let prev = self.bnd[bndv].prev;
                let e1 = self.bnd[next].efirst;
                let co1 = self.bnd[bndv].co;
                let co2 = self.bnd[next].co;
                if e1 != NONE {
                    let [a, b] = self.ends(self.eh[e1].e);
                    let (pa, pb) = (self.co(a), self.co(b));
                    if self.bnd[prev].is_arc_start && self.bnd[next].is_arc_start {
                        let (ikind, meet1, _) = isect_line_line(pa, pb, co1, co2);
                        if ikind != 0 {
                            centerline[i * stride] = meet1;
                            cset[i] = true;
                        }
                    } else if self.bnd[prev].is_arc_start {
                        centerline[i * stride] = closest_to_line_segment(co1, pa, pb);
                        cset[i] = true;
                    } else {
                        centerline[i * stride] = closest_to_line_segment(co2, pa, pb);
                        cset[i] = true;
                    }
                }
                if !cset[i] {
                    centerline[i * stride] = mid(co1, co2);
                    cset[i] = true;
                }
            }
            bndv = self.bnd[bndv].next;
        }
        // Interpolate the rest of each centerline toward the original vertex.
        let mut bndv = vm.boundstart;
        let mut co1 = [0.; 3];
        for i in 0..n_bndv {
            if odd != 0 {
                let next = self.bnd[bndv].next;
                let ang =
                    0.5 * angle(sub(self.bnd[bndv].co, co1), sub(self.bnd[next].co, co1));
                let finalfrac = if ang > SMALL_ANG {
                    (0.5 / ang.sin()).min(0.8)
                } else {
                    0.8
                };
                ns2inv = 1. / (ns2 as f32 + finalfrac);
            }
            let base = i * stride;
            co1 = centerline[base];
            for j in 1..=ns2 {
                centerline[base + j] = interp(co1, vco, j as f32 * ns2inv);
            }
            bndv = self.bnd[bndv].next;
        }
        // Edge and mid/near-mid line coordinates.
        let mut bndv = vm.boundstart;
        for i in 0..n_bndv {
            let co1 = self.bnd[bndv].co;
            let iprev = if i == 0 { n_bndv - 1 } else { i - 1 };
            let co2 = centerline[iprev * stride];
            for j in 0..(ns2 + odd) {
                vm.set(i, j, 0, interp(co1, co2, j as f32 * ns2inv));
            }
            let co2 = centerline[i * stride];
            for k in 1..=ns2 {
                vm.set(i, 0, k, interp(co1, co2, k as f32 * ns2inv));
            }
            bndv = self.bnd[bndv].next;
        }
        if odd == 0 {
            vm.set(0, ns2, ns2, vco);
        }
        vm.copy_equiv_verts();
        // Interior points: intersections of the edge and centerline rays.
        for i in 0..n_bndv {
            let im1 = if i == 0 { n_bndv - 1 } else { i - 1 };
            for j in 1..(ns2 + odd) {
                for k in 1..=ns2 {
                    let p1 = vm.co(i, 0, k);
                    let p2 = centerline[im1 * stride + k];
                    let p3 = vm.co(i, j, 0);
                    let p4 = centerline[i * stride + j];
                    let (ikind, meet1, meet2) = isect_line_line(p1, p2, p3, p4);
                    let co = if ikind == 0 {
                        interp(p1, p2, j as f32 * ns2inv)
                    } else if ikind == 1 {
                        meet1
                    } else {
                        mid(meet1, meet2)
                    };
                    vm.set(i, j, k, co);
                }
            }
        }
        vm.copy_equiv_verts();
        vm
    }

    /// pipe_test: the BoundVert starting a pipe (two beveled edges in line).
    pub(super) fn pipe_test(&self, bv: usize) -> BV {
        let b = &self.bvs[bv];
        if !(3..=4).contains(&b.vmesh.count) || !(3..=4).contains(&b.selcount) {
            return NONE;
        }
        let vco = self.co(b.v);
        let mut epipe = NONE;
        let mut dir1 = [0.; 3];
        let mut v1 = b.vmesh.boundstart;
        loop {
            let v2 = self.bnd[v1].next;
            let v3 = self.bnd[v2].next;
            let (e1, e2, e3) = (self.bnd[v1].ebev, self.bnd[v2].ebev, self.bnd[v3].ebev);
            if e1 != NONE && e2 != NONE && e3 != NONE {
                dir1 = normalized(sub(vco, self.other_co(e1, b.v)));
                let dir3 = normalized(sub(self.other_co(e3, b.v), vco));
                if angle_normalized(dir1, dir3) < EPSILON_ANG {
                    epipe = e1;
                    break;
                }
            }
            v1 = self.bnd[v1].next;
            if v1 == b.vmesh.boundstart {
                break;
            }
        }
        if epipe == NONE {
            return NONE;
        }
        for e in b.edges..b.edges + b.edgecount {
            let fnext = self.eh[e].fnext;
            if fnext != NIL && dot(dir1, self.fno(fnext)).abs() > EPSILON_BIG {
                return NONE;
            }
        }
        v1
    }

    fn snap_to_pipe_profile(&self, vpipe: BV, co: V3) -> V3 {
        let pro = &self.bnd[vpipe].profile;
        if (0..3).all(|i| (pro.start[i] - pro.end[i]).abs() as f64 <= EPSILON_D) {
            return pro.start;
        }
        let [v1, v2] = self.ends(self.eh[self.bnd[vpipe].ebev].e);
        let edir = sub(self.co(v1), self.co(v2));
        let d = -dot(edir, co);
        let to_plane = |pt: V3| madd(pt, edir, -(dot(pt, edir) + d) / len_sq(edir));
        let start_plane = to_plane(pro.start);
        let end_plane = to_plane(pro.end);
        let middle_plane = to_plane(pro.middle);
        if let Some(m) = make_unit_square_map(start_plane, middle_plane, end_plane)
            && let Some(minv) = invert_affine(&m)
        {
            let p = snap_to_superellipsoid(mul_m4_v3(&minv, co), pro.super_r);
            mul_m4_v3(&m, p)
        } else {
            closest_to_line_segment(co, start_plane, end_plane)
        }
    }

    /// pipe_adj_vmesh: an ADJ mesh with its interior snapped to the pipe.
    pub(super) fn pipe_adj_vmesh(&mut self, bv: usize, vpipe: BV) -> VMesh {
        let mut vm = self.adj_vmesh(bv);
        let n_bndv = self.bvs[bv].vmesh.count;
        let half_ns = self.bvs[bv].vmesh.seg / 2;
        for i in 0..n_bndv {
            for j in 1..=half_ns {
                for k in 0..=half_ns {
                    if vm.is_canon(i, j, k) {
                        let co = self.snap_to_pipe_profile(vpipe, vm.co(i, j, k));
                        vm.set(i, j, k, co);
                    }
                }
            }
        }
        vm
    }
}
