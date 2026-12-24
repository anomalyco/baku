//! Profile parameters, superellipse spacing and profile points of
//! `bmesh_bevel.cc`.
use super::*;

/// make_unit_square_map: the matrix taking the unit square to the sheared
/// parallelogram va, vmid, vb; None when the parallelogram is degenerate.
pub(super) fn make_unit_square_map(va: V3, vmid: V3, vb: V3) -> Option<[[f32; 4]; 4]> {
    let va_vmid = sub(vmid, va);
    let vb_vmid = sub(vmid, vb);
    if is_zero(va_vmid) || is_zero(vb_vmid) {
        return None;
    }
    if (angle(va_vmid, vb_vmid) - PI).abs() <= EPSILON_ANG {
        return None;
    }
    let vo = sub(va, vb_vmid);
    let vddir = normalized(cross(vb_vmid, va_vmid));
    let vd = add(vo, vddir);
    let c0 = sub(vmid, va);
    let c1 = sub(vmid, vb);
    let c2 = sub(sub(add(vmid, vd), va), vb);
    let c3 = sub(add(va, vb), vmid);
    Some([
        [c0[0], c0[1], c0[2], 0.],
        [c1[0], c1[1], c1[2], 0.],
        [c2[0], c2[1], c2[2], 0.],
        [c3[0], c3[1], c3[2], 1.],
    ])
}

/// make_unit_cube_map: (1,0,0), (0,1,0), (0,0,1), (1,1,1) to va, vb, vc, vd.
pub(super) fn make_unit_cube_map(va: V3, vb: V3, vc: V3, vd: V3) -> [[f32; 4]; 4] {
    let col = |a: V3, b: V3, c: V3, sign: f32| {
        let v = mul(add(sub(sub(a, b), c), mul(vd, sign)), 0.5);
        [v[0], v[1], v[2], 0.]
    };
    let mut last = mul(sub(add(add(va, vb), vc), vd), 0.5).to_vec();
    last.push(1.);
    [
        col(va, vb, vc, 1.),
        col(vb, va, vc, 1.),
        col(vc, va, vb, 1.),
        [last[0], last[1], last[2], last[3]],
    ]
}

fn superellipse_co(x: f64, r: f32, rbig: bool) -> f64 {
    let r = r as f64;
    if rbig {
        (1.0 - x.powf(r)).powf(1.0 / r)
    } else {
        1.0 - (1.0 - (1.0 - x).powf(r)).powf(1.0 / r)
    }
}

fn hypot(dx: f64, dy: f64) -> f64 {
    (dx.powi(2) + dy.powi(2)).sqrt()
}

/// find_superellipse_chord_endpoint: Illinois false position, ten steps.
fn find_superellipse_chord_endpoint(x0: f64, dtarget: f64, r: f32, rbig: bool) -> f64 {
    let y0 = superellipse_co(x0, r, rbig);
    let tol = 1e-13;
    let mut xmin = (x0 + std::f64::consts::SQRT_2 / 2.0 * dtarget).min(1.0);
    let mut xmax = (x0 + dtarget).min(1.0);
    let ymin = superellipse_co(xmin, r, rbig);
    let ymax = superellipse_co(xmax, r, rbig);
    let mut dmaxerr = hypot(xmax - x0, ymax - y0) - dtarget;
    let mut dminerr = hypot(xmin - x0, ymin - y0) - dtarget;
    let mut xnew = xmax - dmaxerr * (xmax - xmin) / (dmaxerr - dminerr);
    let mut lastupdated_upper = true;
    for _ in 0..10 {
        let ynew = superellipse_co(xnew, r, rbig);
        let dnewerr = hypot(xnew - x0, ynew - y0) - dtarget;
        if dnewerr.abs() < tol {
            break;
        }
        if dnewerr < 0. {
            xmin = xnew;
            dminerr = dnewerr;
            xnew = if !lastupdated_upper {
                (dmaxerr / 2. * xmin - dminerr * xmax) / (dmaxerr / 2. - dminerr)
            } else {
                xmax - dmaxerr * (xmax - xmin) / (dmaxerr - dminerr)
            };
            lastupdated_upper = false;
        } else {
            xmax = xnew;
            dmaxerr = dnewerr;
            xnew = if lastupdated_upper {
                (dmaxerr * xmin - dminerr / 2. * xmax) / (dmaxerr - dminerr / 2.)
            } else {
                xmax - dmaxerr * (xmax - xmin) / (dmaxerr - dminerr)
            };
            lastupdated_upper = true;
        }
    }
    xnew
}

/// find_even_superellipse_chords: equal chords in the first quadrant.
pub(super) fn find_even_superellipse_chords(n: usize, r: f32) -> (Vec<f64>, Vec<f64>) {
    let mut xvals = vec![0f64; n + 1];
    let mut yvals = vec![0f64; n + 1];
    let seg_odd = n % 2 == 1;
    let n2 = n / 2;
    if r == PRO_LINE_R {
        for i in 0..=n {
            xvals[i] = i as f64 / n as f64;
            yvals[i] = 1.0 - i as f64 / n as f64;
        }
        return (xvals, yvals);
    }
    if r == PRO_CIRCLE_R {
        let temp = std::f64::consts::FRAC_PI_2 / n as f64;
        for i in 0..=n {
            xvals[i] = (i as f64 * temp).sin();
            yvals[i] = (i as f64 * temp).cos();
        }
        return (xvals, yvals);
    }
    if r == PRO_SQUARE_IN_R || r == PRO_SQUARE_R {
        let temp = if seg_odd {
            1.0 / (n2 as f64 + std::f64::consts::SQRT_2 / 2.0)
        } else {
            1.0 / n2 as f64
        };
        for i in 0..=n2 {
            if r == PRO_SQUARE_IN_R {
                xvals[i] = 0.0;
                yvals[i] = 1.0 - i as f64 * temp;
            } else {
                xvals[i] = i as f64 * temp;
                yvals[i] = 1.0;
            }
            xvals[n - i] = yvals[i];
            yvals[n - i] = xvals[i];
        }
        return (xvals, yvals);
    }
    let imax = n.div_ceil(2) - 1;
    let rbig = r > 1.0;
    let mx = if rbig {
        0.5f64.powf(1.0 / r as f64)
    } else {
        1.0 - 0.5f64.powf(1.0 / r as f64)
    };
    for i in 0..=imax {
        xvals[i] = i as f64 * mx / n as f64 * 2.;
        yvals[i] = superellipse_co(xvals[i], r, rbig);
    }
    yvals[0] = 1.;
    // Blender's precision test never succeeds, so all ten passes run.
    for _ in 0..10 {
        let mut sum = 0.0;
        for i in 0..imax {
            sum += hypot(xvals[i + 1] - xvals[i], yvals[i + 1] - yvals[i]);
        }
        let davg = if seg_odd {
            sum += std::f64::consts::SQRT_2 / 2. * (yvals[imax] - xvals[imax]);
            sum / (imax as f64 + 0.5)
        } else {
            sum += hypot(xvals[imax] - mx, yvals[imax] - mx);
            sum / (imax as f64 + 1.0)
        };
        for i in 1..=imax {
            xvals[i] = find_superellipse_chord_endpoint(xvals[i - 1], davg, r, rbig);
            yvals[i] = superellipse_co(xvals[i], r, rbig);
        }
    }
    if !seg_odd {
        xvals[imax + 1] = mx;
        yvals[imax + 1] = mx;
    }
    for i in imax + 1..=n {
        yvals[i] = xvals[n - i];
        xvals[i] = yvals[n - i];
    }
    if !rbig {
        for i in 0..=n {
            let temp = xvals[i];
            xvals[i] = 1.0 - yvals[i];
            yvals[i] = 1.0 - temp;
        }
    }
    (xvals, yvals)
}

/// snap_to_superellipsoid for the round profiles (no square special case).
pub(super) fn snap_to_superellipsoid(co: V3, r: f32) -> V3 {
    if r == PRO_CIRCLE_R {
        return normalized(co);
    }
    let a = co[0].max(0.);
    let b = co[1].max(0.);
    let c = co[2].max(0.);
    let rinv = 1. / r;
    if a == 0. {
        if b == 0. {
            [0., 0., c.powf(rinv)]
        } else {
            let y = (1. / (1. + (c / b).powf(r))).powf(rinv);
            [0., y, c * y / b]
        }
    } else {
        let x = (1. / (1. + (b / a).powf(r) + (c / a).powf(r))).powf(rinv);
        [x, b * x / a, c * x / a]
    }
}

impl Bevel {
    /// set_profile_spacing and find_profile_fullness.
    pub(super) fn set_profile_spacing(&mut self) {
        let seg = self.p.seg;
        if seg <= 1 {
            return;
        }
        let seg_2 = seg.next_power_of_two().max(4);
        self.spacing.seg_2 = seg_2;
        if let Some(custom) = &self.extra.custom_profile {
            self.spacing.xvals.clone_from(&custom.xvals);
            self.spacing.yvals.clone_from(&custom.yvals);
            if seg_2 != seg {
                self.spacing.xvals_2.clone_from(&custom.xvals_2);
                self.spacing.yvals_2.clone_from(&custom.yvals_2);
            }
        } else {
            if seg_2 != seg {
                (self.spacing.xvals_2, self.spacing.yvals_2) =
                    find_even_superellipse_chords(seg_2, self.pro_super_r);
            }
            (self.spacing.xvals, self.spacing.yvals) =
                find_even_superellipse_chords(seg, self.pro_super_r);
        }
        const CIRCLE_FULLNESS: [f32; 11] = [
            0.0, 0.559, 0.642, 0.551, 0.646, 0.624, 0.646, 0.619, 0.647, 0.639, 0.647,
        ];
        self.spacing.fullness = if self.pro_super_r == PRO_LINE_R {
            0.
        } else if self.pro_super_r == PRO_CIRCLE_R && seg <= 11 {
            CIRCLE_FULLNESS[seg - 1]
        } else if seg.is_multiple_of(2) {
            2.4506 * self.p.profile - 0.00000300 * seg as f32 - 0.6266
        } else {
            2.3635 * self.p.profile + 0.000152 * seg as f32 - 0.6060
        };
    }

    /// set_profile_params: start, middle, end and projection of one profile.
    pub(super) fn set_profile_params(&mut self, bv: usize, bndv: BV) {
        let mut do_linear_interp = true;
        let e = self.bnd[bndv].ebev;
        let start = self.bnd[bndv].co;
        let end = self.bnd[self.bnd[bndv].next].co;
        let bvco = self.co(self.bvs[bv].v);
        let mut pro = std::mem::take(&mut self.bnd[bndv].profile);
        if e != NONE {
            do_linear_interp = false;
            pro.super_r = self.pro_super_r;
            let bme = self.eh[e].e;
            let [v1, v2] = self.ends(bme);
            pro.proj_dir = sub(self.co(v1), self.co(v2));
            if self.eh[e].is_rev {
                pro.proj_dir = mul(pro.proj_dir, -1.);
            }
            normalize(&mut pro.proj_dir);
            pro.middle = self.project_to_edge(bme, start, end);
            pro.start = start;
            pro.end = end;
            let mut d1 = normalized(sub(pro.middle, start));
            let mut d2 = normalized(sub(pro.middle, end));
            pro.plane_no = normalized(cross(d1, d2));
            if nearly_parallel(d1, d2) {
                pro.middle = bvco;
                let (prev, next) = (self.eh[e].prev, self.eh[e].next);
                if self.eh[prev].is_bev && self.eh[next].is_bev && self.bvs[bv].selcount >= 3 {
                    let [p1, p2] = self.ends(self.eh[prev].e);
                    let [n1, n2] = self.ends(self.eh[next].e);
                    let d3 = normalized(sub(self.co(p1), self.co(p2)));
                    let d4 = normalized(sub(self.co(n1), self.co(n2)));
                    if nearly_parallel(d3, d4) {
                        pro.middle = mid(start, end);
                        do_linear_interp = true;
                    } else {
                        let (kind, meetco, _) =
                            isect_line_line(start, add(start, d3), end, add(end, d4));
                        if kind != 0 {
                            pro.middle = meetco;
                        } else {
                            pro.middle = mid(start, end);
                            do_linear_interp = true;
                        }
                    }
                }
                pro.end = end;
                d1 = normalized(sub(pro.middle, start));
                d2 = normalized(sub(pro.middle, end));
                pro.plane_no = normalized(cross(d1, d2));
                if nearly_parallel(d1, d2) {
                    do_linear_interp = true;
                } else {
                    pro.plane_co = bvco;
                    pro.proj_dir = pro.plane_no;
                }
            }
            pro.plane_co = start;
        } else if self.extra.affect_vertices {
            pro.start = start;
            pro.end = end;
            pro.middle = bvco;
            pro.super_r = self.pro_super_r;
            let d1 = normalized(sub(bvco, start));
            let d2 = normalized(sub(bvco, end));
            pro.plane_no = normalized(cross(d1, d2));
            pro.plane_co = bvco;
            pro.proj_dir = [0.; 3];
            do_linear_interp = nearly_parallel(d1, d2);
        } else if self.bnd[bndv].is_arc_start {
            pro.start = start;
            pro.end = end;
            pro.super_r = PRO_CIRCLE_R;
            pro.plane_co = [0.; 3];
            pro.plane_no = [0.; 3];
            pro.proj_dir = [0.; 3];
            do_linear_interp = false;
        }
        if do_linear_interp {
            pro.super_r = PRO_LINE_R;
            pro.start = start;
            pro.end = end;
            pro.middle = mid(start, end);
            pro.plane_co = [0.; 3];
            pro.plane_no = [0.; 3];
            pro.proj_dir = [0.; 3];
        }
        self.bnd[bndv].profile = pro;
    }

    pub(super) fn move_profile_plane(&mut self, bndv: BV, bmvert: u32) {
        let vco = self.co(bmvert);
        let pro = &mut self.bnd[bndv].profile;
        if is_zero(pro.proj_dir) {
            return;
        }
        let d1 = normalized(sub(vco, pro.start));
        let d2 = normalized(sub(vco, pro.end));
        let mut no = cross(d1, d2);
        let mut no2 = cross(d1, pro.proj_dir);
        let mut no3 = cross(d2, pro.proj_dir);
        if normalize(&mut no) > EPSILON_BIG
            && normalize(&mut no2) > EPSILON_BIG
            && normalize(&mut no3) > EPSILON_BIG
        {
            let dot2 = dot(no, no2);
            let dot3 = dot(no, no3);
            if dot2.abs() < 1. - EPSILON_BIG && dot3.abs() < 1. - EPSILON_BIG {
                pro.plane_no = no;
            }
        }
        pro.special_params = true;
    }

    pub(super) fn move_weld_profile_planes(&mut self, bv: usize, bndv1: BV, bndv2: BV) {
        let dir1 = self.bnd[bndv1].profile.proj_dir;
        let dir2 = self.bnd[bndv2].profile.proj_dir;
        if is_zero(dir1) || is_zero(dir2) {
            return;
        }
        let vco = self.co(self.bvs[bv].v);
        let d1 = sub(vco, self.bnd[bndv1].co);
        let d2 = sub(vco, self.bnd[bndv2].co);
        let mut no = cross(d1, d2);
        let l1 = normalize(&mut no);
        let mut no2 = cross(d1, dir1);
        let l2 = normalize(&mut no2);
        let mut no3 = cross(d2, dir2);
        let l3 = normalize(&mut no3);
        if l1 != 0. && (l2 != 0. || l3 != 0.) {
            let dot1 = dot(no, no2).abs();
            let dot2 = dot(no, no3).abs();
            if (dot1 - 1.).abs() > EPSILON {
                self.bnd[bndv1].profile.plane_no = no;
            }
            if (dot2 - 1.).abs() > EPSILON {
                self.bnd[bndv2].profile.plane_no = no;
            }
        }
        self.bnd[bndv1].profile.special_params = true;
        self.bnd[bndv2].profile.special_params = true;
    }

    /// get_profile_point: point i of nseg along the profile.
    pub(super) fn get_profile_point(&self, pro: &Profile, i: usize, nseg: usize) -> V3 {
        if self.p.seg == 1 {
            if i == 0 { pro.start } else { pro.end }
        } else if nseg == self.p.seg {
            pro.prof_co[i]
        } else {
            pro.prof_co_2[i * (self.spacing.seg_2 / nseg)]
        }
    }

    fn calculate_profile_segments(
        pro: &Profile,
        map: Option<&[[f32; 4]; 4]>,
        reversed: bool,
        ns: usize,
        xvals: &[f64],
        yvals: &[f64],
    ) -> Vec<V3> {
        (0..=ns)
            .map(|k| {
                let co = if k == 0 {
                    pro.start
                } else if k == ns {
                    pro.end
                } else if let Some(map) = map {
                    let p = if reversed {
                        [yvals[ns - k] as f32, xvals[ns - k] as f32, 0.]
                    } else {
                        [xvals[k] as f32, yvals[k] as f32, 0.]
                    };
                    mul_m4_v3(map, p)
                } else {
                    interp(pro.start, pro.end, k as f32 / ns as f32)
                };
                if is_zero(pro.proj_dir) {
                    co
                } else {
                    isect_line_plane(co, add(co, pro.proj_dir), pro.plane_co, pro.plane_no)
                        .unwrap_or(co)
                }
            })
            .collect()
    }

    /// calculate_profile: the seg + 1 (and seg_2 + 1) points of a profile.
    pub(super) fn calculate_profile(&self, bndv: BV, pro: &mut Profile) {
        if self.p.seg == 1 {
            return;
        }
        let custom = self.extra.custom_profile.is_some();
        let reversed = custom && self.bnd[bndv].ebev != NONE && self.eh[self.bnd[bndv].ebev].is_rev;
        let map = if !custom && pro.super_r == PRO_LINE_R {
            None
        } else {
            make_unit_square_map(pro.start, pro.middle, pro.end)
        };
        pro.prof_co = Self::calculate_profile_segments(
            pro,
            map.as_ref(),
            reversed,
            self.p.seg,
            &self.spacing.xvals,
            &self.spacing.yvals,
        );
        pro.prof_co_2 = if self.p.seg != self.spacing.seg_2 {
            Self::calculate_profile_segments(
                pro,
                map.as_ref(),
                reversed,
                self.spacing.seg_2,
                &self.spacing.xvals_2,
                &self.spacing.yvals_2,
            )
        } else {
            pro.prof_co.clone()
        };
    }

    pub(super) fn calculate_vm_profiles(&mut self, bv: usize) {
        let start = self.bvs[bv].vmesh.boundstart;
        let mut bndv = start;
        loop {
            if !self.bnd[bndv].profile.special_params {
                self.set_profile_params(bv, bndv);
            }
            let mut pro = std::mem::take(&mut self.bnd[bndv].profile);
            self.calculate_profile(bndv, &mut pro);
            self.bnd[bndv].profile = pro;
            bndv = self.bnd[bndv].next;
            if bndv == start {
                break;
            }
        }
    }
}
