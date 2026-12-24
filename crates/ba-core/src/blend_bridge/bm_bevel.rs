//! Blender 5.3 `bmesh_bevel.cc` edge bevel as driven by the Bevel modifier
//! (`MOD_bevel.cc`): boundary construction, width adjustment, superellipse
//! profiles, vertex meshes and polygon rebuild on BMesh-ordered pools, so the
//! result has Blender's vertex, edge, face and corner order.
use super::{Mesh, weighted_geometry};
use bmesh::{BMesh, NIL, V3, cross, normalize, sub};
use std::collections::HashMap;
use std::f32::consts::PI;

#[path = "bevel_bmesh.rs"]
mod bmesh;
#[path = "bevel_construct.rs"]
mod construct;
#[path = "bevel_polygons.rs"]
mod polygons;
#[path = "bevel_profile.rs"]
mod profile;
#[path = "bevel_vmesh.rs"]
mod vmesh;

const EPSILON_D: f64 = 1e-6;
const EPSILON: f32 = 1e-6;
const EPSILON_SQ: f32 = 1e-12;
const EPSILON_BIG: f32 = 1e-4;
const EPSILON_ANG: f32 = 2.0 * PI / 180.0;
const SMALL_ANG: f32 = 10.0 * PI / 180.0;
const GOOD_ANGLE: f32 = 0.1;
const MATCH_SPEC_WEIGHT: f64 = 0.2;
const PRO_SQUARE_R: f32 = 1e4;
const PRO_CIRCLE_R: f32 = 2.0;
const PRO_LINE_R: f32 = 1.0;
const PRO_SQUARE_IN_R: f32 = 0.0;
const NONE: usize = usize::MAX;

#[cfg(test)]
pub(super) use construct::apply;
#[allow(unused_imports)]
pub(super) use construct::apply_with_extra;
pub(super) use construct::apply_with_extra_and_strength;

type EH = usize;
type BV = usize;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum OffsetType {
    Offset,
    Width,
    Depth,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Miter {
    Sharp,
    Patch,
    Arc,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Limit {
    None,
    Angle(f32),
    Weight,
}

pub(super) struct CustomSpacing {
    pub xvals: Vec<f64>,
    pub yvals: Vec<f64>,
    pub xvals_2: Vec<f64>,
    pub yvals_2: Vec<f64>,
}

impl Clone for CustomSpacing {
    fn clone(&self) -> Self {
        Self {
            xvals: self.xvals.clone(),
            yvals: self.yvals.clone(),
            xvals_2: self.xvals_2.clone(),
            yvals_2: self.yvals_2.clone(),
        }
    }
}

impl std::fmt::Debug for CustomSpacing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CustomSpacing")
            .field("len", &self.xvals.len())
            .finish()
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct ExtraParams {
    pub custom_profile: Option<CustomSpacing>,
    pub harden_normals: bool,
    pub affect_vertices: bool,
    pub face_str_mode: u8,
    pub use_vgroup: bool,
    pub vgroup_name: String,
    pub invert_vgroup: bool,
    pub vert_weights: Option<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub(super) struct Params {
    pub offset: f32,
    pub offset_type: OffsetType,
    pub seg: usize,
    pub profile: f32,
    pub limit: Limit,
    pub limit_offset: bool,
    pub loop_slide: bool,
    pub mat_nr: i32,
    pub miter_outer: Miter,
    pub miter_inner: Miter,
    pub spread: f32,
}

#[derive(Clone, Default)]
struct EdgeHalf {
    next: EH,
    prev: EH,
    e: u32,
    fprev: u32,
    fnext: u32,
    leftv: BV,
    rightv: BV,
    profile_index: usize,
    seg: usize,
    offset_l: f32,
    offset_r: f32,
    offset_l_spec: f32,
    offset_r_spec: f32,
    is_bev: bool,
    is_rev: bool,
    is_seam: bool,
}

#[derive(Clone, Default)]
struct Profile {
    super_r: f32,
    start: V3,
    middle: V3,
    end: V3,
    plane_no: V3,
    plane_co: V3,
    proj_dir: V3,
    prof_co: Vec<V3>,
    prof_co_2: Vec<V3>,
    special_params: bool,
}

#[derive(Clone, Default)]
struct BoundVert {
    next: BV,
    prev: BV,
    co: V3,
    v: u32,
    efirst: EH,
    elast: EH,
    eon: EH,
    ebev: EH,
    index: usize,
    sinratio: f32,
    adjchain: BV,
    profile: Profile,
    any_seam: bool,
    visited: bool,
    is_arc_start: bool,
    is_patch_start: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MeshKind {
    None,
    Poly,
    Adj,
    TriFan,
}

#[derive(Clone, Copy, Default)]
struct NewVert {
    v: u32,
    co: V3,
}

#[derive(Clone)]
struct VMesh {
    mesh: Vec<NewVert>,
    boundstart: BV,
    count: usize,
    seg: usize,
    kind: MeshKind,
}

impl VMesh {
    fn at(&self, i: usize, j: usize, k: usize) -> usize {
        let nj = self.seg / 2 + 1;
        let nk = self.seg + 1;
        i * nk * nj + j * nk + k
    }
}

struct BevVert {
    v: u32,
    edgecount: usize,
    selcount: usize,
    any_seam: bool,
    // Index of the first EdgeHalf; the rest follow in CCW order.
    edges: EH,
    vmesh: VMesh,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AngleKind {
    Smaller,
    Straight,
    Larger,
}

#[derive(Default)]
struct ProfileSpacing {
    xvals: Vec<f64>,
    yvals: Vec<f64>,
    xvals_2: Vec<f64>,
    yvals_2: Vec<f64>,
    seg_2: usize,
    fullness: f32,
}

struct Bevel {
    bm: BMesh,
    p: Params,
    extra: ExtraParams,
    pro_super_r: f32,
    offset_adjust: bool,
    eh: Vec<EdgeHalf>,
    bnd: Vec<BoundVert>,
    bvs: Vec<BevVert>,
    vert_hash: HashMap<u32, usize>,
    spacing: ProfileSpacing,
    face_component: Vec<u32>,
    uv_faces: HashMap<u32, u32>,
    uv_vert_maps: Vec<HashMap<u32, Vec<Vec<u32>>>>,
    // Selected flag per original face; empty when none is selected.
    selected: Vec<bool>,
    // Work the caller has already charged for this bevel, and what is left
    // of the modifier budget once that is used up.
    paid: usize,
    remaining: usize,
}

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn mul(a: V3, f: f32) -> V3 {
    [a[0] * f, a[1] * f, a[2] * f]
}

fn madd(a: V3, b: V3, f: f32) -> V3 {
    [a[0] + b[0] * f, a[1] + b[1] * f, a[2] + b[2] * f]
}

fn mid(a: V3, b: V3) -> V3 {
    [
        0.5 * (a[0] + b[0]),
        0.5 * (a[1] + b[1]),
        0.5 * (a[2] + b[2]),
    ]
}

fn interp(a: V3, b: V3, t: f32) -> V3 {
    let s = 1. - t;
    [
        s * a[0] + t * b[0],
        s * a[1] + t * b[1],
        s * a[2] + t * b[2],
    ]
}

fn len_sq(a: V3) -> f32 {
    dot(a, a)
}

fn dist(a: V3, b: V3) -> f32 {
    len_sq(sub(b, a)).sqrt()
}

fn normalized(mut a: V3) -> V3 {
    normalize(&mut a);
    a
}

fn is_zero(a: V3) -> bool {
    a == [0.; 3]
}

fn safe_asin(x: f32) -> f32 {
    if x <= -1. {
        -PI / 2.
    } else if x >= 1. {
        PI / 2.
    } else {
        x.asin()
    }
}

fn angle_normalized(a: V3, b: V3) -> f32 {
    if dot(a, b) >= 0. {
        2. * safe_asin(dist(a, b) / 2.)
    } else {
        PI - 2. * safe_asin(dist(a, mul(b, -1.)) / 2.)
    }
}

fn angle(a: V3, b: V3) -> f32 {
    angle_normalized(normalized(a), normalized(b))
}

fn nearly_parallel(a: V3, b: V3) -> bool {
    let ang = angle(a, b);
    ang.abs() < EPSILON_ANG || (ang - PI).abs() < EPSILON_ANG
}

fn nearly_parallel_normalized(a: V3, b: V3) -> bool {
    (dot(a, b).abs() - 1.).abs() <= 1. - EPSILON_ANG.cos()
}

/// isect_line_line_v3: 0 for collinear lines, 1 for one point, 2 for the
/// nearest points of skew lines.
fn isect_line_line(v1: V3, v2: V3, v3: V3, v4: V3) -> (u8, V3, V3) {
    let c = sub(v3, v1);
    let a = sub(v2, v1);
    let b = sub(v4, v3);
    let ab = cross(a, b);
    let d = dot(c, ab);
    let div = dot(ab, ab);
    if div == 0. {
        return (0, [0.; 3], [0.; 3]);
    }
    if d.abs() <= 0.000001 {
        let cb = cross(c, b);
        let i1 = add(v1, mul(a, dot(cb, ab) / div));
        return (1, i1, i1);
    }
    let n = cross(a, b);
    let t = sub(v1, v3);
    let t = mul(n, dot(t, n) / dot(n, n));
    let v3t = add(v3, t);
    let v4t = add(v4, t);
    let c = sub(v3t, v1);
    let b = sub(v4t, v3t);
    let ab = cross(a, b);
    let cb = cross(c, b);
    let i1 = add(v1, mul(a, dot(cb, ab) / dot(ab, ab)));
    (2, i1, sub(i1, t))
}

fn isect_line_plane(l1: V3, l2: V3, plane_co: V3, plane_no: V3) -> Option<V3> {
    let u = sub(l2, l1);
    let h = sub(l1, plane_co);
    let d = dot(plane_no, u);
    (d.abs() > f32::EPSILON).then(|| madd(l1, u, -dot(plane_no, h) / d))
}

fn closest_to_line_segment(p: V3, l1: V3, l2: V3) -> V3 {
    let u = sub(l2, l1);
    let lambda = dot(u, sub(p, l1)) / dot(u, u);
    if lambda <= 0. {
        l1
    } else if lambda >= 1. {
        l2
    } else {
        madd(l1, u, lambda)
    }
}

fn mul_m4_v3(m: &[[f32; 4]; 4], v: V3) -> V3 {
    [
        v[0] * m[0][0] + v[1] * m[1][0] + m[2][0] * v[2] + m[3][0],
        v[0] * m[0][1] + v[1] * m[1][1] + m[2][1] * v[2] + m[3][1],
        v[0] * m[0][2] + v[1] * m[1][2] + m[2][2] * v[2] + m[3][2],
    ]
}

/// Solve the symmetric system with diagonal `diag` and `off[i]` joining
/// unknowns i and (i + 1) % n, in O(n). None when it is singular.
fn solve_cyclic_tridiagonal(diag: &[f64], off: &[f64], mut y: Vec<f64>) -> Option<Vec<f64>> {
    let n = diag.len();
    let usable = |x: f64| (x != 0. && x.is_finite()).then_some(x);
    if n == 1 {
        return Some(vec![y[0] / usable(diag[0] + 2. * off[0])?]);
    }
    if n == 2 {
        let b = off[0] + off[1];
        let det = usable(diag[0] * diag[1] - b * b)?;
        return Some(vec![
            (y[0] * diag[1] - b * y[1]) / det,
            (diag[0] * y[1] - b * y[0]) / det,
        ]);
    }
    // Sherman-Morrison: the corner coupling as a rank-one update of a
    // tridiagonal system, solved by the Thomas algorithm.
    let corner = off[n - 1];
    let gamma = -usable(diag[0])?;
    let mut d = diag.to_vec();
    let mut z = vec![0f64; n];
    if corner != 0. {
        d[0] -= gamma;
        d[n - 1] -= corner * corner / gamma;
        z[0] = gamma;
        z[n - 1] = corner;
    }
    let mut upper = vec![0f64; n];
    let mut pivot = usable(d[0])?;
    upper[0] = off[0] / pivot;
    y[0] /= pivot;
    z[0] /= pivot;
    for k in 1..n {
        let lower = off[k - 1];
        pivot = usable(d[k] - lower * upper[k - 1])?;
        upper[k] = if k + 1 < n { off[k] / pivot } else { 0. };
        y[k] = (y[k] - lower * y[k - 1]) / pivot;
        z[k] = (z[k] - lower * z[k - 1]) / pivot;
    }
    for k in (0..n - 1).rev() {
        y[k] -= upper[k] * y[k + 1];
        z[k] -= upper[k] * z[k + 1];
    }
    if corner != 0. {
        let scale = corner / gamma;
        let factor = (y[0] + scale * y[n - 1]) / usable(1. + z[0] + scale * z[n - 1])?;
        for (y, z) in y.iter_mut().zip(&z) {
            *y -= factor * z;
        }
    }
    y.iter().all(|x| x.is_finite()).then_some(y)
}
impl Bevel {
    fn co(&self, v: u32) -> V3 {
        self.bm.verts.items[v as usize].co
    }

    fn vno(&self, v: u32) -> V3 {
        self.bm.verts.items[v as usize].no
    }

    fn fno(&self, f: u32) -> V3 {
        self.bm.faces.items[f as usize].no
    }

    fn ends(&self, e: u32) -> [u32; 2] {
        self.bm.edges.items[e as usize].v
    }

    fn other_co(&self, eh: EH, v: u32) -> V3 {
        self.co(self.bm.edge_other_vert(self.eh[eh].e, v))
    }

    fn find_edge_half(&self, bv: usize, e: u32) -> EH {
        let b = &self.bvs[bv];
        (b.edges..b.edges + b.edgecount)
            .find(|&i| self.eh[i].e == e)
            .unwrap_or(NONE)
    }

    fn find_other_end_edge_half(&self, eh: EH) -> Option<(EH, usize)> {
        let [v1, v2] = self.ends(self.eh[eh].e);
        let bvo = *self
            .vert_hash
            .get(&if self.eh[eh].is_rev { v1 } else { v2 })?;
        Some((self.find_edge_half(bvo, self.eh[eh].e), bvo))
    }

    fn next_bev(&self, bv: usize, from: EH) -> EH {
        let from = if from == NONE {
            self.bvs[bv].edges + self.bvs[bv].edgecount - 1
        } else {
            from
        };
        let mut e = from;
        loop {
            if self.eh[e].is_bev {
                return e;
            }
            e = self.eh[e].next;
            if e == from {
                return NONE;
            }
        }
    }

    fn add_new_bound_vert(bnd: &mut Vec<BoundVert>, vm: &mut VMesh, co: V3) -> BV {
        let ans = bnd.len();
        let mut b = BoundVert {
            co,
            v: NIL,
            efirst: NONE,
            elast: NONE,
            eon: NONE,
            ebev: NONE,
            adjchain: NONE,
            sinratio: 1.,
            ..BoundVert::default()
        };
        b.profile.super_r = PRO_LINE_R;
        if vm.boundstart == NONE {
            b.index = 0;
            b.next = ans;
            b.prev = ans;
            vm.boundstart = ans;
            bnd.push(b);
        } else {
            let tail = bnd[vm.boundstart].prev;
            b.index = bnd[tail].index + 1;
            b.prev = tail;
            b.next = vm.boundstart;
            bnd.push(b);
            bnd[tail].next = ans;
            bnd[vm.boundstart].prev = ans;
        }
        vm.count += 1;
        ans
    }

    fn new_bound_vert(&mut self, bv: usize, co: V3) -> BV {
        Self::add_new_bound_vert(&mut self.bnd, &mut self.bvs[bv].vmesh, co)
    }

    fn slide_dist(&self, e: EH, v: u32, mut d: f32) -> V3 {
        let mut dir = sub(self.co(v), self.other_co(e, v));
        let len = normalize(&mut dir);
        if d > len {
            d = len - (50.0 * EPSILON_D) as f32;
        }
        madd(self.co(v), dir, -d)
    }

    fn is_outside_edge(&self, e: EH, co: V3) -> Option<u32> {
        let [v1, v2] = self.ends(self.eh[e].e);
        let l1 = self.co(v1);
        let mut u = sub(self.co(v2), l1);
        let h = sub(co, l1);
        let lenu = normalize(&mut u);
        let lambda = dot(u, h);
        if lambda <= -EPSILON_BIG * lenu {
            Some(v1)
        } else if lambda >= (1. + EPSILON_BIG) * lenu {
            Some(v2)
        } else {
            None
        }
    }

    fn edges_angle_kind(&self, e1: EH, e2: EH, v: u32) -> AngleKind {
        let dir1 = normalized(sub(self.co(v), self.other_co(e1, v)));
        let dir2 = normalized(sub(self.co(v), self.other_co(e2, v)));
        if nearly_parallel_normalized(dir1, dir2) {
            return AngleKind::Straight;
        }
        let c = normalized(cross(dir1, dir2));
        let no = if self.eh[e1].fnext != NIL {
            self.fno(self.eh[e1].fnext)
        } else if self.eh[e2].fprev != NIL {
            self.fno(self.eh[e2].fprev)
        } else {
            self.vno(v)
        };
        if dot(c, no) < 0. {
            AngleKind::Larger
        } else {
            AngleKind::Smaller
        }
    }

    fn point_between_edges(&self, co: V3, v: u32, f: u32, e1: EH, e2: EH) -> bool {
        let dir1 = normalized(sub(self.co(v), self.other_co(e1, v)));
        let dir2 = normalized(sub(self.co(v), self.other_co(e2, v)));
        let dirco = normalized(sub(self.co(v), co));
        let mut ang11 = angle_normalized(dir1, dir2);
        let mut ang1co = angle_normalized(dir1, dirco);
        let fno = self.fno(f);
        if dot(cross(dir1, dir2), fno) < 0. {
            ang11 = (std::f64::consts::PI * 2.0) as f32 - ang11;
        }
        if dot(cross(dir1, dirco), fno) < 0. {
            ang1co = (std::f64::consts::PI * 2.0) as f32 - ang1co;
        }
        ang11 - ang1co > -EPSILON_ANG
    }

    /// offset_meet: where the offset lines of e1 (right side) and e2 (left
    /// side) meet around v, e1 preceding e2 in CCW order.
    fn offset_meet(
        &self,
        e1: EH,
        e2: EH,
        v: u32,
        mut f: u32,
        edges_between: bool,
        e_in_plane: EH,
    ) -> V3 {
        let vco = self.co(v);
        let mut dir1 = sub(vco, self.other_co(e1, v));
        let dir2 = sub(self.other_co(e2, v), vco);
        let (dir1n, dir2p) = if edges_between {
            (
                sub(self.other_co(self.eh[e1].next, v), vco),
                sub(vco, self.other_co(self.eh[e2].prev, v)),
            )
        } else {
            ([0.; 3], [0.; 3])
        };
        let ang = angle(dir1, dir2);
        let off_r = self.eh[e1].offset_r;
        let off_l = self.eh[e2].offset_l;
        if ang < EPSILON_ANG {
            let norm_v = if f != NIL {
                self.fno(f)
            } else {
                let mut fcount = 0;
                let mut n = [0.; 3];
                let mut eloop = e1;
                while eloop != e2 {
                    if self.eh[eloop].fnext != NIL {
                        n = add(n, self.fno(self.eh[eloop].fnext));
                        fcount += 1;
                    }
                    eloop = self.eh[eloop].next;
                }
                if fcount == 0 {
                    self.vno(v)
                } else {
                    mul(n, 1. / fcount as f32)
                }
            };
            dir1 = add(dir1, dir2);
            let norm_perp1 = normalized(cross(dir1, norm_v));
            let d = off_r.max(off_l) / (ang / 2.).cos();
            return madd(vco, norm_perp1, d);
        }
        if (ang - PI).abs() < EPSILON_ANG {
            return self.slide_dist(e2, v, off_r.max(off_l));
        }
        let (norm_v1, norm_v2);
        if f != NIL && ang < SMALL_ANG {
            norm_v1 = self.fno(f);
            norm_v2 = norm_v1;
        } else if !edges_between {
            let mut n = normalized(cross(dir2, dir1));
            if dot(n, if f != NIL { self.fno(f) } else { self.vno(v) }) < 0. {
                n = mul(n, -1.);
            }
            norm_v1 = n;
            norm_v2 = n;
        } else {
            let mut n1 = normalized(cross(dir1n, dir1));
            f = self.eh[e1].fnext;
            if dot(n1, if f != NIL { self.fno(f) } else { self.vno(v) }) < 0. {
                n1 = mul(n1, -1.);
            }
            let mut n2 = normalized(cross(dir2, dir2p));
            f = self.eh[e2].fprev;
            if dot(n2, if f != NIL { self.fno(f) } else { self.vno(v) }) < 0. {
                n2 = mul(n2, -1.);
            }
            norm_v1 = n1;
            norm_v2 = n2;
        }
        let norm_perp1 = normalized(cross(dir1, norm_v1));
        let norm_perp2 = normalized(cross(dir2, norm_v2));
        let off1a = madd(vco, norm_perp1, off_r);
        let off1b = add(off1a, dir1);
        let off2a = madd(vco, norm_perp2, off_l);
        let off2b = add(off2a, dir2);
        let (kind, mut meetco, isect2) = isect_line_line(off1a, off1b, off2a, off2b);
        if kind == 0 {
            return off1a;
        }
        if off_r == 0.
            && let Some(closer) = self.is_outside_edge(e1, meetco)
        {
            meetco = self.co(closer);
        }
        if off_l == 0.
            && let Some(closer) = self.is_outside_edge(e2, meetco)
        {
            meetco = self.co(closer);
        }
        if edges_between && off_r > 0. && off_l > 0. {
            if kind == 2 {
                meetco = mid(meetco, isect2);
            }
            let mut e = e1;
            while e != e2 {
                let fnext = self.eh[e].fnext;
                let next = self.eh[e].next;
                if fnext == NIL {
                    e = next;
                    continue;
                }
                let no = self.fno(fnext);
                let side = dot(meetco, no) - dot(no, vco);
                let dropco = madd(meetco, no, -side);
                if e_in_plane != NONE {
                    let a = angle(no, self.fno(self.eh[e_in_plane].fnext));
                    if a.abs() < SMALL_ANG || (a - PI).abs() < SMALL_ANG {
                        e = next;
                        continue;
                    }
                }
                if self.point_between_edges(dropco, v, fnext, e, next) {
                    meetco = dropco;
                    break;
                }
                e = next;
            }
        }
        meetco
    }

    /// offset_meet_edge: the meeting point on the zero-offset edge of the
    /// pair, with the angle from e1 to e2 seen from the vertex normal side.
    fn offset_meet_edge(&self, e1: EH, e2: EH, v: u32) -> (bool, V3, f32) {
        let vco = self.co(v);
        let dir1 = normalized(sub(self.other_co(e1, v), vco));
        let dir2 = normalized(sub(self.other_co(e2, v), vco));
        let mut ang = angle_normalized(dir1, dir2);
        if ang.abs() < GOOD_ANGLE {
            return (false, [0.; 3], 0.);
        }
        if dot(cross(dir1, dir2), self.vno(v)) < 0. {
            ang = 2. * PI - ang;
            return (false, [0.; 3], ang);
        }
        if (ang - PI).abs() < GOOD_ANGLE {
            return (false, [0.; 3], ang);
        }
        let sinang = ang.sin();
        let meetco = if self.eh[e1].offset_r == 0. {
            madd(vco, dir1, self.eh[e2].offset_l / sinang)
        } else {
            madd(vco, dir2, self.eh[e1].offset_r / sinang)
        };
        (true, meetco, ang)
    }

    fn good_offset_on_edge_between(&self, e1: EH, e2: EH, emid: EH, v: u32) -> bool {
        self.offset_meet_edge(e1, emid, v).0 && self.offset_meet_edge(emid, e2, v).0
    }

    fn offset_on_edge_between(&self, e1: EH, e2: EH, emid: EH, v: u32) -> (bool, V3, f32) {
        let (ok1, meet1, ang1) = self.offset_meet_edge(e1, emid, v);
        let (ok2, meet2, ang2) = self.offset_meet_edge(emid, e2, v);
        if ok1 && ok2 {
            let r = if ang1 == 0. {
                1.
            } else {
                ang2.sin() / ang1.sin()
            };
            (true, mid(meet1, meet2), r)
        } else if ok1 {
            (false, meet1, 1.)
        } else if ok2 {
            (false, meet2, 1.)
        } else {
            (false, self.slide_dist(emid, v, self.eh[e1].offset_r), 1.)
        }
    }

    fn offset_in_plane(&self, e: EH, plane_no: Option<V3>, left: bool) -> V3 {
        let eh = &self.eh[e];
        let [v1, v2] = self.ends(eh.e);
        let v = if eh.is_rev { v2 } else { v1 };
        let dir = normalized(sub(self.other_co(e, v), self.co(v)));
        let no = plane_no.unwrap_or(if dir[0].abs() < dir[1].abs() {
            [1., 0., 0.]
        } else {
            [0., 1., 0.]
        });
        let fdir = normalized(if left { cross(dir, no) } else { cross(no, dir) });
        madd(
            self.co(v),
            fdir,
            if left { eh.offset_l } else { eh.offset_r },
        )
    }

    fn project_to_edge(&self, e: u32, co_a: V3, co_b: V3) -> V3 {
        let [v1, v2] = self.ends(e);
        let (kind, projco, _) = isect_line_line(self.co(v1), self.co(v2), co_a, co_b);
        if kind == 0 { self.co(v1) } else { projco }
    }

    fn eh_on_plane(&self, e: EH) -> bool {
        let eh = &self.eh[e];
        if eh.fprev != NIL && eh.fnext != NIL {
            let d = dot(self.fno(eh.fprev), self.fno(eh.fnext));
            return (d + 1.).abs() <= EPSILON_BIG || (d - 1.).abs() <= EPSILON_BIG;
        }
        false
    }

    fn set_bound_vert_seams(&mut self, bv: usize) {
        self.bvs[bv].any_seam = false;
        let start = self.bvs[bv].vmesh.boundstart;
        let mut v = start;
        loop {
            let mut any = false;
            let mut e = self.bnd[v].efirst;
            while e != NONE {
                any |= self.eh[e].is_seam;
                if e == self.bnd[v].elast {
                    break;
                }
                e = self.eh[e].next;
            }
            self.bnd[v].any_seam = any;
            self.bvs[bv].any_seam |= any;
            v = self.bnd[v].next;
            if v == start {
                break;
            }
        }
    }

    fn place(&mut self, bv: usize, construct: bool, existing: BV, co: V3) -> BV {
        if construct {
            self.new_bound_vert(bv, co)
        } else {
            self.bnd[existing].co = co;
            existing
        }
    }

    fn build_boundary_terminal_edge(&mut self, bv: usize, efirst: EH, construct: bool) {
        let v = self.bvs[bv].v;
        let mut e = efirst;
        let face_no = |s: &Self, a: u32, b: u32| {
            if a != NIL {
                Some(s.fno(a))
            } else if b != NIL {
                Some(s.fno(b))
            } else {
                None
            }
        };
        if self.bvs[bv].edgecount == 2 {
            let no = face_no(self, self.eh[e].fprev, self.eh[e].fnext);
            let co = self.offset_in_plane(e, no, true);
            let b = self.place(bv, construct, self.eh[e].leftv, co);
            if construct {
                self.bnd[b].efirst = e;
                self.bnd[b].elast = e;
                self.bnd[b].ebev = e;
                self.eh[e].leftv = b;
            }
            let no = face_no(self, self.eh[e].fnext, self.eh[e].fprev);
            let co = self.offset_in_plane(e, no, false);
            let b = self.place(bv, construct, self.eh[e].rightv, co);
            if construct {
                self.bnd[b].efirst = e;
                self.bnd[b].elast = e;
                self.eh[e].rightv = b;
            }
            let next = self.eh[e].next;
            let co = self.slide_dist(next, v, self.eh[e].offset_l);
            let b = self.place(bv, construct, self.eh[next].leftv, co);
            if construct {
                self.bnd[b].efirst = next;
                self.bnd[b].elast = next;
                self.eh[next].leftv = b;
                self.eh[next].rightv = b;
                self.set_bound_vert_seams(bv);
            }
        } else {
            let prev = self.eh[e].prev;
            let co = self.offset_meet(prev, e, v, self.eh[e].fprev, false, NONE);
            let b = self.place(bv, construct, self.eh[e].leftv, co);
            if construct {
                self.bnd[b].efirst = prev;
                self.bnd[b].elast = e;
                self.bnd[b].ebev = e;
                self.eh[e].leftv = b;
                self.eh[prev].leftv = b;
                self.eh[prev].rightv = b;
            }
            e = self.eh[e].next;
            let prev = self.eh[e].prev;
            let co = self.offset_meet(prev, e, v, self.eh[e].fprev, false, NONE);
            let b = self.place(bv, construct, self.eh[e].leftv, co);
            if construct {
                self.bnd[b].efirst = prev;
                self.bnd[b].elast = e;
                self.eh[e].leftv = b;
                self.eh[e].rightv = b;
                self.eh[prev].rightv = b;
            }
            let mut d = self.eh[efirst].offset_l_spec;
            if self.p.profile < 0.25 {
                d *= 2f32.sqrt();
            }
            e = self.eh[e].next;
            while self.eh[e].next != efirst {
                let co = self.slide_dist(e, v, d);
                let b = self.place(bv, construct, self.eh[e].leftv, co);
                if construct {
                    self.bnd[b].efirst = e;
                    self.bnd[b].elast = e;
                    self.eh[e].leftv = b;
                    self.eh[e].rightv = b;
                }
                e = self.eh[e].next;
            }
        }
        if self.bvs[bv].edgecount >= 3 {
            let bndv = self.bvs[bv].vmesh.boundstart;
            self.set_profile_params(bv, bndv);
            self.move_profile_plane(bndv, v);
        }
        if construct {
            self.set_bound_vert_seams(bv);
            let vm = &mut self.bvs[bv];
            vm.vmesh.kind = if vm.vmesh.count == 2 && vm.edgecount == 3 {
                MeshKind::None
            } else if vm.vmesh.count == 3 {
                MeshKind::TriFan
            } else {
                MeshKind::Poly
            };
        }
    }

    fn adjust_miter_coords(&mut self, bv: usize, emiter: EH) {
        let v1 = self.eh[emiter].rightv;
        let v3 = if self.p.miter_outer == Miter::Patch {
            self.bnd[self.bnd[v1].next].next
        } else {
            self.bnd[v1].next
        };
        let v1prev = self.bnd[v1].prev;
        let v3next = self.bnd[v3].next;
        let co2 = self.bnd[v1].co;
        if self.bnd[v1].is_arc_start {
            self.bnd[v1].profile.middle = co2;
        }
        let v = self.bvs[bv].v;
        let edge_dir = normalized(sub(self.co(v), self.other_co(emiter, v)));
        let d = self.p.offset / (self.p.seg as f32 / 2.);
        let line_p = madd(co2, edge_dir, d);
        let co1 = isect_line_plane(co2, line_p, self.bnd[v1prev].co, edge_dir).unwrap_or(line_p);
        self.bnd[v1].co = co1;
        let emiter_other = self.bnd[v3].elast;
        let edge_dir = normalized(sub(self.co(v), self.other_co(emiter_other, v)));
        let line_p = madd(co2, edge_dir, d);
        // A failed second intersection leaves co3 unset in Blender.
        let co3 = isect_line_plane(co2, line_p, self.bnd[v3next].co, edge_dir).unwrap_or([0.; 3]);
        self.bnd[v3].co = co3;
    }

    fn adjust_miter_inner_coords(&mut self, bv: usize, emiter: EH) {
        let vstart = self.bvs[bv].vmesh.boundstart;
        let bmv = self.bvs[bv].v;
        let mut v = vstart;
        loop {
            if self.bnd[v].is_arc_start {
                let v3 = self.bnd[v].next;
                let e = self.bnd[v].efirst;
                if e != emiter {
                    let co = self.bnd[v].co;
                    let dir = normalized(sub(self.other_co(e, bmv), self.co(bmv)));
                    self.bnd[v].co = madd(co, dir, self.p.spread);
                    let e = self.bnd[v3].elast;
                    let dir = normalized(sub(self.other_co(e, bmv), self.co(bmv)));
                    self.bnd[v3].co = madd(co, dir, self.p.spread);
                }
                v = self.bnd[v3].next;
            } else {
                v = self.bnd[v].next;
            }
            if v == vstart {
                break;
            }
        }
    }

    /// build_boundary_vertex_only: one BoundVert per incident edge along that
    /// edge at distance `offset` (scaled by per-vertex weight when present).
    fn build_boundary_vertex_only(&mut self, bv: usize, construct: bool) {
        let v = self.bvs[bv].v;
        let vco = self.co(v);
        let weight = self
            .extra
            .vert_weights
            .as_ref()
            .and_then(|w| w.get(v as usize).copied())
            .unwrap_or(1.0);
        let offset = self.p.offset * weight;
        let first = self.bvs[bv].edges;
        let count = self.bvs[bv].edgecount;
        for i in 0..count {
            let e = first + i;
            let other = self.other_co(e, v);
            let dir = normalized(sub(other, vco));
            let co = madd(vco, dir, offset);
            if construct {
                let bndv = self.new_bound_vert(bv, co);
                self.bnd[bndv].efirst = e;
                self.bnd[bndv].elast = e;
                self.bnd[bndv].eon = e;
                self.bnd[bndv].ebev = NONE;
                self.eh[e].leftv = bndv;
                self.eh[e].rightv = bndv;
            } else {
                let bndv = self.eh[e].leftv;
                if bndv != NONE {
                    self.bnd[bndv].co = co;
                }
            }
        }
        if construct {
            self.set_boundvert_indices(bv);
            let vm = &mut self.bvs[bv].vmesh;
            vm.kind = if vm.count <= 2 {
                MeshKind::None
            } else if vm.seg == 1 {
                MeshKind::Poly
            } else {
                MeshKind::Adj
            };
        }
    }

    fn set_boundvert_indices(&mut self, bv: usize) {
        let start = self.bvs[bv].vmesh.boundstart;
        if start == NONE {
            return;
        }
        let mut cur = start;
        let mut idx = 0;
        loop {
            self.bnd[cur].index = idx;
            idx += 1;
            cur = self.bnd[cur].next;
            if cur == start {
                break;
            }
        }
    }

    /// build_boundary: the cyclic BoundVert list around one beveled vertex.
    fn build_boundary(&mut self, bv: usize, construct: bool) {
        if self.bvs[bv].edgecount <= 1 {
            return;
        }
        if self.extra.affect_vertices {
            self.build_boundary_vertex_only(bv, construct);
            return;
        }
        let v = self.bvs[bv].v;
        let efirst = self.next_bev(bv, NONE);
        if self.bvs[bv].selcount == 1 {
            self.build_boundary_terminal_edge(bv, efirst, construct);
            return;
        }
        let miter_outer = if self.bvs[bv].selcount >= 3 {
            self.p.miter_outer
        } else {
            Miter::Sharp
        };
        let miter_inner = self.p.miter_inner;
        let mut emiter = NONE;
        let mut e = efirst;
        loop {
            let mut eon = NONE;
            let (mut in_plane, mut not_in_plane) = (0usize, 0usize);
            let (mut enip, mut eip) = (NONE, NONE);
            let mut e2 = self.eh[e].next;
            while !self.eh[e2].is_bev {
                if self.eh_on_plane(e2) {
                    in_plane += 1;
                    eip = e2;
                } else {
                    not_in_plane += 1;
                    enip = e2;
                }
                e2 = self.eh[e2].next;
            }
            let mut r = 0.;
            let fnext = self.eh[e].fnext;
            // An on-edge placement that is not a compromise still moves co.
            let co = if in_plane == 0 && not_in_plane == 0 {
                self.offset_meet(e, e2, v, fnext, false, NONE)
            } else if not_in_plane > 0 {
                if self.p.loop_slide
                    && not_in_plane == 1
                    && self.good_offset_on_edge_between(e, e2, enip, v)
                {
                    let (on, co, ratio) = self.offset_on_edge_between(e, e2, enip, v);
                    if on {
                        eon = enip;
                        r = ratio;
                    }
                    co
                } else {
                    self.offset_meet(e, e2, v, NIL, true, eip)
                }
            } else if self.p.loop_slide
                && in_plane == 1
                && self.good_offset_on_edge_between(e, e2, eip, v)
            {
                let (on, co, ratio) = self.offset_on_edge_between(e, e2, eip, v);
                if on {
                    eon = eip;
                    r = ratio;
                }
                co
            } else {
                self.offset_meet(e, e2, v, fnext, false, NONE)
            };
            let ang_kind = self.edges_angle_kind(e, e2, v);
            let special =
                (miter_outer != Miter::Sharp && emiter == NONE && ang_kind == AngleKind::Larger)
                    || (miter_inner != Miter::Sharp && ang_kind == AngleKind::Smaller);
            let patch = ang_kind == AngleKind::Larger && miter_outer == Miter::Patch;
            if construct {
                let bndv = self.new_bound_vert(bv, co);
                self.bnd[bndv].efirst = e;
                self.bnd[bndv].elast = e2;
                self.bnd[bndv].ebev = e2;
                self.bnd[bndv].eon = eon;
                if eon != NONE {
                    self.bnd[bndv].sinratio = r;
                }
                self.eh[e].rightv = bndv;
                self.eh[e2].leftv = bndv;
                let mut e3 = self.eh[e].next;
                while e3 != e2 {
                    self.eh[e3].leftv = bndv;
                    self.eh[e3].rightv = bndv;
                    e3 = self.eh[e3].next;
                }
                if special {
                    if ang_kind == AngleKind::Larger {
                        emiter = e;
                    }
                    let v1 = bndv;
                    self.bnd[v1].ebev = NONE;
                    let v2 = if patch {
                        self.new_bound_vert(bv, co)
                    } else {
                        NONE
                    };
                    let v3 = self.new_bound_vert(bv, co);
                    self.bnd[v3].ebev = e2;
                    self.bnd[v3].efirst = e2;
                    self.bnd[v3].elast = e2;
                    self.bnd[v3].eon = NONE;
                    self.eh[e2].leftv = v3;
                    if patch {
                        self.bnd[v1].is_patch_start = true;
                        self.bnd[v2].eon = self.bnd[v1].eon;
                        self.bnd[v2].sinratio = self.bnd[v1].sinratio;
                        self.bnd[v2].ebev = NONE;
                        self.bnd[v1].eon = NONE;
                        self.bnd[v1].sinratio = 1.;
                        self.bnd[v1].elast = e;
                        if self.eh[e].next == e2 {
                            self.bnd[v2].efirst = NONE;
                            self.bnd[v2].elast = NONE;
                        } else {
                            self.bnd[v2].efirst = self.eh[e].next;
                            let mut e3 = self.eh[e].next;
                            while e3 != e2 {
                                self.eh[e3].leftv = v2;
                                self.eh[e3].rightv = v2;
                                self.bnd[v2].elast = e3;
                                e3 = self.eh[e3].next;
                            }
                        }
                    } else {
                        self.bnd[v1].is_arc_start = true;
                        self.bnd[v1].profile.middle = co;
                        if self.eh[e].next == e2 {
                            self.bnd[v1].elast = self.bnd[v1].efirst;
                        } else {
                            let between = in_plane + not_in_plane;
                            let bet2 = between / 2;
                            let betodd = between % 2 == 1;
                            let mut i = 0;
                            let mut e3 = self.eh[e].next;
                            while e3 != e2 {
                                self.bnd[v1].elast = e3;
                                self.eh[e3].profile_index = if i < bet2 {
                                    0
                                } else if betodd && i == bet2 {
                                    self.p.seg / 2
                                } else {
                                    self.p.seg
                                };
                                i += 1;
                                e3 = self.eh[e3].next;
                            }
                        }
                    }
                }
            } else if special {
                if ang_kind == AngleKind::Larger {
                    emiter = e;
                }
                let v1 = self.eh[e].rightv;
                let v2 = if patch { self.bnd[v1].next } else { NONE };
                let v3 = if patch {
                    self.bnd[v2].next
                } else {
                    self.bnd[v1].next
                };
                self.bnd[v1].co = co;
                if v2 != NONE {
                    self.bnd[v2].co = co;
                }
                self.bnd[v3].co = co;
            } else {
                let rightv = self.eh[e].rightv;
                self.bnd[rightv].co = co;
            }
            e = e2;
            if e == efirst {
                break;
            }
        }
        if miter_inner != Miter::Sharp {
            self.adjust_miter_inner_coords(bv, emiter);
        }
        if emiter != NONE {
            self.adjust_miter_coords(bv, emiter);
        }
        if construct {
            self.set_bound_vert_seams(bv);
            let seg = self.eh[efirst].seg;
            let vm = &mut self.bvs[bv].vmesh;
            vm.kind = if vm.count == 2 {
                MeshKind::None
            } else if seg == 1 {
                MeshKind::Poly
            } else {
                MeshKind::Adj
            };
        }
    }

    /// adjust_the_cycle_or_chain: least squares over one chain or cycle of
    /// on-edge BoundVerts, even widths against (weighted) the spec widths.
    fn adjust_the_cycle_or_chain(&mut self, vstart: BV, iscycle: bool) {
        let mut chain = Vec::new();
        let mut v = vstart;
        loop {
            chain.push(v);
            v = self.bnd[v].adjchain;
            if v == NONE || v == vstart {
                break;
            }
        }
        let np = chain.len();
        // The normal equations of this least squares problem couple each
        // parameter only with its neighbours along the chain or cycle:
        // off[i] joins i and (i + 1) % np.
        let weight2 = MATCH_SPEC_WEIGHT * MATCH_SPEC_WEIGHT;
        let mut diag = vec![0f64; np];
        let mut off = vec![0f64; np];
        let mut rhs = vec![0f64; np];
        for (i, &v) in chain.iter().enumerate() {
            if !(iscycle || i < np - 1) {
                continue;
            }
            let j = (i + 1) % np;
            let next = self.bnd[v].adjchain;
            let ratio = self.bnd[next].sinratio as f64;
            // Width row x_i - c x_j; the last link of a chain has c = 1.
            let c = if iscycle || j < np - 1 { ratio } else { 1. };
            diag[i] += 1. + weight2;
            diag[j] += c * c + weight2 * ratio * ratio;
            off[i] -= c;
            rhs[i] += weight2 * self.eh[self.bnd[v].efirst].offset_r as f64;
            rhs[j] += weight2 * ratio * self.eh[self.bnd[next].elast].offset_l as f64;
        }
        let Some(x) = solve_cyclic_tridiagonal(&diag, &off, rhs) else {
            return;
        };
        for (i, &v) in chain.iter().enumerate() {
            let val = x[i];
            let eleft = self.bnd[v].elast;
            if iscycle || i < np - 1 {
                let eright = self.bnd[v].efirst;
                self.eh[eright].offset_r = val as f32;
                if iscycle || v != vstart {
                    self.eh[eleft].offset_l = (self.bnd[v].sinratio as f64 * val) as f32;
                }
            } else {
                self.eh[eleft].offset_l = val as f32;
            }
        }
    }

    /// adjust_offsets: even out widths along chains and cycles of BoundVerts
    /// that slid onto an in-between edge, then rebuild every boundary.
    fn adjust_offsets(&mut self) {
        for slot in 0..self.bm.verts.len() {
            if !self.bm.verts.alive[slot] || !self.bm.verts.items[slot].tag {
                continue;
            }
            let Some(&bv) = self.vert_hash.get(&(slot as u32)) else {
                continue;
            };
            let boundstart = self.bvs[bv].vmesh.boundstart;
            if boundstart == NONE {
                continue;
            }
            let mut vanchor = boundstart;
            loop {
                if !self.bnd[vanchor].visited && self.bnd[vanchor].eon != NONE {
                    let mut v = vanchor;
                    let mut vchainstart = vanchor;
                    let mut vchainend = vanchor;
                    let mut iscycle = false;
                    let mut chainlen = 1;
                    while self.bnd[v].eon != NONE && !self.bnd[v].visited && !iscycle {
                        self.bnd[v].visited = true;
                        if self.bnd[v].efirst == NONE {
                            break;
                        }
                        let Some((enext, _)) = self.find_other_end_edge_half(self.bnd[v].efirst)
                        else {
                            break;
                        };
                        let vnext = self.eh[enext].leftv;
                        self.bnd[v].adjchain = vnext;
                        vchainend = vnext;
                        chainlen += 1;
                        if self.bnd[vnext].visited {
                            if vnext != vchainstart {
                                break;
                            }
                            self.adjust_the_cycle_or_chain(vchainstart, true);
                            iscycle = true;
                        }
                        v = vnext;
                    }
                    if !iscycle {
                        self.bnd[v].adjchain = NONE;
                        v = vchainstart;
                        loop {
                            self.bnd[v].visited = true;
                            if self.bnd[v].elast == NONE {
                                break;
                            }
                            let Some((enext, _)) = self.find_other_end_edge_half(self.bnd[v].elast)
                            else {
                                break;
                            };
                            let vnext = self.eh[enext].rightv;
                            self.bnd[vnext].adjchain = v;
                            chainlen += 1;
                            vchainstart = vnext;
                            v = vnext;
                            if self.bnd[v].visited || self.bnd[v].eon == NONE {
                                break;
                            }
                        }
                        if chainlen >= 3
                            && self.bnd[vchainstart].eon == NONE
                            && self.bnd[vchainend].eon == NONE
                        {
                            self.adjust_the_cycle_or_chain(vchainstart, false);
                        }
                    }
                }
                vanchor = self.bnd[vanchor].next;
                if vanchor == boundstart {
                    break;
                }
            }
        }
        for slot in 0..self.bm.verts.len() {
            if self.bm.verts.alive[slot]
                && self.bm.verts.items[slot].tag
                && let Some(&bv) = self.vert_hash.get(&(slot as u32))
            {
                self.build_boundary(bv, false);
            }
        }
    }
}
