//! Freestyle selection, chaining, splitting, and sorting predicates/iterators (native Rust 1:1
//! port of `parameter_editor.py`, `freestyle/predicates.py`, and `freestyle/chainingiterators.py`).

use crate::constants::*;
use blender_sys::freestyle::*;
use libc::c_void;
use std::cell::RefCell;
use std::collections::HashSet;
use std::ffi::CStr;
use std::rc::Rc;

/// RAII wrapper for a native or callback `UnaryPredicate1D*`.
pub struct NativeUP1D(*mut c_void);

impl NativeUP1D {
    pub fn new_native(kind: i32, arg_i: i32, args_d: Option<[f64; 4]>) -> Self {
        let ptr = unsafe {
            ba_frs_up1d_native(
                kind,
                arg_i,
                args_d.as_ref().map_or(std::ptr::null(), |a| a.as_ptr()),
            )
        };
        Self(ptr)
    }

    pub fn eval(&self, i1d: *mut c_void) -> bool {
        unsafe { ba_frs_up1d_eval(self.0, i1d) > 0 }
    }

    pub fn raw(&self) -> *mut c_void {
        self.0
    }
}

impl Drop for NativeUP1D {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ba_frs_up1d_free(self.0) };
        }
    }
}

/// Composable 1D selection predicate matching `parameter_editor.py` 1:1.
pub enum Pred1D {
    True,
    Native(NativeUP1D),
    Not(Box<Pred1D>),
    And(Vec<Pred1D>),
    Or(Vec<Pred1D>),
    QiRange {
        start: i32,
        end: i32,
    },
    Nature(u32),
    FaceMark {
        both: bool,
    },
    ObjectNames {
        names: HashSet<String>,
        negative: bool,
    },
    LengthThreshold {
        min: Option<f64>,
        max: Option<f64>,
    },
    NFirst {
        limit: u32,
        count: RefCell<u32>,
    },
}

impl Pred1D {
    pub fn eval(&self, i1d: *mut c_void) -> bool {
        match self {
            Pred1D::True => true,
            Pred1D::Native(n) => n.eval(i1d),
            Pred1D::Not(p) => !p.eval(i1d),
            Pred1D::And(ps) => ps.iter().all(|p| p.eval(i1d)),
            Pred1D::Or(ps) => ps.iter().any(|p| p.eval(i1d)),
            Pred1D::QiRange { start, end } => {
                let qi = unsafe { ba_frs_f1d_eval(i1d, 0, 0) } as i32;
                *start <= qi && qi <= *end
            }
            Pred1D::Nature(nat) => {
                let n = unsafe { ba_frs_f1d_eval(i1d, 1, 0) } as u32;
                (n & *nat) != 0
            }
            Pred1D::FaceMark { both } => eval_face_mark(i1d, *both),
            Pred1D::ObjectNames { names, negative } => eval_object_names(i1d, names, *negative),
            Pred1D::LengthThreshold { min, max } => {
                let mut len = 0.0;
                unsafe {
                    ba_frs_i1d_info(
                        i1d,
                        &mut len,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    );
                }
                if let Some(lo) = min
                    && len < *lo
                {
                    return false;
                }
                if let Some(hi) = max
                    && len > *hi
                {
                    return false;
                }
                true
            }
            Pred1D::NFirst { limit, count } => {
                let mut c = count.borrow_mut();
                *c += 1;
                *c <= *limit
            }
        }
    }
}

fn eval_face_mark(i1d: *mut c_void, both: bool) -> bool {
    let mut ve = BaFrsViewEdgePod::default();
    if unsafe { ba_frs_ve_read(i1d, &mut ve) } == 0 {
        return false;
    }
    let mut fe = ve.first_fedge;
    while !fe.is_null() {
        let mut pod = BaFrsFEdgePod::default();
        if unsafe { ba_frs_fedge_read(fe, &mut pod) } == 0 {
            break;
        }
        if pod.is_smooth != 0 || (pod.nature & NATURE_BORDER) != 0 {
            if pod.face_mark_left != 0 {
                return true;
            }
        } else if both {
            if pod.face_mark_right != 0 && pod.face_mark_left != 0 {
                return true;
            }
        } else if pod.face_mark_right != 0 || pod.face_mark_left != 0 {
            return true;
        }
        fe = pod.next_fedge;
    }
    false
}

fn eval_object_names(i1d: *mut c_void, names: &HashSet<String>, negative: bool) -> bool {
    let mut ve = BaFrsViewEdgePod::default();
    if unsafe { ba_frs_ve_read(i1d, &mut ve) } == 0 {
        return negative;
    }
    let name = if ve.shape_name.is_null() {
        ""
    } else {
        unsafe { CStr::from_ptr(ve.shape_name) }
            .to_str()
            .unwrap_or("")
    };
    let lib = if ve.shape_lib_path.is_null() {
        ""
    } else {
        unsafe { CStr::from_ptr(ve.shape_lib_path) }
            .to_str()
            .unwrap_or("")
    };
    let found = if !lib.is_empty() {
        names.contains(&format!("{lib}/{name}"))
    } else {
        names.contains(name)
    };
    if negative { !found } else { found }
}

/// Callback trampoline for any `Pred1D`.
pub struct CallbackUP1D {
    raw: *mut c_void,
    _boxed: Box<Pred1D>,
}

impl CallbackUP1D {
    pub fn new(pred: Pred1D) -> Self {
        let mut boxed = Box::new(pred);
        let ctx: *mut Pred1D = &mut *boxed;
        let raw = unsafe { ba_frs_up1d_cb(up1d_trampoline, ctx.cast()) };
        Self { raw, _boxed: boxed }
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for CallbackUP1D {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ba_frs_up1d_free(self.raw) };
        }
    }
}

unsafe extern "C" fn up1d_trampoline(ctx: *mut c_void, i1d: *mut c_void) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let pred = unsafe { &*(ctx as *const Pred1D) };
        if pred.eval(i1d) { 1 } else { 0 }
    }))
    .unwrap_or(-1)
}

// --------------------------------------------------------------------------- //
// 0D Splitting Predicates
// --------------------------------------------------------------------------- //

pub enum Pred0D {
    MaterialBoundary,
    Curvature2DAngle { min: Option<f64>, max: Option<f64> },
    Length2DThreshold { limit: f64, last_t: RefCell<f64> },
    SplitPatternStart(Rc<RefCell<SplitPatternController>>),
    SplitPatternStop(Rc<RefCell<SplitPatternController>>),
}

pub struct SplitPatternController {
    sampling: f64,
    start_pos: Vec<f64>,
    stop_pos: Vec<f64>,
    start_len: f64,
    start_idx: usize,
    stop_len: f64,
    stop_idx: usize,
}

impl SplitPatternController {
    pub fn new(pattern: &[u16], sampling: f64) -> Self {
        let pairs = pattern.len() / 2;
        let mut start_pos = Vec::with_capacity(pairs);
        let mut stop_pos = Vec::with_capacity(pairs);
        for k in 0..pairs {
            let d = f64::from(pattern[2 * k]);
            let g = f64::from(pattern[2 * k + 1]);
            start_pos.push(d + g);
            stop_pos.push(d);
        }
        let mut s = Self {
            sampling,
            start_pos,
            stop_pos,
            start_len: 0.0,
            start_idx: 0,
            stop_len: sampling,
            stop_idx: 0,
        };
        s.init();
        s
    }

    fn init(&mut self) {
        self.start_len = 0.0;
        self.start_idx = 0;
        self.stop_len = self.sampling;
        self.stop_idx = 0;
    }

    fn start(&mut self) -> bool {
        self.start_len += self.sampling;
        if (self.start_len - self.start_pos[self.start_idx]).abs() < self.sampling / 2.0 {
            self.start_len = 0.0;
            self.start_idx = (self.start_idx + 1) % self.start_pos.len();
            return true;
        }
        false
    }

    fn stop(&mut self) -> bool {
        if self.start_len > 0.0 {
            self.init();
        }
        self.stop_len += self.sampling;
        if (self.stop_len - self.stop_pos[self.stop_idx]).abs() < self.sampling / 2.0 {
            self.stop_len = self.sampling;
            self.stop_idx = (self.stop_idx + 1) % self.stop_pos.len();
            return true;
        }
        false
    }
}

impl Pred0D {
    pub fn eval(&self, it0d: *mut c_void) -> bool {
        match self {
            Pred0D::MaterialBoundary => {
                let mut st = BaFrsI0DState::default();
                unsafe { ba_frs_it0d_state(it0d, &mut st) };
                if st.is_begin != 0 || st.at_last != 0 || st.is_end != 0 {
                    return false;
                }
                let fe1 = unsafe { ba_frs_it0d_fedge_offset(it0d, 0, -1) };
                let fe2 = unsafe { ba_frs_it0d_fedge_offset(it0d, 0, 1) };
                if fe1.is_null() || fe2.is_null() {
                    return false;
                }
                let mut p1 = BaFrsFEdgePod::default();
                let mut p2 = BaFrsFEdgePod::default();
                unsafe {
                    ba_frs_fedge_read(fe1, &mut p1);
                    ba_frs_fedge_read(fe2, &mut p2);
                }
                p1.mat_idx_left != p2.mat_idx_left
            }
            Pred0D::Curvature2DAngle { min, max } => {
                let cur = unsafe { ba_frs_f0d_eval(it0d, 0, 0.0, std::ptr::null_mut()) };
                let angle = std::f64::consts::PI - cur;
                if let Some(lo) = min
                    && angle < *lo
                {
                    return true;
                }
                if let Some(hi) = max
                    && angle > *hi
                {
                    return true;
                }
                false
            }
            Pred0D::Length2DThreshold { limit, last_t } => {
                let mut st = BaFrsI0DState::default();
                unsafe { ba_frs_it0d_state(it0d, &mut st) };
                let t = f64::from(st.t);
                let mut prev = last_t.borrow_mut();
                if t < *prev {
                    *prev = 0.0;
                    return false;
                }
                if t - *prev < *limit {
                    return false;
                }
                *prev = t;
                true
            }
            Pred0D::SplitPatternStart(ctrl) => ctrl.borrow_mut().start(),
            Pred0D::SplitPatternStop(ctrl) => ctrl.borrow_mut().stop(),
        }
    }
}

pub struct CallbackUP0D {
    raw: *mut c_void,
    _boxed: Box<Pred0D>,
}

impl CallbackUP0D {
    pub fn new(pred: Pred0D) -> Self {
        let mut boxed = Box::new(pred);
        let ctx: *mut Pred0D = &mut *boxed;
        let raw = unsafe { ba_frs_up0d_cb(up0d_trampoline, ctx.cast()) };
        Self { raw, _boxed: boxed }
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for CallbackUP0D {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ba_frs_up0d_free(self.raw) };
        }
    }
}

unsafe extern "C" fn up0d_trampoline(ctx: *mut c_void, it0d: *mut c_void) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let pred = unsafe { &*(ctx as *const Pred0D) };
        if pred.eval(it0d) { 1 } else { 0 }
    }))
    .unwrap_or(-1)
}

// --------------------------------------------------------------------------- //
// Sorting BinaryPredicate1D
// --------------------------------------------------------------------------- //

pub struct SortBP1D {
    pub sort_key: i32,
    pub integ: i32,
    pub reverse: bool,
}

impl SortBP1D {
    fn eval(&self, a: *mut c_void, b: *mut c_void) -> bool {
        let gt = match self.sort_key {
            LS_SORT_KEY_DISTANCE_FROM_CAMERA => unsafe {
                ba_frs_f1d_eval(a, 2, self.integ) > ba_frs_f1d_eval(b, 2, self.integ)
            },
            LS_SORT_KEY_2D_LENGTH => {
                let (mut la, mut lb) = (0.0, 0.0);
                unsafe {
                    ba_frs_i1d_info(
                        a,
                        &mut la,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    );
                    ba_frs_i1d_info(
                        b,
                        &mut lb,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    );
                }
                la > lb
            }
            LS_SORT_KEY_PROJECTED_X => unsafe {
                ba_frs_f1d_eval(a, 3, self.integ) > ba_frs_f1d_eval(b, 3, self.integ)
            },
            LS_SORT_KEY_PROJECTED_Y => unsafe {
                ba_frs_f1d_eval(a, 4, self.integ) > ba_frs_f1d_eval(b, 4, self.integ)
            },
            _ => false,
        };
        if self.reverse { !gt } else { gt }
    }
}

pub struct CallbackSortBP1D {
    raw: *mut c_void,
    _boxed: Box<SortBP1D>,
}

impl CallbackSortBP1D {
    pub fn new(bp: SortBP1D) -> Self {
        let mut boxed = Box::new(bp);
        let ctx: *mut SortBP1D = &mut *boxed;
        let raw = unsafe { ba_frs_bp1d_cb(sort_bp1d_trampoline, ctx.cast()) };
        Self { raw, _boxed: boxed }
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for CallbackSortBP1D {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ba_frs_bp1d_free(self.raw) };
        }
    }
}

unsafe extern "C" fn sort_bp1d_trampoline(ctx: *mut c_void, a: *mut c_void, b: *mut c_void) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let bp = unsafe { &*(ctx as *const SortBP1D) };
        if bp.eval(a, b) { 1 } else { 0 }
    }))
    .unwrap_or(-1)
}

// --------------------------------------------------------------------------- //
// Sketchy Chaining Iterators (pySketchyChainSilhouetteIterator & pySketchyChainingIterator)
// --------------------------------------------------------------------------- //

struct SketchyState {
    same_object: bool,
    rounds: u32,
    target_ts: u32,
}

fn nature_in_preceding(nature: u32, index: usize) -> bool {
    SILHOUETTE_NATURES[..index]
        .iter()
        .any(|&nat| (nature & nat) != 0)
}

fn collect_adj(adj_it: *mut c_void) -> Vec<*mut c_void> {
    let mut cap = 64i32;
    loop {
        let mut buf = vec![std::ptr::null_mut(); cap as usize];
        let n = unsafe { ba_frs_adj_collect(adj_it, buf.as_mut_ptr(), std::ptr::null_mut(), cap) };
        if n < cap {
            buf.truncate(n as usize);
            return buf;
        }
        cap *= 2;
    }
}

unsafe extern "C" fn sketchy_init(ctx: *mut c_void) -> i32 {
    let st = unsafe { &mut *(ctx as *mut SketchyState) };
    st.target_ts = unsafe { ba_frs_cf_time_stamp() }.wrapping_add(st.rounds);
    0
}

unsafe extern "C" fn sketchy_traverse(
    ctx: *mut c_void,
    c_it: *mut c_void,
    adj_it: *mut c_void,
) -> *mut c_void {
    let st = unsafe { &*(ctx as *const SketchyState) };
    let cur = unsafe { ba_frs_chain_it_current_edge(c_it) };
    if cur.is_null() {
        return std::ptr::null_mut();
    }
    let mut cur_pod = BaFrsViewEdgePod::default();
    if unsafe { ba_frs_ve_read(cur, &mut cur_pod) } == 0 {
        return std::ptr::null_mut();
    }
    let adj = collect_adj(adj_it);

    let make_sketchy = |cand: Option<*mut c_void>| -> *mut c_void {
        let ve = cand.unwrap_or(cur);
        let mut p = BaFrsViewEdgePod::default();
        if unsafe { ba_frs_ve_read(ve, &mut p) } == 0 {
            return std::ptr::null_mut();
        }
        if p.chaining_time_stamp == st.target_ts {
            std::ptr::null_mut()
        } else {
            ve
        }
    };

    if st.same_object {
        // pySketchyChainSilhouetteIterator
        let vv = unsafe { ba_frs_chain_it_next_vertex(c_it) };
        if !vv.is_null() && unsafe { ba_frs_vv_is_tvertex(vv) } != 0 {
            let mate = unsafe { ba_frs_tvertex_mate(vv, cur) };
            let mut mate_pod = BaFrsViewEdgePod::default();
            let matched = if !mate.is_null() && unsafe { ba_frs_ve_read(mate, &mut mate_pod) } != 0
            {
                adj.iter().copied().find(|&ve| {
                    let mut vp = BaFrsViewEdgePod::default();
                    (unsafe { ba_frs_ve_read(ve, &mut vp) != 0 })
                        && vp.id_first == mate_pod.id_first
                        && vp.id_second == mate_pod.id_second
                })
            } else {
                None
            };
            return make_sketchy(matched);
        }
        let mut winner: Option<*mut c_void> = None;
        for (i, &nat) in SILHOUETTE_NATURES.iter().enumerate() {
            if (nat & cur_pod.nature) != 0 {
                for &ve in &adj {
                    let mut vp = BaFrsViewEdgePod::default();
                    if unsafe { ba_frs_ve_read(ve, &mut vp) } == 0 {
                        continue;
                    }
                    if vp.id_first == cur_pod.id_first && vp.id_second == cur_pod.id_second {
                        continue;
                    }
                    if (vp.nature & nat) != 0 {
                        if nat != vp.nature && nature_in_preceding(vp.nature, i) {
                            break;
                        }
                        if winner.is_some() {
                            return make_sketchy(None);
                        }
                        winner = Some(ve);
                    }
                }
                break;
            }
        }
        make_sketchy(winner)
    } else {
        // pySketchyChainingIterator
        let mut winner: Option<*mut c_void> = None;
        let mut found = false;
        for &ve in &adj {
            let mut vp = BaFrsViewEdgePod::default();
            if unsafe { ba_frs_ve_read(ve, &mut vp) } == 0 {
                continue;
            }
            if vp.id_first == cur_pod.id_first && vp.id_second == cur_pod.id_second {
                found = true;
                continue;
            }
            winner = Some(ve);
        }
        if !found {
            return std::ptr::null_mut();
        }
        make_sketchy(winner)
    }
}

pub struct SketchyChainIter {
    raw: *mut c_void,
    _state: Box<SketchyState>,
}

impl SketchyChainIter {
    pub fn new(same_object: bool, rounds: u32) -> Self {
        let ts = unsafe { ba_frs_cf_time_stamp() }.wrapping_add(rounds);
        let mut state = Box::new(SketchyState {
            same_object,
            rounds,
            target_ts: ts,
        });
        let ctx: *mut SketchyState = &mut *state;
        let raw =
            unsafe { ba_frs_chain_it_cb(1, 0, Some(sketchy_init), sketchy_traverse, ctx.cast()) };
        Self { raw, _state: state }
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for SketchyChainIter {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ba_frs_chain_it_free(self.raw) };
        }
    }
}
