//! Psychoscript runtime for Freestyle custom style modules (`FREESTYLE_CONTROL_SCRIPT_MODE`).
//!
//! Runs confined JavaScript style modules over the exact same stateless `ba_shim_freestyle` C ABI
//! used by the native Rust Parameter Editor. Legacy Python text datablocks fail cleanly with a
//! clear diagnostic explaining that Baku runs Freestyle style modules in Psychoscript without
//! CPython.

#[cfg(feature = "script")]
mod inner {
    use blender_sys::freestyle::*;
    use libc::c_void;
    use psychoscript::{
        Args, CompiledModule, HostCtx, HostFunction, HostValue, Limits, Runtime, Val,
    };
    use psychoscript_std::modules::{LoadedModule, ModuleLoader, Modules};
    use std::cell::RefCell;
    use std::ffi::CStr;
    use std::sync::{Mutex, OnceLock};

    static LAST_ERROR: Mutex<Option<String>> = Mutex::new(None);

    thread_local! {
        /// Scoped opaque pointers valid ONLY during the active C++ -> JS callback frame.
        static LIVE_HANDLES: RefCell<HandleScope> = RefCell::new(HandleScope::default());
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum HandleKind {
        Interface1D,
        Interface0D,
        Stroke,
    }

    #[derive(Default)]
    struct HandleScope {
        epoch: u64,
        entries: Vec<(u64, HandleKind, *mut c_void)>,
    }

    impl HandleScope {
        fn push(&mut self, kind: HandleKind, ptr: *mut c_void) -> u64 {
            self.epoch = self.epoch.wrapping_add(1).max(1);
            let id = self.epoch;
            self.entries.push((id, kind, ptr));
            id
        }

        fn pop(&mut self, id: u64) {
            if let Some(pos) = self.entries.iter().rposition(|(eid, _, _)| *eid == id) {
                self.entries.swap_remove(pos);
            }
        }

        fn get(&self, id: u64, expected: HandleKind) -> Option<*mut c_void> {
            self.entries
                .iter()
                .rev()
                .find(|(eid, kind, _)| *eid == id && *kind == expected)
                .map(|(_, _, ptr)| *ptr)
        }
    }

    struct ScopedHandle {
        id: u64,
    }

    impl ScopedHandle {
        fn new(kind: HandleKind, ptr: *mut c_void) -> Self {
            let id = LIVE_HANDLES.with(|h| h.borrow_mut().push(kind, ptr));
            Self { id }
        }
    }

    impl Drop for ScopedHandle {
        fn drop(&mut self) {
            LIVE_HANDLES.with(|h| h.borrow_mut().pop(self.id));
        }
    }

    fn lookup_handle<'a>(
        ctx: &mut HostCtx<'a>,
        val: Val<'a>,
        kind: HandleKind,
    ) -> Result<*mut c_void, Val<'a>> {
        let Some(id) = val.as_f64().map(|n| n as u64) else {
            return Err(ctx.type_error("expected Freestyle handle id"));
        };
        LIVE_HANDLES
            .with(|h| h.borrow().get(id, kind))
            .ok_or_else(|| ctx.type_error("Freestyle handle expired outside its callback"))
    }

    pub fn last_error() -> Option<String> {
        LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn set_error(msg: String) {
        eprintln!("Freestyle script error: {msg}");
        *LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg);
    }

    pub fn clear_error() {
        *LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Detects unmistakable legacy Python style modules so we emit a clear diagnostic instead of a
    /// cryptic JS syntax error.
    fn looks_like_python(src: &str, name: &str, filepath: &str) -> bool {
        if name.ends_with(".py") || filepath.ends_with(".py") {
            return true;
        }
        for line in src.lines().take(40) {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            if t.starts_with("from freestyle")
                || t.starts_with("import freestyle")
                || t.starts_with("import bpy")
                || t.starts_with("def ")
            {
                return true;
            }
        }
        false
    }

    /// Built-in JS source for the `"freestyle"` module (also re-exported by `"freestyle/*"`).
    const FREESTYLE_JS: &str = r#"
export const Nature = Object.freeze({
  POINT: 0,
  S_VERTEX: 1,
  VIEW_VERTEX: 2,
  NON_T_VERTEX: 4,
  T_VERTEX: 8,
  CUSP: 16,
  NO_FEATURE: 0,
  SILHOUETTE: 1,
  BORDER: 2,
  CREASE: 4,
  RIDGE: 8,
  VALLEY: 16,
  SUGGESTIVE_CONTOUR: 32,
  MATERIAL_BOUNDARY: 64,
  EDGE_MARK: 128,
});

export const IntegrationType = Object.freeze({
  MEAN: 0,
  MIN: 1,
  MAX: 2,
  FIRST: 3,
  LAST: 4,
});

// Helper wrappers around scoped handles passed into callbacks
function wrapI1D(h) {
  return {
    __h: h,
    get length_2d() { return __frs.i1dLen(h); },
    get nature() { return __frs.i1dNature(h); },
    get id() { return __frs.i1dId(h); },
    get qi() { return __frs.veQi(h); },
    get time_stamp() { return __frs.veTs(h); },
    get chaining_time_stamp() { return __frs.veChainTs(h); },
    get shape_name() { return __frs.veShapeName(h); },
    evalF1D(kind, integ = 0) { return __frs.f1dEval(h, kind, integ); },
  };
}

function wrapI0D(h) {
  return {
    __h: h,
    get state() { return __frs.i0dState(h); },
    get is_begin() { return __frs.i0dState(h).is_begin; },
    get is_end() { return __frs.i0dState(h).is_end; },
    get at_last() { return __frs.i0dState(h).at_last; },
    get t() { return __frs.i0dState(h).t; },
    get u() { return __frs.i0dState(h).u; },
    get nature() { return __frs.i0dState(h).nature; },
    get point_2d() { return __frs.i0dState(h).pt2d; },
    get point_3d() { return __frs.i0dState(h).pt3d; },
    curvature2DAngle() { return __frs.f0dEval(h, 0, 0); },
    qi() { return __frs.f0dEval(h, 3, 0); },
    zDiscontinuity() { return __frs.f0dEval(h, 4, 0); },
    projectedZ() { return __frs.f0dEval(h, 5, 0); },
    density(wsize = 2.0) { return __frs.f0dEval(h, 6, wsize); },
  };
}

function wrapStroke(h) {
  return {
    __h: h,
    get length() { return __frs.strokeLen(h); },
    get length_2d() { return __frs.strokeLength2D(h); },
    get(i) { return __frs.strokeGetVert(h, i); },
    setPoint(i, x, y) { __frs.strokeSetPoint(h, i, x, y); },
    setAttr(i, opts) { __frs.strokeSetAttr(h, i, opts); },
    resample(nOrStep) {
      if (Number.isInteger(nOrStep) && nOrStep > 0) __frs.strokeResampleN(h, nOrStep);
      else __frs.strokeResampleStep(h, Number(nOrStep));
    },
    resampleN(n) { __frs.strokeResampleN(h, n); },
    resampleStep(step) { __frs.strokeResampleStep(h, step); },
    update_length() { __frs.strokeUpdateLength(h); },
    updateLength() { __frs.strokeUpdateLength(h); },
    removeVertex(i) { __frs.strokeRemoveAt(h, i); },
    vertexOrient2D(i) { return __frs.strokeVertOrient2D(h, i); },
    vertexNormal2D(i) { return __frs.strokeVertNormal2D(h, i); },
    vertexF0D(i, kind, param = 0) { return __frs.strokeVertF0D(h, i, kind, param); },
    material(i, side = 0) { return __frs.strokeVertMaterial(h, i, side); },
  };
}

function toCallable(x, method) {
  if (typeof x === "function") return x;
  if (x && typeof x[method] === "function") return (a, b) => x[method](a, b);
  return x;
}

// Native predicate descriptors (evaluated in C++ with zero JS round-trip when possible)
export function TrueUP1D() { return { __native_up1d: 0 }; }
export function FalseUP1D() { return { __native_up1d: 1 }; }
export function ContourUP1D() { return { __native_up1d: 2 }; }
export function ExternalContourUP1D() { return { __native_up1d: 3 }; }
export function QuantitativeInvisibilityUP1D(qi = 0) { return { __native_up1d: 4, arg: qi | 0 }; }
export function WithinImageBoundaryUP1D(xmin, ymin, xmax, ymax) {
  return { __native_up1d: 5, args: [xmin, ymin, xmax, ymax] };
}
export function ShapeUP1D(id1, id2 = 0) { return { __native_up1d: 6, arg: id1 | 0, args: [id2, 0, 0, 0] }; }
export function EqualToTimeStampUP1D(ts) { return { __native_up1d: 7, arg: ts | 0 }; }
export function EqualToChainingTimeStampUP1D(ts) { return { __native_up1d: 8, arg: ts | 0 }; }

export function pyNatureUP1D(nat) { return (e) => Boolean((e.evalF1D(1, 0) | 0) & nat); }
export function pyHigherLengthUP1D(len) { return (e) => e.length_2d > len; }
export function pyNFirstUP1D(n) { let c = 0; return () => (++c <= n); }
export function QuantitativeInvisibilityRangeUP1D(lo, hi) {
  return (e) => { const q = e.evalF1D(0, 0); return q >= lo && q <= hi; };
}

function evalPred1D(p, edge) {
  if (typeof p === "function") return Boolean(p(edge));
  if (p && typeof p.__native_up1d === "number") {
    return __frs.evalNativeUP1D(p.__native_up1d, p.arg || 0, p.args || null, edge.__h);
  }
  if (p && typeof p.call === "function") return Boolean(p.call(edge));
  return false;
}

export function AndUP1D(...preds) { return (e) => preds.every((p) => evalPred1D(p, e)); }
export function OrUP1D(...preds) { return (e) => preds.some((p) => evalPred1D(p, e)); }
export function NotUP1D(p) { return (e) => !evalPred1D(p, e); }

export function TrueBP1D() { return { __native_bp1d: 0 }; }
export function FalseBP1D() { return { __native_bp1d: 1 }; }
export function Length2DBP1D() { return { __native_bp1d: 2 }; }
export function SameShapeIdBP1D() { return { __native_bp1d: 3 }; }
export function pyZBP1D(integ = 0) { return (a, b) => a.evalF1D(2, integ) > b.evalF1D(2, integ); }
export function pyProjectedXBP1D(integ = 0) { return (a, b) => a.evalF1D(3, integ) > b.evalF1D(3, integ); }
export function pyProjectedYBP1D(integ = 0) { return (a, b) => a.evalF1D(4, integ) > b.evalF1D(4, integ); }
export function pyLengthBP1D() { return (a, b) => a.length_2d > b.length_2d; }

function evalBP1D(p, a, b) {
  if (typeof p === "function") return Boolean(p(a, b));
  if (p && typeof p.__native_bp1d === "number") {
    return __frs.evalNativeBP1D(p.__native_bp1d, a.__h, b.__h);
  }
  return false;
}
export function AndBP1D(...preds) { return (a, b) => preds.every((p) => evalBP1D(p, a, b)); }
export function OrBP1D(...preds) { return (a, b) => preds.some((p) => evalBP1D(p, a, b)); }
export function NotBP1D(p) { return (a, b) => !evalBP1D(p, a, b); }

// 0D Predicates & Functions
export function TrueUP0D() { return () => true; }
export function FalseUP0D() { return () => false; }
export function pyVertexNatureUP0D(nat) { return (it) => Boolean(it.nature & nat); }
export function pyHigherCurvature2DAngleUP0D(a) { return (it) => it.curvature2DAngle() > a; }
export function pyParameterUP0D(pmin, pmax) {
  return (it) => it.curvature2DAngle() > 0.1 && it.u >= pmin && it.u <= pmax;
}
export function Curvature2DAngleF0D() { return (it) => it.curvature2DAngle(); }
export function pyInverseCurvature2DAngleF0D() { return (it) => 3.1415 - it.curvature2DAngle(); }

// Chaining iterators (native + custom JS callback iterators)
export function ChainSilhouetteIterator(stayInSelection = true) {
  return { __native_cit: "silhouette", stay: Boolean(stayInSelection) };
}
export function ChainPredicateIterator(upred, bpred, stayInSelection = true, stayInUnvisited = true) {
  return {
    __native_cit: "predicate",
    upred: upred && typeof upred.__native_up1d === "number" ? upred : (h) => Boolean(toCallable(upred, "call")(wrapI1D(h))),
    bpred: bpred && typeof bpred.__native_bp1d === "number" ? bpred : (ha, hb) => Boolean(toCallable(bpred, "call")(wrapI1D(ha), wrapI1D(hb))),
    stay: Boolean(stayInSelection),
    unvis: Boolean(stayInUnvisited),
  };
}
export function CustomChainingIterator({ stayInSelection = true, stayInUnvisited = true, init = null, traverse }) {
  return {
    __native_cit: "custom",
    stay: Boolean(stayInSelection),
    unvis: Boolean(stayInUnvisited),
    init,
    traverse: (curH, adjHandles) => {
      const picked = traverse(wrapI1D(curH), adjHandles.map(wrapI1D));
      return picked && typeof picked.__h === "number" ? picked.__h : 0;
    },
  };
}

// Native C++ Shaders
export function ConstantColorShader(r, g, b, a = 1.0) { return { __native_shader: 0, f: [r, g, b, a, 0, 0, 0, 0] }; }
export function ConstantThicknessShader(t) { return { __native_shader: 1, f: [t, 0, 0, 0, 0, 0, 0, 0] }; }
export function IncreasingColorShader(r1, g1, b1, a1, r2, g2, b2, a2) {
  return { __native_shader: 2, f: [r1, g1, b1, a1, r2, g2, b2, a2] };
}
export function IncreasingThicknessShader(min, max) { return { __native_shader: 3, f: [min, max, 0, 0, 0, 0, 0, 0] }; }
export function ConstrainedIncreasingThicknessShader(min, max, ratio) {
  return { __native_shader: 4, f: [min, max, ratio, 0, 0, 0, 0, 0] };
}
export function SamplingShader(s) { return { __native_shader: 5, f: [s, 0, 0, 0, 0, 0, 0, 0] }; }
export function BezierCurveShader(err = 4.0) { return { __native_shader: 6, f: [err, 0, 0, 0, 0, 0, 0, 0] }; }
export function SpatialNoiseShader(amp, scale, oct, smooth, pureRandom) {
  return { __native_shader: 7, f: [amp, scale, 0, 0, 0, 0, 0, 0], i: [oct | 0, smooth ? 1 : 0, pureRandom ? 1 : 0, 0] };
}
export function BackboneStretcherShader(len = 2.0) { return { __native_shader: 8, f: [len, 0, 0, 0, 0, 0, 0, 0] }; }
export function TipRemoverShader(len) { return { __native_shader: 9, f: [len, 0, 0, 0, 0, 0, 0, 0] }; }
export function PolygonalizationShader(err) { return { __native_shader: 10, f: [err, 0, 0, 0, 0, 0, 0, 0] }; }
export function GuidingLinesShader(off) { return { __native_shader: 11, f: [off, 0, 0, 0, 0, 0, 0, 0] }; }
export function SmoothingShader(nbIter = 400, fp = 0, fc = 0, fcd = 0.2, ap = 0, an = 0, ac = 0, cf = 1) {
  return { __native_shader: 12, f: [fp, fc, fcd, ap, an, ac, cf, 0], i: [nbIter | 0, 0, 0, 0] };
}
export function CalligraphicShader(min, max, orient, clamp = false) {
  const ox = Array.isArray(orient) ? orient[0] : (orient?.x ?? 1);
  const oy = Array.isArray(orient) ? orient[1] : (orient?.y ?? 0);
  return { __native_shader: 13, f: [min, max, ox, oy, 0, 0, 0, 0], i: [clamp ? 1 : 0, 0, 0, 0] };
}
export function StrokeTextureStepShader(step) { return { __native_shader: 15, f: [step, 0, 0, 0, 0, 0, 0, 0] }; }
export function ColorNoiseShader(amp, period) { return { __native_shader: 16, f: [amp, period, 0, 0, 0, 0, 0, 0] }; }
export function ThicknessNoiseShader(amp, period) { return { __native_shader: 17, f: [amp, period, 0, 0, 0, 0, 0, 0] }; }

// Common JS stroke shaders (matching freestyle/shaders.py)
export function pyMaterialColorShader(threshold = 50) {
  const xn = 0.312713, yn = 0.329016, Yn = 1.0;
  const un = 4.0 * xn / (-2.0 * xn + 12.0 * yn + 3.0);
  const vn = 9.0 * yn / (-2.0 * xn + 12.0 * yn + 3.0);
  return (stroke) => {
    const n = stroke.length;
    for (let i = 0; i < n; i++) {
      const m = stroke.material(i, 0);
      if (!m) continue;
      let [r, g, b] = m.diffuse;
      let X = 0.412453 * r + 0.35758 * g + 0.180423 * b;
      let Y = 0.212671 * r + 0.71516 * g + 0.072169 * b;
      let Z = 0.019334 * r + 0.11919 * g + 0.950227 * b;
      if (X === 0 && Y === 0 && Z === 0) X = Y = Z = 0.01;
      let u = 4.0 * X / (X + 15.0 * Y + 3.0 * Z);
      let v = 9.0 * Y / (X + 15.0 * Y + 3.0 * Z);
      let L = 116.0 * Math.pow(Y / Yn, 1.0 / 3.0) - 16.0;
      let U = 13.0 * L * (u - un);
      let V = 13.0 * L * (v - vn);
      if (L > threshold) { L /= 1.3; U += 10.0; }
      else { L = L + 2.5 * (100.0 - L) * 0.2; U /= 3.0; V /= 3.0; }
      u = U / (13.0 * L) + un;
      v = V / (13.0 * L) + vn;
      Y = Yn * Math.pow((L + 16.0) / 116.0, 3.0);
      X = -9.0 * Y * u / ((u - 4.0) * v - u * v);
      Z = (9.0 * Y - 15.0 * v * Y - v * X) / (3.0 * v);
      r = Math.max(0, 3.240479 * X - 1.53715 * Y - 0.498535 * Z);
      g = Math.max(0, -0.969256 * X + 1.875991 * Y + 0.041556 * Z);
      b = Math.max(0, 0.055648 * X - 0.204043 * Y + 1.057311 * Z);
      stroke.setAttr(i, { color: [r, g, b] });
    }
  };
}

export function pyConstantColorShader(r, g, b, a = 1.0) { return ConstantColorShader(r, g, b, a); }
export function pyConstantThicknessShader(t) { return ConstantThicknessShader(t); }
export function pySamplingShader(s) {
  return (stroke) => { stroke.resampleStep(Number(s)); stroke.updateLength(); };
}
export function pyTVertexRemoverShader() {
  return (stroke) => {
    if (stroke.length < 4) return;
    const last = stroke.length - 1;
    if (stroke.get(last).nature & Nature.T_VERTEX) stroke.removeVertex(last);
    if (stroke.get(0).nature & Nature.T_VERTEX) stroke.removeVertex(0);
    stroke.updateLength();
  };
}
export function pyDepthDiscontinuityThicknessShader(min, max) {
  const a = max - min, b = min;
  return (stroke) => {
    const n = stroke.length;
    for (let i = 0; i < n; i++) {
      const z = stroke.vertexF0D(i, 4, 0);
      const t = a * z + b;
      stroke.setAttr(i, { thickness: [t, t] });
    }
  };
}
export function pyIncreasingThicknessShader(min, max) {
  return (stroke) => {
    const n = stroke.length;
    for (let i = 0; i < n; i++) {
      const c = i / n;
      const t = i < n * 0.5 ? (1 - c) * min + c * max : (1 - c) * max + c * min;
      stroke.setAttr(i, { thickness: [t * 0.5, t * 0.5] });
    }
  };
}
export function pyNonLinearVaryingThicknessShader(ext, mid, exp) {
  return (stroke) => {
    const n = stroke.length;
    for (let i = 0; i < n; i++) {
      let c = i < n * 0.5 ? i / n : (n - i) / n;
      c = Math.pow(c, exp) * Math.pow(2.0, exp);
      const t = (1 - c) * ext + c * mid;
      stroke.setAttr(i, { thickness: [t * 0.5, t * 0.5] });
    }
  };
}
export function pyIncreasingColorShader(r1, g1, b1, a1, r2, g2, b2, a2) {
  return (stroke) => {
    const n = stroke.length - 1;
    if (n <= 0) return;
    for (let i = 0; i <= n; i++) {
      const c = i / n;
      stroke.setAttr(i, {
        color: [(1 - c) * r1 + c * r2, (1 - c) * g1 + c * g2, (1 - c) * b1 + c * b2],
        alpha: (1 - c) * a1 + c * a2,
      });
    }
  };
}
export function pyBackboneStretcherShader(len) {
  return (stroke) => {
    const n = stroke.length;
    if (n < 2) return;
    const p0 = stroke.get(0).point, p1 = stroke.get(1).point;
    const d0x = p0[0] - p1[0], d0y = p0[1] - p1[1];
    const l0 = Math.hypot(d0x, d0y);
    if (l0 > 0) stroke.setPoint(0, p0[0] + (d0x / l0) * len, p0[1] + (d0y / l0) * len);
    const pn = stroke.get(n - 1).point, pn2 = stroke.get(n - 2).point;
    const dnx = pn[0] - pn2[0], dny = pn[1] - pn2[1];
    const ln = Math.hypot(dnx, dny);
    if (ln > 0) stroke.setPoint(n - 1, pn[0] + (dnx / ln) * len, pn[1] + (dny / ln) * len);
    stroke.updateLength();
  };
}

export const ContextFunctions = Object.freeze({
  get_time_stamp: () => __frs.cfTimeStamp(),
  get_canvas_width: () => __frs.cfWidth(),
  get_canvas_height: () => __frs.cfHeight(),
  get_border: () => __frs.cfBorder(),
  read_complete_view_map_pixel: (l, x, y) => __frs.cfReadComplete(l | 0, x >>> 0, y >>> 0),
  read_directional_view_map_pixel: (o, l, x, y) => __frs.cfReadDirectional(o | 0, l | 0, x >>> 0, y >>> 0),
});

export const Operators = Object.freeze({
  select(up1d) {
    return __frs.opSelect(up1d && typeof up1d.__native_up1d === "number" ? up1d : (h) => Boolean(toCallable(up1d, "call")(wrapI1D(h))));
  },
  chain(cit, up1d) {
    const stop = up1d && typeof up1d.__native_up1d === "number" ? up1d : (h) => Boolean(toCallable(up1d, "call")(wrapI1D(h)));
    return __frs.opChain(cit, stop);
  },
  bidirectional_chain(cit, up1d = null) {
    const stop = up1d == null ? null : (typeof up1d.__native_up1d === "number" ? up1d : (h) => Boolean(toCallable(up1d, "call")(wrapI1D(h))));
    return __frs.opBidirectionalChain(cit, stop);
  },
  sequential_split(p1, p2OrSampling = 0.0, sampling = 0.0) {
    if (typeof p2OrSampling === "number") {
      return __frs.opSeqSplit1((h) => Boolean(toCallable(p1, "call")(wrapI0D(h))), p2OrSampling);
    }
    return __frs.opSeqSplit2(
      (h) => Boolean(toCallable(p1, "call")(wrapI0D(h))),
      (h) => Boolean(toCallable(p2OrSampling, "call")(wrapI0D(h))),
      sampling
    );
  },
  recursive_split(f0d, p0OrP1, p1OrSampling = 0.0, sampling = 0.0) {
    const f = (h) => Number(toCallable(f0d, "call")(wrapI0D(h)));
    if (typeof p1OrSampling === "number") {
      const p1 = p0OrP1 && typeof p0OrP1.__native_up1d === "number" ? p0OrP1 : (h) => Boolean(toCallable(p0OrP1, "call")(wrapI1D(h)));
      return __frs.opRecSplit(f, null, p1, p1OrSampling);
    }
    const p0 = (h) => Boolean(toCallable(p0OrP1, "call")(wrapI0D(h)));
    const p1 = p1OrSampling && typeof p1OrSampling.__native_up1d === "number" ? p1OrSampling : (h) => Boolean(toCallable(p1OrSampling, "call")(wrapI1D(h)));
    return __frs.opRecSplit(f, p0, p1, sampling);
  },
  sort(bp1d) {
    return __frs.opSort(bp1d && typeof bp1d.__native_bp1d === "number" ? bp1d : (ha, hb) => Boolean(toCallable(bp1d, "call")(wrapI1D(ha), wrapI1D(hb))));
  },
  create(up1d, shaders) {
    const pred = up1d && typeof up1d.__native_up1d === "number" ? up1d : (h) => Boolean(toCallable(up1d, "call")(wrapI1D(h)));
    const list = (shaders || []).map((s) =>
      s && typeof s.__native_shader === "number" ? s : (h) => { toCallable(s, "shade")(wrapStroke(h)); }
    );
    return __frs.opCreate(pred, list);
  },
  get_strokes_size: () => __frs.opStrokesSize(),
  get_chains_size: () => __frs.opChainsSize(),
  get_view_edges_size: () => __frs.opViewEdgesSize(),
  reset: (rm = true) => __frs.opReset(Boolean(rm)),
});
"#;

    struct BuiltinLoader {
        module: CompiledModule,
    }

    impl ModuleLoader for BuiltinLoader {
        fn load(
            &self,
            _referrer: Option<&str>,
            specifier: &str,
        ) -> Result<Option<LoadedModule>, String> {
            match specifier {
                "freestyle"
                | "freestyle/types"
                | "freestyle/predicates"
                | "freestyle/shaders"
                | "freestyle/chainingiterators"
                | "freestyle/functions"
                | "freestyle/utils" => Ok(Some(LoadedModule::Compiled {
                    id: specifier.to_owned(),
                    module: self.module.clone(),
                    has_tla: false,
                })),
                _ => Ok(None),
            }
        }
    }

    fn modules_system() -> &'static Modules {
        static MODS: OnceLock<Modules> = OnceLock::new();
        MODS.get_or_init(|| {
            let compiled = Modules::precompile(FREESTYLE_JS, "freestyle", false)
                .expect("built-in freestyle JS module must compile");
            Modules::new(BuiltinLoader {
                module: compiled.module,
            })
        })
    }

    // --- Callback trampolines executing JS Val functions synchronously via HostCtx::call ---

    struct JsCallState<'a> {
        ctx: *mut HostCtx<'a>,
        func: Val<'a>,
        error: Option<Val<'a>>,
    }

    struct JsChainState<'a> {
        ctx: *mut HostCtx<'a>,
        init_fn: Option<Val<'a>>,
        traverse_fn: Val<'a>,
        error: Option<Val<'a>>,
    }

    unsafe extern "C" fn js_chain_init_cb(raw_state: *mut c_void) -> i32 {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let st = unsafe { &mut *(raw_state as *mut JsChainState<'_>) };
            if st.error.is_some() {
                return -1;
            }
            if let Some(f) = st.init_fn {
                let ctx = unsafe { &mut *st.ctx };
                if let Err(e) = ctx.call(f, Val::undefined(), &[]) {
                    st.error = Some(e);
                    return -1;
                }
            }
            0
        }))
        .unwrap_or(-1)
    }

    unsafe extern "C" fn js_chain_traverse_cb(
        raw_state: *mut c_void,
        c_it: *mut c_void,
        adj_it: *mut c_void,
    ) -> *mut c_void {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let st = unsafe { &mut *(raw_state as *mut JsChainState<'_>) };
            if st.error.is_some() {
                return std::ptr::null_mut();
            }
            let cur = unsafe { ba_frs_chain_it_current_edge(c_it) };
            if cur.is_null() {
                return std::ptr::null_mut();
            }
            let mut cap = 64i32;
            let adj_ptrs = loop {
                let mut buf = vec![std::ptr::null_mut(); cap as usize];
                let n = unsafe {
                    ba_frs_adj_collect(adj_it, buf.as_mut_ptr(), std::ptr::null_mut(), cap)
                };
                if n < cap {
                    buf.truncate(n as usize);
                    break buf;
                }
                cap *= 2;
            };
            let cur_guard = ScopedHandle::new(HandleKind::Interface1D, cur);
            let adj_guards: Vec<ScopedHandle> = adj_ptrs
                .iter()
                .map(|&p| ScopedHandle::new(HandleKind::Interface1D, p))
                .collect();
            let ctx = unsafe { &mut *st.ctx };
            let vals: Vec<Val<'_>> = adj_guards.iter().map(|g| Val::num(g.id as f64)).collect();
            let adj_arr = ctx.array(&vals);
            match ctx.call(
                st.traverse_fn,
                Val::undefined(),
                &[Val::num(cur_guard.id as f64), adj_arr],
            ) {
                Ok(v) => {
                    let id = v.as_f64().unwrap_or(0.0) as u64;
                    if id == 0 {
                        std::ptr::null_mut()
                    } else {
                        LIVE_HANDLES
                            .with(|h| h.borrow().get(id, HandleKind::Interface1D))
                            .unwrap_or(std::ptr::null_mut())
                    }
                }
                Err(e) => {
                    st.error = Some(e);
                    std::ptr::null_mut()
                }
            }
        }))
        .unwrap_or(std::ptr::null_mut())
    }

    fn val_truthy(v: Val<'_>) -> bool {
        if let Some(b) = v.as_bool() {
            b
        } else if let Some(n) = v.as_f64() {
            n != 0.0 && !n.is_nan()
        } else {
            !v.is_undefined() && !v.is_null()
        }
    }

    struct OwnedRaw(*mut c_void, unsafe extern "C" fn(*mut c_void));
    impl Drop for OwnedRaw {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { (self.1)(self.0) };
            }
        }
    }

    unsafe extern "C" fn js_up1d_cb(raw_state: *mut c_void, i1d: *mut c_void) -> i32 {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let st = unsafe { &mut *(raw_state as *mut JsCallState<'_>) };
            if st.error.is_some() {
                return -1;
            }
            let guard = ScopedHandle::new(HandleKind::Interface1D, i1d);
            let ctx = unsafe { &mut *st.ctx };
            match ctx.call(st.func, Val::undefined(), &[Val::num(guard.id as f64)]) {
                Ok(v) => {
                    if val_truthy(v) {
                        1
                    } else {
                        0
                    }
                }
                Err(e) => {
                    st.error = Some(e);
                    -1
                }
            }
        }))
        .unwrap_or(-1)
    }

    unsafe extern "C" fn js_up0d_cb(raw_state: *mut c_void, it0d: *mut c_void) -> i32 {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let st = unsafe { &mut *(raw_state as *mut JsCallState<'_>) };
            if st.error.is_some() {
                return -1;
            }
            let guard = ScopedHandle::new(HandleKind::Interface0D, it0d);
            let ctx = unsafe { &mut *st.ctx };
            match ctx.call(st.func, Val::undefined(), &[Val::num(guard.id as f64)]) {
                Ok(v) => {
                    if val_truthy(v) {
                        1
                    } else {
                        0
                    }
                }
                Err(e) => {
                    st.error = Some(e);
                    -1
                }
            }
        }))
        .unwrap_or(-1)
    }

    unsafe extern "C" fn js_uf0d_cb(
        raw_state: *mut c_void,
        it0d: *mut c_void,
        out: *mut f64,
    ) -> i32 {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let st = unsafe { &mut *(raw_state as *mut JsCallState<'_>) };
            if st.error.is_some() {
                return -1;
            }
            let guard = ScopedHandle::new(HandleKind::Interface0D, it0d);
            let ctx = unsafe { &mut *st.ctx };
            match ctx.call(st.func, Val::undefined(), &[Val::num(guard.id as f64)]) {
                Ok(v) => {
                    unsafe { *out = v.as_f64().unwrap_or(0.0) };
                    0
                }
                Err(e) => {
                    st.error = Some(e);
                    -1
                }
            }
        }))
        .unwrap_or(-1)
    }

    unsafe extern "C" fn js_bp1d_cb(raw_state: *mut c_void, a: *mut c_void, b: *mut c_void) -> i32 {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let st = unsafe { &mut *(raw_state as *mut JsCallState<'_>) };
            if st.error.is_some() {
                return -1;
            }
            let ga = ScopedHandle::new(HandleKind::Interface1D, a);
            let gb = ScopedHandle::new(HandleKind::Interface1D, b);
            let ctx = unsafe { &mut *st.ctx };
            match ctx.call(
                st.func,
                Val::undefined(),
                &[Val::num(ga.id as f64), Val::num(gb.id as f64)],
            ) {
                Ok(v) => {
                    if val_truthy(v) {
                        1
                    } else {
                        0
                    }
                }
                Err(e) => {
                    st.error = Some(e);
                    -1
                }
            }
        }))
        .unwrap_or(-1)
    }

    unsafe extern "C" fn js_shader_cb(raw_state: *mut c_void, stroke: *mut c_void) -> i32 {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let st = unsafe { &mut *(raw_state as *mut JsCallState<'_>) };
            if st.error.is_some() {
                return -1;
            }
            let guard = ScopedHandle::new(HandleKind::Stroke, stroke);
            let ctx = unsafe { &mut *st.ctx };
            match ctx.call(st.func, Val::undefined(), &[Val::num(guard.id as f64)]) {
                Ok(_) => 0,
                Err(e) => {
                    st.error = Some(e);
                    -1
                }
            }
        }))
        .unwrap_or(-1)
    }

    fn build_up1d<'a>(
        ctx_ptr: *mut HostCtx<'a>,
        val: Val<'a>,
    ) -> Result<(OwnedRaw, Option<Box<JsCallState<'a>>>), Val<'a>> {
        let ctx = unsafe { &mut *ctx_ptr };
        if ctx.type_of(val) == "function" {
            let mut st = Box::new(JsCallState {
                ctx: ctx_ptr,
                func: val,
                error: None,
            });
            let p =
                unsafe { ba_frs_up1d_cb(js_up1d_cb, (&mut *st as *mut JsCallState<'a>).cast()) };
            return Ok((OwnedRaw(p, ba_frs_up1d_free), Some(st)));
        }
        let kind = ctx
            .get(val, "__native_up1d")?
            .as_f64()
            .ok_or_else(|| ctx.type_error("expected UnaryPredicate1D"))? as i32;
        let arg = ctx
            .get(val, "arg")
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as i32;
        let args_val = ctx.get(val, "args").ok();
        let mut d = [0.0f64; 4];
        let has_d = if let Some(av) = args_val {
            if ctx.is_array(av) {
                for (i, slot) in d.iter_mut().enumerate() {
                    *slot = ctx
                        .get_index(av, i as u32)
                        .ok()
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        let p = unsafe {
            ba_frs_up1d_native(kind, arg, if has_d { d.as_ptr() } else { std::ptr::null() })
        };
        Ok((OwnedRaw(p, ba_frs_up1d_free), None))
    }

    fn build_bp1d<'a>(
        ctx_ptr: *mut HostCtx<'a>,
        val: Val<'a>,
    ) -> Result<(OwnedRaw, Option<Box<JsCallState<'a>>>), Val<'a>> {
        let ctx = unsafe { &mut *ctx_ptr };
        if ctx.type_of(val) == "function" {
            let mut st = Box::new(JsCallState {
                ctx: ctx_ptr,
                func: val,
                error: None,
            });
            let p =
                unsafe { ba_frs_bp1d_cb(js_bp1d_cb, (&mut *st as *mut JsCallState<'a>).cast()) };
            return Ok((OwnedRaw(p, ba_frs_bp1d_free), Some(st)));
        }
        let kind = ctx
            .get(val, "__native_bp1d")?
            .as_f64()
            .ok_or_else(|| ctx.type_error("expected BinaryPredicate1D"))? as i32;
        Ok((
            OwnedRaw(unsafe { ba_frs_bp1d_native(kind) }, ba_frs_bp1d_free),
            None,
        ))
    }

    fn build_shader<'a>(
        ctx_ptr: *mut HostCtx<'a>,
        val: Val<'a>,
    ) -> Result<(OwnedRaw, Option<Box<JsCallState<'a>>>), Val<'a>> {
        let ctx = unsafe { &mut *ctx_ptr };
        if ctx.type_of(val) == "function" {
            let mut st = Box::new(JsCallState {
                ctx: ctx_ptr,
                func: val,
                error: None,
            });
            let p = unsafe {
                ba_frs_shader_cb(js_shader_cb, (&mut *st as *mut JsCallState<'a>).cast())
            };
            return Ok((OwnedRaw(p, ba_frs_shader_free), Some(st)));
        }
        let kind = ctx
            .get(val, "__native_shader")?
            .as_f64()
            .ok_or_else(|| ctx.type_error("expected StrokeShader"))? as i32;
        let mut f = [0.0f64; 8];
        if let Ok(fv) = ctx.get(val, "f")
            && ctx.is_array(fv)
        {
            for (i, slot) in f.iter_mut().enumerate() {
                *slot = ctx
                    .get_index(fv, i as u32)
                    .ok()
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
            }
        }
        let mut ia = [0i32; 4];
        if let Ok(iv) = ctx.get(val, "i")
            && ctx.is_array(iv)
        {
            for (i, slot) in ia.iter_mut().enumerate() {
                *slot = ctx
                    .get_index(iv, i as u32)
                    .ok()
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0) as i32;
            }
        }
        Ok((
            OwnedRaw(
                unsafe { ba_frs_shader_native(kind, f.as_ptr(), ia.as_ptr(), std::ptr::null()) },
                ba_frs_shader_free,
            ),
            None,
        ))
    }

    fn host_frs_object() -> HostValue {
        let mut entries: Vec<(String, HostValue)> = Vec::new();
        let mut add = |name: &str, f: HostFunction| {
            entries.push((name.to_owned(), HostValue::Function(f)));
        };

        // Operators (all use single ctx_ptr & RAII OwnedRaw guards)
        add(
            "opSelect",
            HostFunction::direct(|ctx, args: Args| {
                let ctx_ptr: *mut HostCtx<'_> = ctx;
                let (p, st) = build_up1d(ctx_ptr, args.get(0))?;
                let rc = unsafe { ba_frs_op_select(p.0) };
                drop(p);
                if let Some(st) = st
                    && let Some(err) = st.error
                {
                    return Err(err);
                }
                Ok(Val::num(f64::from(rc)))
            }),
        );

        let run_chain = |bidirectional: bool| {
            HostFunction::direct(move |ctx, args: Args| {
                let ctx_ptr: *mut HostCtx<'_> = ctx;
                let cit_val = args.get(0);
                let stop_val = args.get(1);
                let (kind_str, stay, unvis) = {
                    let c = unsafe { &mut *ctx_ptr };
                    let kind_val = c.get(cit_val, "__native_cit").unwrap_or(Val::undefined());
                    let ks = c.text(kind_val).map(|s| s.into_owned()).unwrap_or_default();
                    let stay = c
                        .get(cit_val, "stay")
                        .ok()
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    let unvis = c
                        .get(cit_val, "unvis")
                        .ok()
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    (ks, stay, unvis)
                };
                let mut custom_chain_st: Option<Box<JsChainState<'_>>> = None;
                let (cit_raw, up_keep, bp_keep) = if kind_str == "silhouette" {
                    let cit = OwnedRaw(
                        unsafe { ba_frs_chain_it_silhouette(if stay { 1 } else { 0 }) },
                        ba_frs_chain_it_free,
                    );
                    (cit, None, None)
                } else if kind_str == "predicate" {
                    let (upv, bpv) = {
                        let c = unsafe { &mut *ctx_ptr };
                        (c.get(cit_val, "upred")?, c.get(cit_val, "bpred")?)
                    };
                    let (up, up_st) = build_up1d(ctx_ptr, upv)?;
                    let (bp, bp_st) = build_bp1d(ctx_ptr, bpv)?;
                    let cit = OwnedRaw(
                        unsafe {
                            ba_frs_chain_it_predicate(
                                up.0,
                                bp.0,
                                if stay { 1 } else { 0 },
                                if unvis { 1 } else { 0 },
                            )
                        },
                        ba_frs_chain_it_free,
                    );
                    (cit, Some((up, up_st)), Some((bp, bp_st)))
                } else if kind_str == "custom" {
                    let (init_v, trav_v) = {
                        let c = unsafe { &mut *ctx_ptr };
                        let iv = c.get(cit_val, "init").unwrap_or(Val::undefined());
                        let init_fn = if c.type_of(iv) == "function" {
                            Some(iv)
                        } else {
                            None
                        };
                        let tv = c.get(cit_val, "traverse")?;
                        (init_fn, tv)
                    };
                    let mut st = Box::new(JsChainState {
                        ctx: ctx_ptr,
                        init_fn: init_v,
                        traverse_fn: trav_v,
                        error: None,
                    });
                    let cit = OwnedRaw(
                        unsafe {
                            ba_frs_chain_it_cb(
                                if stay { 1 } else { 0 },
                                if unvis { 1 } else { 0 },
                                Some(js_chain_init_cb),
                                js_chain_traverse_cb,
                                (&mut *st as *mut JsChainState<'_>).cast(),
                            )
                        },
                        ba_frs_chain_it_free,
                    );
                    custom_chain_st = Some(st);
                    (cit, None, None)
                } else {
                    let c = unsafe { &mut *ctx_ptr };
                    return Err(c.type_error("expected ChainSilhouetteIterator, ChainPredicateIterator, or CustomChainingIterator"));
                };
                let stop = if stop_val.is_null() || stop_val.is_undefined() {
                    None
                } else {
                    Some(build_up1d(ctx_ptr, stop_val)?)
                };
                let stop_ptr = stop.as_ref().map_or(std::ptr::null_mut(), |(r, _)| r.0);
                let rc = if bidirectional {
                    unsafe { ba_frs_op_bidirectional_chain(cit_raw.0, stop_ptr) }
                } else {
                    if stop_ptr.is_null() {
                        let c = unsafe { &mut *ctx_ptr };
                        return Err(c.type_error("Operators.chain requires a stopping predicate"));
                    }
                    unsafe { ba_frs_op_chain(cit_raw.0, stop_ptr) }
                };
                drop(cit_raw);
                if let Some(cs) = custom_chain_st
                    && let Some(e) = cs.error
                {
                    return Err(e);
                }
                for st in [
                    up_keep.and_then(|(_, s)| s),
                    bp_keep.and_then(|(_, s)| s),
                    stop.and_then(|(_, s)| s),
                ]
                .into_iter()
                .flatten()
                {
                    if let Some(e) = st.error {
                        return Err(e);
                    }
                }
                Ok(Val::num(f64::from(rc)))
            })
        };

        add("opBidirectionalChain", run_chain(true));
        add("opChain", run_chain(false));

        add(
            "opSeqSplit1",
            HostFunction::direct(|ctx, args: Args| {
                let ctx_ptr: *mut HostCtx<'_> = ctx;
                let mut st = Box::new(JsCallState {
                    ctx: ctx_ptr,
                    func: args.get(0),
                    error: None,
                });
                let sampling = args.get(1).as_f64().unwrap_or(0.0) as f32;
                let p = OwnedRaw(
                    unsafe {
                        ba_frs_up0d_cb(js_up0d_cb, (&mut *st as *mut JsCallState<'_>).cast())
                    },
                    ba_frs_up0d_free,
                );
                let rc = unsafe { ba_frs_op_sequential_split1(p.0, sampling) };
                drop(p);
                if let Some(e) = st.error {
                    return Err(e);
                }
                Ok(Val::num(f64::from(rc)))
            }),
        );

        add(
            "opSeqSplit2",
            HostFunction::direct(|ctx, args: Args| {
                let ctx_ptr: *mut HostCtx<'_> = ctx;
                let mut st1 = Box::new(JsCallState {
                    ctx: ctx_ptr,
                    func: args.get(0),
                    error: None,
                });
                let mut st2 = Box::new(JsCallState {
                    ctx: ctx_ptr,
                    func: args.get(1),
                    error: None,
                });
                let sampling = args.get(2).as_f64().unwrap_or(0.0) as f32;
                let p1 = OwnedRaw(
                    unsafe {
                        ba_frs_up0d_cb(js_up0d_cb, (&mut *st1 as *mut JsCallState<'_>).cast())
                    },
                    ba_frs_up0d_free,
                );
                let p2 = OwnedRaw(
                    unsafe {
                        ba_frs_up0d_cb(js_up0d_cb, (&mut *st2 as *mut JsCallState<'_>).cast())
                    },
                    ba_frs_up0d_free,
                );
                let rc = unsafe { ba_frs_op_sequential_split2(p1.0, p2.0, sampling) };
                drop(p2);
                drop(p1);
                if let Some(e) = st1.error.or(st2.error) {
                    return Err(e);
                }
                Ok(Val::num(f64::from(rc)))
            }),
        );

        add(
            "opRecSplit",
            HostFunction::direct(|ctx, args: Args| {
                let ctx_ptr: *mut HostCtx<'_> = ctx;
                let (p1, st1) = build_up1d(ctx_ptr, args.get(2))?;
                let mut stf = Box::new(JsCallState {
                    ctx: ctx_ptr,
                    func: args.get(0),
                    error: None,
                });
                let pf = OwnedRaw(
                    unsafe {
                        ba_frs_uf0d_cb(js_uf0d_cb, (&mut *stf as *mut JsCallState<'_>).cast())
                    },
                    ba_frs_uf0d_free,
                );
                let up0_val = args.get(1);
                let mut st0 = if up0_val.is_null() || up0_val.is_undefined() {
                    None
                } else {
                    Some(Box::new(JsCallState {
                        ctx: ctx_ptr,
                        func: up0_val,
                        error: None,
                    }))
                };
                let p0 = st0.as_mut().map(|b| {
                    OwnedRaw(
                        unsafe {
                            ba_frs_up0d_cb(js_up0d_cb, (&mut **b as *mut JsCallState<'_>).cast())
                        },
                        ba_frs_up0d_free,
                    )
                });
                let sampling = args.get(3).as_f64().unwrap_or(0.0) as f32;
                let p0_ptr = p0.as_ref().map_or(std::ptr::null_mut(), |r| r.0);
                let rc = unsafe { ba_frs_op_recursive_split(pf.0, p0_ptr, p1.0, sampling) };
                drop(p0);
                drop(pf);
                drop(p1);
                if let Some(e) = stf
                    .error
                    .or_else(|| st0.and_then(|s| s.error))
                    .or_else(|| st1.and_then(|s| s.error))
                {
                    return Err(e);
                }
                Ok(Val::num(f64::from(rc)))
            }),
        );

        add(
            "opSort",
            HostFunction::direct(|ctx, args: Args| {
                let ctx_ptr: *mut HostCtx<'_> = ctx;
                let (p, st) = build_bp1d(ctx_ptr, args.get(0))?;
                let rc = unsafe { ba_frs_op_sort(p.0) };
                drop(p);
                if let Some(s) = st
                    && let Some(e) = s.error
                {
                    return Err(e);
                }
                Ok(Val::num(f64::from(rc)))
            }),
        );

        add(
            "opCreate",
            HostFunction::direct(|ctx, args: Args| {
                let ctx_ptr: *mut HostCtx<'_> = ctx;
                let (up, up_st) = build_up1d(ctx_ptr, args.get(0))?;
                let arr = args.get(1);
                let len = unsafe { &*ctx_ptr }.array_len(arr).unwrap_or(0);
                let mut owned_shaders = Vec::with_capacity(len);
                let mut states = Vec::new();
                for i in 0..len {
                    let elem = unsafe { &mut *ctx_ptr }.get_index(arr, i as u32)?;
                    let (p, st) = build_shader(ctx_ptr, elem)?;
                    owned_shaders.push(p);
                    if let Some(s) = st {
                        states.push(s);
                    }
                }
                let raw_ptrs: Vec<*mut c_void> = owned_shaders.iter().map(|s| s.0).collect();
                let rc =
                    unsafe { ba_frs_op_create(up.0, raw_ptrs.as_ptr(), raw_ptrs.len() as i32) };
                drop(owned_shaders);
                drop(up);
                if let Some(s) = up_st
                    && let Some(e) = s.error
                {
                    return Err(e);
                }
                for s in states {
                    if let Some(e) = s.error {
                        return Err(e);
                    }
                }
                Ok(Val::num(f64::from(rc)))
            }),
        );

        add(
            "opStrokesSize",
            HostFunction::direct(|_, _| {
                Ok(Val::num(f64::from(unsafe { ba_frs_op_strokes_size() })))
            }),
        );
        add(
            "opChainsSize",
            HostFunction::direct(|_, _| {
                Ok(Val::num(f64::from(unsafe { ba_frs_op_chains_size() })))
            }),
        );
        add(
            "opViewEdgesSize",
            HostFunction::direct(|_, _| {
                Ok(Val::num(f64::from(unsafe { ba_frs_op_viewedges_size() })))
            }),
        );
        add(
            "opReset",
            HostFunction::direct(|_, args: Args| {
                unsafe {
                    ba_frs_op_reset(if args.get(0).as_bool().unwrap_or(true) {
                        1
                    } else {
                        0
                    })
                };
                Ok(Val::undefined())
            }),
        );

        // ContextFunctions
        add(
            "cfTimeStamp",
            HostFunction::direct(|_, _| Ok(Val::num(f64::from(unsafe { ba_frs_cf_time_stamp() })))),
        );
        add(
            "cfWidth",
            HostFunction::direct(|_, _| {
                Ok(Val::num(f64::from(unsafe { ba_frs_cf_canvas_width() })))
            }),
        );
        add(
            "cfHeight",
            HostFunction::direct(|_, _| {
                Ok(Val::num(f64::from(unsafe { ba_frs_cf_canvas_height() })))
            }),
        );
        add(
            "cfBorder",
            HostFunction::direct(|ctx, _| {
                let mut b = [0.0f64; 4];
                unsafe { ba_frs_cf_border(b.as_mut_ptr()) };
                Ok(ctx.array(&[
                    Val::num(b[0]),
                    Val::num(b[1]),
                    Val::num(b[2]),
                    Val::num(b[3]),
                ]))
            }),
        );
        add(
            "cfReadComplete",
            HostFunction::direct(|_, args: Args| {
                let l = args.get(0).as_f64().unwrap_or(0.0) as i32;
                let x = args.get(1).as_f64().unwrap_or(0.0) as u32;
                let y = args.get(2).as_f64().unwrap_or(0.0) as u32;
                Ok(Val::num(f64::from(unsafe {
                    ba_frs_cf_read_complete_vm(l, x, y)
                })))
            }),
        );
        add(
            "cfReadDirectional",
            HostFunction::direct(|_, args: Args| {
                let o = args.get(0).as_f64().unwrap_or(0.0) as i32;
                let l = args.get(1).as_f64().unwrap_or(0.0) as i32;
                let x = args.get(2).as_f64().unwrap_or(0.0) as u32;
                let y = args.get(3).as_f64().unwrap_or(0.0) as u32;
                Ok(Val::num(f64::from(unsafe {
                    ba_frs_cf_read_directional_vm(o, l, x, y)
                })))
            }),
        );

        // Native predicate direct eval (used by AndUP1D/OrUP1D/NotUP1D)
        add(
            "evalNativeUP1D",
            HostFunction::direct(|ctx, args: Args| {
                let kind = args.get(0).as_f64().unwrap_or(0.0) as i32;
                let arg = args.get(1).as_f64().unwrap_or(0.0) as i32;
                let av = args.get(2);
                let mut d = [0.0f64; 4];
                let has_d = if ctx.is_array(av) {
                    for (i, slot) in d.iter_mut().enumerate() {
                        *slot = ctx
                            .get_index(av, i as u32)
                            .ok()
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0);
                    }
                    true
                } else {
                    false
                };
                let i1d = lookup_handle(ctx, args.get(3), HandleKind::Interface1D)?;
                let p = unsafe {
                    ba_frs_up1d_native(kind, arg, if has_d { d.as_ptr() } else { std::ptr::null() })
                };
                let r = unsafe { ba_frs_up1d_eval(p, i1d) };
                unsafe { ba_frs_up1d_free(p) };
                Ok(Val::bool(r > 0))
            }),
        );
        add(
            "evalNativeBP1D",
            HostFunction::direct(|ctx, args: Args| {
                let kind = args.get(0).as_f64().unwrap_or(0.0) as i32;
                let a = lookup_handle(ctx, args.get(1), HandleKind::Interface1D)?;
                let b = lookup_handle(ctx, args.get(2), HandleKind::Interface1D)?;
                let p = unsafe { ba_frs_bp1d_native(kind) };
                let r = unsafe { ba_frs_bp1d_eval(p, a, b) };
                unsafe { ba_frs_bp1d_free(p) };
                Ok(Val::bool(r > 0))
            }),
        );

        // Interface1D / ViewEdge accessors
        add(
            "i1dLen",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Interface1D)?;
                let mut len = 0.0;
                unsafe {
                    ba_frs_i1d_info(
                        p,
                        &mut len,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    )
                };
                Ok(Val::num(len))
            }),
        );
        add(
            "i1dNature",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Interface1D)?;
                let mut nat = 0u32;
                unsafe {
                    ba_frs_i1d_info(
                        p,
                        std::ptr::null_mut(),
                        &mut nat,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    )
                };
                Ok(Val::num(f64::from(nat)))
            }),
        );
        add(
            "i1dId",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Interface1D)?;
                let (mut i1, mut i2) = (0u32, 0u32);
                unsafe {
                    ba_frs_i1d_info(
                        p,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        &mut i1,
                        &mut i2,
                        std::ptr::null_mut(),
                    )
                };
                Ok(ctx.array(&[Val::num(f64::from(i1)), Val::num(f64::from(i2))]))
            }),
        );
        add(
            "veQi",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Interface1D)?;
                let mut ve = BaFrsViewEdgePod::default();
                unsafe { ba_frs_ve_read(p, &mut ve) };
                Ok(Val::num(f64::from(ve.qi)))
            }),
        );
        add(
            "veTs",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Interface1D)?;
                let mut ve = BaFrsViewEdgePod::default();
                unsafe { ba_frs_ve_read(p, &mut ve) };
                Ok(Val::num(f64::from(ve.time_stamp)))
            }),
        );
        add(
            "veChainTs",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Interface1D)?;
                let mut ve = BaFrsViewEdgePod::default();
                unsafe { ba_frs_ve_read(p, &mut ve) };
                Ok(Val::num(f64::from(ve.chaining_time_stamp)))
            }),
        );
        add(
            "veShapeName",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Interface1D)?;
                let mut ve = BaFrsViewEdgePod::default();
                unsafe { ba_frs_ve_read(p, &mut ve) };
                let s = if ve.shape_name.is_null() {
                    ""
                } else {
                    unsafe { CStr::from_ptr(ve.shape_name) }
                        .to_str()
                        .unwrap_or("")
                };
                Ok(ctx.string(s))
            }),
        );
        add(
            "f1dEval",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Interface1D)?;
                let k = args.get(1).as_f64().unwrap_or(0.0) as i32;
                let i = args.get(2).as_f64().unwrap_or(0.0) as i32;
                Ok(Val::num(unsafe { ba_frs_f1d_eval(p, k, i) }))
            }),
        );

        // Interface0D accessors
        add(
            "i0dState",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Interface0D)?;
                let mut st = BaFrsI0DState::default();
                unsafe { ba_frs_it0d_state(p, &mut st) };
                let o = ctx.object();
                ctx.set(o, "is_begin", Val::bool(st.is_begin != 0))?;
                ctx.set(o, "is_end", Val::bool(st.is_end != 0))?;
                ctx.set(o, "at_last", Val::bool(st.at_last != 0))?;
                ctx.set(o, "t", Val::num(f64::from(st.t)))?;
                ctx.set(o, "u", Val::num(f64::from(st.u)))?;
                ctx.set(o, "nature", Val::num(f64::from(st.nature)))?;
                let p2 = ctx.array(&[Val::num(st.pt2d[0]), Val::num(st.pt2d[1])]);
                let p3 = ctx.array(&[
                    Val::num(st.pt3d[0]),
                    Val::num(st.pt3d[1]),
                    Val::num(st.pt3d[2]),
                ]);
                ctx.set(o, "pt2d", p2)?;
                ctx.set(o, "pt3d", p3)?;
                Ok(o)
            }),
        );
        add(
            "f0dEval",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Interface0D)?;
                let k = args.get(1).as_f64().unwrap_or(0.0) as i32;
                let param = args.get(2).as_f64().unwrap_or(0.0);
                Ok(Val::num(unsafe {
                    ba_frs_f0d_eval(p, k, param, std::ptr::null_mut())
                }))
            }),
        );

        // Stroke accessors & mutators
        add(
            "strokeLen",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Stroke)?;
                Ok(Val::num(f64::from(unsafe { ba_frs_stroke_len(p) })))
            }),
        );
        add(
            "strokeLength2D",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Stroke)?;
                Ok(Val::num(unsafe { ba_frs_stroke_length_2d(p) }))
            }),
        );
        add(
            "strokeGetVert",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Stroke)?;
                let idx = args.get(1).as_f64().unwrap_or(0.0) as i32;
                let mut v = BaFrsStrokeVertPod::default();
                if unsafe { ba_frs_stroke_get_vert(p, idx, &mut v) } == 0 {
                    return Ok(Val::undefined());
                }
                let o = ctx.object();
                let pt = ctx.array(&[Val::num(v.pt2d[0]), Val::num(v.pt2d[1])]);
                let pt3 = ctx.array(&[
                    Val::num(v.pt3d[0]),
                    Val::num(v.pt3d[1]),
                    Val::num(v.pt3d[2]),
                ]);
                let col = ctx.array(&[
                    Val::num(f64::from(v.color[0])),
                    Val::num(f64::from(v.color[1])),
                    Val::num(f64::from(v.color[2])),
                ]);
                let th = ctx.array(&[
                    Val::num(f64::from(v.thickness[0])),
                    Val::num(f64::from(v.thickness[1])),
                ]);
                ctx.set(o, "point", pt)?;
                ctx.set(o, "point_3d", pt3)?;
                ctx.set(o, "u", Val::num(f64::from(v.u)))?;
                ctx.set(
                    o,
                    "curvilinear_abscissa",
                    Val::num(f64::from(v.curv_abscissa)),
                )?;
                ctx.set(o, "stroke_length", Val::num(f64::from(v.stroke_len)))?;
                ctx.set(o, "nature", Val::num(f64::from(v.nature)))?;
                ctx.set(o, "color", col)?;
                ctx.set(o, "alpha", Val::num(f64::from(v.alpha)))?;
                ctx.set(o, "thickness", th)?;
                ctx.set(o, "visible", Val::bool(v.visible != 0))?;
                Ok(o)
            }),
        );
        add(
            "strokeSetPoint",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Stroke)?;
                let idx = args.get(1).as_f64().unwrap_or(0.0) as i32;
                let x = args.get(2).as_f64().unwrap_or(0.0);
                let y = args.get(3).as_f64().unwrap_or(0.0);
                unsafe { ba_frs_stroke_set_point(p, idx, x, y) };
                Ok(Val::undefined())
            }),
        );
        add(
            "strokeSetAttr",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Stroke)?;
                let idx = args.get(1).as_f64().unwrap_or(0.0) as i32;
                let opts = args.get(2);
                let mut col = [0.0f32; 3];
                let has_col = if let Ok(cv) = ctx.get(opts, "color") {
                    if ctx.is_array(cv) {
                        for (i, slot) in col.iter_mut().enumerate() {
                            *slot = ctx
                                .get_index(cv, i as u32)
                                .ok()
                                .and_then(|v| v.as_f64())
                                .unwrap_or(0.0) as f32;
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                let alpha = ctx
                    .get(opts, "alpha")
                    .ok()
                    .and_then(|v| v.as_f64())
                    .map(|n| n as f32)
                    .unwrap_or(-1e30);
                let mut th = [0.0f32; 2];
                let has_th = if let Ok(tv) = ctx.get(opts, "thickness") {
                    if ctx.is_array(tv) {
                        th[0] = ctx
                            .get_index(tv, 0)
                            .ok()
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0) as f32;
                        th[1] = ctx
                            .get_index(tv, 1)
                            .ok()
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0) as f32;
                        true
                    } else if let Some(s) = tv.as_f64() {
                        th[0] = (s * 0.5) as f32;
                        th[1] = (s * 0.5) as f32;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                let vis = ctx
                    .get(opts, "visible")
                    .ok()
                    .and_then(|v| v.as_bool())
                    .map(|b| if b { 1 } else { 0 })
                    .unwrap_or(-1);
                unsafe {
                    ba_frs_stroke_set_attr(
                        p,
                        idx,
                        if has_col {
                            col.as_ptr()
                        } else {
                            std::ptr::null()
                        },
                        alpha,
                        if has_th {
                            th.as_ptr()
                        } else {
                            std::ptr::null()
                        },
                        vis,
                    );
                }
                Ok(Val::undefined())
            }),
        );
        add(
            "strokeResampleN",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Stroke)?;
                let n = args.get(1).as_f64().unwrap_or(0.0) as i32;
                unsafe { ba_frs_stroke_resample_n(p, n) };
                Ok(Val::undefined())
            }),
        );
        add(
            "strokeResampleStep",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Stroke)?;
                let step = args.get(1).as_f64().unwrap_or(0.0) as f32;
                unsafe { ba_frs_stroke_resample_step(p, step) };
                Ok(Val::undefined())
            }),
        );
        add(
            "strokeUpdateLength",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Stroke)?;
                unsafe { ba_frs_stroke_update_length(p) };
                Ok(Val::undefined())
            }),
        );
        add(
            "strokeRemoveAt",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Stroke)?;
                let idx = args.get(1).as_f64().unwrap_or(0.0) as i32;
                unsafe { ba_frs_stroke_remove_at(p, idx) };
                Ok(Val::undefined())
            }),
        );
        add(
            "strokeVertOrient2D",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Stroke)?;
                let idx = args.get(1).as_f64().unwrap_or(0.0) as i32;
                let mut d = [0.0f64; 2];
                unsafe { ba_frs_stroke_vert_orient2d(p, idx, d.as_mut_ptr()) };
                Ok(ctx.array(&[Val::num(d[0]), Val::num(d[1])]))
            }),
        );
        add(
            "strokeVertNormal2D",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Stroke)?;
                let idx = args.get(1).as_f64().unwrap_or(0.0) as i32;
                let mut d = [0.0f64; 2];
                unsafe { ba_frs_stroke_vert_normal2d(p, idx, d.as_mut_ptr()) };
                Ok(ctx.array(&[Val::num(d[0]), Val::num(d[1])]))
            }),
        );
        add(
            "strokeVertF0D",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Stroke)?;
                let idx = args.get(1).as_f64().unwrap_or(0.0) as i32;
                let kind = args.get(2).as_f64().unwrap_or(0.0) as i32;
                let param = args.get(3).as_f64().unwrap_or(0.0);
                Ok(Val::num(unsafe {
                    ba_frs_stroke_vert_f0d(p, idx, kind, param)
                }))
            }),
        );
        add(
            "strokeVertMaterial",
            HostFunction::direct(|ctx, args: Args| {
                let p = lookup_handle(ctx, args.get(0), HandleKind::Stroke)?;
                let idx = args.get(1).as_f64().unwrap_or(0.0) as i32;
                let side = args.get(2).as_f64().unwrap_or(0.0) as i32;
                let mut v = BaFrsStrokeVertPod::default();
                if unsafe { ba_frs_stroke_get_vert(p, idx, &mut v) } == 0 || v.fedge.is_null() {
                    return Ok(Val::null());
                }
                let mut m = BaFrsMaterialPod::default();
                if unsafe { ba_frs_fedge_material(v.fedge, side, &mut m) } == 0 {
                    return Ok(Val::null());
                }
                let o = ctx.object();
                let diff = ctx.array(&[
                    Val::num(f64::from(m.diffuse[0])),
                    Val::num(f64::from(m.diffuse[1])),
                    Val::num(f64::from(m.diffuse[2])),
                    Val::num(f64::from(m.diffuse[3])),
                ]);
                let spec = ctx.array(&[
                    Val::num(f64::from(m.specular[0])),
                    Val::num(f64::from(m.specular[1])),
                    Val::num(f64::from(m.specular[2])),
                    Val::num(f64::from(m.specular[3])),
                ]);
                let line = ctx.array(&[
                    Val::num(f64::from(m.line[0])),
                    Val::num(f64::from(m.line[1])),
                    Val::num(f64::from(m.line[2])),
                    Val::num(f64::from(m.line[3])),
                ]);
                ctx.set(o, "diffuse", diff)?;
                ctx.set(o, "specular", spec)?;
                ctx.set(o, "line", line)?;
                ctx.set(o, "shininess", Val::num(f64::from(m.shininess)))?;
                ctx.set(o, "priority", Val::num(f64::from(m.priority)))?;
                Ok(o)
            }),
        );

        HostValue::object(entries)
    }

    pub fn run_script_module(
        _scene: *const c_void,
        _vl_name: &str,
        name: &str,
        source: &str,
        filepath: &str,
    ) -> i32 {
        clear_error();
        if looks_like_python(source, name, filepath) {
            set_error(format!(
                "Freestyle style module '{name}' appears to be Python; Baku runs Freestyle without CPython. Port custom style modules to Psychoscript (JavaScript) using `import {{ Operators, ... }} from \"freestyle\"`."
            ));
            return 1;
        }
        let mods = modules_system();
        let limits = Limits {
            max_heap_bytes: Some(256 << 20),
            max_objects: Some(500_000),
            timeout_ms: Some(30_000),
            ..Limits::default()
        };
        let frs = host_frs_object();
        let runtime = Runtime::make()
            .globals(move |_| [("__frs", frs.clone())])
            .extension(mods.clone())
            .limits(limits)
            .offload(false);
        let prepared = match mods.prepare_entry_with(&runtime, source, name, false) {
            Ok(p) => p,
            Err(e) => {
                set_error(format!(
                    "Freestyle style module '{name}' failed to parse as Psychoscript (JavaScript): {e}"
                ));
                return 1;
            }
        };
        match runtime
            .program(prepared.code(), &prepared.program_options())
            .run()
        {
            Ok(outcome) => match outcome.result {
                Ok(_) => 0,
                Err(err) => {
                    set_error(format!("Freestyle style module '{name}' failed: {err:?}"));
                    1
                }
            },
            Err(interrupted) => {
                set_error(format!(
                    "Freestyle style module '{name}' interrupted: {interrupted:?}"
                ));
                1
            }
        }
    }
    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn builtin_freestyle_js_compiles() {
            let compiled = Modules::precompile(FREESTYLE_JS, "freestyle", false);
            assert!(
                compiled.is_ok(),
                "FREESTYLE_JS compile failed: {:?}",
                compiled.err()
            );
        }

        #[test]
        fn python_detector_flags_py_and_allows_js() {
            assert!(looks_like_python(
                "from freestyle.types import Operators\n",
                "mod",
                ""
            ));
            assert!(looks_like_python("print(1)\n", "cartoon.py", ""));
            assert!(!looks_like_python(
                "import { Operators } from 'freestyle';\nOperators.select(() => true);\n",
                "cartoon.js",
                ""
            ));
        }
    }
}

#[cfg(feature = "script")]
pub use inner::{clear_error, last_error, run_script_module, set_error};

#[cfg(not(feature = "script"))]
pub fn clear_error() {}

#[cfg(not(feature = "script"))]
pub fn last_error() -> Option<String> {
    None
}

#[cfg(not(feature = "script"))]
pub fn set_error(msg: String) {
    eprintln!("Freestyle script error: {msg}");
}

#[cfg(not(feature = "script"))]
pub fn run_script_module(
    _scene: *const libc::c_void,
    _vl_name: &str,
    name: &str,
    _source: &str,
    _filepath: &str,
) -> i32 {
    eprintln!(
        "Freestyle style module '{name}': Psychoscript support is disabled (built without `script` feature)"
    );
    1
}
