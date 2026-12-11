/*
 * mathutils: standalone pure-JS Vector, Matrix, Euler, Quaternion and Color for bpy-style
 * scripts. float32 storage, column-major matrices, Blender's formulas. Every type works
 * with or without new: Vector([1,2,3]) and new Vector(1,2,3) are the same call.
 */
const __f32 = Math.fround;
const __ORDERS = { XYZ: [0, 1, 2, 0], XZY: [0, 2, 1, 1], YXZ: [1, 0, 2, 1], YZX: [1, 2, 0, 0], ZXY: [2, 0, 1, 0], ZYX: [2, 1, 0, 1] };
const __AXES = { X: 0, Y: 1, Z: 2 };
function __ord(o) { if (o === undefined || o === null) return __ORDERS.XYZ; const r = __ORDERS[String(o).toUpperCase()]; if (r === undefined) throw new TypeError("mathutils: unknown euler order '" + o + "'"); return r; }
function __seq(v) { if (v === null || v === undefined) return null; if (v.c !== undefined) return v.c; if (v.q !== undefined) return v.q; if (v.v !== undefined && typeof v.v !== "number") return v.v; if (typeof v.toArray === "function" && !ArrayBuffer.isView(v)) return v.toArray(); return v; }
function __arr(n) { return new Float32Array(n); }
function __copyOf(f) { const c = __arr(f.length); c.set(f); return c; }
function __toArray(f) { const a = []; for (let i = 0; i < f.length; i++) a.push(f[i]); return a; }
function __callable(C) {
  const F = function (...a) { return new C(...a); };
  F.prototype = C.prototype;
  for (const k of Object.getOwnPropertyNames(C)) if (k !== "length" && k !== "name" && k !== "prototype") Object.defineProperty(F, k, Object.getOwnPropertyDescriptor(C, k));
  return F;
}
/* bpy's owned values (a Matrix property, a matrix's rows and translation) read their owner on every
   use and write each change back, as bpy's callbacks: read() gives the storage k, write(a) stores it. */
function __own(o, k, read, write) { Object.defineProperty(o, k, { get: read }); Object.defineProperty(o, "__wb", { value: write }); return o; }
function __set(o, k, i, n) { const a = o[k]; a[i] = n; if (o.__wb !== undefined) o.__wb(a); }
/* A Vector operand's components (a live RNA vector is one), else null; the type name bpy's errors give. */
function __vecv(o) { return o instanceof __Vector ? o.v : o !== null && typeof o === "object" && o.__mu === "Vector" ? o.toArray() : null; }
/* m @ v (column_vector_multiplication) for v's components d: the column count, or a 3D point for a 4x4. */
function __mulv(m, d) {
  const n = m.n, a = m.m, k = d.length;
  if (n === 4 && k === 3) { const x = d[0], y = d[1], z = d[2]; return new __Vector([a[0] * x + a[4] * y + a[8] * z + a[12], a[1] * x + a[5] * y + a[9] * z + a[13], a[2] * x + a[6] * y + a[10] * z + a[14]]); }
  if (k !== n) throw new Error("matrix * vector: len(matrix.col) and len(vector) must be the same, except for 4x4 matrix * 3D vector.");
  const out = __arr(n); for (let row = 0; row < n; row++) { let s = 0; for (let c = 0; c < n; c++) s += a[n * c + row] * d[c]; out[row] = s; }
  return new __Vector(out);
}
function __quatv(o) { return o instanceof __Quaternion ? o.q : o !== null && typeof o === "object" && o.__mu === "Quaternion" ? o.toArray() : null; }
function __vecop(a, o, op, sign) {
  const b = __vecv(o); if (b === null) throw new TypeError("Vector " + op + ": (Vector " + sign + " " + __tname(o) + ") invalid type for this operation");
  if (b.length !== a.length) throw new TypeError("Vector " + op + ": vectors must have the same dimensions for this operation");
  return b;
}
function __tname(o) { return o === null ? "null" : Array.isArray(o) ? "Array" : typeof o === "object" ? o.__mu || "Object" : typeof o; }
/* No operator overloading: a mathutils value is its repr as a string ("pos " + v) and never a number. */
function __prim(hint) { if (hint === "number") throw new TypeError(this.__mu + " is not a number: use .add(), .sub(), .mul() or .matmul()"); return this.toString(); }
function __rgb_to_hsv(r, g, b) { const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn; let h = 0; if (d !== 0) { if (mx === r) h = ((g - b) / d) % 6; else if (mx === g) h = (b - r) / d + 2; else h = (r - g) / d + 4; h /= 6; if (h < 0) h += 1; } return [h, mx === 0 ? 0 : d / mx, mx]; }
function __hsv_to_rgb(h, s, v) { const i = Math.floor(h * 6), f = h * 6 - i, p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s); switch (i % 6) { case 0: return [v, t, p]; case 1: return [q, v, p]; case 2: return [p, v, t]; case 3: return [p, q, v]; case 4: return [t, p, v]; default: return [v, p, q]; } }

class __Vector {
  constructor(a, b, c, d) {
    if (typeof a === "number" && arguments.length === 1) throw new TypeError("Vector expects an array or numbers, got " + a + "; pass a sequence, e.g. Vector([1, 2, 3])");
    let s = a, n = a === undefined || a === null ? 3 : typeof a === "number" ? (s = [a, b, c, d], arguments.length) : a.v !== undefined && typeof a.v.length === "number" ? a.v.length : typeof a.toArray === "function" && !ArrayBuffer.isView(a) ? a.toArray().length : typeof a.length === "number" ? a.length : 0;
    if (n === 0 && s !== undefined && s !== null) while (n < 4 && typeof s[n] === "number") n++;
    this.v = __arr(n);
    if (s !== undefined && s !== null) { if (typeof s === "number") this.v[0] = s; else if (s.v !== undefined && typeof s.v.length === "number") this.v.set(s.v); else if (typeof s.toArray === "function" && s.c === undefined && s.q === undefined && !ArrayBuffer.isView(s)) this.v.set(s.toArray()); else if (typeof s.set === "function") this.v.set(s); else for (let i = 0; i < n; i++) this.v[i] = s[i]; }
  }
  get length() { const v = this.v; let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i]; return __f32(Math.sqrt(s)); }
  get length_squared() { const v = this.v; let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i]; return __f32(s); }
  get magnitude() { return this.length; }
  get x() { return this.v[0]; } set x(n) { __set(this, "v", 0, n); } get y() { return this.v[1]; } set y(n) { __set(this, "v", 1, n); }
  get z() { return this.v[2]; } set z(n) { __set(this, "v", 2, n); } get w() { return this.v[3]; } set w(n) { __set(this, "v", 3, n); }
  toArray() { return __toArray(this.v); } to_tuple() { return this.toArray(); } toJSON() { return this.toArray(); } slice(a, b) { return this.toArray().slice(a, b); } map(f) { return this.toArray().map(f); } forEach(f) { this.toArray().forEach(f); }
  toString() { return "Vector((" + this.toArray().join(", ") + "))"; } copy() { return new __Vector(this.v); }
  /* bpy's Vector + and - (Vector_add, Vector_sub): Vectors of one size only; bpy's AttributeError is a TypeError here. */
  add(o) { const a = this.v, b = __vecop(a, o, "addition", "+"), r = __arr(a.length); for (let i = 0; i < a.length; i++) r[i] = a[i] + b[i]; return new __Vector(r); }
  sub(o) { const a = this.v, b = __vecop(a, o, "subtraction", "-"), r = __arr(a.length); for (let i = 0; i < a.length; i++) r[i] = a[i] - b[i]; return new __Vector(r); }
  /* bpy's Vector * (mathutils_Vector.cc Vector_mul): a number scales, a Vector multiplies component-wise. */
  mul(s) {
    const a = this.v, r = __arr(a.length);
    if (typeof s === "number") { for (let i = 0; i < a.length; i++) r[i] = a[i] * s; return new __Vector(r); }
    const b = __vecv(s); if (b === null) throw new TypeError("Element-wise multiplication: not supported between 'Vector' and '" + __tname(s) + "' types");
    if (b.length !== a.length) throw new Error("Vector multiplication: vectors must have the same dimensions for this operation");
    for (let i = 0; i < a.length; i++) r[i] = a[i] * b[i]; return new __Vector(r);
  }
  div(s) {
    if (typeof s !== "number") throw new TypeError("Vector division: Vector must be divided by a float");
    if (Math.fround(s) === 0) throw new Error("Vector division: divide by zero error");
    const a = this.v, r = __arr(a.length), f = 1 / Math.fround(s); for (let i = 0; i < a.length; i++) r[i] = a[i] * f; return new __Vector(r);
  }
  neg() { const a = this.v, r = __arr(a.length); for (let i = 0; i < a.length; i++) r[i] = -a[i]; return new __Vector(r); }
  dot(o) { const a = this.v, b = __seq(o); let d = 0; for (let i = 0; i < a.length; i++) d += a[i] * b[i]; return __f32(d); }
  cross(o) { const a = this.v, b = __seq(o); return new __Vector([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]); }
  normalized() {
    const a = this.v, r = __arr(a.length); let l;
    if (a.length === 3) l = Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); else { let d = 0; for (let i = 0; i < a.length; i++) d += a[i] * a[i]; l = Math.sqrt(d); }
    for (let i = 0; i < a.length; i++) r[i] = l === 0 ? a[i] : a[i] / l; return new __Vector(r);
  }
  normalize() { const n = this.normalized(), a = this.v; a.set(n.v); if (this.__wb !== undefined) this.__wb(a); return this; }
  lerp(o, t) { const a = this.v, b = __seq(o), r = __arr(a.length); for (let i = 0; i < a.length; i++) r[i] = a[i] + t * (b[i] - a[i]); return new __Vector(r); }
  slerp(o, t) {
    const a = this.v, b = __seq(o), la = this.length, lb = Math.sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    if (la === 0 || lb === 0) return this.lerp(o, t);
    let d = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (la * lb); d = d > 1 ? 1 : d < -1 ? -1 : d;
    const th = Math.acos(d), r = __arr(a.length);
    if (th < 1e-6) { for (let i = 0; i < a.length; i++) r[i] = a[i] + t * (b[i] - a[i]); return new __Vector(r); }
    const sn = Math.sin(th), w1 = Math.sin((1 - t) * th) / sn, w2 = Math.sin(t * th) / sn;
    for (let i = 0; i < a.length; i++) r[i] = a[i] * w1 + b[i] * w2; return new __Vector(r);
  }
  angle(o, fallback) {
    const la = this.length, lb = new __Vector(__seq(o)).length; if (la === 0 || lb === 0) return fallback === undefined ? 0 : fallback;
    let d = this.dot(o) / (la * lb); d = d > 1 ? 1 : d < -1 ? -1 : d; return Math.acos(d);
  }
  project(o) { const b = new __Vector(__seq(o)); return b.mul(this.dot(b) / b.length_squared); }
  reflect(o) { const n = new __Vector(__seq(o)).normalized(), d = 2 * this.dot(n), r = __arr(this.v.length); for (let i = 0; i < r.length; i++) r[i] = this.v[i] - d * n.v[i]; return new __Vector(r); }
  rotation_difference(o) {
    const a = this.normalized(), b = new __Vector(__seq(o)).normalized(); let d = a.dot(b); d = d > 1 ? 1 : d < -1 ? -1 : d;
    if (d > 0.999999) return new __Quaternion(); if (d < -0.999999) { const axis = Math.abs(a.x) < 0.9 ? new __Vector([1, 0, 0]).cross(a) : new __Vector([0, 1, 0]).cross(a); return new __Quaternion(axis, Math.PI); }
    return new __Quaternion(a.cross(b), Math.acos(d));
  }
  to_track_quat(track, up) {
    track = track === undefined ? "Z" : String(track); up = up === undefined ? "Y" : String(up);
    const t = __AXES[track.replace("-", "").toUpperCase()], u = __AXES[up.replace("-", "").toUpperCase()];
    if (t === undefined || u === undefined || t === u) throw new TypeError("mathutils: to_track_quat(): bad track or up axis");
    const v = this.normalized().v, f = [v[0], v[1], v[2]], sg = track[0] === "-" ? -1 : 1; for (let i = 0; i < 3; i++) f[i] *= sg;
    let h = [0, 0, 1]; if (Math.abs(f[2]) > 0.9999) { h = [0, 1, 0]; }
    const d = f[0] * h[0] + f[1] * h[1] + f[2] * h[2], uv = [h[0] - f[0] * d, h[1] - f[1] * d, h[2] - f[2] * d];
    const ul = Math.sqrt(uv[0] * uv[0] + uv[1] * uv[1] + uv[2] * uv[2]); for (let i = 0; i < 3; i++) uv[i] /= ul;
    const w = 3 - t - u, cr = [f[1] * uv[2] - f[2] * uv[1], f[2] * uv[0] - f[0] * uv[2], f[0] * uv[1] - f[1] * uv[0]];
    const sgn = u === (t + 1) % 3 ? 1 : -1, m = __arr(9);
    for (let r = 0; r < 3; r++) { m[3 * t + r] = f[r]; m[3 * u + r] = uv[r]; m[3 * w + r] = cr[r] * sgn; }
    return new __Quaternion(__quat_from_m3(m));
  }
  [Symbol.iterator]() { return this.v[Symbol.iterator](); }
}

class __Matrix {
  constructor(a) {
    if (a === undefined || a === null) { this.n = 4; this.m = __Matrix.identity(4).m; return; }
    if (a instanceof __Matrix) { this.n = a.n; this.m = __copyOf(a.m); return; }
    if (typeof a === "number") { this.n = a | 0; this.m = __Matrix.identity(this.n).m; return; }
    if (typeof a.length === "number" && typeof a[0] === "number") {
      const k = a.length, n = k === 16 ? 4 : Math.round(Math.sqrt(k));
      if (n * n !== k) throw new TypeError("mathutils: Matrix(): a flat array needs 4, 9 or 16 numbers");
      this.n = n; this.m = __arr(k); for (let i = 0; i < k; i++) this.m[i] = a[i]; return;
    }
    if (typeof a.length === "number") { const n = a.length; this.n = n; this.m = __arr(n * n); for (let r = 0; r < n; r++) { const row = a[r]; for (let c = 0; c < n; c++) this.m[n * c + r] = row[c]; } return; }
    throw new TypeError("mathutils: Matrix(): expected rows or a flat column-major array");
  }
  static of(m, n) { const o = Object.create(__Matrix.prototype); o.m = m; o.n = n; return o; }
  /* A Matrix property's value (bpy's owned Matrix): read() is its column-major floats, write(a) stores them. */
  static __owned(read, write) { const o = Object.create(__Matrix.prototype); o.n = Math.round(Math.sqrt(read().length)); return __own(o, "m", read, write); }
  static identity(n) { n = n === undefined ? 4 : n | 0; const m = __arr(n * n); for (let i = 0; i < n; i++) m[n * i + i] = 1; return __Matrix.of(m, n); }
  static Identity(n) { return __Matrix.identity(n); }
  get length() { return this.n; }
  [Symbol.iterator]() { const rows = []; for (let r = 0; r < this.n; r++) rows.push(this[r]); return rows[Symbol.iterator](); }
  row(r) { const n = this.n, m = this.m, out = __arr(n); for (let c = 0; c < n; c++) out[c] = m[n * c + r]; return new __Vector(out); }
  col(c) { const n = this.n, m = this.m, out = __arr(n); for (let r = 0; r < n; r++) out[r] = m[n * c + r]; return new __Vector(out); }
  toArray() { const rows = []; for (let r = 0; r < this.n; r++) rows.push(this.row(r).toArray()); return rows; }
  to_tuple() { return this.toArray(); } toJSON() { return this.toArray(); }
  toString() { return "Matrix(" + JSON.stringify(this.toArray()) + ")"; } copy() { return __Matrix.of(__copyOf(this.m), this.n); }
  /* The matrix's own translation, as bpy's: m.translation.x = 1 writes the matrix (and its owner). */
  get translation() { if (this.n < 4) return new __Vector([0, 0, 0]); const self = this; return __own(Object.create(__Vector.prototype), "v", () => { const m = self.m; return Float32Array.of(m[12], m[13], m[14]); }, (a) => { self.translation = a; }); }
  to_translation() { return this.translation.copy(); }
  get median_scale() { return Math.pow(Math.abs((this.n === 4 ? this.to_3x3() : this).determinant()), 1 / 3); }
  to_scale() { return this.decompose()[2]; }
  set translation(v) { if (this.n < 4) throw new Error("mathutils: Matrix.translation needs a 4x4 matrix"); const t = __seq(v), m = this.m; m[12] = t[0]; m[13] = t[1]; m[14] = t[2]; if (this.__wb !== undefined) this.__wb(m); }
  /* bpy's Matrix.normalize (normalize_m3, normalize_m4), in place, returning nothing: unit axes in float32; a 4x4's translation stays. */
  normalize() {
    const n = this.n; if (n !== 3 && n !== 4) throw new Error("Matrix.normalize(): can only use a 3x3 or 4x4 matrix");
    const r = this.m;
    for (let c = 0; c < 3; c++) {
      const o = n * c; let d = __f32(__f32(__f32(r[o] * r[o]) + __f32(r[o + 1] * r[o + 1])) + __f32(r[o + 2] * r[o + 2]));
      if (d > 1.0e-35) { d = __f32(Math.sqrt(d)); const f = __f32(1 / d); for (let i = 0; i < 3; i++) r[o + i] = r[o + i] * f; } else { d = 0; for (let i = 0; i < 3; i++) r[o + i] = 0; }
      if (n === 4 && d !== 0) r[o + 3] = r[o + 3] / d;
    }
    if (this.__wb !== undefined) this.__wb(r);
  }
  /* bpy's Matrix.normalized: normalize on a copy. */
  normalized() { const r = this.copy(); r.normalize(); return r; }
  transposed() { const n = this.n, a = this.m, r = __arr(n * n); for (let c = 0; c < n; c++) for (let row = 0; row < n; row++) r[n * row + c] = a[n * c + row]; return __Matrix.of(r, n); }
  determinant() {
    const n = this.n, m = this.m, a = new Float64Array(n * n);
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) a[r * n + c] = m[n * c + r];
    let det = 1;
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(a[r * n + c]) > Math.abs(a[p * n + c])) p = r;
      if (a[p * n + c] === 0) return 0;
      if (p !== c) { for (let k = 0; k < n; k++) { const t = a[p * n + k]; a[p * n + k] = a[c * n + k]; a[c * n + k] = t; } det = -det; }
      const v = a[c * n + c]; det *= v;
      for (let r = c + 1; r < n; r++) { const f = a[r * n + c] / v; for (let k = c + 1; k < n; k++) a[r * n + k] -= f * a[c * n + k]; }
    }
    return det;
  }
  /* bpy's m @ (Matrix_matmul): a Matrix, or a Vector of the column count (a 3D one for a 4x4, as a point). */
  matmul(o) {
    if (!(o instanceof __Matrix)) {
      const d = __vecv(o); if (d === null) throw new TypeError("Matrix multiplication: not supported between 'Matrix' and '" + __tname(o) + "' types");
      return __mulv(this, d);
    }
    const n = this.n, a = this.m, b = o.m, r = __arr(n * n);
    for (let c = 0; c < n; c++) for (let row = 0; row < n; row++) { let s = 0; for (let k = 0; k < n; k++) s += a[n * k + row] * b[n * c + k]; r[n * c + row] = s; }
    return __Matrix.of(r, n);
  }
  inverted() {
    const n = this.n, a = this.m, w = 2 * n, d = new Float64Array(n * n * 2);
    for (let r = 0; r < n; r++) { for (let c = 0; c < n; c++) d[r * w + c] = a[n * c + r]; for (let c = 0; c < n; c++) d[r * w + n + c] = r === c ? 1 : 0; }
    for (let col = 0; col < n; col++) {
      let piv = col; for (let r = col + 1; r < n; r++) if (Math.abs(d[r * w + col]) > Math.abs(d[piv * w + col])) piv = r;
      if (d[piv * w + col] === 0) throw new Error("mathutils: Matrix.inverted(): matrix does not have an inverse");
      if (piv !== col) for (let c = 0; c < w; c++) { const t = d[piv * w + c]; d[piv * w + c] = d[col * w + c]; d[col * w + c] = t; }
      const p = d[col * w + col]; for (let c = 0; c < w; c++) d[col * w + c] /= p;
      for (let r = 0; r < n; r++) { if (r === col) continue; const f = d[r * w + col]; if (f !== 0) for (let c = 0; c < w; c++) d[r * w + c] -= f * d[col * w + c]; }
    }
    const out = __arr(n * n); for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) out[n * c + r] = d[r * w + n + c];
    return __Matrix.of(out, n);
  }
  decomposed() { return this.decompose(); }
  decompose() {
    const n = this.n, m = this.m, rot = __arr(9), size = __arr(3);
    for (let c = 0; c < 3; c++) { const x = m[n * c], y = m[n * c + 1], z = m[n * c + 2], l = Math.sqrt(x * x + y * y + z * z); size[c] = l; rot[3 * c] = l === 0 ? x : x / l; rot[3 * c + 1] = l === 0 ? y : y / l; rot[3 * c + 2] = l === 0 ? z : z / l; }
    const det = rot[0] * (rot[4] * rot[8] - rot[7] * rot[5]) - rot[3] * (rot[1] * rot[8] - rot[7] * rot[2]) + rot[6] * (rot[1] * rot[5] - rot[4] * rot[2]);
    if (det < 0) { for (let i = 0; i < 9; i++) rot[i] = -rot[i]; for (let i = 0; i < 3; i++) size[i] = -size[i]; }
    return [new __Vector([n > 3 ? m[12] : 0, n > 3 ? m[13] : 0, n > 3 ? m[14] : 0]), new __Quaternion(__quat_from_m3(rot)), new __Vector(size)];
  }
  to_3x3() { if (this.n === 3) return this.copy(); const r = __arr(9), n = this.n; for (let c = 0; c < 3; c++) for (let row = 0; row < 3; row++) r[3 * c + row] = this.m[n * c + row]; return __Matrix.of(r, 3); }
  to_4x4() { if (this.n === 4) return this.copy(); const r = __Matrix.identity(4), n = this.n; for (let c = 0; c < n; c++) for (let row = 0; row < n; row++) r.m[4 * c + row] = this.m[n * c + row]; return r; }
  to_quaternion() { return new __Quaternion(__quat_from_m3_checked(__normalize_m3(this.n === 3 ? this.m : this.to_3x3().m))); }
  to_euler(order) {
    const m = __normalize_m3(this.n === 3 ? this.m : this.to_3x3().m), R = __ord(order), i = R[0], j = R[1], k = R[2], at = (a, b) => m[3 * a + b];
    const cy = Math.hypot(at(i, i), at(i, j)), e1 = [], e2 = [];
    if (cy > 16 * 1.1920929e-7) { e1[i] = Math.atan2(at(j, k), at(k, k)); e1[j] = Math.atan2(-at(i, k), cy); e1[k] = Math.atan2(at(i, j), at(i, i)); e2[i] = Math.atan2(-at(j, k), -at(k, k)); e2[j] = Math.atan2(-at(i, k), -cy); e2[k] = Math.atan2(-at(i, j), -at(i, i)); }
    else { e1[i] = Math.atan2(-at(k, j), at(j, j)); e1[j] = Math.atan2(-at(i, k), cy); e1[k] = 0; for (let x = 0; x < 3; x++) e2[x] = e1[x]; }
    if (R[3]) for (let x = 0; x < 3; x++) { e1[x] = -e1[x]; e2[x] = -e2[x]; }
    const d1 = Math.abs(e1[0]) + Math.abs(e1[1]) + Math.abs(e1[2]), d2 = Math.abs(e2[0]) + Math.abs(e2[1]) + Math.abs(e2[2]);
    return new __Euler(d1 > d2 ? e2 : e1, order);
  }
  toFlat() { return __toArray(this.m); }
  static Translation(v) { const m = __Matrix.identity(4).m, t = __seq(v); m[12] = t[0]; m[13] = t[1]; m[14] = t[2]; return __Matrix.of(m, 4); }
  static Diagonal(v) { const s = __seq(v), n = s.length, m = __arr(n * n); for (let i = 0; i < n; i++) m[n * i + i] = s[i]; return __Matrix.of(m, n); }
  static Rotation(angle, size, axis) {
    const n = size === undefined ? 4 : size | 0, m = __arr(n * n), c = Math.cos(angle), s = Math.sin(angle), t = 1 - c;
    for (let i = 0; i < n; i++) m[n * i + i] = 1; if (axis === undefined || axis === null) axis = "Z";
    if (typeof axis === "string") {
      const i = __AXES[axis.toUpperCase()]; if (i === undefined) throw new TypeError("mathutils: Matrix.Rotation(): bad axis '" + axis + "'");
      if (n === 2) { m[0] = c; m[1] = s; m[2] = -s; m[3] = c; return __Matrix.of(m, 2); }
      const j = (i + 1) % 3, k = (i + 2) % 3; m[n * j + j] = c; m[n * k + k] = c; m[n * k + j] = -s; m[n * j + k] = s; return __Matrix.of(m, n);
    }
    const d = __seq(axis), l = Math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), x = d[0] / l, y = d[1] / l, z = d[2] / l;
    m[0] = c + x * x * t; m[1] = y * x * t + z * s; m[2] = z * x * t - y * s; m[n] = x * y * t - z * s; m[n + 1] = c + y * y * t; m[n + 2] = z * y * t + x * s;
    m[2 * n] = x * z * t + y * s; m[2 * n + 1] = y * z * t - x * s; m[2 * n + 2] = c + z * z * t; return __Matrix.of(m, n);
  }
  static Scale(factor, size, axis) {
    const n = size === undefined ? 4 : size | 0, m = __arr(n * n); for (let i = 0; i < n; i++) m[n * i + i] = 1;
    if (axis === undefined || axis === null) {
      if (typeof factor === "number") { for (let i = 0; i < n; i++) m[n * i + i] = factor; }
      else { const s = __seq(factor); for (let i = 0; i < n && i < s.length; i++) m[n * i + i] = s[i]; }
    } else { const i = typeof axis === "string" ? __AXES[axis.toUpperCase()] : axis | 0; if (i === undefined) throw new TypeError("mathutils: Matrix.Scale(): bad axis '" + axis + "'"); m[n * i + i] = typeof factor === "number" ? factor : __seq(factor)[i]; }
    return __Matrix.of(m, n);
  }
  static LocRotScale(loc, rot, scale) {
    let r; if (rot === undefined || rot === null) { r = __arr(9); r[0] = r[4] = r[8] = 1; }
    else if (rot.q !== undefined) r = __quat_to_m3(rot.q); else if (rot.order !== undefined) r = __eul_to_m3(rot.v, __ord(rot.order)); else r = __copyOf(rot.n === 3 ? rot.m : rot.to_3x3().m);
    const m = __arr(16); for (let c = 0; c < 3; c++) for (let row = 0; row < 3; row++) m[4 * c + row] = r[3 * c + row]; m[15] = 1;
    if (scale !== undefined && scale !== null) { const s = typeof scale === "number" ? [scale, scale, scale] : __seq(scale); for (let c = 0; c < 3; c++) for (let row = 0; row < 3; row++) m[4 * c + row] *= s[c]; }
    if (loc !== undefined && loc !== null) { const l = __seq(loc); m[12] = l[0]; m[13] = l[1]; m[14] = l[2]; }
    return __Matrix.of(m, 4);
  }
}

class __Quaternion {
  constructor(s, angle) {
    this.q = __arr(4);
    if (angle !== undefined) { const v = __seq(s), l = Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), h = angle / 2, sn = Math.sin(h); this.q[0] = Math.cos(h); if (l !== 0) { this.q[1] = v[0] / l * sn; this.q[2] = v[1] / l * sn; this.q[3] = v[2] / l * sn; } }
    else if (s !== undefined && s !== null) { const t = s.q !== undefined ? s.q : s; for (let i = 0; i < 4; i++) this.q[i] = t[i]; }
    else this.q[0] = 1;
  }
  get length() { return 4; } get magnitude() { const q = this.q; return __f32(Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])); }
  get w() { return this.q[0]; } set w(n) { this.q[0] = n; } get x() { return this.q[1]; } set x(n) { this.q[1] = n; }
  get y() { return this.q[2]; } set y(n) { this.q[2] = n; } get z() { return this.q[3]; } set z(n) { this.q[3] = n; }
  toArray() { return [this.q[0], this.q[1], this.q[2], this.q[3]]; } to_tuple() { return this.toArray(); } slice(a, b) { return this.toArray().slice(a, b); } map(f) { return this.toArray().map(f); } forEach(f) { this.toArray().forEach(f); } [Symbol.iterator]() { return this.toArray()[Symbol.iterator](); }
  toJSON() { return this.toArray(); } toString() { return "Quaternion((" + this.toArray().join(", ") + "))"; } copy() { return new __Quaternion(this.q); }
  dot(o) { const a = this.q, b = __seq(o); return __f32(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]); }
  normalized() { const q = this.q, l = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), r = __arr(4); for (let i = 0; i < 4; i++) r[i] = l === 0 ? q[i] : q[i] / l; return new __Quaternion(r); }
  normalize() { const n = this.normalized(); this.q.set(n.q); return this; }
  conjugated() { const q = this.q; return new __Quaternion([q[0], -q[1], -q[2], -q[3]]); }
  inverted() { const q = this.q, l = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]; return new __Quaternion([q[0] / l, -q[1] / l, -q[2] / l, -q[3] / l]); }
  /* bpy's q * (Quaternion_mul): a number scales, a Quaternion multiplies component-wise. */
  mul(o) {
    const a = this.q, r = __arr(4);
    if (typeof o === "number") { for (let i = 0; i < 4; i++) r[i] = a[i] * o; return new __Quaternion(r); }
    const b = __quatv(o); if (b === null) throw new TypeError("Element-wise multiplication: not supported between 'Quaternion' and '" + __tname(o) + "' types");
    for (let i = 0; i < 4; i++) r[i] = a[i] * b[i]; return new __Quaternion(r);
  }
  /* bpy's q @ (Quaternion_matmul): the quaternion product, or a 3D Vector rotated. */
  matmul(o) {
    const a = this.q, b = __quatv(o);
    if (b !== null) return new __Quaternion([a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2], a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]]);
    const d = __vecv(o); if (d === null) throw new TypeError("Quaternion multiplication: not supported between 'Quaternion' and '" + __tname(o) + "' types");
    if (d.length !== 3) throw new Error("Vector multiplication: only 3D vector rotations (with quats) currently supported");
    const q = a, x = d[0], y = d[1], z = d[2];
    const tx = 2 * (q[2] * z - q[3] * y), ty = 2 * (q[3] * x - q[1] * z), tz = 2 * (q[1] * y - q[2] * x);
    return new __Vector([x + q[0] * tx + q[2] * tz - q[3] * ty, y + q[0] * ty + q[3] * tx - q[1] * tz, z + q[0] * tz + q[1] * ty - q[2] * tx]);
  }
  slerp(o, t) {
    const a = this.q, b = new __Quaternion(__seq(o)).q; let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3], sg = 1;
    if (d < 0) { d = -d; sg = -1; } if (d > 0.9995) { const r = __arr(4); for (let i = 0; i < 4; i++) r[i] = a[i] + t * (sg * b[i] - a[i]); return new __Quaternion(r).normalized(); }
    const th = Math.acos(d), sn = Math.sin(th), w1 = Math.sin((1 - t) * th) / sn, w2 = Math.sin(t * th) / sn, r = __arr(4);
    for (let i = 0; i < 4; i++) r[i] = a[i] * w1 + sg * b[i] * w2; return new __Quaternion(r);
  }
  to_matrix() { return __Matrix.of(__quat_to_m3(this.q), 3); }
  to_euler(order) { return __Matrix.of(__quat_to_m3(this.q), 3).to_euler(order); }
  to_axis_angle() { const q = this.normalized().q, w = q[0] > 1 ? 1 : q[0] < -1 ? -1 : q[0], angle = 2 * Math.acos(w), s = Math.sqrt(1 - w * w); return [new __Vector(s < 1e-8 ? [0, 0, 1] : [q[1] / s, q[2] / s, q[3] / s]), angle]; }
  static axis_angle(axis, angle) { return new __Quaternion(axis, angle); }
}

class __Euler {
  constructor(s, order) {
    if (typeof s === "string" && order === undefined) { order = s; s = undefined; }
    this.v = __arr(3); if (s !== undefined && s !== null) for (let i = 0; i < 3; i++) this.v[i] = s[i]; this.order = order || "XYZ";
  }
  get length() { return 3; } get x() { return this.v[0]; } set x(n) { this.v[0] = n; } get y() { return this.v[1]; } set y(n) { this.v[1] = n; } get z() { return this.v[2]; } set z(n) { this.v[2] = n; }
  toArray() { return [this.v[0], this.v[1], this.v[2]]; } to_tuple() { return this.toArray(); } slice(a, b) { return this.toArray().slice(a, b); } map(f) { return this.toArray().map(f); } forEach(f) { this.toArray().forEach(f); } [Symbol.iterator]() { return this.toArray()[Symbol.iterator](); }
  toJSON() { return this.toArray(); } toString() { return "Euler((" + this.toArray().join(", ") + "), '" + this.order + "')"; } copy() { return new __Euler(this.v, this.order); }
  to_matrix() { return __Matrix.of(__eul_to_m3(this.v, __ord(this.order)), 3); } to_quaternion() { return new __Quaternion(__eul_to_quat(this.v, __ord(this.order))); }
  /* bpy's Euler.rotate: other @ self; rotate_axis: self @ the axis rotation (local), as rotate_eulO. */
  rotate(other) { const q = other && other.to_quaternion ? other.to_quaternion() : new __Quaternion(__seq(other)), e = q.matmul(this.to_quaternion()).to_euler(this.order); this.v.set(e.v); return this; }
  rotate_axis(axis, angle) { let a = axis; if (typeof a === "string") { const i = __AXES[a.toUpperCase()]; if (i === undefined) throw new TypeError("mathutils: Euler.rotate_axis(): bad axis '" + a + "'"); a = [0, 0, 0]; a[i] = 1; } const e = this.to_quaternion().matmul(new __Quaternion(a, angle)).to_euler(this.order); this.v.set(e.v); return this; }
}

class __Color {
  constructor(s) { this.c = __arr(3); if (s !== undefined && s !== null) { if (typeof s === "number") this.c[0] = s; else for (let i = 0; i < 3; i++) this.c[i] = s[i]; } }
  get length() { return 3; } get r() { return this.c[0]; } set r(n) { this.c[0] = n; } get g() { return this.c[1]; } set g(n) { this.c[1] = n; } get b() { return this.c[2]; } set b(n) { this.c[2] = n; }
  get h() { return __rgb_to_hsv(this.c[0], this.c[1], this.c[2])[0]; } get s() { return __rgb_to_hsv(this.c[0], this.c[1], this.c[2])[1]; } get v() { return __rgb_to_hsv(this.c[0], this.c[1], this.c[2])[2]; }
  set h(x) { const q = __rgb_to_hsv(this.c[0], this.c[1], this.c[2]); this.c.set(__hsv_to_rgb(x, q[1], q[2])); }
  set s(x) { const q = __rgb_to_hsv(this.c[0], this.c[1], this.c[2]); this.c.set(__hsv_to_rgb(q[0], x, q[2])); }
  set v(x) { const q = __rgb_to_hsv(this.c[0], this.c[1], this.c[2]); this.c.set(__hsv_to_rgb(q[0], q[1], x)); }
  toArray() { return [this.c[0], this.c[1], this.c[2]]; } to_tuple() { return this.toArray(); } toJSON() { return this.toArray(); } slice(a, b) { return this.toArray().slice(a, b); } map(f) { return this.toArray().map(f); } forEach(f) { this.toArray().forEach(f); } [Symbol.iterator]() { return this.toArray()[Symbol.iterator](); }
  toString() { return "Color((" + this.toArray().join(", ") + "))"; } copy() { return new __Color(this.c); }
  from_srgb_to_scene_linear() { const f = (c) => __f32(c < 0.04045 ? c * (1 / 12.92) : Math.pow((c + 0.055) / 1.055, 2.4)); return new __Color([f(this.c[0]), f(this.c[1]), f(this.c[2])]); }
}

/* Blender's generators: math_rotation_c.cc / math_matrix_c.cc. */
const __SQRT2 = Math.SQRT2;
function __quat_to_m3(q) {
  const q0 = __SQRT2 * q[0], q1 = __SQRT2 * q[1], q2 = __SQRT2 * q[2], q3 = __SQRT2 * q[3], qda = q0 * q1, qdb = q0 * q2, qdc = q0 * q3, qaa = q1 * q1, qab = q1 * q2, qac = q1 * q3, qbb = q2 * q2, qbc = q2 * q3, qcc = q3 * q3, m = __arr(9);
  m[0] = 1 - qbb - qcc; m[1] = qdc + qab; m[2] = -qdb + qac; m[3] = -qdc + qab; m[4] = 1 - qaa - qcc; m[5] = qda + qbc; m[6] = qdb + qac; m[7] = -qda + qbc; m[8] = 1 - qaa - qbb;
  return m;
}
function __quat_from_m3(m) {
  const at = (a, b) => m[3 * a + b], q = [0, 0, 0, 0];
  if (at(2, 2) < 0) {
    if (at(0, 0) > at(1, 1)) {
      const trace = 1 + at(0, 0) - at(1, 1) - at(2, 2); let s = 2 * Math.sqrt(trace); if (at(1, 2) < at(2, 1)) s = -s;
      q[1] = 0.25 * s; s = 1 / s; q[0] = (at(1, 2) - at(2, 1)) * s; q[2] = (at(0, 1) + at(1, 0)) * s; q[3] = (at(2, 0) + at(0, 2)) * s;
      if (trace === 1 && q[0] === 0 && q[2] === 0 && q[3] === 0) q[1] = 1;
    } else {
      const trace = 1 - at(0, 0) + at(1, 1) - at(2, 2); let s = 2 * Math.sqrt(trace); if (at(2, 0) < at(0, 2)) s = -s;
      q[2] = 0.25 * s; s = 1 / s; q[0] = (at(2, 0) - at(0, 2)) * s; q[1] = (at(0, 1) + at(1, 0)) * s; q[3] = (at(1, 2) + at(2, 1)) * s;
      if (trace === 1 && q[0] === 0 && q[1] === 0 && q[3] === 0) q[2] = 1;
    }
  } else if (at(0, 0) < -at(1, 1)) {
    const trace = 1 - at(0, 0) - at(1, 1) + at(2, 2); let s = 2 * Math.sqrt(trace); if (at(0, 1) < at(1, 0)) s = -s;
    q[3] = 0.25 * s; s = 1 / s; q[0] = (at(0, 1) - at(1, 0)) * s; q[1] = (at(2, 0) + at(0, 2)) * s; q[2] = (at(1, 2) + at(2, 1)) * s;
    if (trace === 1 && q[0] === 0 && q[1] === 0 && q[2] === 0) q[3] = 1;
  } else {
    const trace = 1 + at(0, 0) + at(1, 1) + at(2, 2); let s = 2 * Math.sqrt(trace); q[0] = 0.25 * s; s = 1 / s;
    q[1] = (at(1, 2) - at(2, 1)) * s; q[2] = (at(2, 0) - at(0, 2)) * s; q[3] = (at(0, 1) - at(1, 0)) * s;
    if (trace === 1 && q[1] === 0 && q[2] === 0 && q[3] === 0) q[0] = 1;
  }
  const ls = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]; if (Math.abs(ls - 1) >= 0.0006) { const l = Math.sqrt(ls); for (let i = 0; i < 4; i++) q[i] /= l; }
  return __arr(q);
}
function __quat_from_m3_checked(m) {
  const det = m[0] * (m[4] * m[8] - m[7] * m[5]) - m[3] * (m[1] * m[8] - m[7] * m[2]) + m[6] * (m[1] * m[5] - m[4] * m[2]);
  if (!isFinite(det)) return __quat_from_m3(new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1])); const mm = det < 0 ? m.map((v) => -v) : m; return __quat_from_m3(mm);
}
function __eul_to_quat(e, R) {
  const i = R[0], j = R[1], k = R[2], p = R[3] ? -0.5 : 0.5, ti = e[i] * 0.5, tj = e[j] * p, th = e[k] * 0.5;
  const ci = Math.cos(ti), cj = Math.cos(tj), ch = Math.cos(th), si = Math.sin(ti), sj = Math.sin(tj), sh = Math.sin(th), cc = ci * ch, cs = ci * sh, sc = si * ch, ss = si * sh, a = [];
  a[i] = cj * sc - sj * cs; a[j] = cj * ss + sj * cc; a[k] = cj * cs - sj * sc; const q = [cj * cc + sj * ss, a[0], a[1], a[2]]; if (R[3]) q[j + 1] = -q[j + 1]; return __arr(q);
}
function __eul_to_m3(e, R) {
  const i = R[0], j = R[1], k = R[2], par = R[3], ti = par ? -e[i] : e[i], tj = par ? -e[j] : e[j], th = par ? -e[k] : e[k];
  const ci = Math.cos(ti), cj = Math.cos(tj), ch = Math.cos(th), si = Math.sin(ti), sj = Math.sin(tj), sh = Math.sin(th), cc = ci * ch, cs = ci * sh, sc = si * ch, ss = si * sh, M = __arr(9);
  M[3 * i + i] = cj * ch; M[3 * j + i] = sj * sc - cs; M[3 * k + i] = sj * cc + ss; M[3 * i + j] = cj * sh; M[3 * j + j] = sj * ss + cc; M[3 * k + j] = sj * cs - sc; M[3 * i + k] = -sj; M[3 * j + k] = cj * si; M[3 * k + k] = cj * ci;
  return M;
}
function __normalize_m3(m) {
  const r = __arr(9); for (let c = 0; c < 3; c++) { const x = m[3 * c], y = m[3 * c + 1], z = m[3 * c + 2], l = Math.sqrt(x * x + y * y + z * z); r[3 * c] = l === 0 ? x : x / l; r[3 * c + 1] = l === 0 ? y : y / l; r[3 * c + 2] = l === 0 ? z : z / l; } return r;
}

const __MU = { Vector: __callable(__Vector), Matrix: __callable(__Matrix), Euler: __callable(__Euler), Quaternion: __callable(__Quaternion), Color: __callable(__Color) };
for (let i = 0; i < 4; i++) {
  Object.defineProperty(__Vector.prototype, i, { configurable: true, get() { return this.v[i]; }, set(n) { __set(this, "v", i, n); } });
  Object.defineProperty(__Quaternion.prototype, i, { configurable: true, get() { return this.q[i]; }, set(n) { this.q[i] = n; } });
  Object.defineProperty(__Euler.prototype, i, { configurable: true, get() { return this.v[i]; }, set(n) { this.v[i] = n; } });
  Object.defineProperty(__Color.prototype, i, { configurable: true, get() { return this.c[i]; }, set(n) { this.c[i] = n; } });
}
/* m[r] is the matrix's row r as a Vector that writes through to the matrix, as bpy's. */
for (let i = 0; i < 4; i++) Object.defineProperty(__Matrix.prototype, i, { configurable: true, get() { if (i >= this.n) return undefined; const self = this; return __own(Object.create(__Vector.prototype), "v", () => self.row(i).v, (a) => { self[i] = a; }); }, set(v) { const n = this.n, m = this.m, s = __seq(v); for (let c = 0; c < n; c++) m[n * c + i] = s[c]; if (this.__wb !== undefined) this.__wb(m); } });
[[__Vector, "Vector"], [__Matrix, "Matrix"], [__Euler, "Euler"], [__Quaternion, "Quaternion"], [__Color, "Color"]].forEach(([C, name]) => { Object.defineProperty(C.prototype, "__mu", { value: name }); Object.defineProperty(C.prototype, Symbol.toPrimitive, { value: __prim }); });
export const Vector = __MU.Vector;
export const Matrix = __MU.Matrix;
export const Euler = __MU.Euler;
export const Quaternion = __MU.Quaternion;
export const Color = __MU.Color;
export default __MU;
