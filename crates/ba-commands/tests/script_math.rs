//! mathutils (Vector, Matrix, Euler, Quaternion, Color) is the pure-JavaScript builtin module
//! "mathutils", whose names are the program's globals next to D and C, so a program calls it
//! without `new` and a flat matrix_world goes straight into Matrix(): m[r][c], .translation,
//! .to_euler(), .decompose(), .inverted() and .toFlat(). An error in the program is still
//! located on the program's own line.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use crate::support::{NativeEngine, shared_engine};
use serde_json::{Value, json};

struct Session<'a> {
    eng: &'a mut NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    cfg: BaConfig,
}

impl<'a> Session<'a> {
    fn new(eng: &'a mut NativeEngine, name: &str) -> Self {
        let mut session = Self {
            eng,
            handlers: HandlerRegistry::new(),
            specs: SpecRegistry::load_all(),
            state: SessionState::new(name),
            cfg: BaConfig::default(),
        };
        session.ok("session.reset", json!({}));
        session
    }

    fn call(&mut self, cmd: &str, params: Value) -> Result<Value, CommandError> {
        self.handlers.dispatch(
            cmd,
            &params,
            self.eng,
            &mut self.state,
            &mut self.cfg,
            &self.specs,
        )
    }

    fn ok(&mut self, cmd: &str, params: Value) -> Value {
        self.call(cmd, params.clone())
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    }

    fn script(&mut self, code: &str) -> Value {
        self.ok("script.run", json!({"code": code, "detail": true}))["result"].clone()
    }
}

#[test]
fn vector_constructor_and_factory_share_the_live_mathutils_type() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-vector-constructor");
        let out = s.script(
            r#"import {Vector as Vec} from 'mathutils';
bpy.ops.mesh.primitive_cube_add();
C.object.location.x = 1;
const a = new Vector(C.object.location);
const b = new Vec(new Float32Array([2, 3, 4]));
const c = new mathutils.Vector(3, 4, 5);
C.object.location = a.add(b);
return [a.toArray(), C.object.location.toArray(), c.sub(b).toArray(),
        Vec === Vector, a instanceof Vector, Vector([1,2,3]) instanceof Vec,
        Object.getPrototypeOf(a) === Object.getPrototypeOf(Vector())];"#,
        );
        assert_eq!(
            out,
            json!([[1, 0, 0], [3, 3, 4], [1, 1, 1], true, true, true, true])
        );
    });
}

/// The floats of a JSON array.
fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("not an array: {value}"))
        .iter()
        .map(|v| v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")))
        .collect()
}

/// A JSON array of floats equals `want` within `tol` (mathutils stores float32).
fn assert_floats(out: &Value, key: &str, want: &[f64], tol: f64) {
    let got = floats(&out[key]);
    assert_eq!(got.len(), want.len(), "{key}: {out}");
    for (i, (got, want)) in got.iter().zip(want).enumerate() {
        assert!(
            (got - want).abs() <= tol,
            "{key}[{i}] = {got}, want {want}: {out}"
        );
    }
}

/// Every constructor the program has as a global, called without `new`, plus the `mathutils`
/// namespace itself.
#[test]
fn mathutils_is_a_prelude_global() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-script-math-global");
        let out = s.script(
            r#"const v = Vector([1, 2, 3]);
const e = Euler([0, 0, 1]);
const q = Quaternion([1, 0, 0, 0]);
const c = Color([1, 0, 0]);
const m = Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
return {
  v: v.toArray(), v_length: v.length, v_count: v.toArray().length,
  e: e.toArray(), e_order: e.order,
  q: q.toArray(), q_w: q.w,
  c: c.toArray(), c_rgb: [c.r, c.g, c.b],
  m: m.toArray(), m_size: m.length,
  namespace: mathutils.Vector === Vector && mathutils.Matrix === Matrix
    && mathutils.Euler === Euler && mathutils.Quaternion === Quaternion
    && mathutils.Color === Color,
  bare: typeof Vector === "function" && typeof Matrix === "function",
};"#,
        );
        assert_floats(&out, "v", &[1.0, 2.0, 3.0], 0.0);
        assert_eq!(out["v_count"], json!(3), "{out}");
        assert_floats(&out, "e", &[0.0, 0.0, 1.0], 0.0);
        assert_eq!(out["e_order"], json!("XYZ"), "{out}");
        assert_floats(&out, "q", &[1.0, 0.0, 0.0, 0.0], 0.0);
        assert!(
            (out["q_w"].as_f64().expect("number") - 1.0).abs() < 1e-9,
            "Quaternion([1,0,0,0]).w: {out}"
        );
        assert_floats(&out, "c", &[1.0, 0.0, 0.0], 0.0);
        assert_floats(&out, "c_rgb", &[1.0, 0.0, 0.0], 0.0);
        assert_eq!(out["m_size"], json!(3), "{out}");
        assert_eq!(out["namespace"], json!(true), "{out}");
        assert_eq!(out["bare"], json!(true), "{out}");
        // Float32 storage: the length is the f32 root, not the f64 one.
        let length = out["v_length"].as_f64().expect("length");
        assert!(
            (length - 14.0f32.sqrt() as f64).abs() < 1e-6,
            "Vector([1,2,3]).length = {length}: {out}"
        );
    });
}

/// Matrix(ob.matrix_world): the shim's flat 16 floats are column-major, so translation,
/// row/column indexing, to_euler, decompose, inverted and toFlat all agree with Blender.
#[test]
fn matrix_reads_a_flat_column_major_matrix_world() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-script-math-matrix");
        let out = s.script(
            r#"const ob = D.objects.new('Probe', null);
C.scene.collection.objects.link(ob);
ob.location = [1, 2, 3];
ob.rotation_euler = [0, 0, Math.PI / 2];
ob.scale = [2, 2, 2];
C.view_layer.update();
const m = Matrix(ob.matrix_world);
const e = m.to_euler();
const [loc, rot, size] = m.decompose();
const back = m.to_3x3().matmul(Vector([1, 0, 0]));
const placed = m.matmul(Vector([1, 0, 0]));
const identity = m.inverted().matmul(m);
return {
  flat: m.toFlat(),
  size: m.length,
  translation: m.translation.toArray(),
  row0: m[0].toArray(),
  row0_col3: m[0][3],
  row3_col0: m[3][0],
  euler: e.toArray(),
  euler_order: e.order,
  decomposed_loc: loc.toArray(),
  decomposed_quat: rot.toArray(),
  decomposed_size: size.toArray(),
  x_axis_world: back.toArray(),
  x_axis_placed: placed.toArray(),
  identity: identity.toFlat(),
  determinant: m.determinant(),
};"#,
        );
        // Column-major: the translation is [12..15], and the X axis (2 * +Y) is [0..3].
        let flat = floats(&out["flat"]);
        assert_eq!(flat.len(), 16, "{out}");
        for (i, want) in [0.0, 2.0, 0.0, 0.0].iter().enumerate() {
            assert!((flat[i] - want).abs() < 1e-5, "flat[{i}]: {out}");
        }
        assert!((flat[12] - 1.0).abs() < 1e-5, "{out}");
        assert!((flat[13] - 2.0).abs() < 1e-5, "{out}");
        assert!((flat[14] - 3.0).abs() < 1e-5, "{out}");
        assert_eq!(out["size"], json!(4), "{out}");
        assert_floats(&out, "translation", &[1.0, 2.0, 3.0], 1e-5);
        // m[r][c] is a row-major read of the column-major storage: row 0 is the X axis and
        // the translation's X in the last column; row 3 is the flat bottom row.
        assert_floats(&out, "row0", &[0.0, -2.0, 0.0, 1.0], 1e-5);
        assert!(
            (out["row0_col3"].as_f64().expect("number") - 1.0).abs() < 1e-5,
            "{out}"
        );
        assert!(
            out["row3_col0"].as_f64().expect("number").abs() < 1e-5,
            "{out}"
        );
        assert_floats(
            &out,
            "euler",
            &[0.0, 0.0, std::f64::consts::FRAC_PI_2],
            1e-5,
        );
        assert_eq!(out["euler_order"], json!("XYZ"), "{out}");
        assert_floats(&out, "decomposed_loc", &[1.0, 2.0, 3.0], 1e-5);
        assert_floats(&out, "decomposed_size", &[2.0, 2.0, 2.0], 1e-5);
        assert_floats(&out, "x_axis_world", &[0.0, 2.0, 0.0], 1e-5);
        // A 4x4 matmul of a 3-vector is an affine transform: the translation comes along.
        assert_floats(&out, "x_axis_placed", &[1.0, 4.0, 3.0], 1e-5);
        assert!(
            (out["determinant"].as_f64().expect("number") - 8.0).abs() < 1e-4,
            "{out}"
        );
        // inverted() * m is the identity, and decompose() gives the Z turn's quaternion.
        let identity = floats(&out["identity"]);
        for (i, value) in identity.iter().enumerate() {
            let want = if i % 5 == 0 { 1.0 } else { 0.0 };
            assert!(
                (value - want).abs() < 1e-4,
                "identity[{i}] = {value}: {out}"
            );
        }
        let quat = floats(&out["decomposed_quat"]);
        assert!(
            (quat[0] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-5,
            "{out}"
        );
        assert!(quat[1].abs() < 1e-5 && quat[2].abs() < 1e-5, "{out}");
        assert!(
            (quat[3] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-5,
            "{out}"
        );
    });
}

/// The static builders an agent places a rig with: LocRotScale takes an Euler, a Quaternion
/// or a Matrix, and Euler, Quaternion and Color convert into each other.
#[test]
fn matrix_statics_and_euler_quaternion_color_round_trip() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-script-math-statics");
        let out = s.script(
            r#"const euler = Euler([0, 0, 0]);
const quat = Quaternion([1, 0, 0, 0]);
const lrs = Matrix.LocRotScale([1, 2, 3], euler, [2, 2, 2]);
const lrs_q = Matrix.LocRotScale([1, 2, 3], quat, [2, 2, 2]);
const turn = Matrix.Rotation(Math.PI / 2, 4, 'Z');
const basis = Matrix.Translation([4, 0, 0]).matmul(turn);
const q = Quaternion([0, 0, 1], Math.PI / 2);
const e = q.to_euler();
const turned = Euler([0, 0, 0]).rotate(q);
const c = Color([0.5, 0.25, 0.125]);
const hsv = [c.h, c.s, c.v];
const linear = c.from_srgb_to_scene_linear();
const scaled = Matrix.Scale([2, 3, 4], 4).toFlat();
return {
  lrs_translation: lrs.translation.toArray(),
  lrs_scale: [lrs.col(0).length, lrs.col(1).length, lrs.col(2).length],
  lrs_q_flat: lrs_q.toFlat(),
  lrs_flat: lrs.toFlat(),
  basis: basis.matmul(Vector([0, 0, 0])).toArray(),
  euler: e.toArray(),
  euler_turned: turned.toArray(),
  quat_of_euler: Euler([0, 0, Math.PI / 2]).to_quaternion().toArray(),
  color: c.toArray(),
  hsv: hsv,
  linear: linear.toArray(),
  scaled: scaled,
  rotation_3x3: Matrix.Rotation(Math.PI / 2, 3, 'X').to_3x3().toFlat(),
};"#,
        );
        assert_floats(&out, "lrs_translation", &[1.0, 2.0, 3.0], 1e-6);
        assert_floats(&out, "lrs_scale", &[2.0, 2.0, 2.0], 1e-6);
        // An Euler and a Quaternion of no rotation place the same matrix.
        assert_floats(&out, "lrs_q_flat", &floats(&out["lrs_flat"]), 0.0);
        assert_floats(&out, "basis", &[4.0, 0.0, 0.0], 1e-5);
        assert_floats(
            &out,
            "euler",
            &[0.0, 0.0, std::f64::consts::FRAC_PI_2],
            1e-5,
        );
        assert_floats(
            &out,
            "euler_turned",
            &[0.0, 0.0, std::f64::consts::FRAC_PI_2],
            1e-5,
        );
        assert_floats(
            &out,
            "quat_of_euler",
            &[
                std::f64::consts::FRAC_1_SQRT_2,
                0.0,
                0.0,
                std::f64::consts::FRAC_1_SQRT_2,
            ],
            1e-5,
        );
        assert_floats(&out, "color", &[0.5, 0.25, 0.125], 0.0);
        // RGB(0.5, 0.25, 0.125) is hue 20 degrees, saturation 0.75, value 0.5.
        assert_floats(&out, "hsv", &[20.0 / 360.0, 0.75, 0.5], 1e-5);
        // sRGB 0.5 (and 0.25, 0.125) to scene linear.
        assert_floats(
            &out,
            "linear",
            &[0.214_041_1, 0.050_876_1, 0.014_349_9],
            1e-5,
        );
        // Matrix.Scale([2, 3, 4], 4) puts each factor on its own diagonal entry.
        let scaled = floats(&out["scaled"]);
        assert_eq!(scaled.len(), 16, "{out}");
        for (i, want) in [(0, 2.0), (5, 3.0), (10, 4.0), (15, 1.0)] {
            assert!((scaled[i] - want).abs() < 1e-6, "scaled[{i}]: {out}");
        }
        assert_floats(
            &out,
            "rotation_3x3",
            &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0],
            1e-6,
        );
    });
}

/// The program's source starts with ba's line, yet a failure inside the program is reported at
/// the program's own line — the first line included.
#[test]
fn a_program_failure_keeps_the_programs_own_line() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-script-math-lines");
        let err = s
            .call("script.run", json!({"code": "throw new Error('boom');"}))
            .expect_err("a thrown error is a failed run");
        let details = err.details.as_ref().expect("details");
        assert_eq!(details["line"], json!(1), "{err:?}");
        let err = s
            .call(
                "script.run",
                json!({"code": "const v = Vector([1, 2, 3]);\nthrow new Error('boom');"}),
            )
            .expect_err("a thrown error is a failed run");
        let details = err.details.as_ref().expect("details");
        assert_eq!(details["line"], json!(2), "{err:?}");
        // A refused call inside the program keeps the program's line too.
        let out = s
            .call(
                "script.run",
                json!({"code": "const v = Vector([1, 2, 3]);\nawait ba.scene.inspect({detail: 'no'});\nreturn 1;"}),
            )
            .expect_err("a bad parameter is a failed run");
        assert_eq!(
            out.details.as_ref().expect("details")["line"],
            json!(2),
            "{out:?}"
        );
    });
}

/// bpy's `Matrix.to_translation()` and `.to_scale()`, `m.matmul(v)` as bpy's `@` (a Vector,
/// a live location, a matrix row or translation; a plain array or a number is a TypeError, a
/// Vector of another size an Error), no `mulv`, and `Vector(number)`: refused with a clear
/// message rather than a one-element vector that only fails later.
#[test]
fn matrix_translation_scale_and_vector_products() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-script-math-affine");
        let out = s.script(
            r#"const m = Matrix.Translation([1, 2, 3]).matmul(Matrix.Diagonal([2, 3, 4]).to_4x4());
const ob = D.objects.new('affine_probe', null);
C.scene.collection.objects.link(ob);
ob.location = [1, 0, 0];
const by_vector = m.matmul(Vector([1, 0, 0]));
const by_proxy = m.matmul(ob.location);
const by_translation = m.matmul(Matrix.Translation([1, 0, 0]).translation);
const by_row = m.to_3x3().matmul(Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])[0]);
const thrown = (f) => { try { f(); return 'none'; } catch (e) { return e instanceof TypeError ? 'TypeError' : 'Error'; } };
let scalar = null;
try { Vector(3); } catch (e) { scalar = e.message; }
const refused = [thrown(() => m.matmul([1, 0, 0])), thrown(() => m.matmul(2)), thrown(() => m.matmul(Vector([1, 0]))), typeof m.mulv];
return {
  translation: m.to_translation().toArray(),
  scale: m.to_scale().toArray(),
  by_vector: by_vector.toArray(),
  by_proxy: by_proxy.toArray(),
  by_translation: by_translation.toArray(),
  by_row: by_row.toArray(),
  numbers: Vector(1, 2, 3).toArray(),
  scalar,
  refused,
};"#,
        );
        assert_floats(&out, "translation", &[1.0, 2.0, 3.0], 1e-6);
        assert_floats(&out, "scale", &[2.0, 3.0, 4.0], 1e-6);
        // 2 * X plus the translation.
        assert_floats(&out, "by_vector", &[3.0, 2.0, 3.0], 1e-6);
        assert_floats(&out, "by_proxy", &[3.0, 2.0, 3.0], 1e-6);
        assert_floats(&out, "by_translation", &[3.0, 2.0, 3.0], 1e-6);
        assert_floats(&out, "by_row", &[2.0, 0.0, 0.0], 1e-6);
        assert_floats(&out, "numbers", &[1.0, 2.0, 3.0], 0.0);
        let scalar = out["scalar"].as_str().unwrap_or_else(|| panic!("{out}"));
        assert!(
            scalar.contains("Vector expects an array or numbers") && scalar.contains("got 3"),
            "Vector(3): {out}"
        );
        assert_eq!(
            out["refused"],
            json!(["TypeError", "TypeError", "Error", "undefined"]),
            "{out}"
        );
    });
}

/// bpy's shapes on the RNA side: a Matrix property is a Matrix (m[r][c], .translation, rows),
/// a fixed-length float property is a live Vector/Euler/Quaternion/Color whose writes go
/// straight back, its methods are mathutils', and returning one serializes as plain numbers.
#[test]
fn rna_properties_are_mathutils_types() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-script-math-rna");
        let out = s.script(
            r#"const ob = D.objects.new('probe', null);
C.scene.collection.objects.link(ob);
ob.location = [1, 2, 3];
ob.scale = [1, 1, 1];
ob.rotation_euler = [0, 0, 0];
ob.rotation_mode = 'XYZ';
C.view_layer.update();
const m = ob.matrix_world;
const rows = [...m].map((r) => r.toArray());
const rowEnds = [];
for (const row of m) rowEnds.push(row[3]);
const matrix = {
  len: m.length,
  flatLen: m.toFlat().length,
  rows,
  rowEnds,
  translation: m.translation.toArray(),
  toTranslation: m.to_translation().toArray(),
  euler: m.to_euler().toArray(),
  same: JSON.stringify(m.toFlat()) === JSON.stringify(Matrix(ob.matrix_world).toFlat()),
  detector: Math.abs(m.determinant() - 1) < 1e-5,
  inverted: m.inverted().matmul(m).toFlat(),
};
ob.location.x = 5;
ob.location[1] = 6;
const liveVector = {
  after: ob.location.toArray(),
  length: ob.location.length,
  magnitude: ob.location.magnitude,
  squared: ob.location.length_squared,
  copy: ob.location.copy().toArray(),
  added: ob.location.add(Vector([1, 1, 1])).toArray(),
  crossed: ob.location.cross([0, 0, 1]).toArray(),
  iterated: [...ob.location],
};
ob.location.normalize();
const normalized = ob.location.toArray();
ob.location = [1, 2, 3];
ob.rotation_euler = [0, 0, 0];
const eulerProxy = ob.rotation_euler;
ob.rotation_euler.z = 1;
const eulerAfter = ob.rotation_euler.toArray();
ob.rotation_euler = [0, 0, 0];
ob.rotation_euler.rotate_axis('Z', Math.PI / 2);
const eulerRotated = ob.rotation_euler.toArray();
const euler = {
  order: eulerProxy.order,
  after: eulerAfter,
  rotated: eulerRotated,
  quaternion: Euler([0, 0, Math.PI / 2]).to_quaternion().toArray(),
  liveQuaternion: ob.rotation_euler.to_quaternion().toArray(),
  mapped: ob.rotation_euler.map((n) => Math.round(n * 1000) / 1000),
};
ob.rotation_mode = 'ZYX';
euler.zyx = ob.rotation_euler.order;
ob.rotation_mode = 'XYZ';
ob.rotation_mode = 'QUATERNION';
ob.rotation_quaternion = [1, 0, 0, 0];
const quaternionW = ob.rotation_quaternion.w;
ob.rotation_quaternion.w = 0.5;
ob.rotation_quaternion.x = 0.5;
ob.rotation_quaternion.y = 0.5;
ob.rotation_quaternion.z = 0.5;
const quat = {
  w: quaternionW,
  array: ob.rotation_quaternion.toArray(),
  indexed: [ob.rotation_quaternion[0], ob.rotation_quaternion[1], ob.rotation_quaternion[2], ob.rotation_quaternion[3]],
  magnitude: ob.rotation_quaternion.magnitude,
  conjugated: ob.rotation_quaternion.conjugated().toArray(),
  matrix: ob.rotation_quaternion.to_matrix().toArray(),
  axisAngle: ob.rotation_quaternion.to_axis_angle()[1],
};
const light = D.lights.new('color_probe', 'POINT');
light.color = [1, 0, 0];
const colorProxy = light.color;
light.color.r = 0.25;
const color = {
  after: light.color.toArray(),
  count: light.color.length,
  hsv: [colorProxy.h, colorProxy.s, colorProxy.v],
  copy: light.color.copy().toArray(),
  mapped: light.color.map((n) => n),
};
ob.matrix_world = Matrix.Translation([7, 8, 9]);
C.view_layer.update();
const byMatrix = ob.location.toArray();
ob.matrix_world = Matrix.Translation([2, 3, 4]).toFlat();
C.view_layer.update();
const byFlat = ob.location.toArray();
const boundBox = [ob.bound_box.length, ob.bound_box[0].length];
return { matrix, liveVector, normalized, euler, quat, color, byMatrix, byFlat, boundBox };"#,
        );
        assert_eq!(out["matrix"]["len"], json!(4), "{out}");
        assert_eq!(out["matrix"]["flatLen"], json!(16), "{out}");
        assert_eq!(
            out["matrix"]["rows"][3].as_array().map(Vec::len),
            Some(4),
            "{out}"
        );
        assert_floats(&out["matrix"], "translation", &[1.0, 2.0, 3.0], 1e-5);
        assert_floats(&out["matrix"], "toTranslation", &[1.0, 2.0, 3.0], 1e-5);
        assert_eq!(out["matrix"]["same"], json!(true), "{out}");
        assert_eq!(out["matrix"]["detector"], json!(true), "{out}");
        for (i, value) in floats(&out["matrix"]["inverted"]).iter().enumerate() {
            let want = if i % 5 == 0 { 1.0 } else { 0.0 };
            assert!((value - want).abs() < 1e-4, "inverted[{i}]: {out}");
        }
        // Row 0 ends with the translation's x; row 1 with y; row 2 with z.
        assert_floats(&out["matrix"], "rowEnds", &[1.0, 2.0, 3.0, 1.0], 1e-5);
        assert_floats(&out["liveVector"], "after", &[5.0, 6.0, 3.0], 0.0);
        assert_eq!(
            out["liveVector"]["length"], out["liveVector"]["magnitude"],
            "a live Vector's length is its magnitude: {out}"
        );
        assert!(
            (out["liveVector"]["magnitude"].as_f64().unwrap() - 70.0f64.sqrt()).abs() < 1e-5,
            "magnitude: {out}"
        );
        assert_eq!(out["liveVector"]["squared"], json!(70), "{out}");
        assert_floats(&out["liveVector"], "copy", &[5.0, 6.0, 3.0], 0.0);
        assert_floats(&out["liveVector"], "added", &[6.0, 7.0, 4.0], 0.0);
        assert_floats(&out["liveVector"], "crossed", &[6.0, -5.0, 0.0], 0.0);
        assert_floats(&out["liveVector"], "iterated", &[5.0, 6.0, 3.0], 0.0);
        let length = 70.0f64.sqrt();
        assert_floats(
            &out,
            "normalized",
            &[5.0 / length, 6.0 / length, 3.0 / length],
            1e-5,
        );
        assert_eq!(out["euler"]["order"], json!("XYZ"), "{out}");
        assert_eq!(out["euler"]["zyx"], json!("ZYX"), "{out}");
        assert_floats(&out["euler"], "after", &[0.0, 0.0, 1.0], 1e-6);
        assert_floats(
            &out["euler"],
            "rotated",
            &[0.0, 0.0, std::f64::consts::FRAC_PI_2],
            1e-5,
        );
        assert_floats(
            &out["euler"],
            "liveQuaternion",
            &[
                std::f64::consts::FRAC_1_SQRT_2,
                0.0,
                0.0,
                std::f64::consts::FRAC_1_SQRT_2,
            ],
            1e-5,
        );
        assert_floats(&out["euler"], "mapped", &[0.0, 0.0, 1.571], 0.0);
        assert_eq!(out["quat"]["w"], json!(1), "{out}");
        assert_floats(&out["quat"], "array", &[0.5, 0.5, 0.5, 0.5], 0.0);
        assert_floats(&out["quat"], "indexed", &[0.5, 0.5, 0.5, 0.5], 0.0);
        assert_eq!(out["quat"]["magnitude"], json!(1), "{out}");
        assert_floats(&out["quat"], "conjugated", &[0.5, -0.5, -0.5, -0.5], 0.0);
        assert!(
            (out["quat"]["axisAngle"].as_f64().unwrap() - 2.0 * std::f64::consts::PI / 3.0).abs()
                < 1e-5,
            "axisAngle: {out}"
        );
        assert_floats(&out["color"], "after", &[0.25, 0.0, 0.0], 0.0);
        assert_eq!(out["color"]["count"], json!(3), "{out}");
        assert_floats(&out["color"], "hsv", &[0.0, 1.0, 0.25], 1e-6);
        assert_floats(&out["color"], "copy", &[0.25, 0.0, 0.0], 0.0);
        assert_floats(&out, "byMatrix", &[7.0, 8.0, 9.0], 1e-5);
        assert_floats(&out, "byFlat", &[2.0, 3.0, 4.0], 1e-5);
        assert_eq!(out["boundBox"], json!([8, 3]), "{out}");
    });
}

/// A returned Matrix, live Vector or detached Euler serializes as numbers: rows for a matrix,
/// components for a vector, never the internal {m: [...], n} or live proxy object.
#[test]
fn returning_mathutils_values_serializes_numbers() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-script-math-return");
        s.script(
            r#"const ob = D.objects.new('return_probe', null);
C.scene.collection.objects.link(ob);
ob.location = [1, 2, 3];
C.view_layer.update();
return 1;"#,
        );
        let vector = s.script("const ob = D.objects.get('return_probe'); ob.location = [1, 2, 3]; return ob.location;");
        assert_eq!(vector, json!([1, 2, 3]), "{vector}");
        let euler = s.script("return D.objects.get('return_probe').matrix_world.to_euler();");
        assert_eq!(euler.as_array().map(Vec::len), Some(3), "{euler}");
        let matrix = s.script("return D.objects.get('return_probe').matrix_world;");
        let rows = matrix.as_array().expect("matrix rows");
        assert_eq!(rows.len(), 4, "{matrix}");
        for row in rows {
            assert_eq!(row.as_array().map(Vec::len), Some(4), "{matrix}");
        }
        assert!(
            (rows[0][3].as_f64().unwrap() - 1.0).abs() < 1e-6
                && (rows[1][3].as_f64().unwrap() - 2.0).abs() < 1e-6
                && (rows[2][3].as_f64().unwrap() - 3.0).abs() < 1e-6,
            "translation: {matrix}"
        );
        let json_matrix = s.script("const ob = D.objects.get('return_probe'); ob.location = [4, 5, 6]; C.view_layer.update(); return JSON.parse(JSON.stringify(ob.matrix_world));");
        assert_eq!(
            json_matrix[0][3].as_f64().map(|v| v.round()),
            Some(4.0),
            "{json_matrix}"
        );
    });
}

/// bpy's semantics where JS would quietly differ: a Vector's length is its magnitude (live or
/// not), mul is component-wise and div takes a number (bpy's errors otherwise), a mathutils
/// value is a string, never a number, an owned Matrix (and its rows and translation) and Euler
/// write through to their owner, and collections have items().
#[test]
fn mathutils_values_behave_as_in_bpy() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-script-math-bpy-traps");
        let out = s.script(
            r#"const ob = D.objects.new('traps', null);
C.scene.collection.objects.link(ob);
ob.location = [3, 4, 0];
ob.rotation_mode = 'XYZ';
C.view_layer.update();
const thrown = (f) => { try { f(); return 'none'; } catch (e) { return e instanceof TypeError ? 'TypeError' : 'Error'; } };
const length = {
  live: ob.location.length, standalone: Vector([3, 4, 0]).length,
  row: ob.matrix_world[2].length, count: ob.location.toArray().length,
};
const v = Vector([1, 2, 3]);
const mul = {
  vv: v.mul(Vector([2, 2, 2])).toArray(), live: ob.location.mul(Vector([1, 2, 3])).toArray(),
  byLive: v.mul(ob.location).toArray(), scalar: v.mul(2).toArray(), div: v.div(2).toArray(),
  array: thrown(() => v.mul([2, 2, 2])), size: thrown(() => v.mul(Vector([1, 2]))),
  divVector: thrown(() => v.div(Vector([1, 1, 1]))), divZero: thrown(() => v.div(0)),
};
const values = [v, Matrix(), Euler([0, 0, 1]), Quaternion(), Color([1, 0, 0]), ob.location, ob.rotation_euler, ob.matrix_world[0]];
const primitive = {
  number: values.map((x) => thrown(() => x * 2)),
  minus: thrown(() => v - v),
  logged: 'pos ' + v, template: `${v}`, live: 'pos ' + ob.location,
  concatenated: thrown(() => { ob.location = v + v; }),
};
ob.matrix_world.translation = Vector([1, 2, 3]);
const byTranslation = ob.location.toArray();
ob.matrix_world.translation.x = 7;
const byTranslationX = ob.location.toArray();
ob.matrix_world[1][3] = 5;
const byElement = ob.location.toArray();
const held = ob.matrix_world;
ob.location = [9, 9, 9];
C.view_layer.update();
const reread = held.translation.toArray();
held[2][3] = 1;
const byHeldRow = ob.location.toArray();
ob.rotation_euler.order = 'ZYX';
const mode = ob.rotation_mode;
const badOrder = thrown(() => { ob.rotation_euler.order = 'XXX'; });
ob.rotation_mode = 'QUATERNION';
const e = ob.rotation_euler;
e.order = 'YXZ';
const quaternionMode = [e.order, ob.rotation_mode];
const items = D.objects.items().filter(([k]) => k === 'traps').map(([k, o]) => [k, o === ob]);
return { length, mul, primitive, byTranslation, byTranslationX, byElement, reread, byHeldRow, mode, badOrder, quaternionMode,
  items, entries: typeof D.objects.entries, missing: D.objects.get('no such object') };"#,
        );
        assert_eq!(out["length"]["live"], json!(5), "{out}");
        assert_eq!(out["length"]["standalone"], json!(5), "{out}");
        assert_eq!(out["length"]["row"], json!(1), "{out}");
        assert_eq!(out["length"]["count"], json!(3), "{out}");
        assert_floats(&out["mul"], "vv", &[2.0, 4.0, 6.0], 0.0);
        assert_floats(&out["mul"], "live", &[3.0, 8.0, 0.0], 0.0);
        assert_floats(&out["mul"], "byLive", &[3.0, 8.0, 0.0], 0.0);
        assert_floats(&out["mul"], "scalar", &[2.0, 4.0, 6.0], 0.0);
        assert_floats(&out["mul"], "div", &[0.5, 1.0, 1.5], 0.0);
        assert_eq!(out["mul"]["array"], json!("TypeError"), "{out}");
        assert_eq!(out["mul"]["size"], json!("Error"), "{out}");
        assert_eq!(out["mul"]["divVector"], json!("TypeError"), "{out}");
        assert_eq!(out["mul"]["divZero"], json!("Error"), "{out}");
        assert_eq!(
            out["primitive"]["number"],
            json!(vec!["TypeError"; 8]),
            "{out}"
        );
        assert_eq!(out["primitive"]["minus"], json!("TypeError"), "{out}");
        let logged = out["primitive"]["logged"].as_str().unwrap_or_default();
        assert!(logged.starts_with("pos Vector(("), "{out}");
        assert_eq!(
            out["primitive"]["template"]
                .as_str()
                .map(|t| format!("pos {t}")),
            Some(logged.to_string()),
            "{out}"
        );
        assert!(
            out["primitive"]["live"]
                .as_str()
                .unwrap_or_default()
                .starts_with("pos Vector(("),
            "{out}"
        );
        assert_ne!(out["primitive"]["concatenated"], json!("none"), "{out}");
        assert_floats(&out, "byTranslation", &[1.0, 2.0, 3.0], 1e-5);
        assert_floats(&out, "byTranslationX", &[7.0, 2.0, 3.0], 1e-5);
        assert_floats(&out, "byElement", &[7.0, 5.0, 3.0], 1e-5);
        assert_floats(&out, "reread", &[9.0, 9.0, 9.0], 1e-5);
        assert_floats(&out, "byHeldRow", &[9.0, 9.0, 1.0], 1e-5);
        assert_eq!(out["mode"], json!("ZYX"), "{out}");
        assert_eq!(out["badOrder"], json!("Error"), "{out}");
        assert_eq!(out["quaternionMode"], json!(["YXZ", "QUATERNION"]), "{out}");
        assert_eq!(out["items"], json!([["traps", true]]), "{out}");
        assert_eq!(out["entries"], json!("undefined"), "{out}");
        assert_eq!(out["missing"], Value::Null, "{out}");
    });
}

/// The rest of bpy's operand rules: Quaternion.mul is component-wise (or by a number) and
/// matmul the product (or a 3D Vector rotated), Vector.add/sub take Vectors only (a live
/// vector or a matrix row is one), Euler.rotate and rotate_axis compose in bpy's order,
/// collection keys() skips unnamed items, and a dynamic RNA array is a sequence without the
/// JS iterators keys/values/entries.
#[test]
fn quaternions_vectors_and_sequences_follow_bpy() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-script-math-bpy-traps-2");
        let out = s.script(
            r#"const ob = D.objects.new('traps2', null);
C.scene.collection.objects.link(ob);
ob.location = [1, 2, 3];
ob.rotation_mode = 'QUATERNION';
ob.rotation_quaternion = Quaternion([0, 0, 1], Math.PI / 2);
C.view_layer.update();
const thrown = (f) => { try { f(); return 'none'; } catch (e) { return e instanceof TypeError ? 'TypeError' : 'Error'; } };
const q = Quaternion([1, 2, 3, 4]);
const quarter = Quaternion([0, 0, 1], Math.PI / 2);
const quat = {
  mul: q.mul(Quaternion([2, 2, 2, 2])).toArray(), scalar: q.mul(2).toArray(), mulArray: thrown(() => q.mul([1, 1, 1, 1])),
  half: quarter.matmul(quarter).to_axis_angle()[1], rotated: quarter.matmul(Vector([1, 0, 0])).toArray(),
  live: ob.rotation_quaternion.matmul(Vector([1, 0, 0])).toArray(), liveMul: ob.rotation_quaternion.mul(Quaternion([2, 2, 2, 2])).toArray(),
  flat: thrown(() => q.matmul(Vector([1, 0]))), matmulArray: thrown(() => q.matmul([1, 0, 0])), mulv: typeof q.mulv,
};
const e = Euler([Math.PI / 2, 0, 0]);
e.rotate(Euler([0, 0, Math.PI / 2]));
const f = Euler([Math.PI / 2, 0, 0]);
f.rotate_axis('Z', Math.PI / 2);
const X = Euler([Math.PI / 2, 0, 0]).to_matrix(), Z = Euler([0, 0, Math.PI / 2]).to_matrix();
const euler = { rotate: e.to_matrix().toFlat(), rotateWant: Z.matmul(X).toFlat(), axis: f.to_matrix().toFlat(), axisWant: X.matmul(Z).toFlat() };
const v = Vector([1, 1, 1]);
const vec = {
  array: thrown(() => v.add([1, 1, 1])), subArray: thrown(() => v.sub([1, 1, 1])), live: thrown(() => ob.location.add([1, 1, 1])),
  size: thrown(() => v.add(Vector([1, 2]))), euler: thrown(() => v.add(Euler([0, 0, 0]))),
  byLive: v.add(ob.location).toArray(), byRow: v.add(Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])[0]).toArray(),
  byTranslation: Vector([1, 2, 3]).sub(ob.matrix_world.translation).toArray(),
};
const me = D.meshes.new('traps2_me');
me.vertices.add(3);
const keys = { unnamed: me.vertices.keys(), indexed: me.vertices.items().map(([k]) => k), named: D.objects.keys().includes('traps2') };
const px = D.images.new('traps2_px', 2, 2).pixels;
let n = 0;
for (const _ of px) n++;
const seq = { iterators: [typeof px.keys, typeof px.values, typeof px.entries], spread: [...px].length, from: Array.from(px).length, length: px.length, forOf: n, first: typeof px[0] };
return { quat, euler, vec, keys, seq };"#,
        );
        assert_floats(&out["quat"], "mul", &[2.0, 4.0, 6.0, 8.0], 0.0);
        assert_floats(&out["quat"], "scalar", &[2.0, 4.0, 6.0, 8.0], 0.0);
        assert_eq!(out["quat"]["mulArray"], json!("TypeError"), "{out}");
        assert!(
            (out["quat"]["half"].as_f64().unwrap() - std::f64::consts::PI).abs() < 1e-5,
            "{out}"
        );
        assert_floats(&out["quat"], "rotated", &[0.0, 1.0, 0.0], 1e-6);
        assert_floats(&out["quat"], "live", &[0.0, 1.0, 0.0], 1e-6);
        let half = std::f64::consts::FRAC_1_SQRT_2 * 2.0;
        assert_floats(&out["quat"], "liveMul", &[half, 0.0, 0.0, half], 1e-6);
        assert_eq!(out["quat"]["flat"], json!("Error"), "{out}");
        assert_eq!(out["quat"]["matmulArray"], json!("TypeError"), "{out}");
        assert_eq!(out["quat"]["mulv"], json!("undefined"), "{out}");
        let want = floats(&out["euler"]["rotateWant"]);
        assert_floats(&out["euler"], "rotate", &want, 1e-5);
        let want = floats(&out["euler"]["axisWant"]);
        assert_floats(&out["euler"], "axis", &want, 1e-5);
        for key in ["array", "subArray", "live", "size", "euler"] {
            assert_eq!(out["vec"][key], json!("TypeError"), "{key}: {out}");
        }
        assert_floats(&out["vec"], "byLive", &[2.0, 3.0, 4.0], 0.0);
        assert_floats(&out["vec"], "byRow", &[2.0, 1.0, 1.0], 0.0);
        assert_floats(&out["vec"], "byTranslation", &[0.0, 0.0, 0.0], 1e-5);
        assert_eq!(out["keys"]["unnamed"], json!([]), "{out}");
        assert_eq!(out["keys"]["indexed"], json!([0, 1, 2]), "{out}");
        assert_eq!(out["keys"]["named"], json!(true), "{out}");
        assert_eq!(
            out["seq"],
            json!({"iterators": ["undefined", "undefined", "undefined"], "spread": 16, "from": 16, "length": 16, "forOf": 16, "first": "number"}),
            "{out}"
        );
    });
}

/// bpy_extras.object_utils.world_to_camera_view, as Blender's Python gives it: reference values
/// from stock Blender 5.3 (bpy_extras/object_utils.py) for a perspective camera with shift,
/// sensor_fit VERTICAL and a scaled object, an ortho camera, and a point behind both.
#[test]
fn world_to_camera_view_matches_blender() {
    shared_engine(|eng| {
        let mut s = Session::new(eng, "teartest-script-math-w2cv");
        let out = s.script(
            r#"import { world_to_camera_view } from 'bpy_extras.object_utils';
const s = C.scene;
s.render.resolution_x = 1920; s.render.resolution_y = 1080; s.render.pixel_aspect_x = 1.0; s.render.pixel_aspect_y = 1.0;
const cd = D.cameras.new('P'); cd.lens = 42.0; cd.sensor_fit = 'VERTICAL'; cd.sensor_height = 20.0; cd.shift_x = 0.13; cd.shift_y = -0.07;
const p = D.objects.new('P', cd); s.collection.objects.link(p);
p.location = [3.0, -4.0, 2.5]; p.rotation_euler = [1.1, 0.2, 0.7]; p.scale = [1.5, 0.8, 2.0];
const od = D.cameras.new('O'); od.type = 'ORTHO'; od.ortho_scale = 7.5; od.shift_x = -0.1;
const o = D.objects.new('O', od); s.collection.objects.link(o);
o.location = [-2.0, 1.0, 6.0]; o.rotation_euler = [0.3, -0.4, 2.0];
C.view_layer.update();
const pts = [Vector([0.5, 1.0, 0.25]), Vector([-1.2, 2.0, 1.0]), Vector([6.0, -8.0, 4.0])];
return { persp: pts.flatMap((v) => world_to_camera_view(s, p, v).toArray()), ortho: pts.flatMap((v) => world_to_camera_view(s, o, v).toArray()),
  global: typeof globalThis.world_to_camera_view };"#,
        );
        // Blender 5.3: world_to_camera_view(scene, obj, coord) for each point.
        #[rustfmt::skip]
        let persp = [
            0.7837589979171753, 0.8383601307868958, 5.725781440734863,
            0.5827252864837646, 1.1945600509643555, 7.109139442443848,
            0.560243546962738, 0.9842762351036072, -5.0903143882751465,
        ];
        #[rustfmt::skip]
        let ortho = [
            0.1736803948879242, -0.3573845326900482, 4.000725269317627,
            0.41117194294929504, -0.09728579968214035, 4.276091575622559,
            -0.9177167415618896, -0.11414207518100739, -3.566136360168457,
        ];
        assert_floats(&out, "persp", &persp, 1e-6);
        assert_floats(&out, "ortho", &ortho, 1e-6);
        assert_eq!(out["global"], json!("undefined"), "{out}");
    });
}
