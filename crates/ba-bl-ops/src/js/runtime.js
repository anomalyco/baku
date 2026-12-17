/*
 * bl_ops runtime: Blender 5.3 operator metadata, defaults, poll()/call(), context overrides and
 * the helpers every batch shares. The module is one scope: a batch file registers with
 * __bl_register(id, {poll, exec}) without importing anything.
 *
 * The bpy.ops contract it reproduces:
 *   - a callable's defaults are the operator's RNA defaults; a keyword the operator does not
 *     declare throws a TypeError, as bpy does;
 *   - a false poll() throws (bpy raises RuntimeError: poll() failed, context is incorrect);
 *   - a call returns the operator's status set as an array, ["FINISHED"] or ["CANCELLED"]. An
 *     operator that returns no status is a bug in its own body, not a success: the call throws;
 *   - a context override replaces only the documented context members listed in
 *     __BL_OVERRIDE_KEYS (below) and refuses any other key.
 *
 * The registry is writable only while the module is being built: install_specs() runs after the
 * batch files, and from then on register() and install_specs() refuse, so a program cannot
 * install, replace or shadow an operator body or its metadata.
 */
import { Vector, Matrix, Euler, Quaternion } from "mathutils";

let __bl_specs;
const __bl_parse = JSON.parse;
const __bl_impls = new Map();
let __bl_bpy = null;
let __bl_frozen = false;

/* Report-list entries a stock operator emits (a warning about a mesh with no UV map, a skipped
   file, ...). script.run has no report list, so they wait in two buffers:

     __bl_warnings      the last operator call's, for both readers: import bl_ops and read
                        warnings() after the call, and the host reads the same list to forward
                        them into the run's report. bpy.ops starts it empty at each call, as a
                        native operator's report list does; reading it does not clear it, so the
                        host's forward (which runs in the call's finally) leaves the program's
                        own read intact.
     __bl_run_warnings  the whole run's, for a host that takes one drain: drain_warnings().
                        Nothing the program reads is removed from it, so a warning is reported
                        once however many times the program reads its own list. */
let __bl_warnings = [];
let __bl_run_warnings = [];

function __bl_report_warning(message) {
  const line = String(message);
  if (__bl_warnings.length < 20) {
    __bl_warnings.push(line);
  }
  if (__bl_run_warnings.length < 20) {
    __bl_run_warnings.push(line);
  }
}

/* What the last call reported. A copy: the caller reads it, and bpy.ops' own forward (or the
   program) reading it again still finds it. */
function __bl_call_warnings() {
  return __bl_warnings.slice();
}

/* The run's take: every warning this run's operators reported, once, for the host's report. */
function __bl_drain_warnings() {
  const out = __bl_run_warnings;
  __bl_run_warnings = [];
  return out;
}

/* bpy binds itself once, after its own roots exist, so an operator body can reach bpy.ops. */
function __bl_bind(bpy) {
  __bl_bpy = bpy;
}

function __bl_bpy_() {
  if (__bl_bpy === null) {
    throw new Error("bl_ops: bpy is not bound");
  }
  return __bl_bpy;
}

/* The Rust table, installed after the batch files so register() needs no spec. Installing it
   closes the registry: from here on the table and the bodies are the module's own. */
function __bl_install_specs(specs) {
  if (__bl_frozen) {
    throw new Error("bl_ops: the operator registry is closed; install_specs() runs once, at module evaluation");
  }
  __bl_specs = specs;
  __bl_frozen = true;
}

/* The datafiles directories the environment names (BAKU_LIB_DIR, BLENDER_SYSTEM_DATAFILES,
   BLENDER_SYSTEM_RESOURCES), installed from Rust after the batch files, so an operator that
   loads shipped assets finds its distribution's datafiles even when the program is not an
   install (a test binary in a target tree, a daemon started through another program). */
const __bl_datafiles = [];
function __bl_install_datafiles(roots) {
  for (const root of roots) {
    __bl_datafiles.push(root);
  }
}

function __bl_datafile_roots() {
  return __bl_datafiles.slice();
}

/* A batch file's registration, during module evaluation only. After install_specs() the
   registry is closed, so a program cannot add or replace an operator body. */
function __bl_register(id, impl) {
  if (__bl_frozen) {
    throw new Error("bl_ops: the operator registry is closed; '" + id + "' cannot be registered");
  }
  if (typeof id !== "string" || id.indexOf(".") < 0) {
    throw new Error("bl_ops: register() needs a 'category.name' id, got " + id);
  }
  if (impl === null || typeof impl !== "object" || typeof impl.exec !== "function") {
    throw new Error("bl_ops: register('" + id + "') needs an exec function");
  }
  __bl_impls.set(id, impl);
}

function __bl_has(id) {
  return __bl_impls.has(id);
}

function __bl_spec(id) {
  const spec = __bl_specs.get(id);
  if (spec === undefined) {
    throw new Error("bl_ops: no metadata for '" + id + "'");
  }
  // The registry is closed before user code runs. Decode each entry once
  // with the original intrinsic, even if a program later replaces JSON.parse.
  if (typeof spec === "string") {
    const decoded = __bl_parse(spec);
    __bl_specs.set(id, decoded);
    return decoded;
  }
  return spec;
}

/* A vector keyword accepts a sequence or a mathutils vector. */
function __bl_seq(value) {
  if (Array.isArray(value)) {
    return value.slice();
  }
  if (value !== null && typeof value === "object") {
    if (typeof value.toArray === "function") {
      return value.toArray();
    }
    if (typeof value.length === "number") {
      const out = [];
      for (let i = 0; i < value.length; i++) {
        out.push(value[i]);
      }
      return out;
    }
  }
  return null;
}

function __bl_default_of(prop) {
  if (prop.kind === "collection") {
    return [];
  }
  if (prop.array_length > 0) {
    return Array.isArray(prop.default) ? prop.default.slice() : new Array(prop.array_length).fill(0);
  }
  return prop.default;
}

function __bl_clamp(prop, value) {
  if (prop.min !== null && value < prop.min) {
    return prop.min;
  }
  if (prop.max !== null && value > prop.max) {
    return prop.max;
  }
  return value;
}

function __bl_enum_ids(prop) {
  return prop.items.map(function (item) { return item.id; });
}

function __bl_coerce(id, prop, value) {
  const where = "bpy.ops." + id + "()";
  if (prop.kind === "collection") {
    /* An RNA collection property: a list of structs, each given as an object of its fields
       ({name: "a.png"}) or as a bare string, which names it. */
    const list = __bl_seq(value);
    if (list === null) {
      throw new TypeError(where + ": '" + prop.name + "' expects a sequence of objects");
    }
    return list.map(function (item) {
      if (typeof item === "string") {
        return { name: item };
      }
      if (item === null || typeof item !== "object" || Array.isArray(item)) {
        throw new TypeError(where + ": '" + prop.name + "' expects objects or strings");
      }
      return Object.assign({}, item);
    });
  }
  if (prop.kind === "enum") {
    if (prop.is_enum_flag) {
      let list;
      if (typeof value === "string") {
        list = [value];
      } else {
        list = __bl_seq(value);
        if (list === null && value !== null && typeof value === "object") {
          list = Array.from(value);
        }
      }
      if (list === null) {
        throw new TypeError(where + ": enum flag '" + prop.name + "' expects a set of strings");
      }
      const ids = __bl_enum_ids(prop);
      for (const item of list) {
        if (ids.indexOf(String(item)) < 0) {
          throw new TypeError(where + ": '" + item + "' is not an enum item of '" + prop.name + "' (use " + ids.join(", ") + ")");
        }
      }
      return list.map(String);
    }
    const text = String(value);
    const ids = __bl_enum_ids(prop);
    if (ids.indexOf(text) < 0) {
      throw new TypeError(where + ": '" + text + "' is not an enum item of '" + prop.name + "' (use " + ids.join(", ") + ")");
    }
    return text;
  }
  if (prop.array_length > 0) {
    const list = __bl_seq(value);
    if (list === null || list.length !== prop.array_length) {
      throw new TypeError(where + ": '" + prop.name + "' expects " + prop.array_length + " numbers");
    }
    const out = [];
    for (const item of list) {
      const number = Number(item);
      if (!isFinite(number)) {
        throw new TypeError(where + ": '" + prop.name + "' expects numbers");
      }
      out.push(__bl_clamp(prop, prop.kind === "int" ? Math.trunc(number) : number));
    }
    return out;
  }
  if (prop.kind === "bool") {
    return !!value;
  }
  if (prop.kind === "int") {
    const number = Number(value);
    if (!isFinite(number)) {
      throw new TypeError(where + ": '" + prop.name + "' expects an int");
    }
    return __bl_clamp(prop, Math.trunc(number));
  }
  if (prop.kind === "float") {
    const number = Number(value);
    if (!isFinite(number)) {
      throw new TypeError(where + ": '" + prop.name + "' expects a float");
    }
    return __bl_clamp(prop, number);
  }
  if (prop.kind === "string") {
    return String(value);
  }
  return value;
}

/* The context members a caller may override, and nothing else. The first group is the scene
   selection every operator understands (bpy's temp_override names); the second is the pointer
   operators whose poll reads a UI selection need, which a headless session can only supply as an
   override:
     active_object, object, selected_objects, edit_object, particle_system
       the selection, the object being edited and the particle system an operator acts on
       (object.quick_explode's BLEND style passes its own system to particle.new_target);
     id, asset, constraint, nla_strip, animated_id, selected_pose_bones_from_active_object,
     window_manager
       the screen-context pointers the pose-library and animation-slot operators poll
       (asset.assign_action, poselib.*, anim.slot_unassign_from_*), which a background session
       has no way to set, and the window manager whose poselib_previous_action a caller may
       supply for poselib.restore_previous_action. */
const __BL_OVERRIDE_KEYS = [
  "active_object",
  "object",
  "selected_objects",
  "edit_object",
  "particle_system",
  "id",
  "asset",
  "constraint",
  "nla_strip",
  "animated_id",
  "selected_pose_bones_from_active_object",
  "window_manager",
  "space_data",
  "area",
];

/* A context view: everything reads through C, except the members the override replaces. An
   unknown key is refused, as bpy refuses a temp_override member the context type has not got. */
function __bl_context(C, override_) {
  if (override_ === null || override_ === undefined) {
    return C;
  }
  if (typeof override_ !== "object" || Array.isArray(override_)) {
    throw new TypeError("context override must be an object of context members");
  }
  const keys = Object.keys(override_);
  if (keys.length === 0) {
    return C;
  }
  for (const key of keys) {
    if (__BL_OVERRIDE_KEYS.indexOf(key) < 0) {
      throw new TypeError(
        "context override member '" + key + "' is not supported; use " + __BL_OVERRIDE_KEYS.join(", ")
      );
    }
  }
  const active = override_.active_object;
  const object = override_.object;
  const selected = override_.selected_objects;
  const ctx = Object.create(C);
  const active_ = active !== undefined ? active : object;
  if (active_ !== undefined) {
    Object.defineProperty(ctx, "active_object", { configurable: true, get: function () { return active_; } });
  }
  if (object !== undefined) {
    Object.defineProperty(ctx, "object", { configurable: true, get: function () { return object; } });
  }
  if (selected !== undefined) {
    const list = __bl_seq(selected) || [];
    Object.defineProperty(ctx, "selected_objects", { configurable: true, get: function () { return list; } });
    Object.defineProperty(ctx, "selected_editable_objects", {
      configurable: true,
      get: function () { return list.filter(function (ob) { return ob.is_editable; }); },
    });
  }
  for (const key of keys) {
    if (key === "active_object" || key === "object" || key === "selected_objects") {
      continue;
    }
    const value = override_[key];
    Object.defineProperty(ctx, key, { configurable: true, get: function () { return value; } });
  }
  return ctx;
}

function __bl_switchable(mode) {
  return ["EDIT", "SCULPT", "WEIGHT_PAINT", "VERTEX_PAINT", "TEXTURE_PAINT"].includes(mode);
}

function __bl_poll(id, C, D, override_) {
  const impl = __bl_impls.get(id);
  if (impl === undefined) {
    throw new Error("bl_ops: '" + id + "' is not registered");
  }
  if (typeof impl.poll !== "function") {
    return true;
  }
  const ctx = __bl_context(C, override_);
  if (__bl_spec(id).object_mode && ctx === C && __bl_active(C) && __bl_switchable(__bl_active(C).mode)) {
    if (!__bl_active(C).visible_get() || !__bl_bpy_().ops.object.mode_set.poll()) return false;
    const scoped = Object.create(C);
    Object.defineProperty(scoped, "mode", {value:"OBJECT"});
    return !!impl.poll(scoped, D);
  }
  return !!impl.poll(ctx, D);
}

function __bl_call(id, C, D, kwargs, override_) {
  const impl = __bl_impls.get(id);
  if (impl === undefined) {
    throw new Error("bl_ops: '" + id + "' is not registered");
  }
  const spec = __bl_spec(id);
  /* The call's report list starts empty, before any check can throw: a refused argument or a
     false poll reports nothing, and the host's forward after the call must not repeat the
     previous operator's warnings. */
  __bl_warnings = [];
  const supplied = kwargs === null || kwargs === undefined ? {} : kwargs;
  if (typeof supplied !== "object" || Array.isArray(supplied)) {
    throw new TypeError("bpy.ops." + id + "(): operator arguments must be an object");
  }
  const by_name = new Map();
  const props = {};
  for (const prop of spec.props) {
    by_name.set(prop.name, prop);
    props[prop.name] = __bl_default_of(prop);
  }
  const given = new Set();
  for (const name of Object.keys(supplied)) {
    const prop = by_name.get(name);
    if (prop === undefined) {
      throw new TypeError("bpy.ops." + id + "() got an unexpected keyword argument '" + name + "'");
    }
    props[name] = __bl_coerce(id, prop, supplied[name]);
    given.add(name);
  }
  const ctx = __bl_context(C, override_);
  const active = spec.object_mode && ctx === C && __bl_active(C);
  const mode = active && active.mode;
  if (!__bl_switchable(mode) || !active.visible_get() || !__bl_bpy_().ops.object.mode_set.poll()) {
    return __bl_execute(id, impl, ctx, D, props, given);
  }
  const uid = active.session_uid;
  const set = mode => __bl_bpy_().ops.object.mode_set({mode, toggle: false});
  try {
    set("OBJECT");
    return __bl_execute(id, impl, __bl_context(C, override_), D, props, given);
  } finally {
    const current = __bl_active(C);
    if (current && current.session_uid === uid && current.mode === "OBJECT" && __bl_bpy_().ops.object.mode_set.poll()) set(mode);
  }
}

function __bl_execute(id, impl, ctx, D, props, given) {
  if (typeof impl.poll === "function" && !impl.poll(ctx, D)) {
    const error = new Error("Operator bpy.ops." + id + ".poll() failed, context is incorrect");
    error.code = "POLL_FAILED";
    throw error;
  }
  /* bpy.ops flushes the depsgraph before the operator executes, so an operator sees the
     transforms and geometry a script set just before the call; a native call must too. */
  ctx.view_layer.update();
  const status = impl.exec(ctx, D, props, given);
  if (status === undefined || status === null) {
    /* A body that says nothing did not finish: bpy's operators return a set, and a port that
       forgets one must fail loudly rather than claim a success nobody verified. */
    const error = new Error("bl_ops: '" + id + "' returned no status; a native operator returns ['FINISHED'] or ['CANCELLED']");
    error.code = "NO_STATUS";
    throw error;
  }
  if (typeof status === "string") {
    return [status];
  }
  return status;
}

/* --- context ------------------------------------------------------------------------- */

function __bl_active(C) {
  const layer = C.view_layer;
  return layer ? layer.objects.active : null;
}

function __bl_selected(C) {
  const out = [];
  for (const ob of C.view_layer.objects) {
    if (ob.select_get()) {
      out.push(ob);
    }
  }
  return out;
}

/* Context.selected_editable_objects: selected and editable (not overridden from a library). */
function __bl_selected_editable(C) {
  return __bl_selected(C).filter(function (ob) { return ob.is_editable; });
}

/* Context.visible_objects: in the view layer and visible (not hidden by the eye, not excluded). */
function __bl_visible(C) {
  const out = [];
  for (const ob of C.view_layer.objects) {
    if (ob.visible_get()) {
      out.push(ob);
    }
  }
  return out;
}

function __bl_same(a, b) {
  if (a === null || a === undefined || b === null || b === undefined) {
    return false;
  }
  if (a.__h !== undefined && b.__h !== undefined) {
    return a.__h === b.__h;
  }
  return a.name === b.name;
}

function __bl_deselect_all(C) {
  for (const ob of C.view_layer.objects) {
    try {
      ob.select_set(false);
    } catch (error) {
      /* Not selectable in this view layer, as bpy's own select_all skips it. */
    }
  }
}

function __bl_set_active(C, ob) {
  C.view_layer.objects.active = ob;
}

/* --- adding an object, as bpy_extras.object_utils (its headless paths) ------------------ */

/* The operator's matrix: translation from location (or the cursor), rotation from rotation and
   align. The view branch needs a viewport, which a headless session has not. */
function __bl_add_object_align_init(C, props, given) {
  let location;
  if (given.has("location")) {
    location = Matrix.Translation(props.location);
  } else {
    location = Matrix.Translation(C.scene.cursor.location);
  }
  const rotation_set = given.has("rotation");
  let align = props.align;
  if (!rotation_set) {
    /* Stock sets align to the preference whenever rotation was not given. */
    align = C.preferences.edit.object_align;
  }
  let rotation;
  if (align === "WORLD") {
    rotation = Euler(props.rotation, "XYZ").to_matrix().to_4x4();
  } else if (align === "VIEW") {
    const space = C.space_data;
    if (!space || space.type !== "VIEW_3D") {
      throw new Error("add object align 'VIEW' needs a 3D viewport");
    }
    rotation = space.region_3d.view_matrix.to_3x3().inverted().to_4x4();
  } else if (align === "CURSOR") {
    rotation = C.scene.cursor.matrix.to_3x3().to_4x4();
  } else {
    rotation = Euler(props.rotation, "XYZ").to_matrix().to_4x4();
  }
  return location.matmul(rotation);
}

/* bpy_extras.object_utils.object_data_add, headless: link into the active collection, make the
   object the only selected one and the active one, and set its world matrix. */
function __bl_object_data_add(C, D, obdata, props, given) {
  const layer = C.view_layer;
  const layer_collection = C.layer_collection !== null && C.layer_collection !== undefined
    ? C.layer_collection
    : layer.active_layer_collection;
  const scene_collection = layer_collection.collection;
  const matrix = __bl_add_object_align_init(C, props, given);
  __bl_deselect_all(C);
  const name = obdata === null || obdata === undefined ? "Object" : obdata.name;
  const obj_new = D.objects.new(name, obdata);
  scene_collection.objects.link(obj_new);
  obj_new.select_set(true);
  obj_new.matrix_world = matrix;
  layer.objects.active = obj_new;
  if (C.preferences.edit.use_enter_edit_mode) {
    if (obdata && obdata.library === null) {
      const modes = { ARMATURE: "EDIT", CURVE: "EDIT", CURVES: "EDIT", FONT: "EDIT", LATTICE: "EDIT", MESH: "EDIT", META: "EDIT", SURFACE: "EDIT" };
      const mode = modes[obj_new.type];
      if (mode !== undefined) {
        __bl_bpy_().ops.object.mode_set({ mode: mode });
      }
    }
  }
  return obj_new;
}

/* --- Python's random, exactly: Mersenne Twister with CPython's seeding ------------------ */

function __bl_random(seed) {
  const N = 624;
  const mt = new Uint32Array(N);
  let index = N;

  function init_genrand(s) {
    mt[0] = s >>> 0;
    for (let i = 1; i < N; i++) {
      const prev = mt[i - 1];
      mt[i] = (Math.imul(1812433253, prev ^ (prev >>> 30)) + i) >>> 0;
    }
    index = N;
  }

  /* CPython random_seed: the absolute value as little-endian 32-bit words. */
  function init_by_array(key) {
    init_genrand(19650218);
    let i = 1;
    let j = 0;
    let k = Math.max(N, key.length);
    for (; k; k--) {
      const prev = mt[i - 1];
      mt[i] = ((mt[i] ^ Math.imul(prev ^ (prev >>> 30), 1664525)) + key[j] + j) >>> 0;
      i++;
      j++;
      if (i >= N) {
        mt[0] = mt[N - 1];
        i = 1;
      }
      if (j >= key.length) {
        j = 0;
      }
    }
    for (k = N - 1; k; k--) {
      const prev = mt[i - 1];
      mt[i] = ((mt[i] ^ Math.imul(prev ^ (prev >>> 30), 1566083941)) - i) >>> 0;
      i++;
      if (i >= N) {
        mt[0] = mt[N - 1];
        i = 1;
      }
    }
    mt[0] = 0x80000000;
    index = N;
  }

  function genrand_uint32() {
    if (index >= N) {
      for (let kk = 0; kk < N; kk++) {
        const y = (mt[kk] & 0x80000000) | (mt[(kk + 1) % N] & 0x7fffffff);
        let next = mt[(kk + 397) % N] ^ (y >>> 1);
        if (y & 1) {
          next ^= 0x9908b0df;
        }
        mt[kk] = next >>> 0;
      }
      index = 0;
    }
    let y = mt[index++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  }

  /* random.random(): 53 random bits. */
  function random() {
    const a = genrand_uint32() >>> 5;
    const b = genrand_uint32() >>> 6;
    return (a * 67108864.0 + b) / 9007199254740992.0;
  }

  function uniform(a, b) {
    return a + (b - a) * random();
  }

  /* random.seed(int): the absolute value's 32-bit words, least significant first. */
  function seed_int(value) {
    let n = Math.abs(Math.trunc(value));
    const key = [];
    do {
      key.push(n >>> 0);
      n = Math.floor(n / 4294967296);
    } while (n > 0);
    init_by_array(key);
  }

  seed_int(seed);
  return { random: random, uniform: uniform };
}

/* --- fnmatch, as Python's fnmatchcase ------------------------------------------------ */

const __bl_regex_specials = ".*+?^$()[]{}|\\";

function __bl_regex_escape(ch) {
  return __bl_regex_specials.indexOf(ch) >= 0 ? "\\" + ch : ch;
}

function __bl_fnmatch_regex(pattern) {
  let out = "^";
  let i = 0;
  const n = pattern.length;
  while (i < n) {
    const ch = pattern[i];
    if (ch === "*") {
      out += "[\\s\\S]*";
      i++;
    } else if (ch === "?") {
      out += "[\\s\\S]";
      i++;
    } else if (ch === "[") {
      let j = i + 1;
      let negate = false;
      if (j < n && (pattern[j] === "!" || pattern[j] === "^")) {
        negate = true;
        j++;
      }
      let body = "";
      if (j < n && pattern[j] === "]") {
        body += "\\]";
        j++;
      }
      while (j < n && pattern[j] !== "]") {
        const inner = pattern[j];
        if (inner === "\\" || inner === "^" || inner === "]") {
          body += "\\" + inner;
        } else {
          body += inner;
        }
        j++;
      }
      if (j >= n) {
        out += "\\[";
        i++;
      } else {
        out += "[" + (negate ? "^" : "") + body + "]";
        i = j + 1;
      }
    } else {
      out += __bl_regex_escape(ch);
      i++;
    }
  }
  out += "$";
  return new RegExp(out);
}

function __bl_fnmatch(name, pattern, case_sensitive) {
  const subject = case_sensitive ? name : name.toUpperCase();
  const pat = case_sensitive ? pattern : pattern.toUpperCase();
  return __bl_fnmatch_regex(pat).test(subject);
}

/* --- mathutils.geometry.barycentric_transform ---------------------------------------- */

function __bl_cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function __bl_sub3(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function __bl_dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function __bl_normalized3(v) {
  const length = Math.sqrt(__bl_dot3(v, v));
  if (length === 0.0) {
    return [0.0, 0.0, 0.0];
  }
  return [v[0] / length, v[1] / length, v[2] / length];
}

/* normal_tri_v3 */
function __bl_normal_tri(v1, v2, v3) {
  return __bl_normalized3(__bl_cross3(__bl_sub3(v1, v2), __bl_sub3(v2, v3)));
}

/* ortho_basis_v3v3_v3 */
function __bl_ortho_basis(n) {
  const eps = 1.1920929e-7;
  const f = n[0] * n[0] + n[1] * n[1];
  if (f > eps) {
    const d = 1.0 / Math.sqrt(f);
    const n1 = [n[1] * d, -n[0] * d, 0.0];
    const n2 = [-n[2] * n1[1], n[2] * n1[0], n[0] * n1[1] - n[1] * n1[0]];
    return [n1, n2];
  }
  const n1 = [n[2] < 0.0 ? -1.0 : 1.0, 0.0, 0.0];
  return [n1, [0.0, 1.0, 0.0]];
}

/* axis_dominant_v3_to_m3 then mul_v3_m3v3: the vector in the dominant-axis frame. */
function __bl_to_tri_space(v, normal) {
  const basis = __bl_ortho_basis(normal);
  return [__bl_dot3(basis[0], v), __bl_dot3(basis[1], v), __bl_dot3(normal, v)];
}

function __bl_cross_tri_v2(v1, v2, v3) {
  return (v1[0] - v2[0]) * (v2[1] - v3[1]) + (v1[1] - v2[1]) * (v3[0] - v2[0]);
}

/* transform_point_by_tri_v3, for barycentric_transform(point, a1, a2, a3, b1, b2, b3). */
function __bl_barycentric_transform(point, a1, a2, a3, b1, b2, b3) {
  const no_tar = __bl_normal_tri(b1, b2, b3);
  const no_src = __bl_normal_tri(a1, a2, a3);
  const pt_src_xy = __bl_to_tri_space(point, no_src);
  const t0 = __bl_to_tri_space(a1, no_src);
  const t1 = __bl_to_tri_space(a2, no_src);
  const t2 = __bl_to_tri_space(a3, no_src);
  const w0 = __bl_cross_tri_v2(t1, t2, pt_src_xy);
  const w1 = __bl_cross_tri_v2(t2, t0, pt_src_xy);
  const w2 = __bl_cross_tri_v2(t0, t1, pt_src_xy);
  const total = w0 + w1 + w2;
  let w;
  if (total !== 0.0 && isFinite(w0) && isFinite(w1) && isFinite(w2)) {
    w = [w0 / total, w1 / total, w2 / total];
  } else {
    w = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
  }
  const out = [
    b1[0] * w[0] + b2[0] * w[1] + b3[0] * w[2],
    b1[1] * w[0] + b2[1] * w[1] + b3[1] * w[2],
    b1[2] * w[0] + b2[2] * w[1] + b3[2] * w[2],
  ];
  const cross_tar = __bl_cross3(__bl_sub3(b1, b2), __bl_sub3(b2, b3));
  const area_tar = Math.sqrt(0.5 * Math.sqrt(__bl_dot3(cross_tar, cross_tar)));
  const cross_src = __bl_cross_tri_v2(t0, t1, t2);
  const area_src = Math.sqrt(0.5 * Math.abs(cross_src));
  const z_ofs_src = pt_src_xy[2] - t0[2];
  const scale = area_src === 0.0 ? 0.0 : (z_ofs_src / area_src) * area_tar;
  return Vector([
    out[0] + no_tar[0] * scale,
    out[1] + no_tar[1] * scale,
    out[2] + no_tar[2] * scale,
  ]);
}

export {
  __bl_bind as bind,
  __bl_register as register,
  __bl_has as has,
  __bl_poll as poll,
  __bl_call as call,
  __bl_install_specs as install_specs,
  __bl_object_data_add as object_data_add,
  __bl_add_object_align_init as add_object_align_init,
  __bl_report_warning as report_warning,
  __bl_call_warnings as warnings,
  __bl_drain_warnings as drain_warnings,
};
