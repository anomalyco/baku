//! Batch 5 of crates/ba-bl-ops against stock Blender 5.3 as a live differential oracle.
//!
//! Every case builds the same scene on both sides, calls the operator, and dumps the observable
//! result: the sequencer's strips and the scene action's F-curves, the freestyle modifier ranges
//! and keying sets, asset tag polls, custom properties with their UI metadata, batch-renamed
//! names, the clip constraint bake's object action, and the poll status. The two dumps must match
//! to 1e-5.
//!
//! Sequences that need media (sound strips, a movie strip, a multicam strip, a movie clip with
//! tracking markers) are built once by stock Blender into a fixture .blend, which both sides open:
//! a script may not create file-backed strips itself. Everything else is built by both sides.
//!
//! Stock runs ~/opt/blender/blender -b --factory-startup (BA_STOCK_BLENDER overrides), built from
//! the same 5.3.0 sources the ports were read from. GPU-free.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::{NativeEngine, shared_engine};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Stock Blender: BA_STOCK_BLENDER, default ~/opt/blender/blender.
fn stock_blender() -> PathBuf {
    let stock = std::env::var_os("BA_STOCK_BLENDER")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("opt/blender/blender")
        });
    assert!(
        stock.is_file(),
        "stock Blender not found at {} (set BA_STOCK_BLENDER)",
        stock.display()
    );
    stock
}

/// The dump both sides produce. Kept parallel in the two languages.
const PREAMBLE_PY: &str = r#"
import bpy, json

RESULT = None

def box(name, size, loc=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)):
    sx, sy, sz = size
    verts = [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz),
             (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = rot
    ob.scale = scale
    return ob

def select(names, active=None):
    for ob in bpy.context.scene.objects:
        ob.select_set(ob.name in names)
    bpy.context.view_layer.objects.active = bpy.data.objects[active] if active else None

def run_op(op, **kw):
    if not op.poll():
        return ["POLL_FAILED"]
    try:
        return list(op(**kw))
    except Exception as error:
        message = str(error)
        if message.startswith("Error: "):
            message = message[len("Error: "):]
        return ["ERROR", message.splitlines()[0] if message else ""]

class _LiveCtx:
    """The context an operator sees in a sequencer UI: active_strip and selected_strips follow
    the editor, not a fixed override. bpy.ops can only pin them headless, so an operator whose
    execute reads context.active_strip again after changing it runs through its own class
    method here, live stock code with the context a real session has."""

    def __init__(self, scene):
        self.scene = scene

    @property
    def sequencer_scene(self):
        return self.scene

    @property
    def active_strip(self):
        se = self.scene.sequence_editor
        return se.active_strip if se else None

    @property
    def selected_strips(self):
        se = self.scene.sequence_editor
        return [s for s in se.strips if s.select] if se else []

    def __getattr__(self, name):
        return getattr(bpy.context, name)

def run_live(operator, **kw):
    import types
    cls = getattr(bpy.types, operator)
    instance = types.SimpleNamespace(**kw)
    context = _LiveCtx(bpy.context.scene)
    if not cls.poll(context):
        return ["POLL_FAILED"]
    return list(cls.execute(instance, context))

def freestyle_setup():
    bpy.context.scene.render.use_freestyle = True
    bpy.context.view_layer.use_freestyle = True
    return bpy.context.view_layer.freestyle_settings.linesets.new("LineSet")

def edit_prop(name):
    bpy.types.WM_OT_properties_edit._old_prop_name = [name]

def rename_action(**kw):
    action = {"name": "", "type": "REPLACE", "set_method": "SUFFIX", "set_name": "",
              "strip_chars": set(), "strip_part": set(), "replace_src": "", "replace_dst": "",
              "replace_match_case": False, "use_replace_regex_src": False,
              "use_replace_regex_dst": False, "case_method": "UPPER",
              "op_add": False, "op_remove": False}
    action.update(kw)
    return action

def rename_data_sequence(only_selected):
    import types

    class SequencerCtx:
        mode = "OBJECT"
        scene = bpy.context.scene
        sequencer_scene = bpy.context.scene
        space_data = types.SimpleNamespace(type="SEQUENCE_EDITOR")
        selected_strips = [s for s in bpy.context.scene.sequence_editor.strips if s.select]

    seq, attr, descr = bpy.types.WM_OT_batch_rename._data_from_context(
        SequencerCtx(), "SEQUENCE_STRIP", only_selected)
    bpy.types.WM_OT_batch_rename._data = (seq, attr, descr)

def seq_ctx():
    scene = bpy.context.scene
    se = scene.sequence_editor
    return bpy.context.temp_override(
        scene=scene,
        sequencer_scene=scene,
        active_strip=se.active_strip if se else None,
        selected_strips=[s for s in se.strips if s.select] if se else [],
        strips=list(se.strips) if se else [],
    )

def rename_data(data_type, data_source='SELECT'):
    seq, attr, descr = bpy.types.WM_OT_batch_rename._data_from_context(
        bpy.context, data_type, data_source == 'SELECT')
    bpy.types.WM_OT_batch_rename._data = (seq, attr, descr)

def _v(value):
    if value is None:
        return None
    try:
        return [float(x) for x in value]
    except TypeError:
        return value

def _plain(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    try:
        return [float(x) for x in value]
    except TypeError:
        return str(value)

def _id_props(item):
    out = {}
    for key in item.keys():
        try:
            ui = item.id_properties_ui(key).as_dict()
        except Exception:
            ui = {}
        out[key] = {"value": _plain(item[key]), "ui": {k: _plain(v) for k, v in ui.items()}}
    return {k: out[k] for k in sorted(out)}

def _fcurves(adt):
    if adt is None or adt.action is None:
        return None
    action = adt.action
    bag = None
    slot = adt.action_slot
    if slot is not None:
        for layer in action.layers:
            for st in layer.strips:
                bag = st.channelbag(slot)
                if bag:
                    break
            if bag:
                break
    curves = []
    if bag is not None:
        for curve in bag.fcurves:
            curves.append({"data_path": curve.data_path, "array_index": curve.array_index,
                           "keys": [[float(k.co[0]), float(k.co[1])] for k in curve.keyframe_points]})
    return {"name": action.name, "fcurves": curves}

def _strip(s):
    out = {"name": s.name, "type": s.type, "channel": s.channel,
           "left": float(s.left_handle), "right": float(s.right_handle),
           "duration": float(s.duration), "blend_alpha": float(s.blend_alpha),
           "select": bool(s.select)}
    try:
        out["volume"] = float(s.volume)
    except AttributeError:
        pass
    try:
        out["use_deinterlace"] = bool(s.use_deinterlace)
    except AttributeError:
        pass
    try:
        out["multicam_source"] = int(s.multicam_source)
    except AttributeError:
        pass
    return out

def _modifiers(coll):
    out = []
    for m in coll:
        target = getattr(m, "target", None)
        out.append({"name": m.name, "type": m.type, "range_min": float(m.range_min),
                    "range_max": float(m.range_max),
                    "target": target.name if target else None})
    return out

def _mesh(me):
    if me is None:
        return None
    attrs = {}
    for name in ("freestyle_edge", "freestyle_face"):
        attr = me.attributes.get(name)
        if attr is not None:
            attrs[name] = [1 if d.value else 0 for d in attr.data]
    return {"name": me.name, "verts": len(me.vertices), "edges": len(me.edges),
            "polys": len(me.polygons),
            "coords": [float(c) for v in me.vertices for c in v.co],
            "vselect": [1 if v.select else 0 for v in me.vertices],
            "eselect": [1 if e.select else 0 for e in me.edges],
            "pselect": [1 if p.select else 0 for p in me.polygons],
            "ehide": [1 if e.hide else 0 for e in me.edges],
            "phide": [1 if p.hide else 0 for p in me.polygons],
            "attrs": attrs}

def _object(o):
    cons = []
    for c in o.constraints:
        clip = getattr(c, "clip", None)
        target = getattr(c, "target", None)
        cons.append({"name": c.name, "type": c.type,
                     "use_active_clip": bool(getattr(c, "use_active_clip", False)),
                     "use_3d_position": bool(getattr(c, "use_3d_position", False)),
                     "clip": clip.name if clip else None,
                     "target": target.name if target else None})
    return {"name": o.name, "type": o.type,
            "parent": o.parent.name if o.parent else None,
            "location": _v(o.location), "rotation_mode": o.rotation_mode,
            "rotation_euler": _v(o.rotation_euler),
            "rotation_quaternion": _v(o.rotation_quaternion), "scale": _v(o.scale),
            "matrix_world": [float(x) for row in o.matrix_world for x in row],
            "selected": bool(o.select_get()),
            "mesh": _mesh(o.data) if o.type == "MESH" else None,
            "constraints": cons, "id_props": _id_props(o),
            "data_id_props": _id_props(o.data) if o.data is not None else {},
            "action": _fcurves(o.animation_data)}

def dump():
    bpy.context.view_layer.update()
    scene = bpy.context.scene
    vl = bpy.context.view_layer
    se = scene.sequence_editor
    keying_sets = []
    for ks in scene.keying_sets:
        keying_sets.append({
            "idname": ks.bl_idname, "label": ks.bl_label, "description": ks.bl_description,
            "paths": [{"data_path": p.data_path, "array_index": p.array_index,
                       "id": p.id.name if p.id else None, "id_type": p.id_type}
                      for p in ks.paths]})
    linesets = []
    if vl.use_freestyle:
        for ls in vl.freestyle_settings.linesets:
            linestyle = ls.linestyle
            linesets.append({"name": ls.name,
                             "linestyle": linestyle.name if linestyle else None,
                             "color": _modifiers(linestyle.color_modifiers) if linestyle else [],
                             "alpha": _modifiers(linestyle.alpha_modifiers) if linestyle else [],
                             "thickness": _modifiers(linestyle.thickness_modifiers) if linestyle else []})
    return {
        "scene": {"name": scene.name, "frame": scene.frame_current,
                  "fps": scene.render.fps, "fps_base": float(scene.render.fps_base),
                  "camera": scene.camera.name if scene.camera else None,
                  "active_clip": scene.active_clip.name if scene.active_clip else None,
                  "use_freestyle": bool(scene.render.use_freestyle),
                  "vl_freestyle": bool(vl.use_freestyle),
                  "keying_sets": keying_sets, "linesets": linesets},
        "strips": [_strip(s) for s in se.strips] if se else None,
        "strips_all": [_strip(s) for s in se.strips_all] if se else None,
        "active_strip": se.active_strip.name if se and se.active_strip else None,
        "action": _fcurves(scene.animation_data),
        "objects": [_object(o) for o in sorted(scene.objects, key=lambda o: o.name)],
        "data": {"objects": sorted(o.name for o in bpy.data.objects),
                 "meshes": sorted(m.name for m in bpy.data.meshes),
                 "materials": sorted(m.name for m in bpy.data.materials),
                 "collections": sorted(c.name for c in bpy.data.collections),
                 "scenes": sorted(s.name for s in bpy.data.scenes),
                 "actions": sorted(a.name for a in bpy.data.actions),
                 "markers": [m.name for m in scene.timeline_markers]},
        "status": RESULT,
    }
"#;

const PREAMBLE_JS: &str = r#"
let RESULT = null;

const freestyleSetup = () => {
  C.scene.render.use_freestyle = true;
  C.view_layer.use_freestyle = true;
  return C.view_layer.freestyle_settings.linesets.new("LineSet");
};
const renameAction = (kw) => Object.assign({
  name: "", type: "REPLACE", set_method: "SUFFIX", set_name: "",
  strip_chars: [], strip_part: [], replace_src: "", replace_dst: "",
  replace_match_case: false, use_replace_regex_src: false,
  use_replace_regex_dst: false, case_method: "UPPER",
  op_add: false, op_remove: false,
}, kw === undefined ? {} : kw);
const _box = (name, size, loc, rot, scale) => {
  const sx = size[0], sy = size[1], sz = size[2];
  const verts = [[-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
    [-sx, -sy, sz], [sx, -sy, sz], [sx, sy, sz], [-sx, sy, sz]];
  const faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
  const me = D.meshes.new(name);
  me.from_pydata(verts, [], faces);
  me.update();
  const ob = D.objects.new(name, me);
  C.scene.collection.objects.link(ob);
  ob.location = loc || [0.0, 0.0, 0.0];
  ob.rotation_euler = rot || [0.0, 0.0, 0.0];
  ob.scale = scale || [1.0, 1.0, 1.0];
  return ob;
};
const _select = (names, active) => {
  for (const ob of C.scene.objects) { ob.select_set(names.indexOf(ob.name) >= 0); }
  C.view_layer.objects.active = active ? D.objects.get(active) : null;
};
const run = (op, kw) => {
  if (!op.poll()) { return ["POLL_FAILED"]; }
  try {
    return op(kw === undefined ? {} : kw);
  } catch (error) {
    let message = String(error && error.message || error);
    if (message.indexOf("Error: ") === 0) { message = message.slice(7); }
    return ["ERROR", message.split("\n")[0]];
  }
};
const _attr = (item, name, fallback) => {
  try {
    const value = item[name];
    return value === undefined ? fallback : value;
  } catch (error) {
    return fallback;
  }
};
const _vec = (value) => {
  if (value === null || value === undefined) { return null; }
  if (typeof value === "number" || typeof value === "string" || typeof value === "boolean") { return value; }
  if (typeof value.toArray === "function") { return value.toArray().map(Number); }
  const out = [];
  for (let i = 0; i < value.length; i++) { out.push(Number(value[i])); }
  return out;
};
const _plain = (value) => {
  if (value === null || value === undefined) { return null; }
  if (typeof value === "boolean" || typeof value === "number" || typeof value === "string") { return value; }
  if (typeof value.toArray === "function" && value.__mu === undefined) { return value.toArray().map(Number); }
  if (Array.isArray(value)) { return value.map((item) => (typeof item === "boolean" ? item : Number(item))); }
  if (typeof value.length === "number") { return _vec(value); }
  return String(value);
};
const _keys = (object) => Object.keys(object).sort();
const _idProps = (item) => {
  if (!item) { return {}; }
  const out = {};
  for (const entry of item.items()) {
    let ui = {};
    try { ui = item.id_properties_ui(entry[0]).as_dict(); } catch (error) { ui = {}; }
    const plain = {};
    for (const key of _keys(ui)) { plain[key] = _plain(ui[key]); }
    out[entry[0]] = { value: _plain(entry[1]), ui: plain };
  }
  const sorted = {};
  for (const key of _keys(out)) { sorted[key] = out[key]; }
  return sorted;
};
const _channelbag = (adt) => {
  const slot = adt.action_slot;
  if (!adt.action || !slot) { return null; }
  for (const layer of adt.action.layers) {
    for (const strip of layer.strips) {
      const bag = strip.channelbag(slot);
      if (bag) { return bag; }
    }
  }
  return null;
};
const _fcurves = (adt) => {
  if (!adt || !adt.action) { return null; }
  const bag = _channelbag(adt);
  const fcurves = [];
  if (bag) {
    for (const fc of bag.fcurves) {
      const keys = [];
      for (const k of fc.keyframe_points) { keys.push([Number(k.co[0]), Number(k.co[1])]); }
      fcurves.push({ data_path: fc.data_path, array_index: fc.array_index, keys: keys });
    }
  }
  return { name: adt.action.name, fcurves: fcurves };
};
const _strip = (s) => {
  const out = {
    name: s.name, type: s.type, channel: s.channel,
    left: Number(s.left_handle), right: Number(s.right_handle),
    duration: Number(s.duration), blend_alpha: Number(s.blend_alpha),
    select: !!s.select,
  };
  const volume = _attr(s, "volume", undefined);
  if (volume !== undefined) { out.volume = Number(volume); }
  const deinterlace = _attr(s, "use_deinterlace", undefined);
  if (deinterlace !== undefined) { out.use_deinterlace = !!deinterlace; }
  const multicam = _attr(s, "multicam_source", undefined);
  if (multicam !== undefined) { out.multicam_source = Number(multicam); }
  return out;
};
const _modifiers = (coll) => {
  const out = [];
  for (const m of coll) {
    const target = _attr(m, "target", null);
    out.push({ name: m.name, type: m.type, range_min: Number(m.range_min),
      range_max: Number(m.range_max), target: target ? target.name : null });
  }
  return out;
};
const _mesh = (me) => {
  if (!me) { return null; }
  const attrs = {};
  for (const name of ["freestyle_edge", "freestyle_face"]) {
    const attr = me.attributes.get(name);
    if (attr) {
      const values = [];
      for (const d of attr.data) { values.push(d.value ? 1 : 0); }
      attrs[name] = values;
    }
  }
  const coords = [];
  for (const v of me.vertices) { coords.push(Number(v.co[0]), Number(v.co[1]), Number(v.co[2])); }
  const vselect = [];
  for (const v of me.vertices) { vselect.push(v.select ? 1 : 0); }
  const eselect = [];
  const ehide = [];
  for (const e of me.edges) { eselect.push(e.select ? 1 : 0); ehide.push(e.hide ? 1 : 0); }
  const pselect = [];
  const phide = [];
  for (const p of me.polygons) { pselect.push(p.select ? 1 : 0); phide.push(p.hide ? 1 : 0); }
  return { name: me.name, verts: me.vertices.length, edges: me.edges.length,
    polys: me.polygons.length, coords: coords, vselect: vselect, eselect: eselect,
    pselect: pselect, ehide: ehide, phide: phide, attrs: attrs };
};
const _object = (o) => {
  const cons = [];
  for (const c of o.constraints) {
    const clip = _attr(c, "clip", null);
    const target = _attr(c, "target", null);
    cons.push({ name: c.name, type: c.type,
      use_active_clip: !!_attr(c, "use_active_clip", false),
      use_3d_position: !!_attr(c, "use_3d_position", false),
      clip: clip ? clip.name : null, target: target ? target.name : null });
  }
  const matrix = [];
  for (const row of o.matrix_world.toArray()) { for (let i = 0; i < 4; i++) { matrix.push(Number(row[i])); } }
  return {
    name: o.name, type: o.type, parent: o.parent ? o.parent.name : null,
    location: _vec(o.location), rotation_mode: o.rotation_mode,
    rotation_euler: _vec(o.rotation_euler), rotation_quaternion: _vec(o.rotation_quaternion),
    scale: _vec(o.scale), matrix_world: matrix, selected: !!o.select_get(),
    mesh: o.type === "MESH" ? _mesh(o.data) : null,
    constraints: cons, id_props: _idProps(o),
    data_id_props: o.data ? _idProps(o.data) : {},
    action: _fcurves(o.animation_data),
  };
};
const _sortedNames = (items) => {
  const list = [];
  for (const item of items) { list.push(item.name); }
  list.sort();
  return list;
};
function dump() {
  C.view_layer.update();
  const scene = C.scene;
  const vl = C.view_layer;
  const se = scene.sequence_editor;
  const keying_sets = [];
  for (const ks of scene.keying_sets) {
    const paths = [];
    for (const p of ks.paths) {
      paths.push({ data_path: p.data_path, array_index: p.array_index,
        id: p.id ? p.id.name : null, id_type: p.id_type });
    }
    keying_sets.push({ idname: ks.bl_idname, label: ks.bl_label,
      description: ks.bl_description, paths: paths });
  }
  const linesets = [];
  if (vl.use_freestyle) {
    for (const ls of vl.freestyle_settings.linesets) {
      const linestyle = ls.linestyle;
      linesets.push({ name: ls.name, linestyle: linestyle ? linestyle.name : null,
        color: linestyle ? _modifiers(linestyle.color_modifiers) : [],
        alpha: linestyle ? _modifiers(linestyle.alpha_modifiers) : [],
        thickness: linestyle ? _modifiers(linestyle.thickness_modifiers) : [] });
    }
  }
  const strips = se ? Array.from(se.strips).map(_strip) : null;
  const strips_all = se ? Array.from(se.strips_all).map(_strip) : null;
  const objects = [];
  const scene_objects = [];
  for (const o of scene.objects) { scene_objects.push(o); }
  scene_objects.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  for (const o of scene_objects) { objects.push(_object(o)); }
  const markers = [];
  for (const m of scene.timeline_markers) { markers.push(m.name); }
  return {
    scene: { name: scene.name, frame: scene.frame_current,
      fps: scene.render.fps, fps_base: Number(scene.render.fps_base),
      camera: scene.camera ? scene.camera.name : null,
      active_clip: scene.active_clip ? scene.active_clip.name : null,
      use_freestyle: !!scene.render.use_freestyle,
      vl_freestyle: !!vl.use_freestyle,
      keying_sets: keying_sets, linesets: linesets },
    strips: strips, strips_all: strips_all,
    active_strip: se && se.active_strip ? se.active_strip.name : null,
    action: _fcurves(scene.animation_data),
    objects: objects,
    data: { objects: _sortedNames(D.objects), meshes: _sortedNames(D.meshes),
      materials: _sortedNames(D.materials), collections: _sortedNames(D.collections),
      scenes: _sortedNames(D.scenes), actions: _sortedNames(D.actions),
      markers: markers },
    status: RESULT,
  };
}
"#;

/// Compare two dumps structurally, numbers to 1e-5.
fn assert_same(path: &str, ba: &Value, stock: &Value) {
    match (ba, stock) {
        (Value::Object(a), Value::Object(b)) => {
            let mut ak: Vec<&String> = a.keys().collect();
            let mut bk: Vec<&String> = b.keys().collect();
            ak.sort();
            bk.sort();
            assert_eq!(ak, bk, "{path}");
            for key in ak {
                assert_same(&format!("{path}.{key}"), &a[key], &b[key]);
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(
                a.len(),
                b.len(),
                "{path}: ba {} items vs stock {} items",
                a.len(),
                b.len()
            );
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_same(&format!("{path}[{i}]"), x, y);
            }
        }
        (Value::Bool(a), Value::Bool(b)) => assert_eq!(a, b, "{path}"),
        (Value::String(a), Value::String(b)) => assert_eq!(a, b, "{path}"),
        (Value::Null, Value::Null) => {}
        _ => {
            let (Some(a), Some(b)) = (ba.as_f64(), stock.as_f64()) else {
                panic!("{path}: ba {ba} vs stock {stock}");
            };
            assert!((a - b).abs() < 1e-5, "{path}: ba {a} vs stock {b}");
        }
    }
}

fn ours(
    eng: &mut NativeEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    fixture: Option<&Path>,
    js: &str,
) -> Value {
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    handlers
        .dispatch("session.reset", &json!({}), eng, state, cfg, &specs)
        .expect("session.reset");
    if let Some(path) = fixture {
        handlers
            .dispatch(
                "session.open",
                &json!({ "path": path.to_string_lossy() }),
                eng,
                state,
                cfg,
                &specs,
            )
            .unwrap_or_else(|error| panic!("session.open failed: {error:?}"));
    }
    let code = format!("{PREAMBLE_JS}\n{js}\nreturn dump();");
    let value = handlers
        .dispatch(
            "script.run",
            &json!({ "code": code }),
            eng,
            state,
            cfg,
            &specs,
        )
        .unwrap_or_else(|error| panic!("our run failed: {error:?}\n{js}"));
    if value.get("result").is_some_and(|result| !result.is_null()) {
        return value["result"].clone();
    }
    let path = value
        .get("result_file")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("script.run gave no result: {value}"));
    serde_json::from_str(&std::fs::read_to_string(path).expect("read result_file")).unwrap()
}

/// Stock Blender's dump for a case, on an empty factory file or on the fixture.
fn theirs(stock: &Path, dir: &Path, name: &str, fixture: Option<&Path>, py: &str) -> Value {
    let script = dir.join(format!("{name}.py"));
    let setup = match fixture {
        Some(path) => format!(
            "bpy.ops.wm.open_mainfile(filepath={})",
            json!(path.to_string_lossy())
        ),
        None => "bpy.ops.wm.read_factory_settings(use_empty=True)".to_string(),
    };
    let source = format!(
        "{PREAMBLE_PY}\nimport bpy\n{setup}\n{py}\nprint('BL_OPS_JSON ' + json.dumps(dump(), sort_keys=True))\n"
    );
    std::fs::write(&script, source).unwrap();
    let out = Command::new(stock)
        // A stock Blender loads its own libs: cargo test puts our no-Python libusd_ms
        // on LD_LIBRARY_PATH, which must not shadow the binary's own.
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("BLENDER_SYSTEM_RESOURCES")
        .env_remove("BLENDER_SYSTEM_SCRIPTS")
        .env_remove("BLENDER_SYSTEM_DATAFILES")
        .env_remove("BLENDER_SYSTEM_PYTHON")
        .env_remove("OCIO")
        .args([
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
        ])
        .arg(&script)
        .output()
        .expect("run stock Blender");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "stock Blender failed for {name}: {text}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("BL_OPS_JSON "))
        .unwrap_or_else(|| panic!("no BL_OPS_JSON from stock Blender for {name}: {text}"));
    serde_json::from_str(line).unwrap()
}

/// Run one case against both, compare the dumps, return ours for the case's own assertions.
#[allow(clippy::too_many_arguments)]
fn parity(
    eng: &mut NativeEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    dir: &Path,
    stock: &Path,
    fixture: Option<&Path>,
    name: &str,
    py: &str,
    js: &str,
) -> Value {
    let want = theirs(stock, dir, name, fixture, py);
    let got = ours(eng, state, cfg, fixture, js);
    assert_same(name, &got, &want);
    got
}

/// The media and sequence fixture both sides open: a WAV, a four-frame MP4, sound/movie/multicam/
/// effect strips, a tracking clip with one track of four markers, a camera, a camera-solver and a
/// follow-track object, and a freestyle target. Built by stock Blender, once per run.
fn build_fixture(stock: &Path, dir: &Path) -> PathBuf {
    let blend = dir.join("b5-fixture.blend");
    let script = dir.join("build-fixture.py");
    let source = format!(
        r#"
import bpy, math, os, struct, wave

DIR = {dir}
WAV = os.path.join(DIR, "beep.wav")
MP4 = os.path.join(DIR, "clip-0001-0004.mp4")
BLEND = {blend}

with wave.open(WAV, "wb") as handle:
    handle.setnchannels(1)
    handle.setsampwidth(2)
    handle.setframerate(44100)
    handle.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * t / 44100)))
                                for t in range(44100)))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 1
scene.cycles.use_denoising = False
scene.render.resolution_x = 16
scene.render.resolution_y = 16
scene.render.resolution_percentage = 100
scene.frame_start = 1
scene.frame_end = 4
scene.render.image_settings.media_type = "VIDEO"
scene.render.image_settings.file_format = "FFMPEG"
scene.render.ffmpeg.format = "MPEG4"
scene.render.ffmpeg.codec = "H264"
scene.render.filepath = os.path.join(DIR, "clip-")
camera_data = bpy.data.cameras.new("RenderCam")
render_camera = bpy.data.objects.new("RenderCam", camera_data)
scene.collection.objects.link(render_camera)
render_camera.location = (0.0, 0.0, 5.0)
scene.camera = render_camera
world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.2, 0.4, 0.8, 1.0)
bpy.ops.render.render(animation=True)
if not os.path.isfile(MP4):
    raise SystemExit("stock Blender did not write " + MP4)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 24
scene.frame_current = 10
se = scene.sequence_editor_create()
s1 = se.strips.new_sound("S1", WAV, channel=1, frame_start=1)
s1.select = True
s2 = se.strips.new_sound("S2", WAV, channel=2, frame_start=12)
s2.select = True
s3 = se.strips.new_sound("S3", WAV, channel=1, frame_start=40)
s3.select = False
mv = se.strips.new_movie("MV", MP4, channel=3, frame_start=1)
mv.select = False
mc = se.strips.new_effect("MC", "MULTICAM", channel=4, frame_start=1, length=30)
mc.select = False
fx = se.strips.new_effect("FX", "COLOR", channel=5, frame_start=1, length=30)
fx.select = False
se.active_strip = s1

clip = bpy.data.movieclips.load(MP4)
scene.active_clip = clip
track = clip.tracking.tracks.new(name="T1")
for frame, x, y in ((1, 0.10, 0.10), (2, 0.15, 0.12), (3, 0.20, 0.14), (4, 0.25, 0.16)):
    track.markers.insert_frame(frame=frame, co=(x, y))

camera_data = bpy.data.cameras.new("Camera")
camera = bpy.data.objects.new("Camera", camera_data)
scene.collection.objects.link(camera)
camera.location = (4.0, -3.0, 2.0)
camera.rotation_euler = (1.1, 0.0, 0.9)
scene.camera = camera

solver = bpy.data.objects.new("Solver", None)
scene.collection.objects.link(solver)
solver.constraints.new("CAMERA_SOLVER").use_active_clip = True
follower = bpy.data.objects.new("Follower", None)
scene.collection.objects.link(follower)
follow = follower.constraints.new("FOLLOW_TRACK")
follow.use_3d_position = True
follow.use_active_clip = True
target = bpy.data.objects.new("Target", None)
scene.collection.objects.link(target)
target.location = (2.0, 1.0, 0.0)

for ob in scene.objects:
    ob.select_set(False)
bpy.ops.wm.save_as_mainfile(filepath=BLEND)
"#,
        dir = json!(dir.to_string_lossy()),
        blend = json!(blend.to_string_lossy()),
    );
    std::fs::write(&script, source).unwrap();
    let out = Command::new(stock)
        // A stock Blender loads its own libs: cargo test puts our no-Python libusd_ms
        // on LD_LIBRARY_PATH, which must not shadow the binary's own.
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("BLENDER_SYSTEM_RESOURCES")
        .env_remove("BLENDER_SYSTEM_SCRIPTS")
        .env_remove("BLENDER_SYSTEM_DATAFILES")
        .env_remove("BLENDER_SYSTEM_PYTHON")
        .env_remove("OCIO")
        .args([
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
        ])
        .arg(&script)
        .output()
        .expect("run stock Blender fixture builder");
    assert!(
        out.status.success(),
        "fixture builder failed: {}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        blend.is_file(),
        "fixture .blend missing at {}",
        blend.display()
    );
    blend
}

/// The whole batch in one engine: stock Blender loads once per side and every case reopens the
/// fixture, so the operators see the same starting state.
#[test]
fn batch_five_operators_match_stock_blender() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b5_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let fixture = build_fixture(&stock, &dir);
    shared_engine(move |eng| {
        let mut state = SessionState::new("teartest-bl-ops-b5");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let mut case = |name: &str, fixture: Option<&Path>, py: &str, js: &str| -> Value {
            parity(
                eng, &mut state, &mut cfg, &dir, &stock, fixture, name, py, js,
            )
        };
        let fx = Some(fixture.as_path());

        // sequencer.fades_add: both sound strips, one second in and out.
        case(
            "fades_sound_in_out",
            fx,
            "with seq_ctx():\n    RESULT = run_op(bpy.ops.sequencer.fades_add, type='IN_OUT', duration_seconds=1.0)",
            "RESULT = run(bpy.ops.sequencer.fades_add, {type: 'IN_OUT', duration_seconds: 1.0});",
        );
        // sequencer.fades_add: a visual strip's blend_alpha, out only, half a second.
        case(
            "fades_effect_out",
            fx,
            "se = bpy.context.scene.sequence_editor\nfor s in se.strips:\n    s.select = s.name == 'FX'\nwith seq_ctx():\n    RESULT = run_op(bpy.ops.sequencer.fades_add, type='OUT', duration_seconds=0.5)",
            "const se = C.scene.sequence_editor;\nfor (const s of se.strips) { s.select = s.name === 'FX'; }\nRESULT = run(bpy.ops.sequencer.fades_add, {type: 'OUT', duration_seconds: 0.5});",
        );
        // sequencer.fades_add: from the time cursor to each overlapping strip's end.
        case(
            "fades_cursor_from",
            fx,
            "se = bpy.context.scene.sequence_editor\nfor s in se.strips:\n    s.select = s.name == 'MV'\nbpy.context.scene.frame_set(3)\nwith seq_ctx():\n    RESULT = run_op(bpy.ops.sequencer.fades_add, type='CURSOR_FROM')",
            "const se = C.scene.sequence_editor;\nfor (const s of se.strips) { s.select = s.name === 'MV'; }\nC.scene.frame_set(3);\nRESULT = run(bpy.ops.sequencer.fades_add, {type: 'CURSOR_FROM'});",
        );
        // sequencer.fades_clear: the fade curves go and the strip value returns to 1.
        case(
            "fades_clear",
            fx,
            "se = bpy.context.scene.sequence_editor\nfor s in se.strips:\n    s.select = s.name == 'FX'\nwith seq_ctx():\n    first = run_op(bpy.ops.sequencer.fades_add, type='OUT', duration_seconds=0.5)\n    second = run_op(bpy.ops.sequencer.fades_clear)\nRESULT = [first, second]",
            "const se = C.scene.sequence_editor;\nfor (const s of se.strips) { s.select = s.name === 'FX'; }\nconst first = run(bpy.ops.sequencer.fades_add, {type: 'OUT', duration_seconds: 0.5});\nRESULT = [first, run(bpy.ops.sequencer.fades_clear)];",
        );
        // sequencer.crossfade_sounds: two overlapping sound strips.
        case(
            "crossfade_sounds",
            fx,
            "se = bpy.context.scene.sequence_editor\nfor s in se.strips:\n    s.select = s.name in {'S1', 'S2'}\nse.active_strip = se.strips['S1']\nwith seq_ctx():\n    RESULT = run_op(bpy.ops.sequencer.crossfade_sounds)",
            "const se = C.scene.sequence_editor;\nfor (const s of se.strips) { s.select = s.name === 'S1' || s.name === 'S2'; }\nse.active_strip = se.strips.get('S1');\nRESULT = run(bpy.ops.sequencer.crossfade_sounds);",
        );
        // sequencer.crossfade_sounds: three selected sound strips are refused.
        case(
            "crossfade_three",
            fx,
            "se = bpy.context.scene.sequence_editor\nfor s in se.strips:\n    s.select = s.name in {'S1', 'S2', 'S3'}\nse.active_strip = se.strips['S1']\nwith seq_ctx():\n    RESULT = run_op(bpy.ops.sequencer.crossfade_sounds)",
            "const se = C.scene.sequence_editor;\nfor (const s of se.strips) { s.select = s.name === 'S1' || s.name === 'S2' || s.name === 'S3'; }\nse.active_strip = se.strips.get('S1');\nRESULT = run(bpy.ops.sequencer.crossfade_sounds);",
        );
        // sequencer.split_multicam: split at the current frame and switch camera.
        case(
            "split_multicam",
            fx,
            "se = bpy.context.scene.sequence_editor\nfor s in se.strips:\n    s.select = s.name == 'MC'\nse.active_strip = se.strips['MC']\nbpy.context.scene.frame_set(10)\nRESULT = run_live(\"SEQUENCER_OT_split_multicam\", camera=2)",
            "const se = C.scene.sequence_editor;\nfor (const s of se.strips) { s.select = s.name === 'MC'; }\nse.active_strip = se.strips.get('MC');\nC.scene.frame_set(10);\nRESULT = run(bpy.ops.sequencer.split_multicam, {camera: 2});",
        );
        // sequencer.split_multicam: a camera at or past the strip's channel is a no-op.
        case(
            "split_multicam_noop",
            fx,
            "se = bpy.context.scene.sequence_editor\nfor s in se.strips:\n    s.select = s.name == 'MC'\nse.active_strip = se.strips['MC']\nbpy.context.scene.frame_set(10)\nRESULT = run_live(\"SEQUENCER_OT_split_multicam\", camera=4)",
            "const se = C.scene.sequence_editor;\nfor (const s of se.strips) { s.select = s.name === 'MC'; }\nse.active_strip = se.strips.get('MC');\nC.scene.frame_set(10);\nRESULT = run(bpy.ops.sequencer.split_multicam, {camera: 4});",
        );
        // sequencer.deinterlace_selected_movies: only the selected movie strip changes.
        case(
            "deinterlace_movies",
            fx,
            "se = bpy.context.scene.sequence_editor\nfor s in se.strips:\n    s.select = s.name in {'MV', 'S1'}\nwith seq_ctx():\n    RESULT = run_op(bpy.ops.sequencer.deinterlace_selected_movies)",
            "const se = C.scene.sequence_editor;\nfor (const s of se.strips) { s.select = s.name === 'MV' || s.name === 'S1'; }\nRESULT = run(bpy.ops.sequencer.deinterlace_selected_movies);",
        );
        // The sequencer operators on an empty sequencer: no strips is a reported error.
        case(
            "sequencer_polls_empty",
            None,
            "with seq_ctx():\n    RESULT = [run_op(bpy.ops.sequencer.fades_add), run_op(bpy.ops.sequencer.fades_clear),\n              run_op(bpy.ops.sequencer.crossfade_sounds), run_op(bpy.ops.sequencer.split_multicam),\n              run_op(bpy.ops.sequencer.deinterlace_selected_movies)]",
            "RESULT = [run(bpy.ops.sequencer.fades_add), run(bpy.ops.sequencer.fades_clear),\n  run(bpy.ops.sequencer.crossfade_sounds), run(bpy.ops.sequencer.split_multicam),\n  run(bpy.ops.sequencer.deinterlace_selected_movies)];",
        );

        // scene.freestyle_fill_range_by_selection: camera-space distances of selected meshes.
        case(
            "freestyle_camera_range",
            None,
            r#"
scene = bpy.context.scene
lineset = freestyle_setup()
lineset.linestyle.color_modifiers.new("Dist", "DISTANCE_FROM_CAMERA")
box("A", (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))
box("B", (0.5, 0.5, 0.5), (-1.0, 2.0, 1.0))
camera_data = bpy.data.cameras.new("Camera")
camera = bpy.data.objects.new("Camera", camera_data)
scene.collection.objects.link(camera)
camera.location = (4.0, -3.0, 2.0)
camera.rotation_euler = (1.1, 0.0, 0.9)
scene.camera = camera
select(["A", "B"], "A")
RESULT = run_op(bpy.ops.scene.freestyle_fill_range_by_selection, type="COLOR", name="Dist")
"#,
            r#"
const scene = C.scene;
const lineset = freestyleSetup();
lineset.linestyle.color_modifiers.new("Dist", "DISTANCE_FROM_CAMERA");
_box("A", [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);
_box("B", [0.5, 0.5, 0.5], [-1.0, 2.0, 1.0]);
const camera = D.objects.new("Camera", D.cameras.new("Camera"));
scene.collection.objects.link(camera);
camera.location = [4.0, -3.0, 2.0];
camera.rotation_euler = [1.1, 0.0, 0.9];
scene.camera = camera;
_select(["A", "B"], "A");
RESULT = run(bpy.ops.scene.freestyle_fill_range_by_selection, {type: "COLOR", name: "Dist"});
"#,
        );
        // scene.freestyle_fill_range_by_selection: world-space distances from a target object.
        case(
            "freestyle_object_range",
            None,
            r#"
scene = bpy.context.scene
lineset = freestyle_setup()
modifier = lineset.linestyle.thickness_modifiers.new("Dist", "DISTANCE_FROM_OBJECT")
target = box("Target", (0.25, 0.25, 0.25), (2.0, 1.0, 0.0))
modifier.target = target
box("B", (0.5, 0.5, 0.5), (-1.0, 2.0, 1.0))
select(["B"], "B")
RESULT = run_op(bpy.ops.scene.freestyle_fill_range_by_selection, type="THICKNESS", name="Dist")
"#,
            r#"
const scene = C.scene;
const lineset = freestyleSetup();
const modifier = lineset.linestyle.thickness_modifiers.new("Dist", "DISTANCE_FROM_OBJECT");
const target = _box("Target", [0.25, 0.25, 0.25], [2.0, 1.0, 0.0]);
modifier.target = target;
_box("B", [0.5, 0.5, 0.5], [-1.0, 2.0, 1.0]);
_select(["B"], "B");
RESULT = run(bpy.ops.scene.freestyle_fill_range_by_selection, {type: "THICKNESS", name: "Dist"});
"#,
        );
        // scene.freestyle_fill_range_by_selection: the edit-mesh branch reads selected vertices.
        case(
            "freestyle_edit_range",
            None,
            r#"
scene = bpy.context.scene
lineset = freestyle_setup()
lineset.linestyle.alpha_modifiers.new("Dist", "DISTANCE_FROM_OBJECT")
target = box("Target", (0.25, 0.25, 0.25), (2.0, 1.0, 0.0))
lineset.linestyle.alpha_modifiers["Dist"].target = target
box("B", (0.75, 0.5, 0.25), (-1.0, 2.0, 1.0))
select(["B"], "B")
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
RESULT = run_op(bpy.ops.scene.freestyle_fill_range_by_selection, type="ALPHA", name="Dist")
"#,
            r#"
const scene = C.scene;
const lineset = freestyleSetup();
lineset.linestyle.alpha_modifiers.new("Dist", "DISTANCE_FROM_OBJECT");
const target = _box("Target", [0.25, 0.25, 0.25], [2.0, 1.0, 0.0]);
lineset.linestyle.alpha_modifiers.get("Dist").target = target;
_box("B", [0.75, 0.5, 0.25], [-1.0, 2.0, 1.0]);
_select(["B"], "B");
bpy.ops.object.mode_set({mode: "EDIT"});
bpy.ops.mesh.select_all({action: "SELECT"});
RESULT = run(bpy.ops.scene.freestyle_fill_range_by_selection, {type: "ALPHA", name: "Dist"});
"#,
        );
        // scene.freestyle_fill_range_by_selection: no camera is a reported error.
        case(
            "freestyle_no_camera",
            None,
            r#"
lineset = freestyle_setup()
lineset.linestyle.color_modifiers.new("Dist", "DISTANCE_FROM_CAMERA")
box("B", (0.5, 0.5, 0.5), (0.0, 0.0, 0.0))
select(["B"], "B")
RESULT = run_op(bpy.ops.scene.freestyle_fill_range_by_selection, type="COLOR", name="Dist")
"#,
            r#"
const lineset = freestyleSetup();
lineset.linestyle.color_modifiers.new("Dist", "DISTANCE_FROM_CAMERA");
_box("B", [0.5, 0.5, 0.5], [0.0, 0.0, 0.0]);
_select(["B"], "B");
RESULT = run(bpy.ops.scene.freestyle_fill_range_by_selection, {type: "COLOR", name: "Dist"});
"#,
        );
        // scene.freestyle_fill_range_by_selection: an empty active object cannot poll.
        case(
            "freestyle_poll_empty_object",
            None,
            r#"
lineset = freestyle_setup()
lineset.linestyle.color_modifiers.new("Dist", "DISTANCE_FROM_CAMERA")
empty = bpy.data.objects.new("Empty", None)
bpy.context.scene.collection.objects.link(empty)
select([], "Empty")
RESULT = run_op(bpy.ops.scene.freestyle_fill_range_by_selection, type="COLOR", name="Dist")
"#,
            r#"
const lineset = freestyleSetup();
lineset.linestyle.color_modifiers.new("Dist", "DISTANCE_FROM_CAMERA");
const empty = D.objects.new("Empty", null);
C.scene.collection.objects.link(empty);
_select([], "Empty");
RESULT = run(bpy.ops.scene.freestyle_fill_range_by_selection, {type: "COLOR", name: "Dist"});
"#,
        );
        // scene.freestyle_add_edge_marks_to_keying_set: the active keying set is created.
        case(
            "freestyle_edge_marks",
            None,
            r#"
ob = box("Marked", (1.0, 1.0, 1.0))
mesh = ob.data
attribute = mesh.attributes.new("freestyle_edge", "BOOLEAN", "EDGE")
for index in (1, 3):
    mesh.edges[index].select = True
    attribute.data[index].value = True
for index in (0, 2):
    mesh.edges[index].select = False
select(["Marked"], "Marked")
RESULT = run_op(bpy.ops.scene.freestyle_add_edge_marks_to_keying_set)
"#,
            r#"
const ob = _box("Marked", [1.0, 1.0, 1.0]);
const mesh = ob.data;
const attribute = mesh.attributes.new("freestyle_edge", "BOOLEAN", "EDGE");
for (const index of [1, 3]) {
  mesh.edges[index].select = true;
  attribute.data[index].value = true;
}
for (const index of [0, 2]) {
  mesh.edges[index].select = false;
}
_select(["Marked"], "Marked");
RESULT = run(bpy.ops.scene.freestyle_add_edge_marks_to_keying_set);
"#,
        );
        // scene.freestyle_add_face_marks_to_keying_set: paths append to an existing keying set.
        case(
            "freestyle_face_marks_existing_set",
            None,
            r#"
ob = box("Marked", (1.0, 1.0, 1.0))
mesh = ob.data
attribute = mesh.attributes.new("freestyle_face", "BOOLEAN", "FACE")
for index in (0, 4):
    mesh.polygons[index].select = True
    attribute.data[index].value = True
for index in (1, 2, 3, 5):
    mesh.polygons[index].select = False
keying_set = bpy.context.scene.keying_sets.new(idname="ExistingSet", name="Existing Set")
select(["Marked"], "Marked")
RESULT = run_op(bpy.ops.scene.freestyle_add_face_marks_to_keying_set)
"#,
            r#"
const ob = _box("Marked", [1.0, 1.0, 1.0]);
const mesh = ob.data;
const attribute = mesh.attributes.new("freestyle_face", "BOOLEAN", "FACE");
for (const index of [0, 4]) {
  mesh.polygons[index].select = true;
  attribute.data[index].value = true;
}
for (const index of [1, 2, 3, 5]) {
  mesh.polygons[index].select = false;
}
const keying_set = C.scene.keying_sets.new("ExistingSet", "Existing Set");
_select(["Marked"], "Marked");
RESULT = run(bpy.ops.scene.freestyle_add_face_marks_to_keying_set);
"#,
        );
        // scene.freestyle_add_edge_marks_to_keying_set: a non-mesh active object cannot poll.
        case(
            "freestyle_marks_poll",
            None,
            r#"
empty = bpy.data.objects.new("Empty", None)
bpy.context.scene.collection.objects.link(empty)
select([], "Empty")
RESULT = run_op(bpy.ops.scene.freestyle_add_edge_marks_to_keying_set)
"#,
            r#"
const empty = D.objects.new("Empty", null);
C.scene.collection.objects.link(empty);
_select([], "Empty");
RESULT = run(bpy.ops.scene.freestyle_add_edge_marks_to_keying_set);
"#,
        );
        // asset.tag_add / asset.tag_remove: no asset browser in a background session, so both
        // polls refuse exactly as stock's do.
        case(
            "asset_tags_poll",
            None,
            r#"
RESULT = [run_op(bpy.ops.asset.tag_add), run_op(bpy.ops.asset.tag_remove)]
"#,
            r#"
RESULT = [run(bpy.ops.asset.tag_add), run(bpy.ops.asset.tag_remove)];
"#,
        );
        // clip.constraint_to_fcurve: a camera solver bakes the clip's motion into keyframes.
        case(
            "clip_camera_solver",
            fx,
            r#"
select(["Solver"], "Solver")
RESULT = run_op(bpy.ops.clip.constraint_to_fcurve)
"#,
            r#"
_select(["Solver"], "Solver");
RESULT = run(bpy.ops.clip.constraint_to_fcurve);
"#,
        );
        // clip.constraint_to_fcurve: a 3D follow-track keeps the matrix and drops the constraint.
        case(
            "clip_follow_track_3d",
            fx,
            r#"
select(["Follower"], "Follower")
RESULT = run_op(bpy.ops.clip.constraint_to_fcurve)
"#,
            r#"
_select(["Follower"], "Follower");
RESULT = run(bpy.ops.clip.constraint_to_fcurve);
"#,
        );
        // clip.constraint_to_fcurve: an object without a tracking constraint reports an error.
        case(
            "clip_no_constraint",
            fx,
            r#"
select(["Target"], "Target")
RESULT = run_op(bpy.ops.clip.constraint_to_fcurve)
"#,
            r#"
_select(["Target"], "Target");
RESULT = run(bpy.ops.clip.constraint_to_fcurve);
"#,
        );
        // clip.constraint_to_fcurve: a camera solver with no clip reports an error.
        case(
            "clip_no_clip",
            fx,
            r#"
bpy.context.scene.active_clip = None
select(["Solver"], "Solver")
RESULT = run_op(bpy.ops.clip.constraint_to_fcurve)
"#,
            r#"
C.scene.active_clip = null;
_select(["Solver"], "Solver");
RESULT = run(bpy.ops.clip.constraint_to_fcurve);
"#,
        );

        // wm.properties_add: the first Add Property makes "prop", the next "prop1".
        case(
            "properties_add_twice",
            None,
            r#"
box("A", (1.0, 1.0, 1.0))
select(["A"], "A")
RESULT = [run_op(bpy.ops.wm.properties_add, data_path="object"),
          run_op(bpy.ops.wm.properties_add, data_path="object")]
"#,
            r#"
_box("A", [1.0, 1.0, 1.0]);
_select(["A"], "A");
RESULT = [run(bpy.ops.wm.properties_add, {data_path: "object"}),
  run(bpy.ops.wm.properties_add, {data_path: "object"})];
"#,
        );
        // wm.properties_add: a property on the object's data-block.
        case(
            "properties_add_mesh",
            None,
            r#"
box("A", (1.0, 1.0, 1.0))
select(["A"], "A")
RESULT = run_op(bpy.ops.wm.properties_add, data_path="object.data")
"#,
            r#"
_box("A", [1.0, 1.0, 1.0]);
_select(["A"], "A");
RESULT = run(bpy.ops.wm.properties_add, {data_path: "object.data"});
"#,
        );
        // wm.properties_remove: a named custom property goes, its UI data with it.
        case(
            "properties_remove",
            None,
            r#"
ob = box("A", (1.0, 1.0, 1.0))
select(["A"], "A")
ob["p"] = 1
ob["q"] = "x"
RESULT = run_op(bpy.ops.wm.properties_remove, data_path="object", property_name="p")
"#,
            r#"
const ob = _box("A", [1.0, 1.0, 1.0]);
_select(["A"], "A");
ob["p"] = 1;
ob["q"] = "x";
RESULT = run(bpy.ops.wm.properties_remove, {data_path: "object", property_name: "p"});
"#,
        );
        // wm.properties_edit: an int becomes a float with the full UI metadata.
        case(
            "properties_edit_float",
            None,
            r#"
ob = box("A", (1.0, 1.0, 1.0))
select(["A"], "A")
ob["p"] = 3
edit_prop("p")
RESULT = run_op(bpy.ops.wm.properties_edit, data_path="object", property_name="p",
                property_type="FLOAT", description="hello",
                min_float=0.0, max_float=10.0, soft_min_float=1.0, soft_max_float=9.0,
                use_soft_limits=True, precision=2, step_float=0.5,
                default_float=[2.25] + [0.0] * 31, subtype="FACTOR",
                is_overridable_library=True)
"#,
            r#"
const ob = _box("A", [1.0, 1.0, 1.0]);
_select(["A"], "A");
ob["p"] = 3;
RESULT = run(bpy.ops.wm.properties_edit, {data_path: "object", property_name: "p",
  property_type: "FLOAT", description: "hello",
  min_float: 0.0, max_float: 10.0, soft_min_float: 1.0, soft_max_float: 9.0,
  use_soft_limits: true, precision: 2, step_float: 0.5,
  default_float: [2.25].concat(new Array(31).fill(0.0)), subtype: "FACTOR",
  is_overridable_library: true});
"#,
        );
        // wm.properties_edit: a float array becomes an int array of the chosen length.
        case(
            "properties_edit_int_array",
            None,
            r#"
ob = box("A", (1.0, 1.0, 1.0))
select(["A"], "A")
ob["p"] = [0.5, 1.5, 2.5]
edit_prop("p")
RESULT = run_op(bpy.ops.wm.properties_edit, data_path="object", property_name="p",
                property_type="INT_ARRAY", array_length=4,
                min_int=-3, max_int=3, soft_min_int=-2, soft_max_int=2,
                use_soft_limits=False, step_int=2,
                default_int=[7, 8, 9, 4] + [0] * 28, description="ints")
"#,
            r#"
const ob = _box("A", [1.0, 1.0, 1.0]);
_select(["A"], "A");
ob["p"] = [0.5, 1.5, 2.5];
RESULT = run(bpy.ops.wm.properties_edit, {data_path: "object", property_name: "p",
  property_type: "INT_ARRAY", array_length: 4,
  min_int: -3, max_int: 3, soft_min_int: -2, soft_max_int: 2,
  use_soft_limits: false, step_int: 2,
  default_int: [7, 8, 9, 4].concat(new Array(28).fill(0)), description: "ints"});
"#,
        );
        // wm.properties_edit: an int becomes a boolean.
        case(
            "properties_edit_bool",
            None,
            r#"
ob = box("A", (1.0, 1.0, 1.0))
select(["A"], "A")
ob["p"] = 3
edit_prop("p")
RESULT = run_op(bpy.ops.wm.properties_edit, data_path="object", property_name="p",
                property_type="BOOL", description="flag",
                default_bool=[True] + [False] * 31)
"#,
            r#"
const ob = _box("A", [1.0, 1.0, 1.0]);
_select(["A"], "A");
ob["p"] = 3;
RESULT = run(bpy.ops.wm.properties_edit, {data_path: "object", property_name: "p",
  property_type: "BOOL", description: "flag",
  default_bool: [true].concat(new Array(31).fill(false))});
"#,
        );
        // wm.properties_edit: an int becomes its decimal string.
        case(
            "properties_edit_string",
            None,
            r#"
ob = box("A", (1.0, 1.0, 1.0))
select(["A"], "A")
ob["p"] = 42
edit_prop("p")
RESULT = run_op(bpy.ops.wm.properties_edit, data_path="object", property_name="p",
                property_type="STRING", description="text", default_string="x")
"#,
            r#"
const ob = _box("A", [1.0, 1.0, 1.0]);
_select(["A"], "A");
ob["p"] = 42;
RESULT = run(bpy.ops.wm.properties_edit, {data_path: "object", property_name: "p",
  property_type: "STRING", description: "text", default_string: "x"});
"#,
        );
        // wm.properties_edit: the Python type takes a literal, never eval.
        case(
            "properties_edit_python",
            None,
            r#"
ob = box("A", (1.0, 1.0, 1.0))
select(["A"], "A")
ob["p"] = [1, 2]
edit_prop("p")
RESULT = run_op(bpy.ops.wm.properties_edit, data_path="object", property_name="p",
                property_type="PYTHON", eval_string="[4, 5, 6]")
"#,
            r#"
const ob = _box("A", [1.0, 1.0, 1.0]);
_select(["A"], "A");
ob["p"] = [1, 2];
RESULT = run(bpy.ops.wm.properties_edit, {data_path: "object", property_name: "p",
  property_type: "PYTHON", eval_string: "[4, 5, 6]"});
"#,
        );
        // wm.properties_edit_value: floats, a float array, a boolean and a string.
        case(
            "properties_edit_value_seq",
            None,
            r#"
ob = box("A", (1.0, 1.0, 1.0))
select(["A"], "A")
ob["p"] = 1.5
RESULT = [run_op(bpy.ops.wm.properties_edit_value, data_path="object", property_name="p", eval_string="2.5"),
          run_op(bpy.ops.wm.properties_edit_value, data_path="object", property_name="p", eval_string="[1.5, 2.5]"),
          run_op(bpy.ops.wm.properties_edit_value, data_path="object", property_name="p", eval_string="True"),
          run_op(bpy.ops.wm.properties_edit_value, data_path="object", property_name="p", eval_string="'hi'")]
"#,
            r#"
const ob = _box("A", [1.0, 1.0, 1.0]);
_select(["A"], "A");
ob["p"] = 1.5;
RESULT = [run(bpy.ops.wm.properties_edit_value, {data_path: "object", property_name: "p", eval_string: "2.5"}),
  run(bpy.ops.wm.properties_edit_value, {data_path: "object", property_name: "p", eval_string: "[1.5, 2.5]"}),
  run(bpy.ops.wm.properties_edit_value, {data_path: "object", property_name: "p", eval_string: "True"}),
  run(bpy.ops.wm.properties_edit_value, {data_path: "object", property_name: "p", eval_string: "'hi'"})];
"#,
        );
        // wm.properties_edit_value: a non-literal string is a warning, not an error.
        case(
            "properties_edit_value_bad",
            None,
            r#"
ob = box("A", (1.0, 1.0, 1.0))
select(["A"], "A")
ob["p"] = 2.5
RESULT = run_op(bpy.ops.wm.properties_edit_value, data_path="object", property_name="p", eval_string="1+")
"#,
            r#"
const ob = _box("A", [1.0, 1.0, 1.0]);
_select(["A"], "A");
ob["p"] = 2.5;
RESULT = run(bpy.ops.wm.properties_edit_value, {data_path: "object", property_name: "p", eval_string: "1+"});
"#,
        );

        // wm.batch_rename: a prefix on the selected objects.
        case(
            "batch_rename_selected_prefix",
            None,
            r#"
box("Cube", (1.0, 1.0, 1.0))
box("Box", (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))
box("Keep", (1.0, 1.0, 1.0), (4.0, 0.0, 0.0))
select(["Cube", "Box"], "Box")
rename_data("OBJECT", "SELECT")
RESULT = run_op(bpy.ops.wm.batch_rename, data_type="OBJECT", data_source="SELECT",
                actions=[rename_action(type="SET", set_method="PREFIX", set_name="Pre_")])
"#,
            r#"
_box("Cube", [1.0, 1.0, 1.0]);
_box("Box", [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);
_box("Keep", [1.0, 1.0, 1.0], [4.0, 0.0, 0.0]);
_select(["Cube", "Box"], "Box");
RESULT = run(bpy.ops.wm.batch_rename, {data_type: "OBJECT", data_source: "SELECT",
  actions: [renameAction({type: "SET", set_method: "PREFIX", set_name: "Pre_"})]});
"#,
        );
        // wm.batch_rename: a suffix on every object.
        case(
            "batch_rename_all_suffix",
            None,
            r#"
box("Cube", (1.0, 1.0, 1.0))
box("Box", (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))
rename_data("OBJECT", "ALL")
RESULT = run_op(bpy.ops.wm.batch_rename, data_type="OBJECT", data_source="ALL",
                actions=[rename_action(type="SET", set_method="SUFFIX", set_name="_x")])
"#,
            r#"
_box("Cube", [1.0, 1.0, 1.0]);
_box("Box", [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);
RESULT = run(bpy.ops.wm.batch_rename, {data_type: "OBJECT", data_source: "ALL",
  actions: [renameAction({type: "SET", set_method: "SUFFIX", set_name: "_x"})]});
"#,
        );
        // wm.batch_rename: digits stripped from the end of every sequence strip name.
        case(
            "batch_rename_strip_digits",
            fx,
            r#"
rename_data_sequence(False)
RESULT = run_op(bpy.ops.wm.batch_rename, data_type="SEQUENCE_STRIP", data_source="ALL",
                actions=[rename_action(type="STRIP", strip_chars={"DIGIT"}, strip_part={"END"})])
"#,
            r#"
RESULT = run(bpy.ops.wm.batch_rename, {data_type: "SEQUENCE_STRIP", data_source: "ALL",
  actions: [renameAction({type: "STRIP", strip_chars: ["DIGIT"], strip_part: ["END"]})]});
"#,
        );
        // wm.batch_rename: a literal find/replace is case-insensitive by default.
        case(
            "batch_rename_replace_literal",
            None,
            r#"
box("Cube", (1.0, 1.0, 1.0))
box("cube", (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))
rename_data("OBJECT", "ALL")
RESULT = run_op(bpy.ops.wm.batch_rename, data_type="OBJECT", data_source="ALL",
                actions=[rename_action(type="REPLACE", replace_src="cube", replace_dst="Sphere")])
"#,
            r#"
_box("Cube", [1.0, 1.0, 1.0]);
_box("cube", [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);
RESULT = run(bpy.ops.wm.batch_rename, {data_type: "OBJECT", data_source: "ALL",
  actions: [renameAction({type: "REPLACE", replace_src: "cube", replace_dst: "Sphere"})]});
"#,
        );
        // wm.batch_rename: a regular expression with a group in the replacement.
        case(
            "batch_rename_replace_regex",
            None,
            r#"
box("arm_L", (1.0, 1.0, 1.0))
box("leg_L", (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))
rename_data("OBJECT", "ALL")
RESULT = run_op(bpy.ops.wm.batch_rename, data_type="OBJECT", data_source="ALL",
                actions=[rename_action(type="REPLACE", replace_src="^(.*)_L$",
                                       replace_dst="L_\\1",
                                       use_replace_regex_src=True,
                                       use_replace_regex_dst=True,
                                       replace_match_case=True)])
"#,
            r#"
_box("arm_L", [1.0, 1.0, 1.0]);
_box("leg_L", [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);
RESULT = run(bpy.ops.wm.batch_rename, {data_type: "OBJECT", data_source: "ALL",
  actions: [renameAction({type: "REPLACE", replace_src: "^(.*)_L$",
    replace_dst: "L_\\1", use_replace_regex_src: true,
    use_replace_regex_dst: true, replace_match_case: true})]});
"#,
        );
        // wm.batch_rename: Python's title case, not a naive capitalize.
        case(
            "batch_rename_case_title",
            None,
            r#"
box("cube_001", (1.0, 1.0, 1.0))
box("a1b c-d", (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))
rename_data("OBJECT", "ALL")
RESULT = run_op(bpy.ops.wm.batch_rename, data_type="OBJECT", data_source="ALL",
                actions=[rename_action(type="CASE", case_method="TITLE")])
"#,
            r#"
_box("cube_001", [1.0, 1.0, 1.0]);
_box("a1b c-d", [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);
RESULT = run(bpy.ops.wm.batch_rename, {data_type: "OBJECT", data_source: "ALL",
  actions: [renameAction({type: "CASE", case_method: "TITLE"})]});
"#,
        );
        // wm.batch_rename: every material.
        case(
            "batch_rename_materials",
            None,
            r#"
for name in ("Red", "Green", "Blue"):
    bpy.data.materials.new(name)
rename_data("MATERIAL", "ALL")
RESULT = run_op(bpy.ops.wm.batch_rename, data_type="MATERIAL", data_source="ALL",
                actions=[rename_action(type="SET", set_method="PREFIX", set_name="M_")])
"#,
            r#"
for (const name of ["Red", "Green", "Blue"]) { D.materials.new(name); }
RESULT = run(bpy.ops.wm.batch_rename, {data_type: "MATERIAL", data_source: "ALL",
  actions: [renameAction({type: "SET", set_method: "PREFIX", set_name: "M_"})]});
"#,
        );
        // wm.batch_rename: every mesh data-block.
        case(
            "batch_rename_mesh_data",
            None,
            r#"
box("Cube", (1.0, 1.0, 1.0))
box("Box", (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))
rename_data("MESH", "ALL")
RESULT = run_op(bpy.ops.wm.batch_rename, data_type="MESH", data_source="ALL",
                actions=[rename_action(type="SET", set_method="SUFFIX", set_name="Mesh")])
"#,
            r#"
_box("Cube", [1.0, 1.0, 1.0]);
_box("Box", [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);
RESULT = run(bpy.ops.wm.batch_rename, {data_type: "MESH", data_source: "ALL",
  actions: [renameAction({type: "SET", set_method: "SUFFIX", set_name: "Mesh"})]});
"#,
        );
        // wm.batch_rename: every collection.
        case(
            "batch_rename_collections",
            None,
            r#"
for name in ("Props", "Set"):
    bpy.data.collections.new(name)
rename_data("COLLECTION", "ALL")
RESULT = run_op(bpy.ops.wm.batch_rename, data_type="COLLECTION", data_source="ALL",
                actions=[rename_action(type="CASE", case_method="UPPER")])
"#,
            r#"
for (const name of ["Props", "Set"]) { D.collections.new(name); }
RESULT = run(bpy.ops.wm.batch_rename, {data_type: "COLLECTION", data_source: "ALL",
  actions: [renameAction({type: "CASE", case_method: "UPPER"})]});
"#,
        );
        // wm.batch_rename: the scene itself.
        case(
            "batch_rename_scene",
            None,
            r#"
rename_data("SCENE", "ALL")
RESULT = run_op(bpy.ops.wm.batch_rename, data_type="SCENE", data_source="ALL",
                actions=[rename_action(type="SET", set_method="NEW", set_name="Shot01")])
"#,
            r#"
RESULT = run(bpy.ops.wm.batch_rename, {data_type: "SCENE", data_source: "ALL",
  actions: [renameAction({type: "SET", set_method: "NEW", set_name: "Shot01"})]});
"#,
        );

        // sequencer.fades_add: a fade in only.
        case(
            "fades_effect_in",
            fx,
            r#"
se = bpy.context.scene.sequence_editor
for s in se.strips:
    s.select = s.name == "MV"
bpy.context.scene.frame_set(1)
with seq_ctx():
    RESULT = run_op(bpy.ops.sequencer.fades_add, type="IN", duration_seconds=0.5)
"#,
            r#"
const se = C.scene.sequence_editor;
for (const s of se.strips) { s.select = s.name === "MV"; }
C.scene.frame_set(1);
RESULT = run(bpy.ops.sequencer.fades_add, {type: "IN", duration_seconds: 0.5});
"#,
        );
        // sequencer.fades_add: from each strip's start to the time cursor.
        case(
            "fades_cursor_to",
            fx,
            r#"
se = bpy.context.scene.sequence_editor
for s in se.strips:
    s.select = s.name == "MV"
bpy.context.scene.frame_set(3)
with seq_ctx():
    RESULT = run_op(bpy.ops.sequencer.fades_add, type="CURSOR_TO")
"#,
            r#"
const se = C.scene.sequence_editor;
for (const s of se.strips) { s.select = s.name === "MV"; }
C.scene.frame_set(3);
RESULT = run(bpy.ops.sequencer.fades_add, {type: "CURSOR_TO"});
"#,
        );
        // wm.properties_edit: an int array becomes a float array of the chosen length.
        case(
            "properties_edit_float_array",
            None,
            r#"
ob = box("A", (1.0, 1.0, 1.0))
select(["A"], "A")
ob["p"] = [1, 2]
edit_prop("p")
RESULT = run_op(bpy.ops.wm.properties_edit, data_path="object", property_name="p",
                property_type="FLOAT_ARRAY", array_length=3,
                min_float=-1.0, max_float=1.0, use_soft_limits=False,
                step_float=0.25, precision=4, subtype="TRANSLATION",
                default_float=[0.5, 0.25] + [0.0] * 30, description="vec")
"#,
            r#"
const ob = _box("A", [1.0, 1.0, 1.0]);
_select(["A"], "A");
ob["p"] = [1, 2];
RESULT = run(bpy.ops.wm.properties_edit, {data_path: "object", property_name: "p",
  property_type: "FLOAT_ARRAY", array_length: 3,
  min_float: -1.0, max_float: 1.0, use_soft_limits: false,
  step_float: 0.25, precision: 4, subtype: "TRANSLATION",
  default_float: [0.5, 0.25].concat(new Array(30).fill(0.0)), description: "vec"});
"#,
        );
        // wm.properties_edit: a Python-type value that is not a literal is a warning.
        case(
            "properties_edit_python_bad",
            None,
            r#"
ob = box("A", (1.0, 1.0, 1.0))
select(["A"], "A")
ob["p"] = [1, 2]
edit_prop("p")
RESULT = run_op(bpy.ops.wm.properties_edit, data_path="object", property_name="p",
                property_type="PYTHON", eval_string="1+")
"#,
            r#"
const ob = _box("A", [1.0, 1.0, 1.0]);
_select(["A"], "A");
ob["p"] = [1, 2];
RESULT = run(bpy.ops.wm.properties_edit, {data_path: "object", property_name: "p",
  property_type: "PYTHON", eval_string: "1+"});
"#,
        );
    });
}

/// The 16 batch operators, as the metadata test walks them.
const BATCH_FIVE_IDS: [&str; 16] = [
    "sequencer.fades_add",
    "sequencer.fades_clear",
    "sequencer.crossfade_sounds",
    "sequencer.split_multicam",
    "sequencer.deinterlace_selected_movies",
    "scene.freestyle_fill_range_by_selection",
    "scene.freestyle_add_edge_marks_to_keying_set",
    "scene.freestyle_add_face_marks_to_keying_set",
    "asset.tag_add",
    "asset.tag_remove",
    "clip.constraint_to_fcurve",
    "wm.properties_add",
    "wm.properties_remove",
    "wm.properties_edit",
    "wm.properties_edit_value",
    "wm.batch_rename",
];

/// Stock Blender's live operator RNA for the batch, as one JSON object.
fn stock_operator_metadata(stock: &Path, dir: &Path) -> Value {
    let script = dir.join("b5-operator-metadata.py");
    let source = format!(
        r#"
import bpy, json
ids = {}
out = {{}}
for oid in ids:
    category, name = oid.split(".", 1)
    rna = getattr(getattr(bpy.ops, category), name).get_rna_type()
    props = []
    for p in rna.properties:
        if p.identifier == "rna_type":
            continue
        length = int(getattr(p, "array_length", 0))
        item = {{"name": p.identifier, "type": p.type, "subtype": p.subtype,
                "array_length": length, "required": bool(p.is_required)}}
        if p.type == "ENUM":
            item["items"] = [entry.identifier for entry in p.enum_items]
            item["default"] = p.default
        elif p.type in ("INT", "FLOAT"):
            item["default"] = p.default
            if length:
                item["default_array"] = list(p.default_array)
            item["min"] = getattr(p, "hard_min", None)
            item["max"] = getattr(p, "hard_max", None)
            item["soft_min"] = getattr(p, "soft_min", None)
            item["soft_max"] = getattr(p, "soft_max", None)
        elif p.type == "BOOLEAN":
            item["default"] = bool(p.default)
            if length:
                item["default_array"] = [bool(value) for value in p.default_array]
        elif p.type == "STRING":
            item["default"] = p.default
        props.append(item)
    out[oid] = {{"label": rna.name, "description": rna.description, "props": props}}
print("B5META " + json.dumps(out, sort_keys=True))
"#,
        json!(BATCH_FIVE_IDS)
    );
    std::fs::write(&script, source).unwrap();
    let out = Command::new(stock)
        // A stock Blender loads its own libs: cargo test puts our no-Python libusd_ms
        // on LD_LIBRARY_PATH, which must not shadow the binary's own.
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("BLENDER_SYSTEM_RESOURCES")
        .env_remove("BLENDER_SYSTEM_SCRIPTS")
        .env_remove("BLENDER_SYSTEM_DATAFILES")
        .env_remove("BLENDER_SYSTEM_PYTHON")
        .env_remove("OCIO")
        .args([
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
        ])
        .arg(&script)
        .output()
        .expect("run stock Blender metadata dump");
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("B5META "))
        .unwrap_or_else(|| panic!("no B5META from stock Blender: {text}"));
    serde_json::from_str(line).unwrap()
}

fn numbers_match(ba: &Value, stock: &Value, what: &str) {
    let (Some(a), Some(b)) = (ba.as_f64(), stock.as_f64()) else {
        panic!("{what}: ba {ba} vs stock {stock}");
    };
    assert!((a - b).abs() < 1e-5, "{what}: ba {a} vs stock {b}");
}

#[test]
fn batch_five_metadata_is_the_live_stock_rna() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b5_meta_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let meta = stock_operator_metadata(&stock, &dir);
    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-bl-ops-b5-meta");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let mut describe = |id: &str| -> Value {
            handlers
                .dispatch(
                    "schema.describe",
                    &json!({ "id": id }),
                    eng,
                    &mut state,
                    &mut cfg,
                    &specs,
                )
                .unwrap_or_else(|error| panic!("schema.describe {id}: {error:?}"))
        };
        for id in BATCH_FIVE_IDS {
            let want = &meta[id];
            let got = describe(id);
            assert_eq!(got["kind"], json!("operator"), "{id}");
            let want_headless = ba_bl_ops::find_spec(id)
                .unwrap()
                .context_requirement
                .headless();
            assert_eq!(got["headless_safe"], json!(want_headless), "{id}");
            assert_eq!(got["name"], want["label"], "{id}: label");
            assert_eq!(got["description"], want["description"], "{id}: description");
            let got_params = got["parameters"].as_array().unwrap();
            let want_params = want["props"].as_array().unwrap();
            let got_names: Vec<&str> = got_params
                .iter()
                .map(|p| p["name"].as_str().unwrap())
                .collect();
            let want_names: Vec<&str> = want_params
                .iter()
                .map(|p| p["name"].as_str().unwrap())
                .collect();
            assert_eq!(got_names, want_names, "{id}: properties");
            for wp in want_params {
                let name = wp["name"].as_str().unwrap();
                let gp = got_params
                    .iter()
                    .find(|p| p["name"] == json!(name))
                    .unwrap();
                let what = format!("{id}.{name}");
                assert_eq!(gp["type"], wp["type"], "{what}: type");
                assert_eq!(gp["required"], wp["required"], "{what}: required");
                if wp["type"] == json!("ENUM") {
                    /* stock's subtype items come from a callback that answers per property
                    type and is empty at introspection time; the table holds the FLOAT and
                    FLOAT_ARRAY sets the operator accepts. */
                    if name != "subtype" {
                        assert_eq!(gp["enum"], wp["items"], "{what}: items");
                        assert_eq!(gp["default"], wp["default"], "{what}: default");
                    }
                } else if wp["type"] == json!("COLLECTION") {
                    assert_eq!(gp["default"], json!([]), "{what}: empty collection");
                } else if let Some(want_default) = wp.get("default_array") {
                    let got_default = gp["default"].as_array().unwrap();
                    let want_default = want_default.as_array().unwrap();
                    assert_eq!(got_default.len(), want_default.len(), "{what}: length");
                    for (i, (a, b)) in got_default.iter().zip(want_default).enumerate() {
                        match (a, b) {
                            (Value::Bool(a), Value::Bool(b)) => {
                                assert_eq!(a, b, "{what}[{i}]: default")
                            }
                            _ => numbers_match(a, b, &format!("{what}[{i}]: default")),
                        }
                    }
                    assert_eq!(
                        gp["array_length"],
                        json!(want_default.len()),
                        "{what}: array_length"
                    );
                } else if let Some(want_default) = wp.get("default") {
                    match (&gp["default"], want_default) {
                        (Value::Bool(a), Value::Bool(b)) => {
                            assert_eq!(a, b, "{what}: default")
                        }
                        (Value::String(a), Value::String(b)) => {
                            assert_eq!(a, b, "{what}: default")
                        }
                        (Value::Null, Value::Null) => {}
                        (a, b) => numbers_match(a, b, &format!("{what}: default")),
                    }
                }
                for (key, stock_key) in [
                    ("hard_min", "min"),
                    ("hard_max", "max"),
                    ("soft_min", "soft_min"),
                    ("soft_max", "soft_max"),
                ] {
                    if let Some(want_number) = wp.get(stock_key)
                        && !want_number.is_null()
                    {
                        numbers_match(&gp[key], want_number, &format!("{what}: {key}"));
                    }
                }
            }
        }
        // schema.search finds each operator by id, headless-safe.
        for id in BATCH_FIVE_IDS {
            let found = handlers
                .dispatch(
                    "schema.search",
                    &json!({ "query": id, "category": "operator" }),
                    eng,
                    &mut state,
                    &mut cfg,
                    &specs,
                )
                .unwrap_or_else(|error| panic!("schema.search {id}: {error:?}"));
            let hit = found["items"]
                .as_array()
                .unwrap()
                .iter()
                .find(|item| item["id"] == json!(id))
                .unwrap_or_else(|| panic!("schema.search did not find {id}: {found}"));
            let want_headless = ba_bl_ops::find_spec(id)
                .unwrap()
                .context_requirement
                .headless();
            assert_eq!(hit["headless_safe"], json!(want_headless), "{id}");
        }
    });
    let _ = std::fs::remove_dir_all(&dir);
}

/// wm.batch_rename(data_type='BONE') really renames bones: the pose-mode selected bones, every
/// bone of the armatures being posed, the selected edit bones and every edit bone, each compared
/// with stock Blender 5.3 on the same scene. Stock's execute reads the instance `_data` that only
/// `invoke` fills, so the stock side calls its own `_data_from_context` first, exactly as the
/// other batch-rename cases do.
#[test]
fn batch_rename_bones_match_stock_blender() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b5_bones_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("bones.py");
    let mut source = String::from(PREAMBLE_PY);
    source.push('\n');
    source.push_str(
        r#"
import bpy, json

def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm = bpy.data.armatures.new('Rig')
    ob = bpy.data.objects.new('Rig', arm)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    parent = None
    for name, head, tail in (('Bone', (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
                             ('Bone.001', (0.0, 0.0, 1.0), (0.0, 0.0, 2.0)),
                             ('Other', (1.0, 0.0, 0.0), (1.0, 0.0, 1.0))):
        eb = arm.edit_bones.new(name)
        eb.head = head
        eb.tail = tail
        if parent is not None:
            eb.parent = parent
        parent = eb
    return ob

def names(ob):
    return {"bones": sorted(b.name for b in ob.data.bones),
            "pose": sorted(pb.name for pb in ob.pose.bones)}

out = {}

ob = build()
bpy.ops.object.mode_set(mode='POSE')
for pb in ob.pose.bones:
    pb.select = pb.name in ('Bone', 'Bone.001')
rename_data('BONE', 'SELECT')
out['pose_select'] = {"status": list(bpy.ops.wm.batch_rename(
    data_type='BONE', data_source='SELECT',
    actions=[rename_action(type='SET', set_method='PREFIX', set_name='P_')])), **names(ob)}

ob = build()
bpy.ops.object.mode_set(mode='POSE')
for pb in ob.pose.bones:
    pb.select = False
rename_data('BONE', 'ALL')
out['pose_all'] = {"status": list(bpy.ops.wm.batch_rename(
    data_type='BONE', data_source='ALL',
    actions=[rename_action(type='SET', set_method='SUFFIX', set_name='_x')])), **names(ob)}

ob = build()
bpy.ops.object.mode_set(mode='EDIT')
for eb in ob.data.edit_bones:
    eb.select = eb.name == 'Bone.001'
rename_data('BONE', 'SELECT')
status = list(bpy.ops.wm.batch_rename(
    data_type='BONE', data_source='SELECT',
    actions=[rename_action(type='SET', set_method='SUFFIX', set_name='_e')]))
# Armature.bones is only populated outside edit mode.
bpy.ops.object.mode_set(mode='OBJECT')
out['edit_select'] = {"status": status, **names(ob)}

ob = build()
bpy.ops.object.mode_set(mode='EDIT')
for eb in ob.data.edit_bones:
    eb.select = True
rename_data('BONE', 'ALL')
status = list(bpy.ops.wm.batch_rename(
    data_type='BONE', data_source='ALL',
    actions=[rename_action(type='SET', set_method='PREFIX', set_name='Edit_')]))
bpy.ops.object.mode_set(mode='OBJECT')
out['edit_all'] = {"status": status, **names(ob)}
print('BL_OPS_JSON ' + json.dumps(out, sort_keys=True))
"#,
    );
    std::fs::write(&script, source).unwrap();
    let out = Command::new(&stock)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("BLENDER_SYSTEM_RESOURCES")
        .env_remove("BLENDER_SYSTEM_SCRIPTS")
        .env_remove("BLENDER_SYSTEM_DATAFILES")
        .env_remove("BLENDER_SYSTEM_PYTHON")
        .env_remove("OCIO")
        .args([
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
        ])
        .arg(&script)
        .output()
        .expect("run stock Blender");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "stock bone rename failed: {text}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("BL_OPS_JSON "))
        .unwrap_or_else(|| panic!("no BL_OPS_JSON: {text}"));
    let want: Value = serde_json::from_str(line).unwrap();
    // Pin the stock result so a broken adapter cannot make both sides agree on nothing.
    assert_eq!(
        want["pose_select"]["pose"],
        json!(["Other", "P_Bone", "P_Bone.001"]),
        "{want}"
    );
    assert_eq!(
        want["edit_select"]["bones"],
        json!(["Bone", "Bone.001_e", "Other"]),
        "{want}"
    );

    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-bl-ops-b5-bones");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let cases = [
            (
                "pose_select",
                "POSE",
                "SELECT",
                r#"for (const pb of ob.pose.bones) { pb.select = pb.name === 'Bone' || pb.name === 'Bone.001'; }"#,
                r#"{type: 'SET', set_method: 'PREFIX', set_name: 'P_'}"#,
            ),
            (
                "pose_all",
                "POSE",
                "ALL",
                r#"for (const pb of ob.pose.bones) { pb.select = false; }"#,
                r#"{type: 'SET', set_method: 'SUFFIX', set_name: '_x'}"#,
            ),
            (
                "edit_select",
                "EDIT",
                "SELECT",
                r#"for (const eb of arm.edit_bones) { eb.select = eb.name === 'Bone.001'; }"#,
                r#"{type: 'SET', set_method: 'SUFFIX', set_name: '_e'}"#,
            ),
            (
                "edit_all",
                "EDIT",
                "ALL",
                r#"for (const eb of arm.edit_bones) { eb.select = true; }"#,
                r#"{type: 'SET', set_method: 'PREFIX', set_name: 'Edit_'}"#,
            ),
        ];
        let mut got = serde_json::Map::new();
        for (name, mode, source, select, action) in cases {
            handlers
                .dispatch(
                    "session.reset",
                    &json!({}),
                    eng,
                    &mut state,
                    &mut cfg,
                    &specs,
                )
                .ok();
            let code = format!(
                r#"{PREAMBLE_JS}
const arm = D.armatures.new('Rig');
const ob = D.objects.new('Rig', arm);
C.scene.collection.objects.link(ob);
C.view_layer.objects.active = ob;
ob.select_set(true);
bpy.ops.object.mode_set({{mode: 'EDIT'}});
let parent = null;
for (const [bone_name, head, tail] of [['Bone', [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
  ['Bone.001', [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]],
  ['Other', [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]]]) {{
  const eb = arm.edit_bones.new(bone_name);
  eb.head = head;
  eb.tail = tail;
  if (parent !== null) {{ eb.parent = parent; }}
  parent = eb;
}}
bpy.ops.object.mode_set({{mode: '{mode}'}});
{select}
const status = bpy.ops.wm.batch_rename({{data_type: 'BONE', data_source: '{source}',
  actions: [renameAction({action})]}});
bpy.ops.object.mode_set({{mode: 'OBJECT'}});
const bones = [];
for (const b of ob.data.bones) {{ bones.push(b.name); }}
bones.sort();
const pose = [];
for (const pb of ob.pose.bones) {{ pose.push(pb.name); }}
pose.sort();
return {{status: status, bones: bones, pose: pose}};"#
            );
            let value = handlers
                .dispatch(
                    "script.run",
                    &json!({"code": code}),
                    eng,
                    &mut state,
                    &mut cfg,
                    &specs,
                )
                .unwrap_or_else(|error| panic!("{name} run failed: {error:?}"));
            got.insert(name.to_string(), value["result"].clone());
        }
        for name in ["pose_select", "pose_all", "edit_select", "edit_all"] {
            assert_eq!(
                got[name]["status"], want[name]["status"],
                "{name} status: {got:?}"
            );
            assert_eq!(
                got[name]["bones"], want[name]["bones"],
                "{name} bones: {got:?}"
            );
            assert_eq!(
                got[name]["pose"], want[name]["pose"],
                "{name} pose bones: {got:?}"
            );
        }
    });
}
