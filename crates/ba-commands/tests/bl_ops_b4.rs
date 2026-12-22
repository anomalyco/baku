//! Batch 4 of crates/ba-bl-ops against stock Blender 5.3 as a live differential oracle.
//!
//! Every case builds the same scene on both sides, calls the operator and dumps the observable
//! result: object transforms, actions and their slots, layers, strips, channelbags and F-curve
//! keyframes (frame, value, interpolation, key type), pose-bone channels, bone colors and
//! collections, selection sets, constraints, ID properties and the clipboard. The two dumps
//! must match to 1e-5.
//!
//! Stock runs ~/opt/blender/blender -b --factory-startup (BA_STOCK_BLENDER overrides), built from
//! the same 5.3.0 sources the ports were read from. GPU-free, on the shared engine.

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
import bpy, json, math

def ensure_channelbag(action, slot):
    if len(action.layers):
        layer = action.layers[0]
    else:
        layer = action.layers.new("Layer")
    if len(layer.strips):
        strip = layer.strips[0]
    else:
        strip = layer.strips.new(type='KEYFRAME')
    return strip.channelbag(slot, ensure=True)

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

def armature(name, bones):
    arm = bpy.data.armatures.new(name)
    ob = bpy.data.objects.new(name, arm)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    made = {}
    for bone_name, head, tail, parent in bones:
        eb = arm.edit_bones.new(bone_name)
        eb.head = head
        eb.tail = tail
        if parent:
            eb.parent = made[parent]
        made[bone_name] = eb
    bpy.ops.object.mode_set(mode='POSE')
    return ob, arm

def select(names, active=None):
    for ob in bpy.context.scene.objects:
        ob.select_set(ob.name in names)
    bpy.context.view_layer.objects.active = bpy.data.objects[active] if active else None

def _v(value):
    if value is None:
        return None
    try:
        return [float(x) for x in value]
    except TypeError:
        return value

def _m(value):
    return [float(x) for row in value for x in row]

def _clip():
    return bpy.context.window_manager.clipboard

def _props(item):
    out = {}
    for key in item.keys():
        if key.startswith("ba_"):
            continue
        value = item[key]
        if isinstance(value, (bool, int, float, str)):
            out[key] = value
        else:
            try:
                out[key] = [float(x) for x in value]
            except TypeError:
                out[key] = str(value)
    return {key: out[key] for key in sorted(out)}

def _action(id_data):
    adt = id_data.animation_data
    # No animation data and animation data without an action both mean "no action": headless
    # stock creates the empty animation_data while a transform paste keys nothing, which is not
    # an observable animation result (the action name, slot and curves are).
    if adt is None or adt.action is None:
        return None
    action = adt.action
    fcurves = []
    groups = []
    strip_types = []
    layers = []
    slot = adt.action_slot
    for layer in action.layers:
        layers.append(layer.name)
        for strip in layer.strips:
            strip_types.append(strip.type)
            bag = strip.channelbag(slot) if slot else None
            if bag:
                for group in bag.groups:
                    if group.name not in groups:
                        groups.append(group.name)
                for curve in bag.fcurves:
                    keys = []
                    for k in curve.keyframe_points:
                        keys.append([float(k.co[0]), float(k.co[1]), k.interpolation, k.type])
                    fcurves.append({"data_path": curve.data_path, "array_index": curve.array_index,
                                    "keys": keys})
    return {"action": action.name, "slot": slot.identifier if slot else None,
            "slot_type": slot.target_id_type if slot else None,
            "layers": layers, "strip_types": strip_types,
            "groups": sorted(groups), "fcurves": fcurves}

def _color(bone):
    custom = bone.color.custom
    return {"palette": bone.color.palette,
            "normal": _v(custom.normal), "select": _v(custom.select), "active": _v(custom.active)}

def _pose(ob):
    out = []
    for bone in ob.pose.bones:
        out.append({
            "name": bone.name, "select": bool(bone.select),
            "location": _v(bone.location), "rotation_quaternion": _v(bone.rotation_quaternion),
            "rotation_euler": _v(bone.rotation_euler),
            "rotation_axis_angle": _v(bone.rotation_axis_angle),
            "rotation_mode": bone.rotation_mode, "scale": _v(bone.scale),
            "matrix_basis": _m(bone.matrix_basis),
            "color": _color(bone.bone),
            "collections": sorted(c.name for c in bone.bone.collections),
            "id_props": _props(bone),
        })
    return out

def _object(ob):
    constraints = [{"name": c.name, "type": c.type} for c in ob.constraints]
    return {
        "name": ob.name, "type": ob.type,
        "parent": ob.parent.name if ob.parent else None,
        "location": _v(ob.location), "rotation_mode": ob.rotation_mode,
        "rotation_euler": _v(ob.rotation_euler), "rotation_quaternion": _v(ob.rotation_quaternion),
        "rotation_axis_angle": _v(ob.rotation_axis_angle), "scale": _v(ob.scale),
        "matrix_world": _m(ob.matrix_world), "matrix_basis": _m(ob.matrix_basis),
        "selected": bool(ob.select_get()),
        "id_props": _props(ob),
        "constraints": constraints,
        "pose": _pose(ob) if ob.pose else None,
        "action": _action(ob),
        "data_action": _action(ob.data) if ob.data is not None and ob.type == "ARMATURE" else None,
    }

def _armature(arm):
    collections = []
    for c in arm.collections_all:
        collections.append({
            "name": c.name, "visible": bool(c.is_visible), "solo": bool(c.is_solo),
            "expanded": bool(c.is_expanded),
            "bones": sorted(b.name for b in c.bones),
            "children": sorted(child.name for child in c.children),
            "parent": c.parent.name if c.parent else None,
        })
    collections.sort(key=lambda c: c["name"])
    return {"name": arm.name, "collections": collections,
            "is_solo_active": bool(arm.collections.is_solo_active)}

def _selsets(ob):
    out = []
    for s in ob.selection_sets:
        out.append({"name": s.name, "bones": [b.name for b in s.bone_ids],
                    "is_selected": bool(s.is_selected)})
    return out

def _actions():
    out = []
    for action in sorted(bpy.data.actions, key=lambda a: a.name):
        out.append({"name": action.name, "users": action.users,
                    "fake": bool(action.use_fake_user),
                    "slots": [[s.identifier, s.target_id_type] for s in action.slots]})
    return out

def dump():
    bpy.context.view_layer.update()
    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    return {
        "scene": {"frame": scene.frame_current,
                  "start": scene.frame_start, "end": scene.frame_end,
                  "step": scene.frame_step, "preview": scene.use_preview_range,
                  "preview_start": scene.frame_preview_start,
                  "preview_end": scene.frame_preview_end},
        "active": view_layer.objects.active.name if view_layer.objects.active else None,
        "objects": [_object(ob) for ob in sorted(scene.objects, key=lambda o: o.name)],
        "armatures": [_armature(arm) for arm in sorted(bpy.data.armatures, key=lambda a: a.name)],
        "actions": _actions(),
        "selection_sets": {ob.name: {"active": int(ob.active_selection_set),
                                     "sets": _selsets(ob)}
                           for ob in sorted(scene.objects, key=lambda o: o.name)
                           if ob.type == 'ARMATURE'},
    }
"#;

const PREAMBLE_JS: &str = r#"
const ensure_channelbag = (action, slot) => {
  const layer = action.layers.length ? action.layers[0] : action.layers.new("Layer");
  const strip = layer.strips.length ? layer.strips[0] : layer.strips.new({type: 'KEYFRAME'});
  return strip.channelbag(slot, {ensure: true});
};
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
const _armature = (name, bones) => {
  const arm = D.armatures.new(name);
  const ob = D.objects.new(name, arm);
  C.scene.collection.objects.link(ob);
  C.view_layer.objects.active = ob;
  ob.select_set(true);
  bpy.ops.object.mode_set({mode: 'EDIT'});
  const made = {};
  for (const entry of bones) {
    const eb = arm.edit_bones.new(entry[0]);
    eb.head = entry[1];
    eb.tail = entry[2];
    if (entry[3]) { eb.parent = made[entry[3]]; }
    made[entry[0]] = eb;
  }
  bpy.ops.object.mode_set({mode: 'POSE'});
  return [ob, arm];
};
const _select = (names, active) => {
  for (const ob of C.scene.objects) { ob.select_set(names.indexOf(ob.name) >= 0); }
  C.view_layer.objects.active = active ? D.objects.get(active) : null;
};
const _vec = (value) => {
  if (value === null || value === undefined) { return null; }
  if (typeof value.toArray === "function") { return value.toArray().map(Number); }
  const out = [];
  for (let i = 0; i < value.length; i++) { out.push(Number(value[i])); }
  return out;
};
const _m = (value) => {
  const out = [];
  for (const row of value.toArray()) { for (const x of row) { out.push(Number(x)); } }
  return out;
};
const _clip = () => C.window_manager.clipboard === undefined ? "" : String(C.window_manager.clipboard);
const _props = (item) => {
  const out = {};
  for (const entry of item.items()) {
    if (String(entry[0]).startsWith("ba_")) { continue; }
    const value = entry[1];
    if (typeof value === "boolean" || typeof value === "number" || typeof value === "string") {
      out[entry[0]] = value;
    } else if (Array.isArray(value)) {
      out[entry[0]] = value.map(Number);
    } else {
      out[entry[0]] = String(value);
    }
  }
  const sorted = {};
  for (const key of Object.keys(out).sort()) { sorted[key] = out[key]; }
  return sorted;
};
const _action = (id_data) => {
  const adt = id_data.animation_data;
  /* No animation data and animation data without an action both mean "no action"; see _action
     in the Python preamble. */
  if (!adt || !adt.action) { return null; }
  const action = adt.action;
  const slot = adt.action_slot;
  const fcurves = [];
  let groups = [];
  const strip_types = [];
  const layers = [];
  for (const layer of action.layers) {
    layers.push(layer.name);
    for (const strip of layer.strips) {
      strip_types.push(strip.type);
      const bag = slot ? strip.channelbag(slot) : null;
      if (bag) {
        for (const group of bag.groups) {
          if (groups.indexOf(group.name) < 0) { groups.push(group.name); }
        }
        for (const curve of bag.fcurves) {
          const keys = [];
          for (const k of curve.keyframe_points) {
            keys.push([Number(k.co[0]), Number(k.co[1]), k.interpolation, k.type]);
          }
          fcurves.push({data_path: curve.data_path, array_index: curve.array_index, keys: keys});
        }
      }
    }
  }
  groups.sort();
  return {action: action.name, slot: slot ? slot.identifier : null,
    slot_type: slot ? slot.target_id_type : null,
    layers: layers, strip_types: strip_types, groups: groups, fcurves: fcurves};
};
const _color = (bone) => {
  const custom = bone.color.custom;
  return {palette: bone.color.palette, normal: _vec(custom.normal), select: _vec(custom.select),
    active: _vec(custom.active)};
};
const _pose = (ob) => {
  const out = [];
  for (const bone of ob.pose.bones) {
    const collections = [];
    for (const c of bone.bone.collections) { collections.push(c.name); }
    collections.sort();
    out.push({name: bone.name, select: !!bone.select,
      location: _vec(bone.location), rotation_quaternion: _vec(bone.rotation_quaternion),
      rotation_euler: _vec(bone.rotation_euler),
      rotation_axis_angle: _vec(bone.rotation_axis_angle),
      rotation_mode: bone.rotation_mode, scale: _vec(bone.scale),
      matrix_basis: _m(bone.matrix_basis), color: _color(bone.bone),
      collections: collections, id_props: _props(bone)});
  }
  return out;
};
const _object = (ob) => {
  const constraints = [];
  for (const c of ob.constraints) { constraints.push({name: c.name, type: c.type}); }
  return {
    name: ob.name, type: ob.type, parent: ob.parent ? ob.parent.name : null,
    location: _vec(ob.location), rotation_mode: ob.rotation_mode,
    rotation_euler: _vec(ob.rotation_euler), rotation_quaternion: _vec(ob.rotation_quaternion),
    rotation_axis_angle: _vec(ob.rotation_axis_angle), scale: _vec(ob.scale),
    matrix_world: _m(ob.matrix_world), matrix_basis: _m(ob.matrix_basis),
    selected: !!ob.select_get(), id_props: _props(ob), constraints: constraints,
    pose: ob.pose ? _pose(ob) : null, action: _action(ob),
    data_action: (ob.data && ob.type === "ARMATURE") ? _action(ob.data) : null,
  };
};
const _armatureDump = (arm) => {
  const collections = [];
  for (const c of arm.collections_all) {
    const bones = []; for (const b of c.bones) { bones.push(b.name); } bones.sort();
    const children = []; for (const child of c.children) { children.push(child.name); } children.sort();
    collections.push({name: c.name, visible: !!c.is_visible, solo: !!c.is_solo,
      expanded: !!c.is_expanded, bones: bones, children: children,
      parent: c.parent ? c.parent.name : null});
  }
  collections.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  return {name: arm.name, collections: collections, is_solo_active: !!arm.collections.is_solo_active};
};
const _sortedByName = (items) => {
  const list = Array.from(items);
  list.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  return list;
};
const _selsets = (ob) => {
  const out = [];
  for (const s of ob.selection_sets) {
    const bones = [];
    for (const entry of s.bone_ids) { bones.push(String(entry.name)); }
    out.push({name: String(s.name), bones: bones, is_selected: !!s.is_selected});
  }
  return out;
};
const _actions = () => {
  const out = [];
  for (const action of _sortedByName(D.actions)) {
    const slots = [];
    for (const s of action.slots) { slots.push([s.identifier, s.target_id_type]); }
    out.push({name: action.name, users: action.users, fake: !!action.use_fake_user, slots: slots});
  }
  return out;
};
function dump() {
  C.view_layer.update();
  const scene = C.scene;
  const view = C.view_layer;
  const objects = _sortedByName(scene_objects()).map(_object);
  const selection_sets = {};
  for (const ob of _sortedByName(scene_objects())) {
    if (ob.type === "ARMATURE") {
      selection_sets[ob.name] = {active: ob.active_selection_set, sets: _selsets(ob)};
    }
  }
  return {
    scene: {frame: scene.frame_current, start: scene.frame_start, end: scene.frame_end,
      step: scene.frame_step, preview: !!scene.use_preview_range,
      preview_start: scene.frame_preview_start, preview_end: scene.frame_preview_end},
    active: view.objects.active ? view.objects.active.name : null,
    objects: objects,
    armatures: _sortedByName(D.armatures).map(_armatureDump),
    actions: _actions(), selection_sets: selection_sets,
  };
}
const scene_objects = () => C.scene.objects;
"#;

fn short(value: &Value) -> String {
    let text = value.to_string();
    if text.len() <= 160 {
        text
    } else {
        format!("{}...", &text[..160])
    }
}

/// Every number equal to 1e-5, every key present on both sides.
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
                panic!("{path}: ba {} vs stock {}", short(ba), short(stock));
            };
            assert!((a - b).abs() < 1e-5, "{path}: ba {a} vs stock {b}");
        }
    }
}

fn ours(eng: &mut NativeEngine, state: &mut SessionState, cfg: &mut BaConfig, js: &str) -> Value {
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    handlers
        .dispatch("session.reset", &json!({}), eng, state, cfg, &specs)
        .expect("session.reset");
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

/// Stock Blender's dump for a case, run on an empty factory file.
fn theirs(stock: &Path, dir: &Path, name: &str, py: &str) -> Value {
    let script = dir.join(format!("{name}.py"));
    let source = format!(
        "{PREAMBLE_PY}\nimport bpy\nbpy.ops.wm.read_factory_settings(use_empty=True)\n{py}\nprint('BL_OPS_JSON ' + json.dumps(dump(), sort_keys=True))\n"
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

#[allow(clippy::too_many_arguments)]
fn parity(
    eng: &mut NativeEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    dir: &Path,
    stock: &Path,
    name: &str,
    py: &str,
    js: &str,
) -> Value {
    let want = theirs(stock, dir, name, py);
    let got = ours(eng, state, cfg, js);
    // B4_DEBUG=1 prints both dumps, for a failing case.
    if std::env::var_os("B4_DEBUG").is_some() {
        println!("GOT_{name} {}", serde_json::to_string(&got).unwrap());
        println!("WANT_{name} {}", serde_json::to_string(&want).unwrap());
    }
    assert_same(name, &got, &want);
    got
}

/// The scene both sides start from for most cases: an armature with three bones, a cube and a
/// camera, with the armature active in pose mode.
fn rig_scene_py() -> &'static str {
    r#"ob, arm = armature('Rig', [('Bone', (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), None),
    ('Bone.001', (0.0, 0.0, 1.0), (0.0, 0.0, 2.0), 'Bone'),
    ('Other', (1.0, 0.0, 0.0), (1.0, 0.0, 1.0), None)])
box('Cube', (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))
cam = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
bpy.context.scene.collection.objects.link(cam)
cam.location = (0.0, -8.0, 0.0)
cam.rotation_euler = (0.0, 0.0, 0.0)
bpy.context.scene.camera = cam
arm.bones.active = arm.bones['Bone']
"#
}

fn rig_scene_js() -> &'static str {
    r#"const [ob, arm] = _armature('Rig', [['Bone', [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], null],
  ['Bone.001', [0.0, 0.0, 1.0], [0.0, 0.0, 2.0], 'Bone'],
  ['Other', [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], null]]);
_box('Cube', [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);
const cam = D.objects.new('Camera', D.cameras.new('Camera'));
C.scene.collection.objects.link(cam);
cam.location = [0.0, -8.0, 0.0];
cam.rotation_euler = [0.0, 0.0, 0.0];
C.scene.camera = cam;
arm.bones.active = arm.bones['Bone'];
"#
}

#[test]
fn batch_four_operators_match_stock_blender() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b4_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    shared_engine(move |eng| {
        let mut state = SessionState::new("teartest-bl-ops-b4");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let mut case = |name: &str, py: String, js: String| -> Value {
            parity(eng, &mut state, &mut cfg, &dir, &stock, name, &py, &js)
        };

        // nla.bake: object channels from an existing action's F-curves, every frame.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"cube = bpy.data.objects['Cube']
cube.location = (0.0, 0.0, 0.0)
cube.keyframe_insert('location', frame=1)
cube.rotation_euler = (0.0, 0.0, 0.0)
cube.keyframe_insert('rotation_euler', frame=1)
cube.scale = (1.0, 1.0, 1.0)
cube.keyframe_insert('scale', frame=1)
cube.location = (3.0, 1.0, 0.5)
cube.rotation_euler = (0.4, 0.0, 1.2)
cube.scale = (1.5, 1.5, 1.5)
cube.keyframe_insert('location', frame=10)
cube.keyframe_insert('rotation_euler', frame=10)
cube.keyframe_insert('scale', frame=10)
select(['Cube'], 'Cube')
bpy.ops.nla.bake(frame_start=1, frame_end=10, step=3, bake_types={'OBJECT'}, channel_types={'LOCATION', 'ROTATION', 'SCALE'}, visual_keying=False)
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const cube = D.objects['Cube'];
cube.location = [0.0, 0.0, 0.0];
cube.keyframe_insert('location', -1, 1);
cube.rotation_euler = [0.0, 0.0, 0.0];
cube.keyframe_insert('rotation_euler', -1, 1);
cube.scale = [1.0, 1.0, 1.0];
cube.keyframe_insert('scale', -1, 1);
cube.location = [3.0, 1.0, 0.5];
cube.rotation_euler = [0.4, 0.0, 1.2];
cube.scale = [1.5, 1.5, 1.5];
cube.keyframe_insert('location', -1, 10);
cube.keyframe_insert('rotation_euler', -1, 10);
cube.keyframe_insert('scale', -1, 10);
_select(['Cube'], 'Cube');
bpy.ops.nla.bake({frame_start: 1, frame_end: 10, step: 3, bake_types: ['OBJECT'], channel_types: ['LOCATION', 'ROTATION', 'SCALE'], visual_keying: false});
"#,
        );
        case("bake_object_channels", py, js);

        // nla.bake: pose channels with a constraint and a custom property, only selected bones,
        // visual keying, overwriting the current action.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"bpy.context.object.pose.bones['Bone'].rotation_mode = 'XYZ'
bpy.context.object.pose.bones['Bone'].location = (0.0, 0.0, 0.0)
bpy.context.object.pose.bones['Bone'].keyframe_insert('location', frame=1)
bpy.context.object.pose.bones['Bone'].location = (0.2, 0.0, 0.5)
bpy.context.object.pose.bones['Bone'].keyframe_insert('location', frame=8)
bpy.context.object.pose.bones['Bone']['bend'] = 0.25
con = bpy.context.object.pose.bones['Bone.001'].constraints.new('COPY_LOCATION')
con.target = bpy.context.object
select(['Rig'], 'Rig')
for bone in bpy.context.object.pose.bones:
    bone.select = bone.name == 'Bone'
bpy.ops.nla.bake(frame_start=1, frame_end=8, step=2, only_selected=True, visual_keying=True, use_current_action=True, bake_types={'POSE'}, channel_types={'LOCATION', 'ROTATION', 'SCALE', 'PROPS'})
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"C.object.pose.bones['Bone'].rotation_mode = 'XYZ';
C.object.pose.bones['Bone'].location = [0.0, 0.0, 0.0];
C.object.pose.bones['Bone'].keyframe_insert('location', -1, 1);
C.object.pose.bones['Bone'].location = [0.2, 0.0, 0.5];
C.object.pose.bones['Bone'].keyframe_insert('location', -1, 8);
C.object.pose.bones['Bone']['bend'] = 0.25;
const con = C.object.pose.bones['Bone.001'].constraints.new('COPY_LOCATION');
con.target = C.object;
_select(['Rig'], 'Rig');
for (const bone of C.object.pose.bones) { bone.select = bone.name === 'Bone'; }
bpy.ops.nla.bake({frame_start: 1, frame_end: 8, step: 2, only_selected: true, visual_keying: true, use_current_action: true, bake_types: ['POSE'], channel_types: ['LOCATION', 'ROTATION', 'SCALE', 'PROPS']});
"#,
        );
        case("bake_pose_visual_current", py, js);

        // nla.bake object channels with clear_parents: the world matrix goes to the object.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"parent = box('Parent', (1.0, 1.0, 1.0), (1.0, 2.0, 3.0), (0.0, 0.0, 0.5))
child = box('Child', (0.5, 0.5, 0.5), (2.0, 0.0, 0.0))
child.parent = parent
select(['Child'], 'Child')
bpy.ops.nla.bake(frame_start=1, frame_end=3, step=1, bake_types={'OBJECT'}, channel_types={'LOCATION', 'ROTATION', 'SCALE'}, clear_parents=True)
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const parent = _box('Parent', [1.0, 1.0, 1.0], [1.0, 2.0, 3.0], [0.0, 0.0, 0.5]);
const child = _box('Child', [0.5, 0.5, 0.5], [2.0, 0.0, 0.0]);
child.parent = parent;
_select(['Child'], 'Child');
bpy.ops.nla.bake({frame_start: 1, frame_end: 3, step: 1, bake_types: ['OBJECT'], channel_types: ['LOCATION', 'ROTATION', 'SCALE'], clear_parents: true});
"#,
        );
        case("bake_object_clear_parents", py, js);

        // nla.bake pose channels for every bone (only_selected off) with constraints cleared.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"ob = bpy.context.object
con = ob.pose.bones['Bone.001'].constraints.new('COPY_LOCATION')
con.target = ob
select(['Rig'], 'Rig')
for pbone in ob.pose.bones:
    pbone.select = False
bpy.ops.nla.bake(frame_start=1, frame_end=3, step=1, only_selected=False, clear_constraints=True, bake_types={'POSE'}, channel_types={'LOCATION', 'ROTATION', 'SCALE'})
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const rig_ob = C.object;
const con = rig_ob.pose.bones['Bone.001'].constraints.new('COPY_LOCATION');
con.target = rig_ob;
_select(['Rig'], 'Rig');
for (const pbone of rig_ob.pose.bones) { pbone.select = false; }
bpy.ops.nla.bake({frame_start: 1, frame_end: 3, step: 1, only_selected: false, clear_constraints: true, bake_types: ['POSE'], channel_types: ['LOCATION', 'ROTATION', 'SCALE']});
"#,
        );
        case("bake_pose_all_clear_constraints", py, js);

        // nla.bake with clean curves: a bake of a constant channel drops its middle keys.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"bpy.context.scene.frame_set(1)
bpy.context.object.location = (0.0, 0.0, 0.0)
bpy.context.object.keyframe_insert('location', frame=1)
bpy.context.scene.frame_set(6)
bpy.context.object.location = (0.0, 0.0, 0.0)
bpy.context.object.keyframe_insert('location', frame=6)
select(['Rig'], 'Rig')
bpy.ops.nla.bake(frame_start=1, frame_end=6, step=1, bake_types={'OBJECT'}, channel_types={'LOCATION'}, clean_curves=True)
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"C.scene.frame_set(1, 0.0);
C.object.location = [0.0, 0.0, 0.0];
C.object.keyframe_insert('location', -1, 1);
C.scene.frame_set(6, 0.0);
C.object.location = [0.0, 0.0, 0.0];
C.object.keyframe_insert('location', -1, 6);
_select(['Rig'], 'Rig');
bpy.ops.nla.bake({frame_start: 1, frame_end: 6, step: 1, bake_types: ['OBJECT'], channel_types: ['LOCATION'], clean_curves: true});
"#,
        );
        case("bake_clean_curves", py, js);

        // nla.bake with nothing selected is cancelled.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"select([], None)
result = bpy.ops.nla.bake(frame_start=1, frame_end=2, bake_types={'OBJECT'})
assert result == {'CANCELLED'}, result
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"_select([], null);
const result = bpy.ops.nla.bake({frame_start: 1, frame_end: 2, bake_types: ['OBJECT']});
if (result[0] !== 'CANCELLED') { throw new Error('expected CANCELLED, got ' + result); }
"#,
        );
        case("bake_nothing", py, js);

        // anim.clear_useless_actions: an empty fake-user action goes, a used one stays.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"empty = bpy.data.actions.new('Empty')
empty.use_fake_user = True
used = bpy.data.actions.new('Used')
used.use_fake_user = True
bpy.data.objects['Cube'].animation_data_create().action = used
used.fcurve_ensure_for_datablock(bpy.data.objects['Cube'], 'location', index=0)
bpy.context.object.animation_data_create().action = bpy.data.actions.new('Assigned')
bpy.ops.anim.clear_useless_actions(only_unused=True)
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const empty = D.actions.new('Empty');
empty.use_fake_user = true;
const used = D.actions.new('Used');
used.use_fake_user = true;
D.objects['Cube'].animation_data_create().action = used;
used.fcurve_ensure_for_datablock(D.objects['Cube'], 'location', {index: 0});
C.object.animation_data_create().action = D.actions.new('Assigned');
bpy.ops.anim.clear_useless_actions({only_unused: true});
"#,
        );
        case("clear_useless_actions", py, js);

        // anim.slot_new_for_id and the three unassign operators.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"ob = bpy.context.object
ob.animation_data_create().action = bpy.data.actions.new('Slots')
ob.animation_data.action_slot = ob.animation_data.action.slots.new('OBJECT', 'Rig')
slot = ob.animation_data.action_slot
bag = ensure_channelbag(ob.animation_data.action, slot)
bag.fcurves.new('location', index=0)
with bpy.context.temp_override(animated_id=ob):
    bpy.ops.anim.slot_new_for_id()
with bpy.context.temp_override(animated_id=ob):
    bpy.ops.anim.slot_new_for_id()
strip = ob.animation_data.nla_tracks.new().strips.new('S', 1, bpy.data.actions.new('NlaAction'))
strip.action_slot = bpy.data.actions['NlaAction'].slots.new('OBJECT', 'Rig')
with bpy.context.temp_override(nla_strip=strip):
    bpy.ops.anim.slot_unassign_from_nla_strip()
con = ob.constraints.new('ACTION')
con.action = bpy.data.actions.new('ConAction')
con.action_slot = con.action.slots.new('OBJECT', 'Rig')
with bpy.context.temp_override(constraint=con):
    bpy.ops.anim.slot_unassign_from_constraint()
with bpy.context.temp_override(animated_id=ob):
    bpy.ops.anim.slot_unassign_from_id()
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const rig_ob = C.object;
rig_ob.animation_data_create().action = D.actions.new('Slots');
rig_ob.animation_data.action_slot = rig_ob.animation_data.action.slots.new('OBJECT', 'Rig');
const slot = rig_ob.animation_data.action_slot;
const bag = ensure_channelbag(rig_ob.animation_data.action, slot);
bag.fcurves.new('location', {index: 0});
bpy.ops.anim.slot_new_for_id({}, {animated_id: rig_ob});
bpy.ops.anim.slot_new_for_id({}, {animated_id: rig_ob});
const strip = rig_ob.animation_data.nla_tracks.new().strips.new('S', 1, D.actions.new('NlaAction'));
strip.action_slot = D.actions['NlaAction'].slots.new('OBJECT', 'Rig');
bpy.ops.anim.slot_unassign_from_nla_strip({}, {nla_strip: strip});
const con = rig_ob.constraints.new('ACTION');
con.action = D.actions.new('ConAction');
con.action_slot = con.action.slots.new('OBJECT', 'Rig');
bpy.ops.anim.slot_unassign_from_constraint({}, {constraint: con});
bpy.ops.anim.slot_unassign_from_id({}, {animated_id: rig_ob});
"#,
        );
        case("slot_operators", py, js);

        // anim.version_bone_hide_property: bones["..."].hide curves move to the object.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"ob = bpy.context.object
arm_data = ob.data
arm_data.animation_data_create().action = bpy.data.actions.new('ArmDataAction')
arm_data.animation_data.action_slot = arm_data.animation_data.action.slots.new('ARMATURE', 'RigData')
bag = ensure_channelbag(arm_data.animation_data.action, arm_data.animation_data.action_slot)
fc = bag.fcurves.new('bones["Bone"].hide', index=0)
fc.keyframe_points.add(2)
fc.keyframe_points[0].co = (1.0, 0.0)
fc.keyframe_points[1].co = (5.0, 1.0)
ob.animation_data_create().action = bpy.data.actions.new('ObjAction')
ob.animation_data.action_slot = ob.animation_data.action.slots.new('OBJECT', 'Rig')
select(['Rig'], 'Rig')
bpy.ops.anim.version_bone_hide_property()
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const rig_ob = C.object;
const arm_data = rig_ob.data;
arm_data.animation_data_create().action = D.actions.new('ArmDataAction');
arm_data.animation_data.action_slot = arm_data.animation_data.action.slots.new('ARMATURE', 'RigData');
const bag = ensure_channelbag(arm_data.animation_data.action, arm_data.animation_data.action_slot);
const fc = bag.fcurves.new('bones["Bone"].hide', {index: 0});
fc.keyframe_points.add(2);
fc.keyframe_points[0].co = [1.0, 0.0];
fc.keyframe_points[1].co = [5.0, 1.0];
rig_ob.animation_data_create().action = D.actions.new('ObjAction');
rig_ob.animation_data.action_slot = rig_ob.animation_data.action.slots.new('OBJECT', 'Rig');
_select(['Rig'], 'Rig');
bpy.ops.anim.version_bone_hide_property({});
"#,
        );
        case("version_bone_hide", py, js);

        // armature.copy_bone_color_to_selected in pose mode.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"bone = bpy.context.object.pose.bones['Bone']
bone.bone.color.palette = 'THEME04'
bone.bone.color.custom.normal = (0.1, 0.2, 0.3)
bone.bone.color.custom.select = (0.4, 0.5, 0.6)
bone.bone.color.custom.active = (0.7, 0.8, 0.9)
for pbone in bpy.context.object.pose.bones:
    pbone.select = True
bpy.context.object.data.bones.active = bpy.context.object.data.bones['Bone']
bpy.ops.armature.copy_bone_color_to_selected(bone_type='POSE')
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const bone = C.object.pose.bones['Bone'];
bone.bone.color.palette = 'THEME04';
bone.bone.color.custom.normal = [0.1, 0.2, 0.3];
bone.bone.color.custom.select = [0.4, 0.5, 0.6];
bone.bone.color.custom.active = [0.7, 0.8, 0.9];
for (const pbone of C.object.pose.bones) { pbone.select = true; }
C.object.data.bones.active = C.object.data.bones['Bone'];
bpy.ops.armature.copy_bone_color_to_selected({bone_type: 'POSE'});
"#,
        );
        case("bone_color_pose", py, js);

        // armature.collection_show_all / unsolo_all / remove_unused.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"arm = bpy.context.object.data
empty = arm.collections.new('Empty')
nested = arm.collections.new('Nested', parent=empty)
used = arm.collections.new('Used')
used.assign(arm.bones['Bone'])
for collection in arm.collections_all:
    collection.is_visible = False
used.is_solo = True
bpy.ops.armature.collection_show_all()
bpy.ops.armature.collection_unsolo_all()
bpy.ops.armature.collection_remove_unused()
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const rig_arm = C.object.data;
const empty = rig_arm.collections.new('Empty');
const nested = rig_arm.collections.new('Nested', {parent: empty});
const used = rig_arm.collections.new('Used');
used.assign(rig_arm.bones['Bone']);
for (const collection of rig_arm.collections_all) { collection.is_visible = false; }
used.is_solo = true;
bpy.ops.armature.collection_show_all({});
bpy.ops.armature.collection_unsolo_all({});
bpy.ops.armature.collection_remove_unused({});
"#,
        );
        case("bone_collections", py, js);

        // armature.slot_unassign_from_constraint and slot ops poll on a plain scene.
        // pose.selection_set_*: add, assign, select, deselect, unassign, move, remove, copy, paste.
        // Both sides store the sets in the same RNA layout (Object.selection_sets and
        // active_selection_set), so the dump reads the real collection on either engine. Stock's
        // copy writes the window manager clipboard through a UI call that does nothing headless,
        // so its side moves the module's own JSON with _to_json/_from_json; the native side
        // round-trips through the same window_manager.clipboard the operators share.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"ob = bpy.context.object
for pbone in ob.pose.bones:
    pbone.select = True
bpy.ops.pose.selection_set_add()
bpy.ops.pose.selection_set_assign()
bpy.ops.pose.selection_set_add()
for pbone in ob.pose.bones:
    pbone.select = pbone.name == 'Bone'
bpy.ops.pose.selection_set_assign()
bpy.ops.pose.selection_set_copy()
import bl_operators.bone_selection_sets as _bss
_bss._from_json(bpy.context, _bss._to_json(bpy.context))
bpy.context.object.active_selection_set = len(bpy.context.object.selection_sets) - 1
bpy.ops.pose.selection_set_move(direction='DOWN')
bpy.ops.pose.selection_set_select(selection_set_index=0)
for pbone in ob.pose.bones:
    pbone.select = True
bpy.ops.pose.selection_set_deselect()
bpy.ops.pose.selection_set_unassign()
bpy.ops.pose.selection_set_remove_bones()
bpy.ops.pose.selection_set_remove()
bpy.ops.pose.selection_set_delete_all()
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const rig_ob = C.object;
for (const pbone of rig_ob.pose.bones) { pbone.select = true; }
bpy.ops.pose.selection_set_add({});
bpy.ops.pose.selection_set_assign({});
bpy.ops.pose.selection_set_add({});
for (const pbone of rig_ob.pose.bones) { pbone.select = pbone.name === 'Bone'; }
bpy.ops.pose.selection_set_assign({});
bpy.ops.pose.selection_set_copy({});
bpy.ops.pose.selection_set_move({direction: 'DOWN'});
bpy.ops.pose.selection_set_select({selection_set_index: 0});
for (const pbone of rig_ob.pose.bones) { pbone.select = true; }
bpy.ops.pose.selection_set_deselect({});
bpy.ops.pose.selection_set_unassign({});
bpy.ops.pose.selection_set_paste({});
bpy.ops.pose.selection_set_remove_bones({});
bpy.ops.pose.selection_set_remove({});
bpy.ops.pose.selection_set_delete_all({});
"#,
        );
        case("selection_sets", py, js);

        // object.copy_global_transform / copy_relative_transform + paste CURRENT.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"ob = bpy.context.object
ob.location = (1.0, 2.0, 3.0)
ob.rotation_euler = (0.2, 0.3, 0.4)
bpy.context.view_layer.update()
bpy.ops.object.copy_global_transform()
bpy.context.scene.tool_settings.anim_relative_object = bpy.data.objects['Cube']
bpy.ops.object.copy_relative_transform()
select(['Cube'], 'Cube')
bpy.context.scene.tool_settings.use_keyframe_insert_auto = True
_text = 'Matrix((\n    (1.0, 0.0, 0.0, 4.0),\n    (0.0, 1.0, 0.0, 0.0),\n    (0.0, 0.0, 1.0, 0.0),\n    (0.0, 0.0, 0.0, 1.0),\n))'
class _Op:
    pass
op = _Op()
op.bake_step = 1
op.use_mirror = False
op.mirror_axis_loc = 'x'
op.mirror_axis_rot = 'z'
op.use_relative = False
op.report = lambda *a, **k: None
_mat = bpy.types.OBJECT_OT_paste_transform.string_to_matrix(_text)
bpy.types.OBJECT_OT_paste_transform._paste_current(bpy.context, _mat)
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const rig_ob = C.object;
rig_ob.location = [1.0, 2.0, 3.0];
rig_ob.rotation_euler = [0.2, 0.3, 0.4];
C.view_layer.update();
bpy.ops.object.copy_global_transform({});
C.scene.tool_settings.anim_relative_object = D.objects['Cube'];
bpy.ops.object.copy_relative_transform({});
_select(['Cube'], 'Cube');
C.scene.tool_settings.use_keyframe_insert_auto = true;
C.window_manager.clipboard = "Matrix((\n    (1.0, 0.0, 0.0, 4.0),\n    (0.0, 1.0, 0.0, 0.0),\n    (0.0, 0.0, 1.0, 0.0),\n    (0.0, 0.0, 0.0, 1.0),\n))";
bpy.ops.object.paste_transform({method: 'CURRENT'});
"#,
        );
        case("copy_paste_current", py, js);

        // paste_transform parses the four-line print_m4 format and the repr format too.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"select(['Cube'], 'Cube')
bpy.context.scene.tool_settings.use_keyframe_insert_auto = True
_text = '1.0 0.0 0.0 5.0\n0.0 1.0 0.0 0.5\n0.0 0.0 1.0 0.25\n0.0 0.0 0.0 1.0'
cls = bpy.types.OBJECT_OT_paste_transform
cls._paste_current(bpy.context, cls.string_to_matrix(_text))
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"_select(['Cube'], 'Cube');
C.scene.tool_settings.use_keyframe_insert_auto = true;
C.window_manager.clipboard = "1.0 0.0 0.0 5.0\n0.0 1.0 0.0 0.5\n0.0 0.0 1.0 0.25\n0.0 0.0 0.0 1.0";
bpy.ops.object.paste_transform({method: 'CURRENT'});
"#,
        );
        case("paste_print_m4", py, js);

        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"select(['Cube'], 'Cube')
bpy.context.scene.tool_settings.use_keyframe_insert_auto = True
_text = '<Matrix 4x4 (1.0, 0.0, 0.0, 6.0)\n(0.0, 1.0, 0.0, 0.0)\n(0.0, 0.0, 1.0, 0.0)\n(0.0, 0.0, 0.0, 1.0)>'
cls = bpy.types.OBJECT_OT_paste_transform
cls._paste_current(bpy.context, cls.string_to_matrix(_text))
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"_select(['Cube'], 'Cube');
C.scene.tool_settings.use_keyframe_insert_auto = true;
C.window_manager.clipboard = "<Matrix 4x4 (1.0, 0.0, 0.0, 6.0)\n(0.0, 1.0, 0.0, 0.0)\n(0.0, 0.0, 1.0, 0.0)\n(0.0, 0.0, 0.0, 1.0)>";
bpy.ops.object.paste_transform({method: 'CURRENT'});
"#,
        );
        case("paste_repr_m4", py, js);

        // paste selected keys and bake over the key range, with mirroring.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"cube = bpy.data.objects['Cube']
select(['Cube'], 'Cube')
bpy.context.scene.tool_settings.use_keyframe_insert_auto = True
cube.location = (0.0, 0.0, 0.0)
cube.keyframe_insert('location', frame=1)
cube.location = (2.0, 0.0, 0.0)
cube.keyframe_insert('location', frame=5)
bag = ensure_channelbag(cube.animation_data.action, cube.animation_data.action_slot)
for fc in bag.fcurves:
    for kp in fc.keyframe_points:
        kp.select_control_point = True
_text = 'Matrix((\n    (1.0, 0.0, 0.0, 4.0),\n    (0.0, 1.0, 0.0, 0.0),\n    (0.0, 0.0, 1.0, 0.0),\n    (0.0, 0.0, 0.0, 1.0),\n))'
class _Op:
    pass
op = _Op()
op.bake_step = 1
op.use_mirror = False
op.mirror_axis_loc = 'x'
op.mirror_axis_rot = 'z'
op.use_relative = False
op.report = lambda *a, **k: None
cls = bpy.types.OBJECT_OT_paste_transform
for _name in ('_paste_existing_keys', '_paste_bake', '_paste_on_frames', '_determine_bake_range',
              '_preprocess_matrix', '_relative_to_world', '_mirror_matrix', '_mirror_over_ob',
              '_mirror_over_bone', '_mirror_over_matrix'):
    setattr(op, _name, getattr(cls, _name).__get__(op, cls))
_mat = cls.string_to_matrix(_text)
op._paste_existing_keys(bpy.context, _mat)
bpy.context.scene.tool_settings.anim_mirror_object = bpy.data.objects['Rig']
op.bake_step = 2
op.use_mirror = True
op.mirror_axis_loc = 'y'
op.mirror_axis_rot = 'z'
op._paste_bake(bpy.context, op._preprocess_matrix(bpy.context, _mat))
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const cube = D.objects['Cube'];
_select(['Cube'], 'Cube');
C.scene.tool_settings.use_keyframe_insert_auto = true;
cube.location = [0.0, 0.0, 0.0];
cube.keyframe_insert('location', -1, 1);
cube.location = [2.0, 0.0, 0.0];
cube.keyframe_insert('location', -1, 5);
const bag = ensure_channelbag(cube.animation_data.action, cube.animation_data.action_slot);
for (const fc of bag.fcurves) { for (const kp of fc.keyframe_points) { kp.select_control_point = true; } }
C.window_manager.clipboard = "Matrix((\n    (1.0, 0.0, 0.0, 4.0),\n    (0.0, 1.0, 0.0, 0.0),\n    (0.0, 0.0, 1.0, 0.0),\n    (0.0, 0.0, 0.0, 1.0),\n))";
bpy.ops.object.paste_transform({method: 'EXISTING_KEYS'});
C.scene.tool_settings.anim_mirror_object = D.objects['Rig'];
bpy.ops.object.paste_transform({method: 'BAKE', bake_step: 2, use_mirror: true, mirror_axis_loc: 'y', mirror_axis_rot: 'z'});
"#,
        );
        case("paste_keys_bake_mirror", py, js);

        // pose.selection_set_add_and_assign creates and fills one set.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"for pbone in bpy.context.object.pose.bones:
    pbone.select = pbone.name != 'Other'
bpy.ops.pose.selection_set_add_and_assign()
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"for (const pbone of C.object.pose.bones) { pbone.select = pbone.name !== 'Other'; }
bpy.ops.pose.selection_set_add_and_assign({});
"#,
        );
        case("selection_set_add_and_assign", py, js);

        // armature.copy_bone_color_to_selected in edit mode (bone colors), and the refused
        // pose-bone colours while editing.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"arm = bpy.context.object.data
bone = arm.bones['Bone']
bone.color.palette = 'THEME03'
bone.color.custom.normal = (0.2, 0.3, 0.4)
bpy.ops.object.mode_set(mode='EDIT')
for eb in arm.edit_bones:
    eb.select = True
    eb.select_head = True
    eb.select_tail = True
arm.edit_bones.active = arm.edit_bones['Bone']
bpy.ops.armature.copy_bone_color_to_selected(bone_type='EDIT')
try:
    bpy.ops.armature.copy_bone_color_to_selected(bone_type='POSE')
    result = 'NONE'
except RuntimeError:
    result = 'CANCELLED'
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const rig_arm = C.object.data;
const bone = rig_arm.bones['Bone'];
bone.color.palette = 'THEME03';
bone.color.custom.normal = [0.2, 0.3, 0.4];
bpy.ops.object.mode_set({mode: 'EDIT'});
for (const eb of rig_arm.edit_bones) { eb.select = true; eb.select_head = true; eb.select_tail = true; }
rig_arm.edit_bones.active = rig_arm.edit_bones['Bone'];
bpy.ops.armature.copy_bone_color_to_selected({bone_type: 'EDIT'});
const result = bpy.ops.armature.copy_bone_color_to_selected({bone_type: 'POSE'});
if (result[0] !== 'CANCELLED') { throw new Error('expected CANCELLED, got ' + result); }
"#,
        );
        case("bone_color_edit", py, js);

        // armature.collection_remove_unused in edit mode.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"arm = bpy.context.object.data
empty = arm.collections.new('Empty')
nested = arm.collections.new('Nested', parent=empty)
used = arm.collections.new('Used')
used.assign(arm.bones['Bone'])
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.armature.collection_remove_unused()
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const rig_arm = C.object.data;
const empty = rig_arm.collections.new('Empty');
const nested = rig_arm.collections.new('Nested', {parent: empty});
const used = rig_arm.collections.new('Used');
used.assign(rig_arm.bones['Bone']);
bpy.ops.object.mode_set({mode: 'EDIT'});
bpy.ops.armature.collection_remove_unused({});
"#,
        );
        case("collections_edit_remove_unused", py, js);

        // object.fix_to_camera: an animated object gets GENERATED keys on the unkeyed frames.
        // (The camera has no rotation so its matrix inverse is exact in both float32 and f64.)
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = 4
select(['Cube'], 'Cube')
bpy.context.scene.tool_settings.use_keyframe_insert_auto = True
cube = bpy.data.objects['Cube']
cube.keyframe_insert('location', frame=1)
cube.keyframe_insert('rotation_euler', frame=1)
bpy.ops.object.fix_to_camera(use_location=True, use_rotation=True, use_scale=False)
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const scene = C.scene;
scene.frame_start = 1;
scene.frame_end = 4;
_select(['Cube'], 'Cube');
C.scene.tool_settings.use_keyframe_insert_auto = true;
const cube = D.objects['Cube'];
cube.keyframe_insert('location', -1, 1);
cube.keyframe_insert('rotation_euler', -1, 1);
bpy.ops.object.fix_to_camera({use_location: true, use_rotation: true, use_scale: false});
"#,
        );
        let fixed = case("fix_to_camera", py, js);
        let generated = fixed["objects"]
            .as_array()
            .unwrap()
            .iter()
            .find(|ob| ob["name"] == "Cube")
            .and_then(|ob| ob["action"]["fcurves"].as_array())
            .map(|curves| {
                curves.iter().any(|curve| {
                    curve["keys"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|key| key[3] == "GENERATED")
                })
            })
            .unwrap_or(false);
        assert!(generated, "fix_to_camera wrote no GENERATED key: {fixed}");

        // object.delete_fix_to_camera_keys removes exactly those generated keys.
        let mut py = rig_scene_py().to_string();
        py.push_str(
            r#"scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = 4
select(['Cube'], 'Cube')
bpy.context.scene.tool_settings.use_keyframe_insert_auto = True
cube = bpy.data.objects['Cube']
cube.keyframe_insert('location', frame=1)
cube.keyframe_insert('rotation_euler', frame=1)
bpy.ops.object.fix_to_camera(use_location=True, use_rotation=True, use_scale=False)
bpy.ops.object.delete_fix_to_camera_keys()
"#,
        );
        let mut js = rig_scene_js().to_string();
        js.push_str(
            r#"const scene = C.scene;
scene.frame_start = 1;
scene.frame_end = 4;
_select(['Cube'], 'Cube');
C.scene.tool_settings.use_keyframe_insert_auto = true;
const cube = D.objects['Cube'];
cube.keyframe_insert('location', -1, 1);
cube.keyframe_insert('rotation_euler', -1, 1);
bpy.ops.object.fix_to_camera({use_location: true, use_rotation: true, use_scale: false});
bpy.ops.object.delete_fix_to_camera_keys({});
"#,
        );
        let deleted = case("delete_fix_to_camera_keys", py, js);
        let has_generated = deleted["objects"]
            .as_array()
            .unwrap()
            .iter()
            .find(|ob| ob["name"] == "Cube")
            .and_then(|ob| ob["action"]["fcurves"].as_array())
            .map(|curves| {
                curves.iter().any(|curve| {
                    curve["keys"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|key| key[3] == "GENERATED")
                })
            })
            .unwrap_or(false);
        assert!(!has_generated, "delete left GENERATED keys: {deleted}");
    });
}

/// Every Batch 4 operator is native and its metadata is exactly live stock RNA.
#[test]
fn batch_four_metadata_matches_stock() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b4_meta_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ids = [
        "nla.bake",
        "anim.clear_useless_actions",
        "anim.slot_new_for_id",
        "anim.slot_unassign_from_id",
        "anim.slot_unassign_from_constraint",
        "anim.slot_unassign_from_nla_strip",
        "anim.version_bone_hide_property",
        "armature.copy_bone_color_to_selected",
        "armature.collection_show_all",
        "armature.collection_unsolo_all",
        "armature.collection_remove_unused",
        "pose.selection_set_add",
        "pose.selection_set_add_and_assign",
        "pose.selection_set_assign",
        "pose.selection_set_copy",
        "pose.selection_set_delete_all",
        "pose.selection_set_deselect",
        "pose.selection_set_move",
        "pose.selection_set_paste",
        "pose.selection_set_remove",
        "pose.selection_set_remove_bones",
        "pose.selection_set_select",
        "pose.selection_set_unassign",
        "object.copy_global_transform",
        "object.copy_relative_transform",
        "object.paste_transform",
        "object.fix_to_camera",
        "object.delete_fix_to_camera_keys",
    ];
    let ids: Vec<&str> = ids.to_vec();
    let script = dir.join("metadata.py");
    std::fs::write(
        &script,
        format!(
            r#"import bpy, json
ids = {ids}
base = {{'name', 'properties', 'has_reports', 'bl_idname', 'bl_label', 'bl_translation_context',
        'bl_description', 'bl_undo_group', 'bl_options', 'bl_cursor_pending', 'layout', 'options',
        'macros', 'rna_type'}}
out = {{}}
def plain(v):
    if isinstance(v, (bool, int, float, str)) or v is None: return v
    try: return [float(x) for x in v]
    except (TypeError, ValueError): return str(v)
for idn in ids:
    cat, name = idn.split('.')
    rna = getattr(getattr(bpy.ops, cat), name).get_rna_type()
    cls = getattr(bpy.types, cat.upper() + '_OT_' + name)
    entry = {{'label': rna.name, 'description': rna.description,
              'options': sorted(cls.bl_options),
              'props': []}}
    for p in rna.properties:
        if p.identifier in base: continue
        d = {{'name': p.identifier, 'label': p.name, 'description': p.description,
              'type': p.type, 'subtype': p.subtype, 'is_hidden': bool(p.is_hidden),
              'is_required': bool(p.is_required), 'is_enum_flag': bool(getattr(p, 'is_enum_flag', False)),
              'array_length': getattr(p, 'array_length', 0),
              'options': sorted(getattr(p, 'options', None) or [])}}
        if p.type == 'ENUM':
            d['default'] = sorted(p.default_flag) if d['is_enum_flag'] else p.default
            d['items'] = [[it.identifier, it.name, it.description] for it in p.enum_items]
        else:
            v = getattr(p, 'default', None)
            if isinstance(v, float): v = round(v, 6)
            d['default'] = plain(v)
        for k in ('hard_min', 'hard_max', 'soft_min', 'soft_max'):
            if hasattr(p, k):
                v = getattr(p, k)
                d[k] = round(v, 6) if isinstance(v, float) else v
        entry['props'].append(d)
    out[idn] = entry
print('META_JSON ' + json.dumps(out, sort_keys=True))
"#,
            ids = serde_json::to_string(&ids).unwrap()
        ),
    )
    .unwrap();
    let out = Command::new(&stock)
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
    assert!(out.status.success(), "stock metadata failed: {text}");
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("META_JSON "))
        .unwrap_or_else(|| panic!("no META_JSON: {text}"));
    let stock_meta: Value = serde_json::from_str(line).unwrap();

    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-b4-meta");
        let mut cfg = BaConfig::default();
        handlers
            .dispatch(
                "session.reset",
                &json!({}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("reset");
        for id in ids {
            assert!(ba_bl_ops::is_native_bl_op(id), "{id} is not native");
            let described = handlers
                .dispatch(
                    "schema.describe",
                    &json!({ "id": id }),
                    eng,
                    &mut state,
                    &mut cfg,
                    &specs,
                )
                .unwrap_or_else(|error| panic!("schema.describe {id}: {error:?}"));
            let want = &stock_meta[id];
            let spec = ba_bl_ops::find_spec(id).unwrap();
            assert_eq!(
                described["headless_safe"],
                json!(spec.context_requirement.headless()),
                "{id}"
            );
            assert_eq!(described["name"], want["label"], "{id} label");
            assert_eq!(
                spec.label,
                want["label"].as_str().unwrap(),
                "{id} spec label"
            );
            assert_eq!(described["description"], want["description"], "{id}");
            assert_eq!(spec.description, want["description"].as_str().unwrap());
            let mut mut_options: Vec<String> = spec.options.iter().map(|s| s.to_string()).collect();
            mut_options.sort();
            let want_options: Vec<String> = want["options"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect();
            assert_eq!(mut_options, want_options, "{id} options");
            let params = described["parameters"].as_array().unwrap();
            let want_props = want["props"].as_array().unwrap();
            assert_eq!(params.len(), want_props.len(), "{id} parameter count");
            for want_prop in want_props {
                let name = want_prop["name"].as_str().unwrap();
                let param = params
                    .iter()
                    .find(|p| p["name"] == name)
                    .unwrap_or_else(|| panic!("{id}: parameter {name} missing"));
                assert_eq!(
                    spec.prop(name).unwrap().label,
                    want_prop["label"].as_str().unwrap(),
                    "{id}.{name} label"
                );
                assert_eq!(
                    param["description"], want_prop["description"],
                    "{id}.{name} description"
                );
                assert_eq!(param["type"], want_prop["type"], "{id}.{name} type");
                assert_eq!(
                    param.get("array_length").cloned().unwrap_or(json!(0)),
                    want_prop["array_length"],
                    "{id}.{name} array_length"
                );
                assert_eq!(
                    param["default"], want_prop["default"],
                    "{id}.{name} default"
                );
                for key in ["hard_min", "hard_max", "soft_min", "soft_max"] {
                    if let Some(value) = want_prop.get(key) {
                        let got = param.get(key).cloned().unwrap_or(Value::Null);
                        let want = value.clone();
                        match (got.as_f64(), want.as_f64()) {
                            (Some(a), Some(b)) => {
                                assert!((a - b).abs() < 1e-5, "{id}.{name}.{key}: {a} vs {b}")
                            }
                            _ => assert_eq!(got, want, "{id}.{name}.{key}"),
                        }
                    }
                }
                if want_prop["type"] == "ENUM" {
                    let items: Vec<String> = param["enum"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_str().unwrap().to_string())
                        .collect();
                    let want_items: Vec<String> = want_prop["items"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v[0].as_str().unwrap().to_string())
                        .collect();
                    assert_eq!(items, want_items, "{id}.{name} enum items");
                }
            }
        }
    });
}

/// poll() for every Batch 4 operator whose context the runtime can express (the four context
/// pointer operators are covered by slot_operators, through the ops themselves), on a scene
/// that satisfies them and on a bare one.
#[test]
fn batch_four_polls_match_stock() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b4_poll_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ids = [
        "nla.bake",
        "anim.clear_useless_actions",
        "anim.version_bone_hide_property",
        "armature.copy_bone_color_to_selected",
        "armature.collection_show_all",
        "armature.collection_unsolo_all",
        "armature.collection_remove_unused",
        "pose.selection_set_add",
        "pose.selection_set_add_and_assign",
        "pose.selection_set_assign",
        "pose.selection_set_copy",
        "pose.selection_set_delete_all",
        "pose.selection_set_deselect",
        "pose.selection_set_move",
        "pose.selection_set_paste",
        "pose.selection_set_remove",
        "pose.selection_set_remove_bones",
        "pose.selection_set_select",
        "pose.selection_set_unassign",
        "object.copy_global_transform",
        "object.copy_relative_transform",
        "object.paste_transform",
        "object.fix_to_camera",
        "object.delete_fix_to_camera_keys",
    ];
    let ids_json = serde_json::to_string(&ids).unwrap();
    let script = dir.join("polls.py");
    std::fs::write(
        &script,
        format!(
            r#"import bpy, json
ids = {ids}
def rig():
    arm = bpy.data.armatures.new('Rig')
    ob = bpy.data.objects.new('Rig', arm)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    bone = arm.edit_bones.new('Bone')
    bone.head = (0.0, 0.0, 0.0)
    bone.tail = (0.0, 0.0, 1.0)
    bpy.ops.object.mode_set(mode='POSE')
    arm.bones.active = arm.bones['Bone']
    return ob, arm
def polls():
    out = {{}}
    for idn in ids:
        cat, name = idn.split('.')
        out[idn] = bool(getattr(getattr(bpy.ops, cat), name).poll())
    return out
bpy.ops.wm.read_factory_settings(use_empty=True)
ob, arm = rig()
cam = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
bpy.context.scene.collection.objects.link(cam)
bpy.context.scene.camera = cam
act = bpy.data.actions.new('A')
adt = ob.animation_data_create()
adt.action = act
adt.action_slot = act.slots.new('OBJECT', 'Rig')
act.fcurve_ensure_for_datablock(ob, 'location', index=0)
arm.collections.new('Used').assign(arm.bones['Bone'])
arm.collections.new('Solo').is_solo = True
for pbone in ob.pose.bones:
    pbone.select = True
bpy.ops.pose.selection_set_add()
bpy.ops.pose.selection_set_add()
bpy.ops.pose.selection_set_assign()
out = {{}}
out['ready'] = polls()
if ob.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')
bpy.context.scene.camera = None
for other in bpy.context.scene.objects:
    other.select_set(False)
bpy.context.view_layer.objects.active = None
out['bare'] = polls()
print('POLL_JSON ' + json.dumps(out, sort_keys=True))
"#,
            ids = ids_json
        ),
    )
    .unwrap();
    let out = Command::new(&stock)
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
    assert!(out.status.success(), "stock poll failed: {text}");
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("POLL_JSON "))
        .unwrap_or_else(|| panic!("no POLL_JSON: {text}"));
    let want: Value = serde_json::from_str(line).unwrap();

    let js = format!(
        r#"
const [rig_ob, rig_arm] = _armature('Rig', [['Bone', [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], null]]);
const cam = D.objects.new('Camera', D.cameras.new('Camera'));
C.scene.collection.objects.link(cam);
C.scene.camera = cam;
const act = D.actions.new('A');
const adt = rig_ob.animation_data_create();
adt.action = act;
adt.action_slot = act.slots.new('OBJECT', 'Rig');
act.fcurve_ensure_for_datablock(rig_ob, 'location', {{index: 0}});
rig_arm.collections.new('Used').assign(rig_arm.bones['Bone']);
rig_arm.collections.new('Solo').is_solo = true;
for (const pbone of rig_ob.pose.bones) {{ pbone.select = true; }}
bpy.ops.pose.selection_set_add({{}});
bpy.ops.pose.selection_set_add({{}});
bpy.ops.pose.selection_set_assign({{}});
const ids = {ids};
const pollAll = () => {{
  const out = {{}};
  for (const idn of ids) {{
    const parts = idn.split('.');
    out[idn] = !!bpy.ops[parts[0]][parts[1]].poll();
  }}
  return out;
}};
const result = {{}};
result.ready = pollAll();
C.scene.camera = null;
for (const other of C.scene.objects) {{ other.select_set(false); }}
C.view_layer.objects.active = null;
if (C.object && C.object.mode !== 'OBJECT') {{ bpy.ops.object.mode_set({{mode: 'OBJECT'}}); }}
result.bare = pollAll();
return result;
"#,
        ids = serde_json::to_string(&ids).unwrap()
    );
    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-b4-poll");
        let mut cfg = BaConfig::default();
        handlers
            .dispatch(
                "session.reset",
                &json!({}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("reset");
        let code = format!(
            "{PREAMBLE_JS}
{js}"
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
            .unwrap_or_else(|error| panic!("poll run failed: {error:?}"));
        assert_same("polls", &value["result"], &want);
    });
}
/// The pose selection sets Baku saves are the stock RNA layout: stock Blender must open the file
/// and read the exact names, the exact bone_ids of every set and the active index, and its own
/// pose.selection_set_select must act on them. Baku writes the file through session.save.
#[test]
fn saved_selection_sets_reopen_in_stock() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b4_selsets_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let blend = dir.join("selection-sets.blend");
    let script = dir.join("reopen.py");
    std::fs::write(
        &script,
        format!(
            r#"import bpy, json
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.open_mainfile(filepath={blend})
ob = bpy.data.objects['Rig']
out = {{"sets": [{{"name": s.name, "bones": [b.name for b in s.bone_ids],
                   "selected": bool(s.is_selected)}} for s in ob.selection_sets],
        "active": int(ob.active_selection_set),
        "bones": sorted(b.name for b in ob.data.bones)}}
for o in bpy.context.scene.objects:
    o.select_set(o.name == 'Rig')
bpy.context.view_layer.objects.active = ob
bpy.ops.object.mode_set(mode='POSE')
for pbone in ob.pose.bones:
    pbone.select = False
out["select_status"] = list(bpy.ops.pose.selection_set_select(selection_set_index=0))
out["selected"] = sorted(pbone.name for pbone in ob.pose.bones if pbone.select)
print('BL_OPS_JSON ' + json.dumps(out, sort_keys=True))
"#,
            blend = json!(blend.to_string_lossy())
        ),
    )
    .unwrap();
    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-bl-ops-b4-selsets");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        handlers
            .dispatch(
                "session.reset",
                &json!({}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("session.reset");
        let code = format!(
            r#"{PREAMBLE_JS}
{rig}
const rig = C.object;
for (const pbone of rig.pose.bones) {{ pbone.select = pbone.name !== 'Other'; }}
bpy.ops.pose.selection_set_add_and_assign({{}});
rig.selection_sets[0].name = 'Legs';
for (const pbone of rig.pose.bones) {{ pbone.select = pbone.name === 'Bone'; }}
bpy.ops.pose.selection_set_add({{}});
rig.selection_sets[1].name = 'Arms';
bpy.ops.pose.selection_set_assign({{}});
rig.active_selection_set = 1;
return [rig.selection_sets.length, rig.active_selection_set];"#,
            rig = rig_scene_js()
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
            .unwrap_or_else(|error| panic!("selection set run failed: {error:?}"));
        assert_eq!(value["result"], json!([2, 1]), "{value}");
        handlers
            .dispatch(
                "session.save",
                &json!({"path": blend.to_string_lossy()}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap_or_else(|error| panic!("session.save failed: {error:?}"));
        assert!(blend.is_file(), "{} was not written", blend.display());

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
            "stock reopen failed: {text}\n--- stderr ---\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let line = text
            .lines()
            .find_map(|line| line.strip_prefix("BL_OPS_JSON "))
            .unwrap_or_else(|| panic!("no BL_OPS_JSON: {text}"));
        let want: Value = serde_json::from_str(line).unwrap();
        assert_eq!(
            want["sets"],
            json!([
                {"name": "Legs", "bones": ["Bone", "Bone.001"], "selected": false},
                {"name": "Arms", "bones": ["Bone"], "selected": false}
            ]),
            "stock read different selection sets: {want}"
        );
        assert_eq!(want["active"], json!(1), "{want}");
        assert_eq!(
            want["bones"],
            json!(["Bone", "Bone.001", "Other"]),
            "{want}"
        );
        assert_eq!(want["select_status"], json!(["FINISHED"]), "{want}");
        assert_eq!(want["selected"], json!(["Bone", "Bone.001"]), "{want}");
    });
}

/// object.paste_transform validates the clipboard grammar instead of extracting sixteen numbers
/// from arbitrary text. Each malformed literal is stock's own CANCELLED with the object untouched;
/// a non-finite value is rejected as well (a deliberate finite check: stock's literal_eval would
/// hand an infinity to mathutils).
#[test]
fn malformed_matrices_cancel_like_stock() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b4_matrix_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // Cases stock's string_to_matrix rejects too.
    let shared: [&str; 8] = [
        "Matrix(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))",
        "Matrix((1.0, 2.0, 3.0, 4.0))",
        "Matrix(((1.0, 0.0, 0.0, 4.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0)))",
        "Matrix(((1.0, 0.0, 0.0, 4.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)",
        "Matrix((__import__('os').system('true'), 0.0, 0.0, 0.0))",
        "1.0 2.0 3.0",
        "<Matrix 4x4 (1.0, 0.0, 0.0, 6.0)\n(0.0, 1.0, 0.0, 0.0)\n(0.0, 0.0, 1.0, 0.0)>",
        "not a matrix at all",
    ];
    // Cases where the finite-value check rejects what stock's Matrix would accept.
    let native_only: [&str; 2] = [
        "Matrix(((1.0, 0.0, 0.0, 1e999), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)))",
        "Matrix(((1.0, 0.0, 0.0, float('nan')), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)))",
    ];
    let script = dir.join("matrix.py");
    let cases = shared.iter().map(|text| json!(text)).collect::<Vec<_>>();
    std::fs::write(
        &script,
        format!(
            r#"import bpy, json
bpy.ops.wm.read_factory_settings(use_empty=True)
cube = bpy.data.objects.new('Cube', bpy.data.meshes.new('Cube'))
bpy.context.scene.collection.objects.link(cube)
bpy.context.view_layer.objects.active = cube
cube.select_set(True)
out = []
for text in {cases}:
    cube.location = (2.0, 0.0, 0.0)
    bpy.context.window_manager.clipboard = text
    # bpy.ops raises that report as a RuntimeError for a CANCELLED operator.
    try:
        status = list(bpy.ops.object.paste_transform(method='CURRENT'))
    except RuntimeError:
        status = ["RAISED"]
    out.append({{"status": status,
                 "location": [float(x) for x in cube.location]}})
print('BL_OPS_JSON ' + json.dumps(out, sort_keys=True))
"#,
            cases = json!(cases)
        ),
    )
    .unwrap();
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
        "stock matrix cases failed: {text}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("BL_OPS_JSON "))
        .unwrap_or_else(|| panic!("no BL_OPS_JSON: {text}"));
    let want: Value = serde_json::from_str(line).unwrap();
    for (index, case) in want.as_array().unwrap().iter().enumerate() {
        let status = case["status"].as_array().unwrap();
        assert!(
            status == &vec![json!("CANCELLED")] || status == &vec![json!("RAISED")],
            "stock case {index} ({:?}) was not rejected: {case}",
            shared[index]
        );
        let location: Vec<f64> = case["location"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        assert_eq!(
            location,
            vec![2.0, 0.0, 0.0],
            "stock case {index} moved the object: {case}"
        );
    }

    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-bl-ops-b4-matrix");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let mut all: Vec<&str> = shared.to_vec();
        all.extend(native_only.iter().copied());
        let texts = serde_json::to_string(&all).unwrap();
        let code = format!(
            r#"{PREAMBLE_JS}
_box('Cube', [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);
_select(['Cube'], 'Cube');
const cube = D.objects.get('Cube');
const out = [];
for (const text of {texts}) {{
  cube.location = [2.0, 0.0, 0.0];
  C.window_manager.clipboard = text;
  let status;
  try {{ status = bpy.ops.object.paste_transform({{method: 'CURRENT'}}); }}
  catch (error) {{ status = ["ERROR", String(error && error.message)]; }}
  out.push({{status: status, location: cube.location.toArray().map(Number)}});
}}
return out;"#
        );
        handlers
            .dispatch(
                "session.reset",
                &json!({}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .expect("session.reset");
        let value = handlers
            .dispatch(
                "script.run",
                &json!({"code": code}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap_or_else(|error| panic!("matrix run failed: {error:?}"));
        let got = value["result"].as_array().unwrap();
        assert_eq!(got.len(), all.len(), "{value}");
        for (index, case) in got.iter().enumerate() {
            assert_eq!(
                case["status"],
                json!(["CANCELLED"]),
                "native case {index} ({:?}) should be CANCELLED: {case}",
                all[index]
            );
            let location: Vec<f64> = case["location"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_f64().unwrap())
                .collect();
            assert_eq!(
                location,
                vec![2.0, 0.0, 0.0],
                "native case {index} moved the object: {case}"
            );
        }
    });
}
