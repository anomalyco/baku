//! Batch 1 of crates/ba-bl-ops against stock Blender 5.3 as a live differential oracle.
//!
//! Each case builds the same scene on both sides, calls the operator, and dumps the whole
//! observable result: every object's transform, flags, mesh (vertices, edges, polygons, loops,
//! UVs, selection), modifiers, shape keys, action F-curves, custom properties and their defaults,
//! the scene, the collections, the cursor, and every material and world node tree. The two dumps
//! must match to 1e-5, so the operator's geometry, transforms, selection and side effects are
//! compared, not a hand-picked summary.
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
import bpy, json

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

def _mesh(me):
    if me is None:
        return None
    uvs = []
    if me.uv_layers.active is not None:
        for loop in me.uv_layers.active.data:
            uvs.extend([float(loop.uv[0]), float(loop.uv[1])])
    keys = None
    if me.shape_keys is not None:
        keys = {"name": me.shape_keys.name, "blocks": [
            {"name": block.name, "value": block.value,
             "coords": [float(c) for point in block.data for c in point.co]}
            for block in me.shape_keys.key_blocks]}
    return {
        "name": me.name,
        "verts": len(me.vertices), "edges": len(me.edges), "polys": len(me.polygons), "loops": len(me.loops),
        "uv_layers": [layer.name for layer in me.uv_layers],
        "coords": [float(c) for v in me.vertices for c in v.co],
        "uvs": uvs,
        "poly_sizes": [p.loop_total for p in me.polygons],
        "poly_verts": [int(i) for p in me.polygons for i in p.vertices],
        "attributes": sorted(a.name for a in me.attributes),
        "vselect": [1 if v.select else 0 for v in me.vertices],
        "eselect": [1 if e.select else 0 for e in me.edges],
        "pselect": [1 if p.select else 0 for p in me.polygons],
        "active_poly": me.polygons.active,
        "shape_keys": keys,
    }

def _action(o):
    adt = o.animation_data
    if adt is None or adt.action is None:
        return None
    channelbag = None
    slot = adt.action_slot
    if slot is not None:
        for layer in adt.action.layers:
            for strip in layer.strips:
                channelbag = strip.channelbag(slot)
                if channelbag:
                    break
            if channelbag:
                break
    fcurves = []
    if channelbag is not None:
        for curve in channelbag.fcurves:
            fcurves.append({"data_path": curve.data_path, "array_index": curve.array_index,
                            "keys": [[float(k.co[0]), float(k.co[1])] for k in curve.keyframe_points]})
    return {"name": adt.action.name, "fcurves": fcurves}

def _tree(tree):
    if tree is None:
        return None
    return {
        "nodes": [{"name": n.name, "type": n.bl_idname, "location": _v(n.location),
                   "width": float(n.width), "height": float(n.height), "label": n.label,
                   "mute": bool(n.mute), "hide": bool(n.hide)} for n in tree.nodes],
        "links": [{"from_node": link.from_node.name, "from_socket": link.from_socket.name,
                   "to_node": link.to_node.name, "to_socket": link.to_socket.name} for link in tree.links],
    }

def _object(o):
    return {
        "name": o.name, "type": o.type,
        "parent": o.parent.name if o.parent else None,
        "location": _v(o.location), "rotation_mode": o.rotation_mode,
        "rotation_euler": _v(o.rotation_euler), "rotation_quaternion": _v(o.rotation_quaternion),
        "rotation_axis_angle": _v(o.rotation_axis_angle), "scale": _v(o.scale),
        "delta_location": _v(o.delta_location), "delta_rotation_euler": _v(o.delta_rotation_euler),
        "delta_rotation_quaternion": _v(o.delta_rotation_quaternion), "delta_scale": _v(o.delta_scale),
        "matrix_world": [float(x) for row in o.matrix_world for x in row],
        "hide_render": bool(o.hide_render), "hide_viewport": bool(o.hide_viewport),
        "selected": bool(o.select_get()),
        "instance_type": o.instance_type,
        "instance_collection": o.instance_collection.name if o.instance_collection else None,
        "use_instance_faces_scale": bool(o.use_instance_faces_scale),
        "instance_faces_scale": float(o.instance_faces_scale),
        "display_shadows": bool(o.display.show_shadows),
        "show_only_shape_key": bool(o.show_only_shape_key),
        "active_shape_key_index": int(o.active_shape_key_index),
        "active_shape_key": o.active_shape_key.name if o.active_shape_key else None,
        "mesh": _mesh(o.data) if o.type == "MESH" else None,
        "modifiers": [{"name": m.name, "type": m.type,
                       "levels": int(getattr(m, "levels", 0)),
                       "render_levels": int(getattr(m, "render_levels", 0)),
                       "show_render": bool(m.show_render), "show_viewport": bool(m.show_viewport)}
                      for m in o.modifiers],
        "id_props": _id_props(o),
        "data_id_props": _id_props(o.data) if o.data is not None else {},
        "pose_bones": [{"name": bone.name, "select": bool(bone.select), "id_props": _id_props(bone)}
                       for bone in (o.pose.bones if o.pose else [])],
        "action": _action(o),
    }

def _collection(name, c):
    return {"name": name,
            "objects": sorted(o.name for o in c.objects),
            "children": sorted(child.name for child in c.children),
            "instance_offset": _v(c.instance_offset)}

def dump():
    bpy.context.view_layer.update()
    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    return {
        "scene": {"name": scene.name, "frame": scene.frame_current,
                  "camera": scene.camera.name if scene.camera else None,
                  "resolution": [scene.render.resolution_x, scene.render.resolution_y],
                  "pixel_aspect": [float(scene.render.pixel_aspect_x), float(scene.render.pixel_aspect_y)],
                  "world": scene.world.name if scene.world else None},
        "cursor": _v(scene.cursor.location),
        "active": view_layer.objects.active.name if view_layer.objects.active else None,
        "selection": sorted(o.name for o in view_layer.objects if o.select_get()),
        "collections": [_collection("__master__", scene.collection)]
            + [_collection(c.name, c) for c in sorted(bpy.data.collections, key=lambda c: c.name)],
        "objects": [_object(o) for o in sorted(scene.objects, key=lambda o: o.name)],
        "materials": [{"name": m.name, "tree": _tree(m.node_tree) if m.use_nodes else None}
                      for m in sorted(bpy.data.materials, key=lambda m: m.name)],
        "worlds": [{"name": w.name, "tree": _tree(w.node_tree) if w.node_tree else None,
                    "use_eevee_finite_volume": bool(w.use_eevee_finite_volume)}
                   for w in sorted(bpy.data.worlds, key=lambda w: w.name)],
    }
"#;

const PREAMBLE_JS: &str = r#"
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
const _vec = (value) => {
  if (value === null || value === undefined) { return null; }
  if (typeof value.toArray === "function") { return value.toArray().map(Number); }
  const out = [];
  for (let i = 0; i < value.length; i++) { out.push(Number(value[i])); }
  return out;
};
const _plain = (value) => {
  if (value === null || value === undefined) { return null; }
  if (typeof value === "boolean" || typeof value === "number" || typeof value === "string") { return value; }
  if (Array.isArray(value)) { return value.map(Number); }
  if (typeof value.length === "number") { return _vec(value); }
  return String(value);
};
const _keys = (object) => Object.keys(object).sort();
const _idProps = (item) => {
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
const _mesh = (me) => {
  if (me === null || me === undefined) { return null; }
  const uvs = [];
  const active = me.uv_layers.active;
  if (active) { for (const loop of active.data) { uvs.push(Number(loop.uv[0]), Number(loop.uv[1])); } }
  let keys = null;
  if (me.shape_keys) {
    const blocks = [];
    for (const block of me.shape_keys.key_blocks) {
      const coords = [];
      for (const point of block.data) { for (let i = 0; i < 3; i++) { coords.push(Number(point.co[i])); } }
      blocks.push({ name: block.name, value: Number(block.value), coords: coords });
    }
    keys = { name: me.shape_keys.name, blocks: blocks };
  }
  const coords = [];
  for (const v of me.vertices) { coords.push(Number(v.co[0]), Number(v.co[1]), Number(v.co[2])); }
  const poly_sizes = [];
  const poly_verts = [];
  for (const p of me.polygons) {
    poly_sizes.push(p.loop_total);
    for (const index of p.vertices.toArray()) { poly_verts.push(index); }
  }
  const vselect = [];
  for (const v of me.vertices) { vselect.push(v.select ? 1 : 0); }
  const eselect = [];
  for (const e of me.edges) { eselect.push(e.select ? 1 : 0); }
  const pselect = [];
  for (const p of me.polygons) { pselect.push(p.select ? 1 : 0); }
  const attributes = [];
  for (const a of me.attributes) { attributes.push(a.name); }
  attributes.sort();
  return {
    name: me.name,
    verts: me.vertices.length, edges: me.edges.length, polys: me.polygons.length, loops: me.loops.length,
    uv_layers: Array.from(me.uv_layers).map((layer) => layer.name),
    coords: coords, uvs: uvs, poly_sizes: poly_sizes, poly_verts: poly_verts,
    attributes: attributes, vselect: vselect, eselect: eselect, pselect: pselect,
    active_poly: me.polygons.active, shape_keys: keys,
  };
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
const _action = (o) => {
  const adt = o.animation_data;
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
const _tree = (tree) => {
  if (!tree) { return null; }
  const nodes = [];
  for (const n of tree.nodes) {
    nodes.push({ name: n.name, type: n.bl_idname, location: _vec(n.location),
      width: Number(n.width), height: Number(n.height), label: n.label,
      mute: !!n.mute, hide: !!n.hide });
  }
  const links = [];
  for (const link of tree.links) {
    links.push({ from_node: link.from_node.name, from_socket: link.from_socket.name,
      to_node: link.to_node.name, to_socket: link.to_socket.name });
  }
  return { nodes: nodes, links: links };
};
const _object = (o) => {
  const pose_bones = [];
  if (o.pose) { for (const bone of o.pose.bones) { pose_bones.push({ name: bone.name, select: !!bone.select, id_props: _idProps(bone) }); } }
  const modifiers = [];
  for (const m of o.modifiers) {
    modifiers.push({ name: m.name, type: m.type, levels: Number(m.levels === undefined ? 0 : m.levels),
      render_levels: Number(m.render_levels === undefined ? 0 : m.render_levels),
      show_render: !!m.show_render, show_viewport: !!m.show_viewport });
  }
  const matrix = [];
  for (const row of o.matrix_world.toArray()) { for (let i = 0; i < 4; i++) { matrix.push(Number(row[i])); } }
  return {
    name: o.name, type: o.type, parent: o.parent ? o.parent.name : null,
    location: _vec(o.location), rotation_mode: o.rotation_mode,
    rotation_euler: _vec(o.rotation_euler), rotation_quaternion: _vec(o.rotation_quaternion),
    rotation_axis_angle: _vec(o.rotation_axis_angle), scale: _vec(o.scale),
    delta_location: _vec(o.delta_location), delta_rotation_euler: _vec(o.delta_rotation_euler),
    delta_rotation_quaternion: _vec(o.delta_rotation_quaternion), delta_scale: _vec(o.delta_scale),
    matrix_world: matrix,
    hide_render: !!o.hide_render, hide_viewport: !!o.hide_viewport, selected: !!o.select_get(),
    instance_type: o.instance_type,
    instance_collection: o.instance_collection ? o.instance_collection.name : null,
    use_instance_faces_scale: !!o.use_instance_faces_scale,
    instance_faces_scale: Number(o.instance_faces_scale),
    display_shadows: !!o.display.show_shadows,
    show_only_shape_key: !!o.show_only_shape_key,
    active_shape_key_index: Number(o.active_shape_key_index),
    active_shape_key: o.active_shape_key ? o.active_shape_key.name : null,
    mesh: o.type === "MESH" ? _mesh(o.data) : null,
    modifiers: modifiers, id_props: _idProps(o),
    data_id_props: o.data ? _idProps(o.data) : {}, pose_bones: pose_bones,
    action: _action(o),
  };
};
const _collection = (name, c) => {
  const objects = [];
  for (const o of c.objects) { objects.push(o.name); }
  objects.sort();
  const children = [];
  for (const child of c.children) { children.push(child.name); }
  children.sort();
  return { name: name, objects: objects, children: children, instance_offset: _vec(c.instance_offset) };
};
const _sortedByName = (items) => {
  const list = Array.from(items);
  list.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  return list;
};
function dump() {
  C.view_layer.update();
  const scene = C.scene;
  const view_layer = C.view_layer;
  const collections = [_collection("__master__", scene.collection)];
  for (const c of _sortedByName(D.collections)) { collections.push(_collection(c.name, c)); }
  const materials = [];
  for (const m of _sortedByName(D.materials)) {
    materials.push({ name: m.name, tree: m.use_nodes ? _tree(m.node_tree) : null });
  }
  const worlds = [];
  for (const w of _sortedByName(D.worlds)) {
    worlds.push({ name: w.name, tree: w.node_tree ? _tree(w.node_tree) : null,
      use_eevee_finite_volume: !!w.use_eevee_finite_volume });
  }
  const selection = [];
  for (const o of view_layer.objects) { if (o.select_get()) { selection.push(o.name); } }
  selection.sort();
  return {
    scene: { name: scene.name, frame: scene.frame_current,
      camera: scene.camera ? scene.camera.name : null,
      resolution: [scene.render.resolution_x, scene.render.resolution_y],
      pixel_aspect: [Number(scene.render.pixel_aspect_x), Number(scene.render.pixel_aspect_y)],
      world: scene.world ? scene.world.name : null },
    cursor: _vec(scene.cursor.location),
    active: view_layer.objects.active ? view_layer.objects.active.name : null,
    selection: selection, collections: collections,
    objects: _sortedByName(scene.objects).map(_object), materials: materials, worlds: worlds,
  };
}
"#;

fn short(value: &Value) -> String {
    let text = value.to_string();
    if text.len() <= 120 {
        text
    } else {
        format!("{}...", &text[..120])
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

/// Run one case against both, compare the dumps, return ours for the case's own assertions.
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
    assert_same(name, &got, &want);
    got
}

#[test]
fn batch_one_operators_match_stock_blender() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b1_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    shared_engine(move |eng| {
        let mut state = SessionState::new("teartest-bl-ops-b1");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let mut case = |name: &str, py: &str, js: &str| -> Value {
            parity(eng, &mut state, &mut cfg, &dir, &stock, name, py, js)
        };
        // mesh.primitive_torus_add: stock's default torus.
        case(
            "torus_default",
            "bpy.ops.mesh.primitive_torus_add()",
            "bpy.ops.mesh.primitive_torus_add();",
        );
        case(
            "torus_ext_int",
            "bpy.ops.mesh.primitive_torus_add(major_segments=12, minor_segments=6, mode='EXT_INT', abso_major_rad=3.0, abso_minor_rad=1.0, location=(1.0, 2.0, 3.0), rotation=(0.2, 0.3, 0.4))",
            "bpy.ops.mesh.primitive_torus_add({major_segments: 12, minor_segments: 6, mode: 'EXT_INT', abso_major_rad: 3.0, abso_minor_rad: 1.0, location: [1.0, 2.0, 3.0], rotation: [0.2, 0.3, 0.4]});",
        );
        case(
            "torus_no_uvs_wrap",
            "bpy.ops.mesh.primitive_torus_add(major_segments=7, minor_segments=5, major_radius=2.0, minor_radius=0.5, generate_uvs=False)",
            "bpy.ops.mesh.primitive_torus_add({major_segments: 7, minor_segments: 5, major_radius: 2.0, minor_radius: 0.5, generate_uvs: false});",
        );
        case(
            "torus_cursor_align",
            "bpy.context.scene.cursor.location = (1.0, -2.0, 0.5)\nbpy.context.scene.cursor.rotation_euler = (0.3, 0.0, 0.5)\nbpy.ops.mesh.primitive_torus_add(align='CURSOR', rotation=(0.0, 0.0, 0.0))",
            "C.scene.cursor.location = [1.0, -2.0, 0.5];\nC.scene.cursor.rotation_euler = [0.3, 0.0, 0.5];\nbpy.ops.mesh.primitive_torus_add({align: 'CURSOR', rotation: [0.0, 0.0, 0.0]});",
        );
        case(
            "align_negative_active",
            "box('A', (1.0, 1.0, 1.0), (3.0, 0.0, 0.0))\nbox('B', (0.5, 2.0, 1.0), (-1.0, 2.0, 1.0))\nbox('C', (2.0, 0.5, 3.0), (0.0, -2.0, -1.0))\nselect(['A', 'B', 'C'], 'B')\nbpy.ops.object.align(align_axis={'X', 'Z'}, relative_to='OPT_4', align_mode='OPT_1', bb_quality=True)",
            "_box('A', [1.0, 1.0, 1.0], [3.0, 0.0, 0.0]);\n_box('B', [0.5, 2.0, 1.0], [-1.0, 2.0, 1.0]);\n_box('C', [2.0, 0.5, 3.0], [0.0, -2.0, -1.0]);\n_select(['A', 'B', 'C'], 'B');\nbpy.ops.object.align({align_axis: ['X', 'Z'], relative_to: 'OPT_4', align_mode: 'OPT_1', bb_quality: true});",
        );
        case(
            "align_centers_selection",
            "box('A', (1.0, 1.0, 1.0), (3.0, 0.0, 0.0), (0.3, 0.0, 0.2))\nbox('B', (0.5, 2.0, 1.0), (-1.0, 2.0, 1.0))\nbox('C', (2.0, 0.5, 3.0), (0.0, -2.0, -1.0), (0.0, 0.4, 0.0))\nselect(['A', 'B', 'C'], 'A')\nbpy.ops.object.align(align_axis={'X', 'Y', 'Z'}, relative_to='OPT_3', align_mode='OPT_2', bb_quality=False)",
            "_box('A', [1.0, 1.0, 1.0], [3.0, 0.0, 0.0], [0.3, 0.0, 0.2]);\n_box('B', [0.5, 2.0, 1.0], [-1.0, 2.0, 1.0]);\n_box('C', [2.0, 0.5, 3.0], [0.0, -2.0, -1.0], [0.0, 0.4, 0.0]);\n_select(['A', 'B', 'C'], 'A');\nbpy.ops.object.align({align_axis: ['X', 'Y', 'Z'], relative_to: 'OPT_3', align_mode: 'OPT_2', bb_quality: false});",
        );
        case(
            "align_cursor_positive",
            "box('A', (1.0, 2.0, 0.5), (3.0, 0.0, 0.0))\nbox('B', (0.5, 1.0, 1.0), (-1.0, 2.0, 1.0), (0.0, 0.0, 0.5))\nbpy.context.scene.cursor.location = (1.0, -1.0, 2.0)\nselect(['A', 'B'], 'B')\nbpy.ops.object.align(align_axis={'Y'}, relative_to='OPT_2', align_mode='OPT_3', bb_quality=True)",
            "_box('A', [1.0, 2.0, 0.5], [3.0, 0.0, 0.0]);\n_box('B', [0.5, 1.0, 1.0], [-1.0, 2.0, 1.0], [0.0, 0.0, 0.5]);\nC.scene.cursor.location = [1.0, -1.0, 2.0];\n_select(['A', 'B'], 'B');\nbpy.ops.object.align({align_axis: ['Y'], relative_to: 'OPT_2', align_mode: 'OPT_3', bb_quality: true});",
        );
        case(
            "randomize_loc_rot_scale",
            "box('A', (1.0, 1.0, 1.0), (3.0, 0.0, 0.0))\nbox('B', (0.5, 2.0, 1.0), (-1.0, 2.0, 1.0), (0.2, 0.1, 0.3), (2.0, 1.0, 1.5))\nbox('C', (2.0, 0.5, 3.0), (0.0, -2.0, -1.0))\nselect(['A', 'B', 'C'], 'A')\nbpy.ops.object.randomize_transform(random_seed=7, loc=(1.0, 2.0, 3.0), rot=(0.5, 0.6, 0.7), scale=(1.5, 1.5, 1.5), scale_even=False)",
            "_box('A', [1.0, 1.0, 1.0], [3.0, 0.0, 0.0]);\n_box('B', [0.5, 2.0, 1.0], [-1.0, 2.0, 1.0], [0.2, 0.1, 0.3], [2.0, 1.0, 1.5]);\n_box('C', [2.0, 0.5, 3.0], [0.0, -2.0, -1.0]);\n_select(['A', 'B', 'C'], 'A');\nbpy.ops.object.randomize_transform({random_seed: 7, loc: [1.0, 2.0, 3.0], rot: [0.5, 0.6, 0.7], scale: [1.5, 1.5, 1.5], scale_even: false});",
        );
        case(
            "randomize_delta_even",
            "ob = box('A', (1.0, 1.0, 1.0), (3.0, 0.0, 0.0), (0.0, 0.0, 0.0), (2.0, 2.0, 2.0))\nob.rotation_mode = 'QUATERNION'\nob.delta_location = (1.0, 0.0, 0.0)\nselect(['A'], 'A')\nbpy.ops.object.randomize_transform(random_seed=0, use_delta=True, loc=(0.5, 0.5, 0.5), rot=(0.2, 0.2, 0.2), scale=(2.0, 2.0, 2.0), scale_even=True)",
            "const ob = _box('A', [1.0, 1.0, 1.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);\nob.rotation_mode = 'QUATERNION';\nob.delta_location = [1.0, 0.0, 0.0];\n_select(['A'], 'A');\nbpy.ops.object.randomize_transform({random_seed: 0, use_delta: true, loc: [0.5, 0.5, 0.5], rot: [0.2, 0.2, 0.2], scale: [2.0, 2.0, 2.0], scale_even: true});",
        );
        case(
            "select_pattern_case",
            "box('Cube', (1.0, 1.0, 1.0))\nbox('Cube.001', (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))\nbox('Cylinder', (1.0, 1.0, 1.0), (4.0, 0.0, 0.0))\nbox('Sphere', (1.0, 1.0, 1.0), (6.0, 0.0, 0.0))\nselect(['Cube', 'Cylinder'], 'Cube')\nbpy.ops.object.select_pattern(pattern='Cube*', extend=False, case_sensitive=True)",
            "_box('Cube', [1.0, 1.0, 1.0]);\n_box('Cube.001', [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);\n_box('Cylinder', [1.0, 1.0, 1.0], [4.0, 0.0, 0.0]);\n_box('Sphere', [1.0, 1.0, 1.0], [6.0, 0.0, 0.0]);\n_select(['Cube', 'Cylinder'], 'Cube');\nbpy.ops.object.select_pattern({pattern: 'Cube*', extend: false, case_sensitive: true});",
        );
        case(
            "select_pattern_insensitive",
            "box('Cube', (1.0, 1.0, 1.0))\nbox('cube.001', (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))\nbox('Cylinder', (1.0, 1.0, 1.0), (4.0, 0.0, 0.0))\nselect(['Cube', 'Cylinder'], 'Cube')\nbpy.ops.object.select_pattern(pattern='cube*', extend=True, case_sensitive=False)",
            "_box('Cube', [1.0, 1.0, 1.0]);\n_box('cube.001', [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);\n_box('Cylinder', [1.0, 1.0, 1.0], [4.0, 0.0, 0.0]);\n_select(['Cube', 'Cylinder'], 'Cube');\nbpy.ops.object.select_pattern({pattern: 'cube*', extend: true, case_sensitive: false});",
        );
        case(
            "select_camera",
            "box('Cube', (1.0, 1.0, 1.0))\ncam = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))\nbpy.context.scene.collection.objects.link(cam)\nbpy.context.scene.camera = cam\nselect(['Cube'], 'Cube')\nbpy.ops.object.select_camera()",
            "_box('Cube', [1.0, 1.0, 1.0]);\nconst cam = D.objects.new('Camera', D.cameras.new('Camera'));\nC.scene.collection.objects.link(cam);\nC.scene.camera = cam;\n_select(['Cube'], 'Cube');\nbpy.ops.object.select_camera({});",
        );
        case(
            "select_camera_extend",
            "box('Cube', (1.0, 1.0, 1.0))\ncam = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))\nbpy.context.scene.collection.objects.link(cam)\nbpy.context.scene.camera = cam\nselect(['Cube'], 'Cube')\nbpy.ops.object.select_camera(extend=True)",
            "_box('Cube', [1.0, 1.0, 1.0]);\nconst cam = D.objects.new('Camera', D.cameras.new('Camera'));\nC.scene.collection.objects.link(cam);\nC.scene.camera = cam;\n_select(['Cube'], 'Cube');\nbpy.ops.object.select_camera({extend: true});",
        );
        case(
            "select_hierarchy_children",
            "p = box('P', (1.0, 1.0, 1.0))\nc1 = box('C1', (0.5, 0.5, 0.5), (2.0, 0.0, 0.0))\nc2 = box('C2', (0.5, 0.5, 0.5), (0.0, 2.0, 0.0))\ng = box('G', (0.5, 0.5, 0.5), (0.0, 0.0, 2.0))\nc1.parent = p\nc2.parent = p\ng.parent = c1\nselect(['P'], 'P')\nbpy.ops.object.select_hierarchy(direction='CHILD', extend=False)",
            "const p = _box('P', [1.0, 1.0, 1.0]);\nconst c1 = _box('C1', [0.5, 0.5, 0.5], [2.0, 0.0, 0.0]);\nconst c2 = _box('C2', [0.5, 0.5, 0.5], [0.0, 2.0, 0.0]);\nconst g = _box('G', [0.5, 0.5, 0.5], [0.0, 0.0, 2.0]);\nc1.parent = p;\nc2.parent = p;\ng.parent = c1;\n_select(['P'], 'P');\nbpy.ops.object.select_hierarchy({direction: 'CHILD', extend: false});",
        );
        case(
            "select_hierarchy_parent",
            "p = box('P', (1.0, 1.0, 1.0))\nc1 = box('C1', (0.5, 0.5, 0.5), (2.0, 0.0, 0.0))\nc2 = box('C2', (0.5, 0.5, 0.5), (0.0, 2.0, 0.0))\nc1.parent = p\nc2.parent = p\nselect(['C1'], 'C1')\nbpy.ops.object.select_hierarchy(direction='PARENT', extend=True)",
            "const p = _box('P', [1.0, 1.0, 1.0]);\nconst c1 = _box('C1', [0.5, 0.5, 0.5], [2.0, 0.0, 0.0]);\nconst c2 = _box('C2', [0.5, 0.5, 0.5], [0.0, 2.0, 0.0]);\nc1.parent = p;\nc2.parent = p;\n_select(['C1'], 'C1');\nbpy.ops.object.select_hierarchy({direction: 'PARENT', extend: true});",
        );
        case(
            "subdivision_new",
            "box('A', (1.0, 1.0, 1.0))\nselect(['A'], 'A')\nbpy.ops.object.subdivision_set(level=2, relative=False)",
            "_box('A', [1.0, 1.0, 1.0]);\n_select(['A'], 'A');\nbpy.ops.object.subdivision_set({level: 2, relative: false});",
        );
        case(
            "subdivision_relative",
            "ob = box('A', (1.0, 1.0, 1.0))\nmod = ob.modifiers.new('Subdivision', 'SUBSURF')\nmod.levels = 1\nselect(['A'], 'A')\nbpy.ops.object.subdivision_set(level=3, relative=True)",
            "const ob = _box('A', [1.0, 1.0, 1.0]);\nconst mod = ob.modifiers.new('Subdivision', 'SUBSURF');\nmod.levels = 1;\n_select(['A'], 'A');\nbpy.ops.object.subdivision_set({level: 3, relative: true});",
        );
        case(
            "isolate_type_render",
            "box('A', (1.0, 1.0, 1.0))\nbox('B', (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))\nbox('C', (1.0, 1.0, 1.0), (4.0, 0.0, 0.0))\ncam = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))\nbpy.context.scene.collection.objects.link(cam)\nselect(['A', 'B'], 'B')\nbpy.ops.object.isolate_type_render()",
            "_box('A', [1.0, 1.0, 1.0]);\n_box('B', [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);\n_box('C', [1.0, 1.0, 1.0], [4.0, 0.0, 0.0]);\nconst cam = D.objects.new('Camera', D.cameras.new('Camera'));\nC.scene.collection.objects.link(cam);\n_select(['A', 'B'], 'B');\nbpy.ops.object.isolate_type_render({});",
        );
        case(
            "hide_render_clear_all",
            "a = box('A', (1.0, 1.0, 1.0))\nb = box('B', (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))\na.hide_render = True\nb.hide_render = True\nbpy.ops.object.hide_render_clear_all()",
            "const a = _box('A', [1.0, 1.0, 1.0]);\nconst b = _box('B', [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);\na.hide_render = true;\nb.hide_render = true;\nbpy.ops.object.hide_render_clear_all({});",
        );
        case(
            "transforms_to_deltas_all",
            "ob = box('A', (1.0, 1.0, 1.0), (3.0, 2.0, 1.0), (0.2, 0.3, 0.4), (2.0, 3.0, 4.0))\nob.delta_location = (1.0, 0.0, 0.0)\nselect(['A'], 'A')\nbpy.ops.object.transforms_to_deltas(mode='ALL', reset_values=True)",
            "const ob = _box('A', [1.0, 1.0, 1.0], [3.0, 2.0, 1.0], [0.2, 0.3, 0.4], [2.0, 3.0, 4.0]);\nob.delta_location = [1.0, 0.0, 0.0];\n_select(['A'], 'A');\nbpy.ops.object.transforms_to_deltas({mode: 'ALL', reset_values: true});",
        );
        case(
            "transforms_to_deltas_quaternion",
            "ob = box('A', (1.0, 1.0, 1.0), (3.0, 2.0, 1.0), (0.2, 0.3, 0.4), (2.0, 3.0, 4.0))\nob.rotation_mode = 'QUATERNION'\nob.delta_rotation_quaternion = (0.9238795, 0.0, 0.0, 0.3826834)\nselect(['A'], 'A')\nbpy.ops.object.transforms_to_deltas(mode='ROT', reset_values=False)",
            "const ob = _box('A', [1.0, 1.0, 1.0], [3.0, 2.0, 1.0], [0.2, 0.3, 0.4], [2.0, 3.0, 4.0]);\nob.rotation_mode = 'QUATERNION';\nob.delta_rotation_quaternion = [0.9238795, 0.0, 0.0, 0.3826834];\n_select(['A'], 'A');\nbpy.ops.object.transforms_to_deltas({mode: 'ROT', reset_values: false});",
        );
        case(
            "swap_dimensions",
            "bpy.context.scene.render.resolution_x = 800\nbpy.context.scene.render.resolution_y = 600\nbpy.context.scene.render.pixel_aspect_x = 2.0\nbpy.ops.render.swap_dimensions()",
            "C.scene.render.resolution_x = 800;\nC.scene.render.resolution_y = 600;\nC.scene.render.pixel_aspect_x = 2.0;\nbpy.ops.render.swap_dimensions({});",
        );
        case(
            "instance_offset_from_cursor",
            "bpy.context.scene.cursor.location = (1.0, 2.0, 3.0)\nbpy.ops.object.instance_offset_from_cursor()",
            "C.scene.cursor.location = [1.0, 2.0, 3.0];\nbpy.ops.object.instance_offset_from_cursor({});",
        );
        case(
            "instance_offset_to_cursor",
            "bpy.context.scene.collection.instance_offset = (4.0, 5.0, 6.0)\nbpy.ops.object.instance_offset_to_cursor()",
            "C.scene.collection.instance_offset = [4.0, 5.0, 6.0];\nbpy.ops.object.instance_offset_to_cursor({});",
        );
        case(
            "instance_offset_from_object",
            "ob = box('A', (1.0, 1.0, 1.0), (3.0, 2.0, 1.0), (0.0, 0.0, 0.7))\nselect(['A'], 'A')\nbpy.ops.object.instance_offset_from_object()",
            "_box('A', [1.0, 1.0, 1.0], [3.0, 2.0, 1.0], [0.0, 0.0, 0.7]);\n_select(['A'], 'A');\nbpy.ops.object.instance_offset_from_object({});",
        );
        case(
            "shape_key_transfer_offset",
            "target = box('Target', (1.0, 1.0, 1.0))\nsrc = box('Source', (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))\nsrc.shape_key_add(name='Basis', from_mix=False)\nkey = src.shape_key_add(name='Smile', from_mix=False)\nfor point in key.data:\n    point.co = (point.co.x * 1.1, point.co.y * 1.2, point.co.z * 1.3)\nkey.value = 1.0\nsrc.active_shape_key_index = 1\nselect(['Target', 'Source'], 'Target')\nbpy.ops.object.shape_key_transfer(mode='OFFSET', use_clamp=False)",
            "const target = _box('Target', [1.0, 1.0, 1.0]);\nconst src = _box('Source', [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);\nsrc.shape_key_add({name: 'Basis', from_mix: false});\nconst key = src.shape_key_add({name: 'Smile', from_mix: false});\nfor (const point of key.data) { point.co = [point.co[0] * 1.1, point.co[1] * 1.2, point.co[2] * 1.3]; }\nkey.value = 1.0;\nsrc.active_shape_key_index = 1;\n_select(['Target', 'Source'], 'Target');\nbpy.ops.object.shape_key_transfer({mode: 'OFFSET', use_clamp: false});",
        );
        case(
            "shape_key_transfer_relative_face",
            "target = box('Target', (1.0, 1.0, 1.0))\nsrc = box('Source', (2.0, 0.5, 1.0), (2.0, 0.0, 0.0), (0.2, 0.0, 0.4))\nsrc.shape_key_add(name='Basis', from_mix=False)\nkey = src.shape_key_add(name='Smile', from_mix=False)\nfor point in key.data:\n    point.co = (point.co.x * 1.05, point.co.y * 1.1, point.co.z + 0.1)\nkey.value = 1.0\nsrc.active_shape_key_index = 1\nselect(['Target', 'Source'], 'Target')\nbpy.ops.object.shape_key_transfer(mode='RELATIVE_FACE', use_clamp=True)",
            "const target = _box('Target', [1.0, 1.0, 1.0]);\nconst src = _box('Source', [2.0, 0.5, 1.0], [2.0, 0.0, 0.0], [0.2, 0.0, 0.4]);\nsrc.shape_key_add({name: 'Basis', from_mix: false});\nconst key = src.shape_key_add({name: 'Smile', from_mix: false});\nfor (const point of key.data) { point.co = [point.co[0] * 1.05, point.co[1] * 1.1, point.co[2] + 0.1]; }\nkey.value = 1.0;\nsrc.active_shape_key_index = 1;\n_select(['Target', 'Source'], 'Target');\nbpy.ops.object.shape_key_transfer({mode: 'RELATIVE_FACE', use_clamp: true});",
        );
        case(
            "join_uvs",
            "a = box('A', (1.0, 1.0, 1.0))\nb = box('B', (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))\na.data.uv_layers.new(name='UVMap')\nfor i, loop in enumerate(a.data.uv_layers.active.data):\n    loop.uv = (i * 0.1, 0.25)\nselect(['A', 'B'], 'A')\nbpy.ops.object.join_uvs()",
            "const a = _box('A', [1.0, 1.0, 1.0]);\nconst b = _box('B', [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);\na.data.uv_layers.new({name: 'UVMap'});\nlet at = 0;\nfor (const loop of a.data.uv_layers.active.data) { loop.uv = [at * 0.1, 0.25]; at++; }\n_select(['A', 'B'], 'A');\nbpy.ops.object.join_uvs({});",
        );
        case(
            "make_dupli_face",
            "a = box('A', (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.5))\nb = box('B', (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))\nb.data = a.data\nbox('C', (1.0, 1.0, 1.0), (0.0, 2.0, 0.0))\nselect(['A', 'B', 'C'], 'A')\nbpy.ops.object.make_dupli_face()",
            "const a = _box('A', [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.5]);\nconst b = _box('B', [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);\nb.data = a.data;\n_box('C', [1.0, 1.0, 1.0], [0.0, 2.0, 0.0]);\n_select(['A', 'B', 'C'], 'A');\nbpy.ops.object.make_dupli_face({});",
        );
        case(
            "anim_transforms_to_deltas",
            "ob = box('A', (1.0, 1.0, 1.0), (3.0, 2.0, 1.0), (0.2, 0.3, 0.4), (2.0, 3.0, 4.0))\nob.animation_data_create()\nob.animation_data.action = bpy.data.actions.new('Anim')\nfc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, 'location', index=0)\nfc.keyframe_points.add(2)\nfc.keyframe_points[0].co = (1.0, 0.0)\nfc.keyframe_points[1].co = (10.0, 5.0)\nfc.update()\nfc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, 'rotation_euler', index=2)\nfc.keyframe_points.add(2)\nfc.keyframe_points[0].co = (1.0, 0.0)\nfc.keyframe_points[1].co = (10.0, 0.5)\nfc.update()\nfc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, 'scale', index=1)\nfc.keyframe_points.add(2)\nfc.keyframe_points[0].co = (1.0, 1.0)\nfc.keyframe_points[1].co = (10.0, 3.0)\nfc.update()\nselect(['A'], 'A')\nbpy.ops.object.anim_transforms_to_deltas()",
            "const ob = _box('A', [1.0, 1.0, 1.0], [3.0, 2.0, 1.0], [0.2, 0.3, 0.4], [2.0, 3.0, 4.0]);\nob.animation_data_create();\nob.animation_data.action = D.actions.new('Anim');\nlet fc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, 'location', {index: 0});\nfc.keyframe_points.add(2);\nfc.keyframe_points[0].co = [1.0, 0.0];\nfc.keyframe_points[1].co = [10.0, 5.0];\nfc.update();\nfc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, 'rotation_euler', {index: 2});\nfc.keyframe_points.add(2);\nfc.keyframe_points[0].co = [1.0, 0.0];\nfc.keyframe_points[1].co = [10.0, 0.5];\nfc.update();\nfc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, 'scale', {index: 1});\nfc.keyframe_points.add(2);\nfc.keyframe_points[0].co = [1.0, 1.0];\nfc.keyframe_points[1].co = [10.0, 3.0];\nfc.update();\n_select(['A'], 'A');\nbpy.ops.object.anim_transforms_to_deltas({});",
        );
        case(
            "assign_property_defaults",
            "ob = box('A', (1.0, 1.0, 1.0))\nob['stiffness'] = 0.75\nob.id_properties_ui('stiffness').update(min=0.0, max=2.0)\nob.data['cloth_note'] = 'cloth'\nob.data.id_properties_ui('cloth_note').update(default='none')\nselect(['A'], 'A')\nbpy.ops.object.assign_property_defaults(process_data=True, process_bones=True)",
            "const ob = _box('A', [1.0, 1.0, 1.0]);\nob['stiffness'] = 0.75;\nob.id_properties_ui('stiffness').update({min: 0.0, max: 2.0});\nob.data['cloth_note'] = 'cloth';\nob.data.id_properties_ui('cloth_note').update({default: 'none'});\n_select(['A'], 'A');\nbpy.ops.object.assign_property_defaults({process_data: true, process_bones: true});",
        );
        case(
            "world_convert_volume",
            "w = bpy.data.worlds.new('World')\nbpy.context.scene.world = w\nw.use_nodes = True\ntree = w.node_tree\ntree.nodes.clear()\nout = tree.nodes.new('ShaderNodeOutputWorld')\nvol = tree.nodes.new('ShaderNodeVolumePrincipled')\nvol.inputs['Density'].default_value = 0.5\nvol.location = (100.0, 200.0)\ntree.links.new(vol.outputs['Volume'], out.inputs['Volume'])\nbpy.ops.world.convert_volume_to_mesh()",
            "const w = D.worlds.new('World');\nC.scene.world = w;\nw.use_nodes = true;\nconst tree = w.node_tree;\ntree.nodes.clear();\nconst out = tree.nodes.new('ShaderNodeOutputWorld');\nconst vol = tree.nodes.new('ShaderNodeVolumePrincipled');\nvol.inputs.get('Density').default_value = 0.5;\nvol.location = [100.0, 200.0];\ntree.links.new(vol.outputs.get('Volume'), out.inputs.get('Volume'));\nbpy.ops.world.convert_volume_to_mesh({});",
        );
        case(
            "select_pattern_pose",
            "arm = bpy.data.armatures.new('Arm')\nob = bpy.data.objects.new('Arm', arm)\nbpy.context.scene.collection.objects.link(ob)\nbpy.context.view_layer.objects.active = ob\nob.select_set(True)\nbpy.ops.object.mode_set(mode='EDIT')\nb1 = arm.edit_bones.new('Bone')\nb1.head = (0.0, 0.0, 0.0)\nb1.tail = (0.0, 0.0, 1.0)\nb2 = arm.edit_bones.new('Bone.001')\nb2.head = (0.0, 0.0, 1.0)\nb2.tail = (0.0, 0.0, 2.0)\nb3 = arm.edit_bones.new('Other')\nb3.head = (1.0, 0.0, 0.0)\nb3.tail = (1.0, 0.0, 1.0)\nbpy.ops.object.mode_set(mode='POSE')\nfor bone in ob.pose.bones:\n    bone.select = False\nbpy.ops.object.select_pattern(pattern='Bone*', extend=True, case_sensitive=True)",
            "const arm = D.armatures.new('Arm');\nconst ob = D.objects.new('Arm', arm);\nC.scene.collection.objects.link(ob);\nC.view_layer.objects.active = ob;\nob.select_set(true);\nbpy.ops.object.mode_set({mode: 'EDIT'});\nconst b1 = arm.edit_bones.new('Bone');\nb1.head = [0.0, 0.0, 0.0];\nb1.tail = [0.0, 0.0, 1.0];\nconst b2 = arm.edit_bones.new('Bone.001');\nb2.head = [0.0, 0.0, 1.0];\nb2.tail = [0.0, 0.0, 2.0];\nconst b3 = arm.edit_bones.new('Other');\nb3.head = [1.0, 0.0, 0.0];\nb3.tail = [1.0, 0.0, 1.0];\nbpy.ops.object.mode_set({mode: 'POSE'});\nfor (const bone of ob.pose.bones) { bone.select = false; }\nbpy.ops.object.select_pattern({pattern: 'Bone*', extend: true, case_sensitive: true});",
        );
        case(
            "torus_active_collection",
            "scene = bpy.context.scene\nchild = bpy.data.collections.new('Sub')\nscene.collection.children.link(child)\nlayer = bpy.context.view_layer\nfor c in layer.layer_collection.children:\n    if c.name == 'Sub':\n        layer.active_layer_collection = c\nbpy.ops.mesh.primitive_torus_add()",
            "const child = D.collections.new('Sub');\nC.scene.collection.children.link(child);\nfor (const c of C.view_layer.layer_collection.children) { if (c.name === 'Sub') { C.view_layer.active_layer_collection = c; } }\nbpy.ops.mesh.primitive_torus_add({});",
        );
        case(
            "torus_master_collection",
            "bpy.ops.mesh.primitive_torus_add()\nassert len(bpy.context.view_layer.layer_collection.children) == 0\nassert bpy.data.objects['Torus'].users_collection[0] == bpy.context.scene.collection",
            "bpy.ops.mesh.primitive_torus_add({});\nif (C.view_layer.layer_collection.children.length !== 0) { throw new Error('unexpected child collection'); }\nif (D.objects.get('Torus').users_collection[0].name !== C.scene.collection.name) { throw new Error('not in the master collection'); }",
        );
        case(
            "blend_strings_utf8",
            "ob = box('A', (1.0, 1.0, 1.0))\nob.name = 'Aehre \\u00e4'\nob['note'] = 'gr\\u00fcn'\nbox('B', (1.0, 1.0, 1.0), (2.0, 0.0, 0.0))\nbpy.ops.wm.blend_strings_utf8_validate()",
            "const ob = _box('A', [1.0, 1.0, 1.0]);\nob.name = 'Aehre \\u00e4';\nob['note'] = 'gr\\u00fcn';\n_box('B', [1.0, 1.0, 1.0], [2.0, 0.0, 0.0]);\nbpy.ops.wm.blend_strings_utf8_validate({});",
        );
    });
}

/// The mesh state both sides read after a step has left edit mode and flushed its selection.
const SELECT_READ: &str = r#"const read = () => ({
  active: me.polygons.active,
  pselect: Array.from(me.polygons).map((p) => p.select ? 1 : 0),
  vselect: Array.from(me.vertices).map((v) => v.select ? 1 : 0),
  eselect: Array.from(me.edges).map((e) => e.select ? 1 : 0),
});"#;

/// mesh.select_next_item and mesh.select_prev_item step the edit mesh's real BMesh selection
/// history. Stock can seed that history only from Python (bm.select_history) and Baku has no
/// bmesh at all, so both sides start from .blend files stock saved while in edit mode: Mesh
/// .mselect is part of the file, and entering edit mode restores the ordered history on either
/// engine. Three fixtures carry two entries [0, 1], one entry [0], and none.
///
/// Each step is a separate command (a session.open, then one script.run per step), and leaves
/// edit mode after the operator so the mesh selection it flushed can be read. Stock's own
/// operator ignores find_adjacent's answer and always returns FINISHED; the native port reports
/// CANCELLED when the history could not move, so the expected status is derived from whether
/// stock's bmesh state changed: FINISHED exactly when it did.
#[test]
fn mesh_select_pair_matches_stock() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b1_select_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("select_pair.py");
    std::fs::write(
        &script,
        format!(
            r#"import bpy, bmesh, json
DIR = {dir}
SEQUENCE = [True, True, False, False, False, True, True]

def build(name, history):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    verts = [(x, y, 0.0) for y in range(5) for x in range(5)]
    faces = [(y*5+x, y*5+x+1, (y+1)*5+x+1, (y+1)*5+x) for y in range(4) for x in range(4)]
    me = bpy.data.meshes.new('Grid')
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new('Grid', me)
    bpy.context.scene.collection.objects.link(ob)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='DESELECT')
    bm = bmesh.from_edit_mesh(me)
    bm.faces.ensure_lookup_table()
    for index in history:
        bm.faces[index].select = True
    bm.select_flush(True)
    for index in history:
        bm.select_history.add(bm.faces[index])
    bpy.ops.wm.save_as_mainfile(filepath=DIR + '/' + name + '.blend', compress=False)

def read(ob):
    me = ob.data
    return {{"active": me.polygons.active,
             "pselect": [1 if p.select else 0 for p in me.polygons],
             "vselect": [1 if v.select else 0 for v in me.vertices],
             "eselect": [1 if e.select else 0 for e in me.edges]}}

out = {{}}
for name, history in (("two", [0, 1]), ("one", [0]), ("none", [])):
    build(name, history)
    bpy.ops.wm.open_mainfile(filepath=DIR + '/' + name + '.blend')
    ob = bpy.data.objects['Grid']
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.object.mode_set(mode='OBJECT')
    previous = read(ob)
    bpy.ops.object.mode_set(mode='EDIT')
    steps = []
    for is_next in SEQUENCE:
        status = list(bpy.ops.mesh.select_next_item() if is_next else bpy.ops.mesh.select_prev_item())
        bpy.ops.object.mode_set(mode='OBJECT')
        current = read(ob)
        bpy.ops.object.mode_set(mode='EDIT')
        # find_adjacent returns false when the history cannot move: the bmesh state is unchanged.
        steps.append({{"next": is_next, "status": status, "moved": current != previous,
                       "state": current}})
        previous = current
    bpy.ops.object.mode_set(mode='OBJECT')
    out[name] = steps
print('BL_OPS_JSON ' + json.dumps(out, sort_keys=True))
"#,
            dir = json!(dir.to_string_lossy())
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
    assert!(
        out.status.success(),
        "stock select fixture failed: {text}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("BL_OPS_JSON "))
        .unwrap_or_else(|| panic!("no BL_OPS_JSON: {text}"));
    let want: Value = serde_json::from_str(line).unwrap();

    // The two-entry history walks the faces in order, then steps back; the one-entry history
    // can only step back. Pinned so a fixture that quietly loses its history cannot pass.
    let active: Vec<i64> = want["two"]
        .as_array()
        .unwrap()
        .iter()
        .map(|step| step["state"]["active"].as_i64().unwrap())
        .collect();
    assert_eq!(active, vec![2, 3, 2, 0, 0, 0, 0], "{want}");
    assert_eq!(
        want["two"][0]["state"]["pselect"],
        json!([1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        "{want}"
    );

    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-bl-ops-b1-select");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let run = |handlers: &HandlerRegistry,
                   eng: &mut NativeEngine,
                   state: &mut SessionState,
                   cfg: &mut BaConfig,
                   code: &str,
                   what: &str|
         -> Value {
            let value = handlers
                .dispatch(
                    "script.run",
                    &json!({"code": format!("{PREAMBLE_JS}\n{SELECT_READ}\n{code}")}),
                    eng,
                    state,
                    cfg,
                    &specs,
                )
                .unwrap_or_else(|error| panic!("{what} failed: {error:?}"));
            value["result"].clone()
        };
        for name in ["two", "one", "none"] {
            let fixture = dir.join(format!("{name}.blend"));
            handlers
                .dispatch(
                    "session.open",
                    &json!({"path": fixture.to_string_lossy()}),
                    eng,
                    &mut state,
                    &mut cfg,
                    &specs,
                )
                .unwrap_or_else(|error| panic!("session.open {name}: {error:?}"));
            for (index, step) in want[name].as_array().unwrap().iter().enumerate() {
                let op = if step["next"].as_bool().unwrap() {
                    "select_next_item"
                } else {
                    "select_prev_item"
                };
                let code = format!(
                    r#"import * as bl_ops from "bl_ops";
const ob = D.objects.get('Grid');
const me = ob.data;
bpy.ops.object.mode_set({{mode: 'EDIT'}});
let status;
try {{ status = bpy.ops.mesh.{op}({{}}); }}
catch (error) {{ status = ["ERROR", String(error && error.message)]; }}
bpy.ops.object.mode_set({{mode: 'OBJECT'}});
return {{status: status, state: read()}};"#
                );
                let got = run(
                    &handlers,
                    eng,
                    &mut state,
                    &mut cfg,
                    &code,
                    &format!("{name} step {index}"),
                );
                assert_same(
                    &format!("{name}.{index}.state"),
                    &got["state"],
                    &step["state"],
                );
                assert_eq!(
                    step["status"],
                    json!(["FINISHED"]),
                    "stock {name} step {index} status"
                );
                let moved = step["moved"].as_bool().unwrap();
                let expected = if moved {
                    json!(["FINISHED"])
                } else {
                    json!(["CANCELLED"])
                };
                assert_eq!(
                    got["status"], expected,
                    "{name} step {index}: stock moved {moved}, native {:?}",
                    got["status"]
                );
            }
        }
    });
}

/// wm.blend_strings_utf8_validate repairs the file's strings at the byte level (stock walks the
/// bytes, not the decoded JavaScript strings). Stock Blender writes a .blend holding two Text
/// lines with a known ASCII marker and one valid non-ASCII line plus a non-ASCII data-block name;
/// the test then overwrites each marker in place with 0xFF bytes, which are never valid UTF-8.
/// The native operator must report exactly those two repairs, substitute '?' for every invalid
/// byte, leave the valid strings alone, and report zero changes on a second pass.
#[test]
fn blend_strings_utf8_validate_repairs_real_bytes() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b1_utf8_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let plain = dir.join("utf8-plain.blend");
    let broken = dir.join("utf8-broken.blend");
    let script = dir.join("utf8-build.py");
    std::fs::write(
        &script,
        format!(
            r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
ob = bpy.data.objects.new("Aehre \u00e4", bpy.data.meshes.new("M"))
bpy.context.scene.collection.objects.link(ob)
text = bpy.data.texts.new("RepairScript")
text.write("REPAIR_ONE_AAAAAA\nREPAIR_TWO_BBBBBB\nkeep \u00e4\n")
# Uncompressed: the two markers must appear as plain bytes to corrupt in place.
bpy.ops.wm.save_as_mainfile(filepath={plain}, compress=False)
"#,
            plain = json!(plain.to_string_lossy())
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
    assert!(
        out.status.success(),
        "stock utf8 fixture failed: {}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    // Replace the two markers with the same number of bytes so every .blend chunk offset stays
    // valid: 0xFF is not a UTF-8 continuation or lead byte.
    let mut bytes = std::fs::read(&plain).expect("read utf8 fixture");
    for marker in [b"REPAIR_ONE_AAAAAA".as_slice(), b"REPAIR_TWO_BBBBBB"] {
        assert_eq!(
            bytes.windows(marker.len()).filter(|w| *w == marker).count(),
            1,
            "marker {marker:?} must occur exactly once in the .blend"
        );
        let at = bytes
            .windows(marker.len())
            .position(|w| w == marker)
            .unwrap();
        bytes[at..at + marker.len()].fill(0xff);
    }
    std::fs::write(&broken, &bytes).unwrap();

    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-bl-ops-b1-utf8");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        handlers
            .dispatch(
                "session.open",
                &json!({"path": broken.to_string_lossy()}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap_or_else(|error| panic!("session.open utf8 fixture: {error:?}"));
        let code = r#"import * as bl_ops from "bl_ops";
const text = D.texts.get('RepairScript');
const out = {valid_before: text.lines[2].body};
out.first = __rna.utf8val();
out.lines = Array.from(text.lines).map((line) => line.body);
out.second = __rna.utf8val();
out.kept = D.objects.get('Aehre ä') ? 'Aehre ä' : null;
return out;"#;
        let value = handlers
            .dispatch(
                "script.run",
                &json!({"code": format!("{PREAMBLE_JS}\n{code}")}),
                eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap_or_else(|error| panic!("utf8 run failed: {error:?}"));
        let got = &value["result"];
        assert_eq!(got["valid_before"], json!("keep ä"), "{got}");
        assert_eq!(got["first"]["changed"], json!(2), "{got}");
        assert_eq!(
            got["first"]["repaired"],
            json!([
                "texts[\"RepairScript\"].lines[0]",
                "texts[\"RepairScript\"].lines[1]"
            ]),
            "{got}"
        );
        assert_eq!(
            got["first"]["fixed"], got["first"]["repaired"],
            "both report spellings name the same repairs: {got}"
        );
        assert!(
            got["first"]["checked"].as_i64().unwrap_or(0) > 0,
            "the walk checked strings: {got}"
        );
        // Each of the 17 invalid bytes becomes the one-byte substitute stock's BLI helper writes.
        assert_eq!(
            got["lines"],
            json!(["?????????????????", "?????????????????", "keep ä", ""]),
            "{got}"
        );
        // A repaired file is clean: the same operator reports nothing to do.
        assert_eq!(got["second"]["changed"], json!(0), "{got}");
        assert_eq!(got["second"]["repaired"], json!([]), "{got}");
        assert_eq!(got["kept"], json!("Aehre ä"), "{got}");
    });
}

/// The bpy.ops contract: every batch-1 operator is native (never the stock fallback), a failed
/// poll throws, an unknown keyword throws a TypeError, a cancelled operator returns its status,
/// and poll() answers as stock's does on the same scene.
#[test]
fn batch_one_contracts_match_stock() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b1_contracts_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("polls.py");
    std::fs::write(
        &script,
        r#"import bpy, json
bpy.ops.wm.read_factory_settings(use_empty=True)
polls = {}
for idname in ('object.select_hierarchy', 'mesh.select_next_item', 'object.align',
               'object.shape_key_transfer', 'object.subdivision_set', 'object.randomize_transform',
               'object.select_camera', 'mesh.primitive_torus_add', 'world.convert_volume_to_mesh',
               'object.assign_property_defaults', 'object.join_uvs'):
    category, name = idname.split('.')
    polls[idname] = bool(getattr(getattr(bpy.ops, category), name).poll())
print('BL_OPS_JSON ' + json.dumps(polls, sort_keys=True))
"#,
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
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("BL_OPS_JSON "))
        .unwrap_or_else(|| panic!("no BL_OPS_JSON: {text}"));
    let want: Value = serde_json::from_str(line).unwrap();

    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-bl-ops-b1-contracts");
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
        let ids = [
            "mesh.primitive_torus_add",
            "mesh.select_next_item",
            "mesh.select_prev_item",
            "object.align",
            "object.anim_transforms_to_deltas",
            "object.assign_property_defaults",
            "object.hide_render_clear_all",
            "object.instance_offset_from_cursor",
            "object.instance_offset_from_object",
            "object.instance_offset_to_cursor",
            "object.isolate_type_render",
            "object.join_uvs",
            "object.make_dupli_face",
            "object.randomize_transform",
            "object.select_camera",
            "object.select_hierarchy",
            "object.select_pattern",
            "object.shape_key_transfer",
            "object.subdivision_set",
            "object.transforms_to_deltas",
            "render.swap_dimensions",
            "wm.blend_strings_utf8_validate",
            "world.convert_volume_to_mesh",
        ];
        let code = format!(
            r#"import * as bl_ops from "bl_ops";
const ids = {ids};
const out = {{missing: ids.filter((id) => !bl_ops.has(id)), polls: {{}}}};
for (const id of ["object.select_hierarchy", "mesh.select_next_item", "object.align",
                  "object.shape_key_transfer", "object.subdivision_set", "object.randomize_transform",
                  "object.select_camera", "mesh.primitive_torus_add", "world.convert_volume_to_mesh",
                  "object.assign_property_defaults", "object.join_uvs"]) {{
  const [category, name] = id.split(".");
  out.polls[id] = bpy.ops[category][name].poll();
}}
try {{ bpy.ops.mesh.primitive_torus_add({{nope: 1}}); out.bad_kwarg = "none"; }}
catch (error) {{ out.bad_kwarg = error.constructor.name + ": " + error.message; }}
try {{ bpy.ops.object.select_hierarchy({{}}); out.poll_throw = "none"; }}
catch (error) {{ out.poll_throw = error.message; }}
out.camera = bpy.ops.object.select_camera({{}});
out.subdivision = bpy.ops.object.subdivision_set({{level: 1}});
out.deltas = bpy.ops.object.transforms_to_deltas({{}});
out.is_array = Array.isArray(out.camera) && Array.isArray(out.camera);
return out;"#,
            ids = serde_json::to_string(&ids).unwrap()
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
            .unwrap_or_else(|error| panic!("contracts run failed: {error:?}"));
        let got = &value["result"];
        assert_eq!(
            got["missing"],
            json!([]),
            "an operator fell back to stock: {got}"
        );
        assert_same("polls", &got["polls"], &want);
        assert!(
            got["bad_kwarg"].as_str().unwrap().starts_with("TypeError"),
            "{got}"
        );
        assert!(
            got["poll_throw"]
                .as_str()
                .unwrap()
                .contains("poll() failed"),
            "{got}"
        );
        assert_eq!(got["camera"], json!(["CANCELLED"]), "{got}");
        assert_eq!(got["subdivision"], json!(["CANCELLED"]), "{got}");
        assert_eq!(got["deltas"], json!(["CANCELLED"]), "{got}");
        assert_eq!(got["is_array"], json!(true), "{got}");
    });
}

/// schema.search and schema.describe see every native operator: headless-safe, with its full
/// parameter schema (types, defaults, ranges, enum items).
#[test]
fn schema_sees_the_native_operators() {
    shared_engine(|eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-bl-ops-b1-schema");
        let mut cfg = BaConfig {
            gpu: ba_protocol::GpuMode::Off,
            cycles_device: "CPU".into(),
            ..BaConfig::default()
        };
        let mut call = |cmd: &str, params: Value| -> Value {
            handlers
                .dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
                .unwrap_or_else(|error| panic!("{cmd} failed: {error:?}"))
        };
        let search = call(
            "schema.search",
            json!({"query": "torus", "category": "operator", "headless_only": true, "limit": 5}),
        );
        let items = search["items"].as_array().unwrap();
        assert!(
            items
                .iter()
                .any(|item| item["id"] == "mesh.primitive_torus_add"
                    && item["headless_safe"] == true),
            "{search}"
        );

        let describe = call("schema.describe", json!({"id": "mesh.primitive_torus_add"}));
        assert_eq!(describe["headless_safe"], json!(true));
        let params = describe["parameters"].as_array().unwrap();
        let major = params
            .iter()
            .find(|p| p["name"] == "major_segments")
            .unwrap();
        assert_eq!(major["type"], json!("INT"));
        assert_eq!(major["default"], json!(48));
        assert_eq!(major["hard_min"], json!(3.0));
        assert_eq!(major["hard_max"], json!(256.0));
        let mode = params.iter().find(|p| p["name"] == "mode").unwrap();
        assert_eq!(mode["type"], json!("ENUM"));
        assert_eq!(mode["enum"], json!(["MAJOR_MINOR", "EXT_INT"]));
        assert_eq!(mode["default"], json!("MAJOR_MINOR"));

        let randomize = call(
            "schema.describe",
            json!({"id": "object.randomize_transform"}),
        );
        let params = randomize["parameters"].as_array().unwrap();
        let seed = params.iter().find(|p| p["name"] == "random_seed").unwrap();
        assert_eq!(seed["default"], json!(0));
        assert_eq!(seed["hard_max"], json!(10000.0));
        let loc = params.iter().find(|p| p["name"] == "loc").unwrap();
        assert_eq!(loc["array_length"], json!(3));
        assert_eq!(loc["default"], json!([0.0, 0.0, 0.0]));

        let align = call("schema.describe", json!({"id": "object.align"}));
        let params = align["parameters"].as_array().unwrap();
        let axis = params.iter().find(|p| p["name"] == "align_axis").unwrap();
        assert_eq!(axis["enum"], json!(["X", "Y", "Z"]));
        assert_eq!(axis["default"], json!([]));
    });
}
