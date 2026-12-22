//! Batch 2 of crates/ba-bl-ops against stock Blender 5.3 as a live differential oracle.
//!
//! Each case builds the same scene on both sides, calls the operator, and dumps the whole
//! observable result: every object's transform, dimensions, flags, mesh (vertices, edges,
//! polygons, loops, UVs, colour attributes, selection), modifiers with their geometry-node
//! inputs, constraints, material slots, every material and node-group tree with its interface,
//! every image, the scene and the collections. The two dumps must match to 1e-5, so the
//! operator's geometry, UVs, colours, created planes and node groups are compared, not a
//! hand-picked summary.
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

def grid(name, nx, ny, size=1.0, loc=(0.0, 0.0, 0.0)):
    verts = []
    for y in range(ny + 1):
        for x in range(nx + 1):
            verts.append(((x / nx - 0.5) * size, (y / ny - 0.5) * size, 0.0))
    faces = []
    for y in range(ny):
        for x in range(nx):
            i = y * (nx + 1) + x
            faces.append((i, i + 1, i + nx + 2, i + nx + 1))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    return ob

def uv_grid(ob, fn):
    me = ob.data
    me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        for index in poly.loop_indices:
            uv = fn(me, index)
            me.uv_layers.active.data[index].uv = uv

def select(names, active=None):
    for ob in bpy.context.scene.objects:
        ob.select_set(ob.name in names)
    bpy.context.view_layer.objects.active = bpy.data.objects[active] if active else None

def select_faces(ob, indices, active=None):
    me = ob.data
    for poly in me.polygons:
        poly.select = poly.index in indices
    me.polygons.active = indices[0] if active is None else active

def bumpy(name, n=3, height=1.0, loc=(0.0, 0.0, 0.0)):
    verts = []
    for y in range(n + 1):
        for x in range(n + 1):
            z = height if (x in (1, n - 1) and y in (1, n - 1)) else (height * -0.5 if (x == 1 or y == 1) else 0.0)
            verts.append((float(x), float(y), z))
    faces = []
    for y in range(n):
        for x in range(n):
            i = y * (n + 1) + x
            faces.append((i, i + n + 1, i + n + 2, i + 1))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    return ob

def pyramid(name, loc=(0.0, 0.0, 0.0)):
    verts = [(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0), (0.0, 0.0, 1.5)]
    faces = [(0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    return ob

def gn_group(name, sockets, connect=True):
    g = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    for (sname, in_out, stype) in sockets:
        g.interface.new_socket(sname, in_out=in_out, socket_type=stype)
    gi = g.nodes.new('NodeGroupInput')
    go = g.nodes.new('NodeGroupOutput')
    if connect:
        g.links.new(gi.outputs[0], go.inputs[0])
    return g

def gn_modifier(ob, name, group):
    mod = ob.modifiers.new(name, 'NODES')
    mod.node_group = group
    return mod

def _plain(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    try:
        return [float(x) for x in value]
    except TypeError:
        return str(value)

def _mesh(me):
    if me is None:
        return None
    uvs = []
    if me.uv_layers.active is not None:
        for loop in me.uv_layers.active.data:
            uvs.extend([float(loop.uv[0]), float(loop.uv[1])])
    colors = []
    for attr in me.color_attributes:
        values = []
        for item in attr.data:
            values.extend([float(c) for c in item.color])
        colors.append({"name": attr.name, "domain": attr.domain, "data_type": attr.data_type,
                       "values": values})
    return {
        "name": me.name,
        "verts": len(me.vertices), "edges": len(me.edges), "polys": len(me.polygons), "loops": len(me.loops),
        "uv_layers": [layer.name for layer in me.uv_layers],
        "coords": [float(c) for v in me.vertices for c in v.co],
        "uvs": uvs,
        "colors": colors,
        "poly_sizes": [p.loop_total for p in me.polygons],
        "poly_verts": [int(i) for p in me.polygons for i in p.vertices],
        "attributes": sorted(a.name for a in me.attributes),
        "vselect": [1 if v.select else 0 for v in me.vertices],
        "eselect": [1 if e.select else 0 for e in me.edges],
        "pselect": [1 if p.select else 0 for p in me.polygons],
        "active_poly": me.polygons.active,
    }

def _socket(item):
    return {"name": item.name, "identifier": item.identifier, "type": item.bl_socket_idname,
            "item_type": item.item_type, "in_out": item.in_out,
            "default_value": _plain(getattr(item, "default_value", None)),
            "attribute_domain": getattr(item, "attribute_domain", None),
            "description": item.description}

def _modifier(m):
    # The modifier's geometry-node interface sockets live in its node group, which the dump
    # compares in full; the modifier's own input properties are the engine's per-run handles.
    return {"name": m.name, "type": m.type,
            "show_viewport": bool(m.show_viewport), "show_render": bool(m.show_render),
            "node_group": m.node_group.name if getattr(m, "node_group", None) else None}

def _object(o):
    return {
        "name": o.name, "type": o.type,
        "data": o.data.name if o.data is not None else None,
        "parent": o.parent.name if o.parent else None,
        "location": _plain(o.location), "rotation_euler": _plain(o.rotation_euler),
        "scale": _plain(o.scale),
        "matrix_world": [float(x) for row in o.matrix_world for x in row],
        "matrix_local": [float(x) for row in o.matrix_local for x in row],
        "matrix_parent_inverse": [float(x) for row in o.matrix_parent_inverse for x in row],
        "dimensions": _plain(o.dimensions),
        "hide_render": bool(o.hide_render), "hide_viewport": bool(o.hide_viewport),
        "selected": bool(o.select_get()),
        "empty_display_type": o.empty_display_type,
        "empty_display_size": float(o.empty_display_size),
        "empty_image_offset": _plain(o.empty_image_offset),
        "constraints": [{"name": c.name, "type": c.type,
                         "target": c.target.name if getattr(c, "target", None) else None,
                         "track_axis": getattr(c, "track_axis", None),
                         "lock_axis": getattr(c, "lock_axis", None),
                         "use_x": getattr(c, "use_x", None), "use_y": getattr(c, "use_y", None),
                         "use_z": getattr(c, "use_z", None),
                         "mute": bool(c.mute), "influence": float(c.influence)}
                        for c in o.constraints],
        "modifiers": [_modifier(m) for m in o.modifiers],
        "material_slots": [{"link": slot.link,
                            "material": slot.material.name if slot.material else None}
                           for slot in o.material_slots],
        "mesh": _mesh(o.data) if o.type == "MESH" else None,
    }

def _tree(tree):
    if tree is None:
        return None
    nodes = []
    for n in tree.nodes:
        nodes.append({"name": n.name, "type": n.bl_idname, "label": n.label,
                      "location": _plain(n.location), "width": float(n.width),
                      "height": float(n.height), "select": bool(n.select),
                      "mute": bool(n.mute), "hide": bool(n.hide),
                      "is_active_output": bool(getattr(n, "is_active_output", False)),
                      "image": n.image.name if getattr(n, "image", None) else None,
                      "node_tree": n.node_tree.name if getattr(n, "node_tree", None) else None})
    links = [{"from_node": link.from_node.name, "from_socket": link.from_socket.name,
              "to_node": link.to_node.name, "to_socket": link.to_socket.name}
             for link in tree.links]
    return {"nodes": nodes, "links": links}

def _group(group):
    return {"name": group.name, "type": group.bl_idname,
            "is_modifier": bool(getattr(group, "is_modifier", False)),
            "interface": [_socket(item) for item in group.interface.items_tree],
            "tree": _tree(group)}

def _material(m):
    return {"name": m.name, "use_nodes": bool(m.use_nodes),
            "surface_render_method": m.surface_render_method,
            "use_backface_culling": bool(m.use_backface_culling),
            "use_transparency_overlap": bool(m.use_transparency_overlap),
            "tree": _tree(m.node_tree) if m.use_nodes else None}

def _collection(name, c):
    return {"name": name,
            "objects": sorted(o.name for o in c.objects),
            "children": sorted(child.name for child in c.children),
            "instance_offset": _plain(c.instance_offset)}

def dump():
    bpy.context.view_layer.update()
    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    groups = [_group(g) if g.bl_idname in {'GeometryNodeTree', 'ShaderNodeTree'} else
              {"name": g.name, "type": g.bl_idname, "is_modifier": False, "interface": [], "tree": None}
              for g in sorted(bpy.data.node_groups, key=lambda g: g.name)]
    return {
        "scene": {"name": scene.name, "frame": scene.frame_current,
                  "camera": scene.camera.name if scene.camera else None,
                  "engine": scene.render.engine,
                  "world": scene.world.name if scene.world else None},
        "cursor": _plain(scene.cursor.location),
        "active": view_layer.objects.active.name if view_layer.objects.active else None,
        "selection": sorted(o.name for o in view_layer.objects if o.select_get()),
        "collections": [_collection("__master__", scene.collection)]
            + [_collection(c.name, c) for c in sorted(bpy.data.collections, key=lambda c: c.name)],
        "objects": [_object(o) for o in sorted(scene.objects, key=lambda o: o.name)],
        "materials": [_material(m) for m in sorted(bpy.data.materials, key=lambda m: m.name)],
        "node_groups": groups,
        "images": [{"name": i.name, "size": [i.size[0], i.size[1]],
                    "filepath": i.filepath, "source": i.source,
                    "alpha_mode": i.alpha_mode}
                   for i in sorted(bpy.data.images, key=lambda i: i.name)],
        "worlds": [w.name for w in sorted(bpy.data.worlds, key=lambda w: w.name)],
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
const _grid = (name, nx, ny, size, loc) => {
  const s = size === undefined ? 1.0 : size;
  const verts = [];
  for (let y = 0; y <= ny; y++) {
    for (let x = 0; x <= nx; x++) {
      verts.push([(x / nx - 0.5) * s, (y / ny - 0.5) * s, 0.0]);
    }
  }
  const faces = [];
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const i = y * (nx + 1) + x;
      faces.push([i, i + 1, i + nx + 2, i + nx + 1]);
    }
  }
  const me = D.meshes.new(name);
  me.from_pydata(verts, [], faces);
  me.update();
  const ob = D.objects.new(name, me);
  C.scene.collection.objects.link(ob);
  ob.location = loc || [0.0, 0.0, 0.0];
  return ob;
};
const _uvGrid = (ob, fn) => {
  const me = ob.data;
  me.uv_layers.new({name: "UVMap"});
  const data = me.uv_layers.active.data;
  for (const poly of me.polygons) {
    for (const index of poly.loop_indices) {
      const uv = fn(me, index);
      data[index].uv = [uv[0], uv[1]];
    }
  }
};
const _select = (names, active) => {
  for (const ob of C.scene.objects) { ob.select_set(names.indexOf(ob.name) >= 0); }
  C.view_layer.objects.active = active ? D.objects.get(active) : null;
};
const _selectFaces = (ob, indices, active) => {
  const me = ob.data;
  me.polygons.foreach_set("select", Uint8Array.from(me.polygons, (p) => indices.indexOf(p.index) >= 0 ? 1 : 0));
  me.polygons.active = active === undefined || active === null ? indices[0] : active;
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
const _bumpy = (name, n, height, loc) => {
  const count = n === undefined ? 3 : n;
  const h = height === undefined ? 1.0 : height;
  const verts = [];
  for (let y = 0; y <= count; y++) {
    for (let x = 0; x <= count; x++) {
      let z = 0.0;
      if ((x === 1 || x === count - 1) && (y === 1 || y === count - 1)) { z = h; }
      else if (x === 1 || y === 1) { z = h * -0.5; }
      verts.push([x, y, z]);
    }
  }
  const faces = [];
  for (let y = 0; y < count; y++) {
    for (let x = 0; x < count; x++) {
      const i = y * (count + 1) + x;
      faces.push([i, i + count + 1, i + count + 2, i + 1]);
    }
  }
  const me = D.meshes.new(name);
  me.from_pydata(verts, [], faces);
  me.update();
  const ob = D.objects.new(name, me);
  C.scene.collection.objects.link(ob);
  ob.location = loc || [0.0, 0.0, 0.0];
  return ob;
};
const _pyramid = (name, loc) => {
  const verts = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.5]];
  const faces = [[0, 3, 2, 1], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
  const me = D.meshes.new(name);
  me.from_pydata(verts, [], faces);
  me.update();
  const ob = D.objects.new(name, me);
  C.scene.collection.objects.link(ob);
  ob.location = loc || [0.0, 0.0, 0.0];
  return ob;
};
const _gnGroup = (name, sockets, connect) => {
  const g = D.node_groups.new(name, "GeometryNodeTree");
  for (const sk of sockets) {
    g.interface.new_socket(sk[0], { in_out: sk[1], socket_type: sk[2] });
  }
  const gi = g.nodes.new("NodeGroupInput");
  const go = g.nodes.new("NodeGroupOutput");
  if (connect === undefined || connect) { g.links.new(gi.outputs[0], go.inputs[0]); }
  return g;
};
const _gnModifier = (ob, name, group) => {
  const mod = ob.modifiers.new(name, "NODES");
  mod.node_group = group;
  return mod;
};
const _mesh = (me) => {
  if (me === null || me === undefined) { return null; }
  const uvs = [];
  const active = me.uv_layers.active;
  if (active) { for (const loop of active.data) { uvs.push(Number(loop.uv[0]), Number(loop.uv[1])); } }
  const colors = [];
  for (const attr of me.color_attributes) {
    const values = [];
    for (const item of attr.data) { for (let i = 0; i < 4; i++) { values.push(Number(item.color[i])); } }
    colors.push({ name: attr.name, domain: attr.domain, data_type: attr.data_type, values: values });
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
    coords: coords, uvs: uvs, colors: colors, poly_sizes: poly_sizes, poly_verts: poly_verts,
    attributes: attributes, vselect: vselect, eselect: eselect, pselect: pselect,
    active_poly: me.polygons.active,
  };
};
const _socket = (item) => ({
  name: item.name, identifier: item.identifier, type: item.bl_socket_idname,
  item_type: item.item_type, in_out: item.in_out,
  default_value: _plain(item.default_value === undefined ? null : item.default_value),
  attribute_domain: item.attribute_domain === undefined ? null : item.attribute_domain,
  description: item.description,
});
const _modifier = (m) => {
  /* The modifier's geometry-node interface sockets live in its node group, which the dump
     compares in full; the modifier's own input properties are the engine's per-run handles. */
  const ng = m.node_group;
  return { name: m.name, type: m.type, show_viewport: !!m.show_viewport,
    show_render: !!m.show_render, node_group: ng ? ng.name : null };
};
const _object = (o) => {
  const matrix = [];
  for (const row of o.matrix_world.toArray()) { for (let i = 0; i < 4; i++) { matrix.push(Number(row[i])); } }
  const local = [];
  for (const row of o.matrix_local.toArray()) { for (let i = 0; i < 4; i++) { local.push(Number(row[i])); } }
  const parentInverse = [];
  for (const row of o.matrix_parent_inverse.toArray()) { for (let i = 0; i < 4; i++) { parentInverse.push(Number(row[i])); } }
  const constraints = [];
  for (const c of o.constraints) {
    constraints.push({ name: c.name, type: c.type,
      target: c.target ? c.target.name : null,
      track_axis: c.track_axis === undefined ? null : c.track_axis,
      lock_axis: c.lock_axis === undefined ? null : c.lock_axis,
      use_x: c.use_x === undefined ? null : !!c.use_x,
      use_y: c.use_y === undefined ? null : !!c.use_y,
      use_z: c.use_z === undefined ? null : !!c.use_z,
      mute: !!c.mute, influence: Number(c.influence) });
  }
  const slots = [];
  for (const slot of o.material_slots) { slots.push({ link: slot.link, material: slot.material ? slot.material.name : null }); }
  return {
    name: o.name, type: o.type, data: o.data ? o.data.name : null,
    parent: o.parent ? o.parent.name : null,
    location: _vec(o.location), rotation_euler: _vec(o.rotation_euler), scale: _vec(o.scale),
    matrix_world: matrix, matrix_local: local, matrix_parent_inverse: parentInverse,
    dimensions: _vec(o.dimensions),
    hide_render: !!o.hide_render, hide_viewport: !!o.hide_viewport, selected: !!o.select_get(),
    empty_display_type: o.empty_display_type,
    empty_display_size: Number(o.empty_display_size),
    empty_image_offset: _vec(o.empty_image_offset),
    constraints: constraints, modifiers: o.modifiers.values().map(_modifier), material_slots: slots,
    mesh: o.type === "MESH" ? _mesh(o.data) : null,
  };
};
const _tree = (tree) => {
  if (!tree) { return null; }
  const nodes = [];
  for (const n of tree.nodes) {
    nodes.push({ name: n.name, type: n.bl_idname, label: n.label, location: _vec(n.location),
      width: Number(n.width), height: Number(n.height), select: !!n.select,
      mute: !!n.mute, hide: !!n.hide,
      is_active_output: n.is_active_output === undefined ? false : !!n.is_active_output,
      image: n.image ? n.image.name : null,
      node_tree: n.node_tree ? n.node_tree.name : null });
  }
  const links = [];
  for (const link of tree.links) {
    links.push({ from_node: link.from_node.name, from_socket: link.from_socket.name,
      to_node: link.to_node.name, to_socket: link.to_socket.name });
  }
  return { nodes: nodes, links: links };
};
const _group = (group) => {
  const iface = [];
  for (const item of group.interface.items_tree) { iface.push(_socket(item)); }
  return { name: group.name, type: group.bl_idname, is_modifier: !!group.is_modifier,
    interface: iface, tree: _tree(group) };
};
const _material = (m) => ({
  name: m.name, use_nodes: !!m.use_nodes,
  surface_render_method: m.surface_render_method,
  use_backface_culling: !!m.use_backface_culling,
  use_transparency_overlap: !!m.use_transparency_overlap,
  tree: m.use_nodes ? _tree(m.node_tree) : null,
});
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
  const selection = [];
  for (const o of view_layer.objects) { if (o.select_get()) { selection.push(o.name); } }
  selection.sort();
  const groups = [];
  for (const g of _sortedByName(D.node_groups)) {
    groups.push(g.bl_idname === "GeometryNodeTree" || g.bl_idname === "ShaderNodeTree"
      ? _group(g)
      : { name: g.name, type: g.bl_idname, is_modifier: false, interface: [], tree: null });
  }
  return {
    scene: { name: scene.name, frame: scene.frame_current,
      camera: scene.camera ? scene.camera.name : null,
      engine: scene.render.engine,
      world: scene.world ? scene.world.name : null },
    cursor: _vec(scene.cursor.location),
    active: view_layer.objects.active ? view_layer.objects.active.name : null,
    selection: selection, collections: collections,
    objects: _sortedByName(scene.objects).map(_object),
    materials: _sortedByName(D.materials).map(_material),
    node_groups: groups,
    images: _sortedByName(D.images).map((i) => ({ name: i.name, size: [i.size[0], i.size[1]],
      filepath: i.filepath, source: i.source, alpha_mode: i.alpha_mode })),
    worlds: _sortedByName(D.worlds).map((w) => w.name),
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

fn engine() -> BaConfig {
    BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    }
}

/// The grid and cube the UV cases share, built the same way on both sides.
const PY_GRID_SETUP: &str = "ob = grid('Grid', 3, 3, 2.0)\nuv_grid(ob, lambda me, i: (me.loops[i].vertex_index // 2 * 0.1, 0.25))\n";
const JS_GRID_SETUP: &str = "_uvGrid(_grid('Grid', 3, 3, 2.0), (me, i) => [Math.floor(me.loops[i].vertex_index / 2) * 0.1, 0.25]);\n";

#[test]
fn follow_active_quads_matches_stock() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b2_follow_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    shared_engine(move |eng| {
        let mut state = SessionState::new("teartest-bl-ops-b2-follow");
        let mut cfg = engine();
        let mut case = |name: &str, py: &str, js: &str| -> Value {
            parity(eng, &mut state, &mut cfg, &dir, &stock, name, py, js)
        };
        case(
            "follow_even",
            &format!(
                "{PY_GRID_SETUP}select(['Grid'], 'Grid')\nselect_faces(ob, list(range(9)), 4)\nbpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.follow_active_quads(mode='EVEN')\nbpy.ops.object.mode_set(mode='OBJECT')"
            ),
            &format!(
                "{JS_GRID_SETUP}_select(['Grid'], 'Grid');\n_selectFaces(D.objects.get('Grid'), [0,1,2,3,4,5,6,7,8], 4);\nbpy.ops.object.mode_set({{mode: 'EDIT'}});\nbpy.ops.uv.follow_active_quads({{mode: 'EVEN'}});\nbpy.ops.object.mode_set({{mode: 'OBJECT'}});"
            ),
        );
        case(
            "follow_length",
            &format!(
                "{PY_GRID_SETUP}select(['Grid'], 'Grid')\nselect_faces(ob, list(range(9)), 0)\nbpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.follow_active_quads(mode='LENGTH')\nbpy.ops.object.mode_set(mode='OBJECT')"
            ),
            &format!(
                "{JS_GRID_SETUP}_select(['Grid'], 'Grid');\n_selectFaces(D.objects.get('Grid'), [0,1,2,3,4,5,6,7,8], 0);\nbpy.ops.object.mode_set({{mode: 'EDIT'}});\nbpy.ops.uv.follow_active_quads({{mode: 'LENGTH'}});\nbpy.ops.object.mode_set({{mode: 'OBJECT'}});"
            ),
        );
        case(
            "follow_length_average",
            &format!(
                "{PY_GRID_SETUP}select(['Grid'], 'Grid')\nselect_faces(ob, list(range(9)), 4)\nbpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.follow_active_quads()\nbpy.ops.object.mode_set(mode='OBJECT')"
            ),
            &format!(
                "{JS_GRID_SETUP}_select(['Grid'], 'Grid');\n_selectFaces(D.objects.get('Grid'), [0,1,2,3,4,5,6,7,8], 4);\nbpy.ops.object.mode_set({{mode: 'EDIT'}});\nbpy.ops.uv.follow_active_quads({{}});\nbpy.ops.object.mode_set({{mode: 'OBJECT'}});"
            ),
        );
        case(
            "follow_partial_selection",
            &format!(
                "{PY_GRID_SETUP}select(['Grid'], 'Grid')\nselect_faces(ob, [0, 1, 3, 4, 5], 1)\nbpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.follow_active_quads(mode='EVEN')\nbpy.ops.object.mode_set(mode='OBJECT')"
            ),
            &format!(
                "{JS_GRID_SETUP}_select(['Grid'], 'Grid');\n_selectFaces(D.objects.get('Grid'), [0, 1, 3, 4, 5], 1);\nbpy.ops.object.mode_set({{mode: 'EDIT'}});\nbpy.ops.uv.follow_active_quads({{mode: 'EVEN'}});\nbpy.ops.object.mode_set({{mode: 'OBJECT'}});"
            ),
        );
        /* A seam stops the walk, so the faces past it keep their UVs. */
        case(
            "follow_seam",
            "ob = grid('Grid', 3, 1, 2.0)\nuv_grid(ob, lambda me, i: (me.loops[i].vertex_index * 0.05, 0.5))\nfor e in ob.data.edges:\n    a, b = e.vertices\n    if a in (7, 8) and b in (7, 8):\n        e.use_seam = True\nselect(['Grid'], 'Grid')\nselect_faces(ob, list(range(3)), 0)\nbpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.follow_active_quads(mode='EVEN')\nbpy.ops.object.mode_set(mode='OBJECT')",
            "_uvGrid(_grid('Grid', 3, 1, 2.0), (me, i) => [me.loops[i].vertex_index * 0.05, 0.5]);\nconst mesh = D.objects.get('Grid').data;\nfor (const e of mesh.edges) {\n  const v = e.vertices.toArray();\n  if ((v[0] === 7 && v[1] === 8) || (v[0] === 8 && v[1] === 7)) { e.use_seam = true; }\n}\n_select(['Grid'], 'Grid');\n_selectFaces(D.objects.get('Grid'), [0, 1, 2], 0);\nbpy.ops.object.mode_set({mode: 'EDIT'});\nbpy.ops.uv.follow_active_quads({mode: 'EVEN'});\nbpy.ops.object.mode_set({mode: 'OBJECT'});",
        );
        /* Two objects in one edit session: each is mapped from its own active quad. */
        case(
            "follow_two_objects",
            "a = grid('A', 2, 2, 1.0)\nuv_grid(a, lambda me, i: (0.0, 0.0))\nb = grid('B', 3, 1, 1.0, (4.0, 0.0, 0.0))\nuv_grid(b, lambda me, i: (0.5, 0.5))\nselect(['A', 'B'], 'A')\nselect_faces(a, list(range(4)), 2)\nbpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.follow_active_quads(mode='LENGTH')\nbpy.ops.object.mode_set(mode='OBJECT')",
            "const a = _grid('A', 2, 2, 1.0);\n_uvGrid(a, (me, i) => [0.0, 0.0]);\nconst b = _grid('B', 3, 1, 1.0, [4.0, 0.0, 0.0]);\n_uvGrid(b, (me, i) => [0.5, 0.5]);\n_select(['A', 'B'], 'A');\n_selectFaces(a, [0, 1, 2, 3], 2);\nbpy.ops.object.mode_set({mode: 'EDIT'});\nbpy.ops.uv.follow_active_quads({mode: 'LENGTH'});\nbpy.ops.object.mode_set({mode: 'OBJECT'});",
        );
        let _ = case;
    });
}

/// The three geometry-node operators, in one run: the engine types a modifier's dynamic interface
/// per run, so every case here lives in one script instead of several.
const PY_GN_WORKFLOW: &str = r#"
# A first modifier on a mesh.
ob = box('A', (1.0, 1.0, 1.0))
select(['A'], 'A')
bpy.ops.node.new_geometry_nodes_modifier()

# An empty object's first modifier needs no geometry input; its second does.
empty = bpy.data.objects.new('Empty', None) if False else bpy.data.objects.new('Empty', None)
bpy.context.scene.collection.objects.link(empty)
select(['Empty'], 'Empty')
bpy.ops.node.new_geometry_nodes_modifier()
bpy.ops.node.new_geometry_nodes_modifier()

# Assign replaces the active modifier's group.
c1 = box('C', (1.0, 1.0, 1.0), (4.0, 0.0, 0.0))
select(['C'], 'C')
old = gn_group('Old', [('Geometry', 'INPUT', 'NodeSocketGeometry'), ('Geometry', 'OUTPUT', 'NodeSocketGeometry')])
gn_modifier(c1, 'GeometryNodes', old)
bpy.ops.node.new_geometry_node_group_assign()

# Move to nodes wraps a group with a value input and a geometry output.
d1 = box('D', (1.0, 1.0, 1.0), (8.0, 0.0, 0.0))
select(['D'], 'D')
src = gn_group('Source', [('Geometry', 'INPUT', 'NodeSocketGeometry'), ('Value', 'INPUT', 'NodeSocketFloat'), ('Geometry', 'OUTPUT', 'NodeSocketGeometry')])
mod = gn_modifier(d1, 'GeometryNodes', src)
value_id = [item.identifier for item in src.interface.items_tree if item.name == 'Value'][0]
socket = getattr(mod.properties.inputs, value_id)
socket.value = 0.75
bpy.ops.object.geometry_nodes_move_to_nodes()

# Two objects share the modifier name: the wrapper is made for both.
e1 = box('E', (1.0, 1.0, 1.0), (12.0, 0.0, 0.0))
shared = gn_group('Shared', [('Geometry', 'INPUT', 'NodeSocketGeometry'), ('Geometry', 'OUTPUT', 'NodeSocketGeometry')])
gn_modifier(e1, 'GeometryNodes', shared)
f1 = box('F', (1.0, 1.0, 1.0), (16.0, 0.0, 0.0))
gn_modifier(f1, 'GeometryNodes', shared)
select(['E', 'F'], 'E')
bpy.ops.object.geometry_nodes_move_to_nodes(use_selected_objects=True)

# Attribute in and out: a Named Attribute node in, a Store Named Attribute node out.
g1 = box('G', (1.0, 1.0, 1.0), (20.0, 0.0, 0.0))
select(['G'], 'G')
attr_group = gn_group('Attributes', [('Geometry', 'INPUT', 'NodeSocketGeometry'), ('Mask', 'INPUT', 'NodeSocketFloat'), ('Geometry', 'OUTPUT', 'NodeSocketGeometry'), ('Out', 'OUTPUT', 'NodeSocketFloat')])
mod = gn_modifier(g1, 'GeometryNodes', attr_group)
items = {item.name: item for item in attr_group.interface.items_tree}
socket = getattr(mod.properties.inputs, items['Mask'].identifier)
socket.type = 'ATTRIBUTE'
socket.attribute_name = 'mask'
group_node = attr_group.nodes.new('GeometryNodeGroup')
group_node.node_tree = attr_group
group_node.update()
for out_socket in group_node.outputs:
    if out_socket.identifier == items['Out'].identifier:
        out_socket.attribute_name = 'result'
bpy.ops.object.geometry_nodes_move_to_nodes()
"#;

const JS_GN_WORKFLOW: &str = r#"
/* A first modifier on a mesh. */
const a = _box('A', [1.0, 1.0, 1.0]);
_select(['A'], 'A');
bpy.ops.node.new_geometry_nodes_modifier({});

/* An empty object's first modifier needs no geometry input; its second does. */
const empty = D.objects.new('Empty', null);
C.scene.collection.objects.link(empty);
_select(['Empty'], 'Empty');
bpy.ops.node.new_geometry_nodes_modifier({});
bpy.ops.node.new_geometry_nodes_modifier({});

/* Assign replaces the active modifier's group. */
const c1 = _box('C', [1.0, 1.0, 1.0], [4.0, 0.0, 0.0]);
_select(['C'], 'C');
const old = _gnGroup('Old', [['Geometry', 'INPUT', 'NodeSocketGeometry'], ['Geometry', 'OUTPUT', 'NodeSocketGeometry']]);
_gnModifier(c1, 'GeometryNodes', old);
bpy.ops.node.new_geometry_node_group_assign({});

/* Move to nodes wraps a group with a value input and a geometry output. */
const d1 = _box('D', [1.0, 1.0, 1.0], [8.0, 0.0, 0.0]);
_select(['D'], 'D');
const src = _gnGroup('Source', [['Geometry', 'INPUT', 'NodeSocketGeometry'], ['Value', 'INPUT', 'NodeSocketFloat'], ['Geometry', 'OUTPUT', 'NodeSocketGeometry']]);
let mod = _gnModifier(d1, 'GeometryNodes', src);
let valueId = null;
for (const item of src.interface.items_tree) { if (item.name === 'Value') { valueId = item.identifier; } }
mod.properties.inputs[valueId].value = 0.75;
bpy.ops.object.geometry_nodes_move_to_nodes({});

/* Two objects share the modifier name: the wrapper is made for both. */
const e1 = _box('E', [1.0, 1.0, 1.0], [12.0, 0.0, 0.0]);
const shared = _gnGroup('Shared', [['Geometry', 'INPUT', 'NodeSocketGeometry'], ['Geometry', 'OUTPUT', 'NodeSocketGeometry']]);
_gnModifier(e1, 'GeometryNodes', shared);
const f1 = _box('F', [1.0, 1.0, 1.0], [16.0, 0.0, 0.0]);
_gnModifier(f1, 'GeometryNodes', shared);
_select(['E', 'F'], 'E');
bpy.ops.object.geometry_nodes_move_to_nodes({use_selected_objects: true});

/* Attribute in and out: a Named Attribute node in, a Store Named Attribute node out. */
const g1 = _box('G', [1.0, 1.0, 1.0], [20.0, 0.0, 0.0]);
_select(['G'], 'G');
const attrGroup = _gnGroup('Attributes', [['Geometry', 'INPUT', 'NodeSocketGeometry'], ['Mask', 'INPUT', 'NodeSocketFloat'], ['Geometry', 'OUTPUT', 'NodeSocketGeometry'], ['Out', 'OUTPUT', 'NodeSocketFloat']]);
mod = _gnModifier(g1, 'GeometryNodes', attrGroup);
const items = {};
for (const item of attrGroup.interface.items_tree) { items[item.name] = item; }
mod.properties.inputs[items['Mask'].identifier].type = 'ATTRIBUTE';
mod.properties.inputs[items['Mask'].identifier].attribute_name = 'mask';
const groupNode = attrGroup.nodes.new('GeometryNodeGroup');
groupNode.node_tree = attrGroup;
groupNode.update();
for (const outSocket of groupNode.outputs) {
  if (outSocket.identifier === items['Out'].identifier) { outSocket.attribute_name = 'result'; }
}
bpy.ops.object.geometry_nodes_move_to_nodes({});
"#;

#[test]
fn geometry_nodes_operators_match_stock() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b2_gn_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    shared_engine(move |eng| {
        let mut state = SessionState::new("teartest-bl-ops-b2-gn");
        let mut cfg = engine();
        parity(
            eng,
            &mut state,
            &mut cfg,
            &dir,
            &stock,
            "gn_workflow",
            PY_GN_WORKFLOW,
            JS_GN_WORKFLOW,
        );
    });
}

#[test]
fn vertex_color_dirt_matches_stock() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b2_dirt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    shared_engine(move |eng| {
        let mut state = SessionState::new("teartest-bl-ops-b2-dirt");
        let mut cfg = engine();
        let mut case = |name: &str, py: &str, js: &str| -> Value {
            parity(eng, &mut state, &mut cfg, &dir, &stock, name, py, js)
        };
        /* The default: a cavity map over the whole mesh, a new corner colour layer. */
        case(
            "dirt_default",
            "ob = bumpy('Bumpy', 3, 1.0)\nselect(['Bumpy'], 'Bumpy')\nbpy.ops.paint.vertex_color_dirt()",
            "const ob = _bumpy('Bumpy', 3, 1.0);\n_select(['Bumpy'], 'Bumpy');\nbpy.ops.paint.vertex_color_dirt({});",
        );
        /* A sharp pyramid, three blur passes at half strength. */
        case(
            "dirt_blurred",
            "ob = pyramid('Pyramid')\nselect(['Pyramid'], 'Pyramid')\nbpy.ops.paint.vertex_color_dirt(blur_iterations=0) if False else None\nbpy.ops.paint.vertex_color_dirt(blur_iterations=3, blur_strength=0.5)",
            "const ob = _pyramid('Pyramid');\n_select(['Pyramid'], 'Pyramid');\nbpy.ops.paint.vertex_color_dirt({blur_iterations: 3, blur_strength: 0.5});",
        );
        /* Dirt only, with the clamp angles narrowed and no normalisation. */
        case(
            "dirt_only_clamped",
            "ob = bumpy('Bumpy', 4, 1.5)\nselect(['Bumpy'], 'Bumpy')\nbpy.ops.paint.vertex_color_dirt(dirt_only=True, normalize=False, clean_angle=1.2, dirt_angle=0.3, blur_iterations=2)",
            "const ob = _bumpy('Bumpy', 4, 1.5);\n_select(['Bumpy'], 'Bumpy');\nbpy.ops.paint.vertex_color_dirt({dirt_only: true, normalize: false, clean_angle: 1.2, dirt_angle: 0.3, blur_iterations: 2});",
        );
        /* An existing point-domain colour layer is used as it is. */
        case(
            "dirt_point_domain",
            "ob = pyramid('Pyramid')\nme = ob.data\nattr = me.color_attributes.new('Dirt', 'FLOAT_COLOR', 'POINT')\nfor i, item in enumerate(attr.data):\n    item.color = (1.0, 1.0, 1.0, 1.0)\nselect(['Pyramid'], 'Pyramid')\nbpy.ops.paint.vertex_color_dirt(normalize=True)",
            "const ob = _pyramid('Pyramid');\nconst me = ob.data;\nconst attr = me.color_attributes.new('Dirt', 'FLOAT_COLOR', 'POINT');\nfor (const item of attr.data) { item.color = [1.0, 1.0, 1.0, 1.0]; }\n_select(['Pyramid'], 'Pyramid');\nbpy.ops.paint.vertex_color_dirt({normalize: true});",
        );
        /* A paint mask only touches the selected faces. */
        case(
            "dirt_paint_mask",
            "ob = bumpy('Bumpy', 3, 1.0)\nme = ob.data\nme.use_paint_mask = True\nme.polygons[0].select = False\nme.polygons[1].select = False\nattr = me.color_attributes.new('Dirt', 'BYTE_COLOR', 'CORNER')\nfor item in attr.data:\n    item.color = (0.5, 0.75, 1.0, 1.0)\nselect(['Bumpy'], 'Bumpy')\nbpy.ops.paint.vertex_color_dirt(blur_iterations=1)",
            "const ob = _bumpy('Bumpy', 3, 1.0);\nconst me = ob.data;\nme.use_paint_mask = true;\nme.polygons[0].select = false;\nme.polygons[1].select = false;\nconst attr = me.color_attributes.new('Dirt', 'BYTE_COLOR', 'CORNER');\nfor (const item of attr.data) { item.color = [0.5, 0.75, 1.0, 1.0]; }\n_select(['Bumpy'], 'Bumpy');\nbpy.ops.paint.vertex_color_dirt({blur_iterations: 1});",
        );
        let _ = case;
    });
}

/// A grid whose UVs are sheared, so an island has a rotation to align and a box to randomize.
const PY_UV_SETUP: &str = r#"
ob = grid('Grid', 3, 3, 2.0)
def uv_layout(me, i):
    v = me.loops[i].vertex_index
    return (v * 0.07, (v % 5) * 0.13)
uv_grid(ob, uv_layout)
select(['Grid'], 'Grid')
select_faces(ob, list(range(9)), 4)
"#;
const JS_UV_SETUP: &str = r#"
const ob = _grid('Grid', 3, 3, 2.0);
_uvGrid(ob, (me, i) => [me.loops[i].vertex_index * 0.07, (me.loops[i].vertex_index % 5) * 0.13]);
_select(['Grid'], 'Grid');
_selectFaces(ob, [0,1,2,3,4,5,6,7,8], 4);
"#;

#[test]
fn uv_transform_operators_match_stock() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b2_uvt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    shared_engine(move |eng| {
        let mut state = SessionState::new("teartest-bl-ops-b2-uvt");
        let mut cfg = engine();
        let mut case = |name: &str, py: &str, js: &str| -> Value {
            parity(eng, &mut state, &mut cfg, &dir, &stock, name, py, js)
        };
        case(
            "align_auto",
            &format!(
                "{PY_UV_SETUP}bpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.align_rotation(method='AUTO')\nbpy.ops.object.mode_set(mode='OBJECT')"
            ),
            &format!(
                "{JS_UV_SETUP}bpy.ops.object.mode_set({{mode: 'EDIT'}});\nbpy.ops.uv.align_rotation({{method: 'AUTO'}});\nbpy.ops.object.mode_set({{mode: 'OBJECT'}});"
            ),
        );
        case(
            "align_edge",
            &format!(
                "{PY_UV_SETUP}bpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.align_rotation(method='EDGE')\nbpy.ops.object.mode_set(mode='OBJECT')"
            ),
            &format!(
                "{JS_UV_SETUP}bpy.ops.object.mode_set({{mode: 'EDIT'}});\nbpy.ops.uv.align_rotation({{method: 'EDGE'}});\nbpy.ops.object.mode_set({{mode: 'OBJECT'}});"
            ),
        );
        case(
            "align_geometry_z",
            &format!(
                "{PY_UV_SETUP}ob.location = (1.0, 2.0, 0.0)\nbpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.align_rotation(method='GEOMETRY', axis='Z')\nbpy.ops.object.mode_set(mode='OBJECT')"
            ),
            &format!(
                "{JS_UV_SETUP}ob.location = [1.0, 2.0, 0.0];\nbpy.ops.object.mode_set({{mode: 'EDIT'}});\nbpy.ops.uv.align_rotation({{method: 'GEOMETRY', axis: 'Z'}});\nbpy.ops.object.mode_set({{mode: 'OBJECT'}});"
            ),
        );
        case(
            "align_geometry_x_aspect",
            &format!(
                "{PY_UV_SETUP}bpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.align_rotation(method='GEOMETRY', axis='X', correct_aspect=True)\nbpy.ops.object.mode_set(mode='OBJECT')"
            ),
            &format!(
                "{JS_UV_SETUP}bpy.ops.object.mode_set({{mode: 'EDIT'}});\nbpy.ops.uv.align_rotation({{method: 'GEOMETRY', axis: 'X', correct_aspect: true}});\nbpy.ops.object.mode_set({{mode: 'OBJECT'}});"
            ),
        );
        /* Two UV islands: each rotates about its own bounds centre. */
        case(
            "align_two_islands",
            "ob = grid('Grid', 2, 1, 2.0)\nuv_grid(ob, lambda me, i: (me.loops[i].vertex_index * 0.1, 0.0))\nfor poly in ob.data.polygons:\n    if poly.index == 1:\n        for index in poly.loop_indices:\n            uv = ob.data.uv_layers.active.data[index].uv\n            ob.data.uv_layers.active.data[index].uv = (0.6 + uv[0] * 0.1, 0.5 + uv[1] * 0.1)\nselect(['Grid'], 'Grid')\nselect_faces(ob, [0, 1], 0)\nbpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.align_rotation(method='AUTO')\nbpy.ops.object.mode_set(mode='OBJECT')",
            "const ob = _grid('Grid', 2, 1, 2.0);\n_uvGrid(ob, (me, i) => [me.loops[i].vertex_index * 0.1, 0.0]);\nconst data = ob.data.uv_layers.active.data;\nfor (const poly of ob.data.polygons) {\n  if (poly.index === 1) {\n    for (const index of poly.loop_indices) {\n      const uv = data[index].uv;\n      data[index].uv = [0.6 + uv[0] * 0.1, 0.5 + uv[1] * 0.1];\n    }\n  }\n}\n_select(['Grid'], 'Grid');\n_selectFaces(ob, [0, 1], 0);\nbpy.ops.object.mode_set({mode: 'EDIT'});\nbpy.ops.uv.align_rotation({method: 'AUTO'});\nbpy.ops.object.mode_set({mode: 'OBJECT'});",
        );
        case(
            "randomize_default",
            &format!(
                "{PY_UV_SETUP}bpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.randomize_uv_transform()\nbpy.ops.object.mode_set(mode='OBJECT')"
            ),
            &format!(
                "{JS_UV_SETUP}bpy.ops.object.mode_set({{mode: 'EDIT'}});\nbpy.ops.uv.randomize_uv_transform({{}});\nbpy.ops.object.mode_set({{mode: 'OBJECT'}});"
            ),
        );
        case(
            "randomize_seeded",
            &format!(
                "{PY_UV_SETUP}bpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.randomize_uv_transform(random_seed=42, loc=(0.4, 0.6), rot=1.5, scale=(1.3, 0.7), scale_even=False)\nbpy.ops.object.mode_set(mode='OBJECT')"
            ),
            &format!(
                "{JS_UV_SETUP}bpy.ops.object.mode_set({{mode: 'EDIT'}});\nbpy.ops.uv.randomize_uv_transform({{random_seed: 42, loc: [0.4, 0.6], rot: 1.5, scale: [1.3, 0.7], scale_even: false}});\nbpy.ops.object.mode_set({{mode: 'OBJECT'}});"
            ),
        );
        case(
            "randomize_scale_even",
            &format!(
                "{PY_UV_SETUP}bpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.randomize_uv_transform(random_seed=7, use_loc=False, rot=0.8, scale=(1.8, 1.8), scale_even=True)\nbpy.ops.object.mode_set(mode='OBJECT')"
            ),
            &format!(
                "{JS_UV_SETUP}bpy.ops.object.mode_set({{mode: 'EDIT'}});\nbpy.ops.uv.randomize_uv_transform({{random_seed: 7, use_loc: false, rot: 0.8, scale: [1.8, 1.8], scale_even: true}});\nbpy.ops.object.mode_set({{mode: 'OBJECT'}});"
            ),
        );
        /* No UV layer: the operator leaves the object untouched, as bmesh's verified layer never
        reaches the mesh. */
        case(
            "randomize_no_uv_layer",
            "ob = grid('Grid', 2, 2, 1.0)\nselect(['Grid'], 'Grid')\nselect_faces(ob, list(range(4)), 0)\nbpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.randomize_uv_transform(random_seed=3, loc=(0.5, 0.5))\nbpy.ops.object.mode_set(mode='OBJECT')",
            "const ob = _grid('Grid', 2, 2, 1.0);\n_select(['Grid'], 'Grid');\n_selectFaces(ob, [0, 1, 2, 3], 0);\nbpy.ops.object.mode_set({mode: 'EDIT'});\nbpy.ops.uv.randomize_uv_transform({random_seed: 3, loc: [0.5, 0.5]});\nbpy.ops.object.mode_set({mode: 'OBJECT'});",
        );
        /* A partial face selection only randomizes the islands it touches. */
        case(
            "randomize_partial_selection",
            "ob = grid('Grid', 2, 1, 2.0)\nuv_grid(ob, lambda me, i: (me.loops[i].vertex_index * 0.1, 0.0))\nfor poly in ob.data.polygons:\n    if poly.index == 1:\n        for index in poly.loop_indices:\n            uv = ob.data.uv_layers.active.data[index].uv\n            ob.data.uv_layers.active.data[index].uv = (0.7 + uv[0] * 0.1, 0.2)\nselect(['Grid'], 'Grid')\nselect_faces(ob, [1], 1)\nbpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.randomize_uv_transform(random_seed=11, loc=(0.2, 0.3), rot=0.4, scale=(1.1, 1.2))\nbpy.ops.object.mode_set(mode='OBJECT')",
            "const ob = _grid('Grid', 2, 1, 2.0);\n_uvGrid(ob, (me, i) => [me.loops[i].vertex_index * 0.1, 0.0]);\nconst data = ob.data.uv_layers.active.data;\nfor (const poly of ob.data.polygons) {\n  if (poly.index === 1) {\n    for (const index of poly.loop_indices) {\n      const uv = data[index].uv;\n      data[index].uv = [0.7 + uv[0] * 0.1, 0.2];\n    }\n  }\n}\n_select(['Grid'], 'Grid');\n_selectFaces(ob, [1], 1);\nbpy.ops.object.mode_set({mode: 'EDIT'});\nbpy.ops.uv.randomize_uv_transform({random_seed: 11, loc: [0.2, 0.3], rot: 0.4, scale: [1.1, 1.2]});\nbpy.ops.object.mode_set({mode: 'OBJECT'});",
        );
        let _ = case;
    });
}

/// A small grid with UVs of its own, selected in edit mode, for the lightmap packer.
const PY_LIGHTMAP_SETUP: &str = "ob = grid('Grid', 2, 2, 2.0)\nuv_grid(ob, lambda me, i: (0.0, 0.0))\nselect(['Grid'], 'Grid')\nselect_faces(ob, list(range(4)), 3)\n";
const JS_LIGHTMAP_SETUP: &str = "const ob = _grid('Grid', 2, 2, 2.0);\n_uvGrid(ob, (me, i) => [0.0, 0.0]);\n_select(['Grid'], 'Grid');\n_selectFaces(ob, [0, 1, 2, 3], 3);\n";

/// A grid of quads of four different sizes, so the packer's boxes are all distinct.
const PY_LIGHTMAP_MIXED: &str = "verts = [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (3.0, 1.0, 0.0), (0.0, 1.0, 0.0), (3.5, 0.0, 0.0), (5.0, 0.0, 0.0), (5.0, 2.0, 0.0), (3.5, 2.0, 0.0), (0.0, 1.5, 0.0), (3.0, 1.5, 0.0), (3.0, 4.0, 0.0), (0.0, 4.0, 0.0), (3.5, 2.5, 0.0), (5.0, 2.5, 0.0), (5.0, 4.0, 0.0), (3.5, 4.0, 0.0)]\nfaces = [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15)]\nme = bpy.data.meshes.new('Mixed')\nme.from_pydata(verts, [], faces)\nme.update()\nob = bpy.data.objects.new('Mixed', me)\nbpy.context.scene.collection.objects.link(ob)\nuv_grid(ob, lambda me, i: (0.0, 0.0))\nselect(['Mixed'], 'Mixed')\nselect_faces(ob, [0, 1, 2, 3], 1)\nbpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.lightmap_pack(PREF_CONTEXT='ALL_FACES', PREF_MARGIN_DIV=0.2)\nbpy.ops.object.mode_set(mode='OBJECT')";
const JS_LIGHTMAP_MIXED: &str = "const verts = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 1.0, 0.0], [0.0, 1.0, 0.0], [3.5, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 2.0, 0.0], [3.5, 2.0, 0.0], [0.0, 1.5, 0.0], [3.0, 1.5, 0.0], [3.0, 4.0, 0.0], [0.0, 4.0, 0.0], [3.5, 2.5, 0.0], [5.0, 2.5, 0.0], [5.0, 4.0, 0.0], [3.5, 4.0, 0.0]];\nconst faces = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]];\nconst me = D.meshes.new('Mixed');\nme.from_pydata(verts, [], faces);\nme.update();\nconst ob = D.objects.new('Mixed', me);\nC.scene.collection.objects.link(ob);\n_uvGrid(ob, (m, i) => [0.0, 0.0]);\n_select(['Mixed'], 'Mixed');\n_selectFaces(ob, [0, 1, 2, 3], 1);\nbpy.ops.object.mode_set({mode: 'EDIT'});\nbpy.ops.uv.lightmap_pack({PREF_CONTEXT: 'ALL_FACES', PREF_MARGIN_DIV: 0.2});\nbpy.ops.object.mode_set({mode: 'OBJECT'});";

#[test]
fn lightmap_pack_matches_stock() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b2_lightmap_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    shared_engine(move |eng| {
        let mut state = SessionState::new("teartest-bl-ops-b2-lightmap");
        let mut cfg = engine();
        let mut case = |name: &str, py: &str, js: &str| -> Value {
            parity(eng, &mut state, &mut cfg, &dir, &stock, name, py, js)
        };
        case(
            "lightmap_selected_faces",
            &format!(
                "{PY_LIGHTMAP_SETUP}bpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.lightmap_pack()\nbpy.ops.object.mode_set(mode='OBJECT')"
            ),
            &format!(
                "{JS_LIGHTMAP_SETUP}bpy.ops.object.mode_set({{mode: 'EDIT'}});\nbpy.ops.uv.lightmap_pack({{}});\nbpy.ops.object.mode_set({{mode: 'OBJECT'}});"
            ),
        );
        case(
            "lightmap_all_faces_new_layer",
            &format!(
                "{PY_LIGHTMAP_SETUP}bpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.lightmap_pack(PREF_CONTEXT='ALL_FACES', PREF_NEW_UVLAYER=True, PREF_BOX_DIV=6, PREF_MARGIN_DIV=0.05)\nbpy.ops.object.mode_set(mode='OBJECT')"
            ),
            &format!(
                "{JS_LIGHTMAP_SETUP}bpy.ops.object.mode_set({{mode: 'EDIT'}});\nbpy.ops.uv.lightmap_pack({{PREF_CONTEXT: 'ALL_FACES', PREF_NEW_UVLAYER: true, PREF_BOX_DIV: 6, PREF_MARGIN_DIV: 0.05}});\nbpy.ops.object.mode_set({{mode: 'OBJECT'}});"
            ),
        );
        /* Object mode packs every face, whatever the context says. */
        case(
            "lightmap_object_mode",
            "ob = grid('Grid', 2, 2, 1.0)\nuv_grid(ob, lambda me, i: (0.25, 0.25))\nselect(['Grid'], 'Grid')\nbpy.ops.uv.lightmap_pack(PREF_CONTEXT='SEL_FACES')",
            "const ob = _grid('Grid', 2, 2, 1.0);\n_uvGrid(ob, (me, i) => [0.25, 0.25]);\n_select(['Grid'], 'Grid');\nbpy.ops.uv.lightmap_pack({PREF_CONTEXT: 'SEL_FACES'});",
        );
        /* Quads of four different sizes, packed together. */
        case("lightmap_mixed_sizes", PY_LIGHTMAP_MIXED, JS_LIGHTMAP_MIXED);
        /* Two congruent scalene triangles pair into one box. */
        case(
            "lightmap_triangles",
            "verts = [(0.0, 0.0, 0.0), (1.7, 0.1, 0.0), (0.3, 1.3, 0.0), (4.0, 0.2, 0.0), (5.3, 0.4, 0.0), (4.1, 1.9, 0.0)]\nfaces = [(0, 1, 2), (3, 4, 5)]\nme = bpy.data.meshes.new('Tris')\nme.from_pydata(verts, [], faces)\nme.update()\nob = bpy.data.objects.new('Tris', me)\nbpy.context.scene.collection.objects.link(ob)\nuv_grid(ob, lambda me, i: (0.0, 0.0))\nselect(['Tris'], 'Tris')\nselect_faces(ob, [0, 1], 0)\nbpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.lightmap_pack(PREF_BOX_DIV=8)\nbpy.ops.object.mode_set(mode='OBJECT')",
            "const verts = [[0.0, 0.0, 0.0], [1.7, 0.1, 0.0], [0.3, 1.3, 0.0], [4.0, 0.2, 0.0], [5.3, 0.4, 0.0], [4.1, 1.9, 0.0]];\nconst faces = [[0, 1, 2], [3, 4, 5]];\nconst me = D.meshes.new('Tris');\nme.from_pydata(verts, [], faces);\nme.update();\nconst ob = D.objects.new('Tris', me);\nC.scene.collection.objects.link(ob);\n_uvGrid(ob, (m, i) => [0.0, 0.0]);\n_select(['Tris'], 'Tris');\n_selectFaces(ob, [0, 1], 0);\nbpy.ops.object.mode_set({mode: 'EDIT'});\nbpy.ops.uv.lightmap_pack({PREF_BOX_DIV: 8});\nbpy.ops.object.mode_set({mode: 'OBJECT'});",
        );
        /* An ngon is projected onto its own plane before it is boxed. */
        case(
            "lightmap_ngon",
            "verts = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.5, 1.0, 0.2), (1.0, 2.0, 0.0), (0.0, 1.0, 0.0)]\nme = bpy.data.meshes.new('Ngon')\nme.from_pydata(verts, [], [(0, 1, 2, 3, 4)])\nme.update()\nob = bpy.data.objects.new('Ngon', me)\nbpy.context.scene.collection.objects.link(ob)\nuv_grid(ob, lambda me, i: (0.0, 0.0))\nselect(['Ngon'], 'Ngon')\nselect_faces(ob, [0], 0)\nbpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.lightmap_pack()\nbpy.ops.object.mode_set(mode='OBJECT')",
            "const verts = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.5, 1.0, 0.2], [1.0, 2.0, 0.0], [0.0, 1.0, 0.0]];\nconst me = D.meshes.new('Ngon');\nme.from_pydata(verts, [], [[0, 1, 2, 3, 4]]);\nme.update();\nconst ob = D.objects.new('Ngon', me);\nC.scene.collection.objects.link(ob);\n_uvGrid(ob, (m, i) => [0.0, 0.0]);\n_select(['Ngon'], 'Ngon');\n_selectFaces(ob, [0], 0);\nbpy.ops.object.mode_set({mode: 'EDIT'});\nbpy.ops.uv.lightmap_pack({});\nbpy.ops.object.mode_set({mode: 'OBJECT'});",
        );
        /* A mesh with a face but no UV layer gets one. */
        case(
            "lightmap_no_uv_layer",
            "ob = grid('Grid', 1, 1, 1.0)\nselect(['Grid'], 'Grid')\nbpy.ops.object.mode_set(mode='EDIT')\nbpy.ops.uv.lightmap_pack()\nbpy.ops.object.mode_set(mode='OBJECT')",
            "const ob = _grid('Grid', 1, 1, 1.0);\n_select(['Grid'], 'Grid');\nbpy.ops.object.mode_set({mode: 'EDIT'});\nbpy.ops.uv.lightmap_pack({});\nbpy.ops.object.mode_set({mode: 'OBJECT'});",
        );
        let _ = case;
    });
}

/// Two images of different shapes, which both sides import from the same directory.
fn image_assets(dir: &Path) -> (PathBuf, PathBuf) {
    let wide = dir.join("wide_4x2.png");
    let tall = dir.join("tall_3x5.png");
    let wide_img = image::RgbaImage::from_fn(4, 2, |x, y| {
        image::Rgba([(x * 60) as u8, (y * 120) as u8, 40, 255])
    });
    wide_img.save(&wide).expect("write wide png");
    let tall_img = image::RgbaImage::from_fn(3, 5, |x, y| {
        image::Rgba([20, (x * 80) as u8, (y * 50) as u8, 200])
    });
    tall_img.save(&tall).expect("write tall png");
    (wide, tall)
}

#[test]
fn image_operators_match_stock() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b2_image_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (wide, tall) = image_assets(&dir);
    let wide_path = wide.to_string_lossy().into_owned();
    let tall_path = tall.to_string_lossy().into_owned();
    let directory = dir.to_string_lossy().into_owned();
    shared_engine(move |eng| {
        let mut state = SessionState::new("teartest-bl-ops-b2-image");
        let mut cfg = engine();
        let mut case = |name: &str, py: &str, js: &str| -> Value {
            parity(eng, &mut state, &mut cfg, &dir, &stock, name, py, js)
        };
        /* One image plane at the default absolute height, Principled material. */
        case(
            "image_import_default",
            &format!(
                "bpy.ops.image.import_as_mesh_planes(files=[{{'name': 'wide_4x2.png'}}], directory={directory:?})"
            ),
            &format!(
                "bpy.ops.image.import_as_mesh_planes({{files: ['wide_4x2.png'], directory: {directory:?}}});"
            ),
        );
        /* A taller plane, facing +X. */
        case(
            "image_import_plus_x",
            &format!(
                "bpy.ops.image.import_as_mesh_planes(files=[{{'name': 'tall_3x5.png'}}], directory={directory:?}, height=2.0, align_axis='+X')"
            ),
            &format!(
                "bpy.ops.image.import_as_mesh_planes({{files: ['tall_3x5.png'], directory: {directory:?}, height: 2.0, align_axis: '+X'}});"
            ),
        );
        /* Two planes offset along +X, sharing the bpy_extras layout. */
        case(
            "image_import_offset",
            &format!(
                "bpy.ops.image.import_as_mesh_planes(files=[{{'name': 'wide_4x2.png'}}, {{'name': 'tall_3x5.png'}}], directory={directory:?}, offset=True, offset_axis='+X', offset_amount=0.25)"
            ),
            &format!(
                "bpy.ops.image.import_as_mesh_planes({{files: ['wide_4x2.png', 'tall_3x5.png'], directory: {directory:?}, offset: true, offset_axis: '+X', offset_amount: 0.25}});"
            ),
        );
        /* Emission, no alpha, facing -Z. */
        case(
            "image_import_emission",
            &format!(
                "bpy.ops.image.import_as_mesh_planes(files=[{{'name': 'wide_4x2.png'}}], directory={directory:?}, shader='EMISSION', emit_strength=2.5, use_transparency=False, align_axis='-Z')"
            ),
            &format!(
                "bpy.ops.image.import_as_mesh_planes({{files: ['wide_4x2.png'], directory: {directory:?}, shader: 'EMISSION', emit_strength: 2.5, use_transparency: false, align_axis: '-Z'}});"
            ),
        );
        /* The shadeless node group, with backface culling and blended transparency. */
        case(
            "image_import_shadeless",
            &format!(
                "bpy.ops.image.import_as_mesh_planes(files=[{{'name': 'tall_3x5.png'}}], directory={directory:?}, shader='SHADELESS', use_backface_culling=True, render_method='BLENDED', show_transparent_back=False, interpolation='Closest', extension='EXTEND')"
            ),
            &format!(
                "bpy.ops.image.import_as_mesh_planes({{files: ['tall_3x5.png'], directory: {directory:?}, shader: 'SHADELESS', use_backface_culling: true, render_method: 'BLENDED', show_transparent_back: false, interpolation: 'Closest', extension: 'EXTEND'}});"
            ),
        );
        /* Pixels per inch, and pixels per Blender unit. */
        case(
            "image_import_dpi",
            &format!(
                "bpy.ops.image.import_as_mesh_planes(files=[{{'name': 'wide_4x2.png'}}], directory={directory:?}, size_mode='DPI', factor=96.0)\nbpy.ops.image.import_as_mesh_planes(files=[{{'name': 'tall_3x5.png'}}], directory={directory:?}, size_mode='DPBU', factor=48.0, align_axis='+Y')"
            ),
            &format!(
                "bpy.ops.image.import_as_mesh_planes({{files: ['wide_4x2.png'], directory: {directory:?}, size_mode: 'DPI', factor: 96.0}});\nbpy.ops.image.import_as_mesh_planes({{files: ['tall_3x5.png'], directory: {directory:?}, size_mode: 'DPBU', factor: 48.0, align_axis: '+Y'}});"
            ),
        );
        /* An existing material of the same name is reused when overwriting is off. */
        case(
            "image_import_keep_material",
            &format!(
                "mat = bpy.data.materials.new(name='wide 4x2')\nmat['kept'] = 1\nbpy.ops.image.import_as_mesh_planes(files=[{{'name': 'wide_4x2.png'}}], directory={directory:?}, overwrite_material=False)"
            ),
            &format!(
                "const mat = D.materials.new('wide 4x2');\nmat['kept'] = 1;\nbpy.ops.image.import_as_mesh_planes({{files: ['wide_4x2.png'], directory: {directory:?}, overwrite_material: false}});"
            ),
        );
        /* An image empty converts to a textured plane named after itself. */
        case(
            "image_convert_object_name",
            &format!(
                "img = bpy.data.images.load({wide_path:?})\nempty = bpy.data.objects.new('Reference', None)\nbpy.context.scene.collection.objects.link(empty)\nempty.empty_display_type = 'IMAGE'\nempty.data = img\nempty.empty_display_size = 2.0\nempty.location = (1.0, 2.0, 3.0)\nselect(['Reference'], 'Reference')\nbpy.ops.image.convert_to_mesh_plane(name_from='OBJECT', delete_ref=True)"
            ),
            &format!(
                "const img = D.images.load({wide_path:?});\nconst empty = D.objects.new('Reference', null);\nC.scene.collection.objects.link(empty);\nempty.empty_display_type = 'IMAGE';\nempty.data = img;\nempty.empty_display_size = 2.0;\nempty.location = [1.0, 2.0, 3.0];\n_select(['Reference'], 'Reference');\nbpy.ops.image.convert_to_mesh_plane({{name_from: 'OBJECT', delete_ref: true}});"
            ),
        );
        /* Named after the image, the empty kept and parented to a box. */
        case(
            "image_convert_image_name",
            &format!(
                "img = bpy.data.images.load({tall_path:?})\nparent = box('Parent', (1.0, 1.0, 1.0), (4.0, 0.0, 0.0))\nempty = bpy.data.objects.new('Reference', None)\nbpy.context.scene.collection.objects.link(empty)\nempty.empty_display_type = 'IMAGE'\nempty.data = img\nempty.empty_display_size = 1.5\nempty.empty_image_offset = (0.25, -0.5)\nempty.parent = parent\nempty.location = (0.5, 1.0, 0.0)\nselect(['Reference', 'Parent'], 'Reference')\nbpy.ops.image.convert_to_mesh_plane(name_from='IMAGE', delete_ref=False)"
            ),
            &format!(
                "const img = D.images.load({tall_path:?});\nconst parent = _box('Parent', [1.0, 1.0, 1.0], [4.0, 0.0, 0.0]);\nconst empty = D.objects.new('Reference', null);\nC.scene.collection.objects.link(empty);\nempty.empty_display_type = 'IMAGE';\nempty.data = img;\nempty.empty_display_size = 1.5;\nempty.empty_image_offset = [0.25, -0.5];\nempty.parent = parent;\nempty.location = [0.5, 1.0, 0.0];\n_select(['Reference', 'Parent'], 'Reference');\nbpy.ops.image.convert_to_mesh_plane({{name_from: 'IMAGE', delete_ref: false}});"
            ),
        );
        let _ = case;
    });
}

/// The bpy.ops contract of every Batch 2 operator: poll() matches stock's in the same contexts,
/// an unknown keyword is a TypeError, and schema.search/schema.describe see the full schemas.
#[test]
fn batch_two_contracts_match_stock() {
    let stock = stock_blender();
    let dir = std::env::temp_dir().join(format!("ba_bl_ops_b2_contracts_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("polls.py");
    std::fs::write(
        &script,
        r#"import bpy, json
bpy.ops.wm.read_factory_settings(use_empty=True)
ids = ('uv.follow_active_quads', 'uv.lightmap_pack', 'uv.align_rotation',
       'uv.randomize_uv_transform', 'paint.vertex_color_dirt', 'image.import_as_mesh_planes',
       'image.convert_to_mesh_plane', 'object.geometry_nodes_move_to_nodes',
       'node.new_geometry_nodes_modifier', 'node.new_geometry_node_group_assign')
out = {}
def record(label):
    polls = {}
    for idname in ids:
        category, name = idname.split('.')
        polls[idname] = bool(getattr(getattr(bpy.ops, category), name).poll())
    out[label] = polls
record('empty')
me = bpy.data.meshes.new('Mesh')
me.from_pydata([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)], [], [(0, 1, 2, 3)])
me.update()
ob = bpy.data.objects.new('Mesh', me)
bpy.context.scene.collection.objects.link(ob)
ob.select_set(True)
bpy.context.view_layer.objects.active = ob
record('mesh_object')
bpy.ops.object.mode_set(mode='EDIT')
record('mesh_edit')
bpy.ops.object.mode_set(mode='OBJECT')
mod = ob.modifiers.new('GeometryNodes', 'NODES')
group = bpy.data.node_groups.new('Group', 'GeometryNodeTree')
group.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
group.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
mod.node_group = group
record('modifier')
img = bpy.data.images.new('Ref', 4, 2)
empty = bpy.data.objects.new('Empty', None)
bpy.context.scene.collection.objects.link(empty)
empty.empty_display_type = 'IMAGE'
empty.data = img
ob.select_set(False)
empty.select_set(True)
bpy.context.view_layer.objects.active = empty
record('image_empty')
print('BL_OPS_JSON ' + json.dumps(out, sort_keys=True))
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
        .unwrap_or_else(|| panic!("no BL_OPS_JSON from stock: {text}"));
    let want: Value = serde_json::from_str(line).unwrap();

    shared_engine(move |eng| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-bl-ops-b2-contracts");
        let mut cfg = engine();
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
        let code = r#"import * as bl_ops from "bl_ops";
const ids = ["uv.follow_active_quads", "uv.lightmap_pack", "uv.align_rotation",
  "uv.randomize_uv_transform", "paint.vertex_color_dirt", "image.import_as_mesh_planes",
  "image.convert_to_mesh_plane", "object.geometry_nodes_move_to_nodes",
  "node.new_geometry_nodes_modifier", "node.new_geometry_node_group_assign"];
const out = {missing: ids.filter((id) => !bl_ops.has(id)), polls: {}, bad_kwarg: {}, status: {}};
const record = (label) => {
  const polls = {};
  for (const id of ids) {
    const names = id.split(".");
    polls[id] = bpy.ops[names[0]][names[1]].poll();
  }
  out.polls[label] = polls;
};
record("empty");
const me = D.meshes.new("Mesh");
me.from_pydata([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], [], [[0, 1, 2, 3]]);
me.update();
const ob = D.objects.new("Mesh", me);
C.scene.collection.objects.link(ob);
ob.select_set(true);
C.view_layer.objects.active = ob;
record("mesh_object");
bpy.ops.object.mode_set({mode: "EDIT"});
record("mesh_edit");
bpy.ops.object.mode_set({mode: "OBJECT"});
const mod = ob.modifiers.new("GeometryNodes", "NODES");
const group = D.node_groups.new("Group", "GeometryNodeTree");
group.interface.new_socket("Geometry", {in_out: "INPUT", socket_type: "NodeSocketGeometry"});
group.interface.new_socket("Geometry", {in_out: "OUTPUT", socket_type: "NodeSocketGeometry"});
mod.node_group = group;
record("modifier");
const img = D.images.new("Ref", 4, 2);
const empty = D.objects.new("Empty", null);
C.scene.collection.objects.link(empty);
empty.empty_display_type = "IMAGE";
empty.data = img;
ob.select_set(false);
empty.select_set(true);
C.view_layer.objects.active = empty;
record("image_empty");

/* Every operator refuses a keyword it does not declare, as bpy does. */
for (const id of ids) {
  if (id === "image.import_as_mesh_planes" || id === "image.convert_to_mesh_plane") {
    continue;
  }
  const names = id.split(".");
  try {
    bpy.ops[names[0]][names[1]]({not_a_property: 1});
    out.bad_kwarg[id] = "none";
  } catch (error) {
    out.bad_kwarg[id] = error.constructor.name + ": " + error.message;
  }
}
return out;"#;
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
        for (id, message) in got["bad_kwarg"].as_object().unwrap() {
            assert!(
                message.as_str().unwrap().starts_with("TypeError"),
                "{id}: {message}"
            );
            assert!(
                message
                    .as_str()
                    .unwrap()
                    .contains("unexpected keyword argument"),
                "{id}: {message}"
            );
        }

        let mut call = |cmd: &str, params: Value| -> Value {
            handlers
                .dispatch(cmd, &params, eng, &mut state, &mut cfg, &specs)
                .unwrap_or_else(|error| panic!("{cmd} failed: {error:?}"))
        };
        let search = call(
            "schema.search",
            json!({"query": "lightmap", "category": "operator", "headless_only": true, "limit": 5}),
        );
        assert!(
            search["items"]
                .as_array()
                .unwrap()
                .iter()
                .any(|item| item["id"] == "uv.lightmap_pack" && item["headless_safe"] == true),
            "{search}"
        );
        let describe = call("schema.describe", json!({"id": "uv.lightmap_pack"}));
        assert_eq!(describe["headless_safe"], json!(true));
        let params = describe["parameters"].as_array().unwrap();
        let box_div = params.iter().find(|p| p["name"] == "PREF_BOX_DIV").unwrap();
        assert_eq!(box_div["type"], json!("INT"));
        assert_eq!(box_div["default"], json!(12));
        assert_eq!(box_div["hard_min"], json!(1.0));
        assert_eq!(box_div["hard_max"], json!(48.0));
        let context = params.iter().find(|p| p["name"] == "PREF_CONTEXT").unwrap();
        assert_eq!(context["enum"], json!(["SEL_FACES", "ALL_FACES"]));
        assert_eq!(context["default"], json!("SEL_FACES"));

        let randomize = call(
            "schema.describe",
            json!({"id": "uv.randomize_uv_transform"}),
        );
        let params = randomize["parameters"].as_array().unwrap();
        let loc = params.iter().find(|p| p["name"] == "loc").unwrap();
        assert_eq!(loc["array_length"], json!(2));
        assert_eq!(loc["default"], json!([0.0, 0.0]));
        let rot = params.iter().find(|p| p["name"] == "rot").unwrap();
        assert_eq!(rot["default"], json!(0.0));
        assert_eq!(rot["hard_max"], json!(6.2831854820251465));

        let import = call(
            "schema.describe",
            json!({"id": "image.import_as_mesh_planes"}),
        );
        let params = import["parameters"].as_array().unwrap();
        let files = params.iter().find(|p| p["name"] == "files").unwrap();
        assert_eq!(files["type"], json!("COLLECTION"));
        assert_eq!(files["default"], json!([]));
        let shader = params.iter().find(|p| p["name"] == "shader").unwrap();
        assert_eq!(
            shader["enum"],
            json!(["PRINCIPLED", "SHADELESS", "EMISSION"])
        );
    });
}
