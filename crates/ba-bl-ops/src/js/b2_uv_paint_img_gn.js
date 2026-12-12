/*
 * Batch 2: the uv, paint, image and geometry-node operators of
 * startup/bl_operators/{uvcalc_follow_active, uvcalc_lightmap, uvcalc_transform, vertexpaint_dirt,
 * image_as_planes, geometry_nodes}.py, ported one-to-one onto the RNA runtime. Comments name the
 * stock function each block follows.
 *
 * Stock edits the edit-mode bmesh; a script's RNA reaches the same geometry as the Mesh datablock,
 * so a port leaves edit mode first (the bmesh flushes into the mesh), works on the mesh, and
 * returns to edit mode, which rebuilds the bmesh from the result.
 */

/* --- shared: leaving edit mode, the unique-data object list and the mesh view ---------- */

/* bpy's context.objects_in_mode_unique_data: the objects in edit mode, one per mesh datablock. */
function __bl2_objects_in_mode_unique_data(C) {
  const out = [];
  const seen = new Set();
  for (const ob of C.view_layer.objects) {
    if (ob.mode !== "EDIT") {
      continue;
    }
    const data = ob.data;
    if (data !== null && data !== undefined && data.__h !== undefined) {
      if (seen.has(data.__h)) {
        continue;
      }
      seen.add(data.__h);
    }
    out.push(ob);
  }
  return out;
}

/* Leave edit mode, remembering what to restore. Stock's bmesh edits flush when it does the same. */
function __bl2_leave_edit(C) {
  if (C.mode !== "EDIT_MESH") {
    return null;
  }
  const state = {
    active: C.view_layer.objects.active,
    selected: __bl_selected(C),
  };
  __bl_bpy_().ops.object.mode_set({ mode: "OBJECT", toggle: false });
  return state;
}

function __bl2_return_edit(C, state) {
  if (state === null) {
    return;
  }
  __bl_deselect_all(C);
  for (const ob of state.selected) {
    try {
      ob.select_set(true);
    } catch (error) {
      /* Not selectable in this view layer, as bpy's own select_set. */
    }
  }
  C.view_layer.objects.active = state.active;
  __bl_bpy_().ops.object.mode_set({ mode: "EDIT", toggle: false });
}

/* The loop after l inside its face, as l.link_loop_next. */
function __bl2_loop_next(v, l) {
  const start = v.pstart[v.lface[l]];
  const total = v.ptotal[v.lface[l]];
  return start + ((l - start + 1) % total);
}

/* The mesh as bmesh.from_edit_mesh exposed it: loops, their edges, radial neighbours and flags. */
function __bl2_mesh(me) {
  const nv = me.vertices.length;
  const nl = me.loops.length;
  const np = me.polygons.length;
  const ne = me.edges.length;
  const co = new Float32Array(nv * 3);
  me.vertices.foreach_get("co", co);
  const loop_vert = new Int32Array(nl);
  me.loops.foreach_get("vertex_index", loop_vert);
  const pstart = new Int32Array(np);
  me.polygons.foreach_get("loop_start", pstart);
  const ptotal = new Int32Array(np);
  me.polygons.foreach_get("loop_total", ptotal);
  const pselect = new Uint8Array(np);
  me.polygons.foreach_get("select", pselect);
  const phide = new Uint8Array(np);
  me.polygons.foreach_get("hide", phide);
  const pnormal = new Float32Array(np * 3);
  me.polygons.foreach_get("normal", pnormal);
  const parea = new Float32Array(np);
  me.polygons.foreach_get("area", parea);
  const edge_verts = new Int32Array(ne * 2);
  me.edges.foreach_get("vertices", edge_verts);
  const eselect = new Uint8Array(ne);
  me.edges.foreach_get("select", eselect);
  const eseam = new Uint8Array(ne);
  me.edges.foreach_get("use_seam", eseam);

  const v = {
    nv: nv,
    nl: nl,
    np: np,
    ne: ne,
    co: co,
    loop_vert: loop_vert,
    pstart: pstart,
    ptotal: ptotal,
    pselect: pselect,
    phide: phide,
    pnormal: pnormal,
    parea: parea,
    edge_verts: edge_verts,
    eselect: eselect,
    eseam: eseam,
    loop_edge: new Int32Array(nl),
    edge_loops: new Array(ne),
    radial: new Int32Array(nl).fill(-1),
    lface: new Int32Array(nl),
    uvs: null,
  };
  v.edge_by_key = new Map();
  for (let e = 0; e < ne; e++) {
    const a = edge_verts[e * 2];
    const b = edge_verts[e * 2 + 1];
    v.edge_by_key.set((a < b ? a : b) + ":" + (a < b ? b : a), e);
  }
  for (let p = 0; p < np; p++) {
    const start = pstart[p];
    const total = ptotal[p];
    for (let k = 0; k < total; k++) {
      const l = start + k;
      v.lface[l] = p;
      const a = loop_vert[l];
      const b = loop_vert[start + ((k + 1) % total)];
      const e = v.edge_by_key.get((a < b ? a : b) + ":" + (a < b ? b : a));
      v.loop_edge[l] = e === undefined ? -1 : e;
      if (e !== undefined) {
        if (v.edge_loops[e] === undefined) {
          v.edge_loops[e] = [];
        }
        v.edge_loops[e].push(l);
      }
    }
  }
  /* l.link_loop_radial_next: the other loop on the edge, for the two faces of a manifold edge. */
  for (let e = 0; e < ne; e++) {
    const loops = v.edge_loops[e];
    if (loops === undefined || loops.length !== 2) {
      continue;
    }
    if (v.lface[loops[0]] === v.lface[loops[1]]) {
      continue;
    }
    v.radial[loops[0]] = loops[1];
    v.radial[loops[1]] = loops[0];
  }
  const uv_layer = me.uv_layers.active;
  if (uv_layer !== null && uv_layer !== undefined) {
    const flat = new Float32Array(nl * 2);
    uv_layer.data.foreach_get("uv", flat);
    const uvs = new Array(nl);
    for (let l = 0; l < nl; l++) {
      uvs[l] = [flat[l * 2], flat[l * 2 + 1]];
    }
    v.uvs = uvs;
  }
  return v;
}

/* Write the UVs the port computed back into the mesh's active UV layer. */
function __bl2_write_uvs(me, v, uvs) {
  const flat = new Float32Array(v.nl * 2);
  for (let l = 0; l < v.nl; l++) {
    flat[l * 2] = uvs[l][0];
    flat[l * 2 + 1] = uvs[l][1];
  }
  me.uv_layers.active.data.foreach_set("uv", flat);
  me.update();
}

/* is_face_uv_selected_fn_from_context, with the UV selection sync bmesh reports as valid: the
   UV flags mirror the mesh's own selection, which is what the mesh RNA exposes. */
function __bl2_face_uv_selected(C, v, f, any_edge) {
  if (v.phide[f]) {
    return false;
  }
  if (C.scene.tool_settings.use_uv_select_sync) {
    if (v.pselect[f]) {
      return true;
    }
    if (any_edge) {
      const start = v.pstart[f];
      const total = v.ptotal[f];
      for (let k = 0; k < total; k++) {
        const e = v.loop_edge[start + k];
        if (e >= 0 && v.eselect[e]) {
          return true;
        }
      }
    }
    return false;
  }
  /* Without sync the UV-space flags stand alone, and a script's mesh RNA has none set. */
  return false;
}

/* is_loop_edge_uv_selected_fn_from_context, same sync. */
function __bl2_loop_uv_edge_selected(C, v, l) {
  if (v.phide[v.lface[l]]) {
    return false;
  }
  if (!C.scene.tool_settings.use_uv_select_sync) {
    return false;
  }
  const e = v.loop_edge[l];
  return e >= 0 && v.eselect[e] !== 0;
}

/* --- uv.follow_active_quads (uvcalc_follow_active.py) ---------------------------------- */

const __BL2_STATUS_OK = 1 << 0;
const __BL2_ERR_ACTIVE_FACE = 1 << 1;
const __BL2_ERR_NOT_SELECTED = 1 << 2;
const __BL2_ERR_NOT_QUAD = 1 << 3;
const __BL2_ERR_MISSING_UV_LAYER = 1 << 4;
const __BL2_ERR_NO_FACES_SELECTED = 1 << 5;

/* walk_edgeloop_all: every edge of the quad strip through e, even over 3+ user edges. */
function __bl2_walk_edgeloop_all(v, e0) {
  const edges = [e0];
  const visited = new Set([e0]);
  const stack = [];
  const visit = function (l) {
    const l_other = __bl2_loop_next(v, __bl2_loop_next(v, l));
    const e_other = v.loop_edge[l_other];
    if (e_other < 0 || visited.has(e_other)) {
      return;
    }
    visited.add(e_other);
    edges.push(e_other);
    if (v.edge_loops[e_other].length !== 1) {
      stack.push(l_other);
    }
  };
  const start_loops = v.edge_loops[e0];
  if (start_loops !== undefined) {
    for (const l of start_loops) {
      if (v.ptotal[v.lface[l]] !== 4) {
        continue;
      }
      visit(l);
    }
  }
  while (stack.length > 0) {
    const l_test = stack.pop();
    let l = l_test;
    while ((l = v.radial[l]) !== l_test) {
      if (l < 0) {
        break;
      }
      if (v.ptotal[v.lface[l]] !== 4) {
        continue;
      }
      visit(l);
    }
  }
  return edges;
}

function __bl2_edge_length(v, e) {
  const a = v.edge_verts[e * 2];
  const b = v.edge_verts[e * 2 + 1];
  const dx = Math.fround(v.co[a * 3] - v.co[b * 3]);
  const dy = Math.fround(v.co[a * 3 + 1] - v.co[b * 3 + 1]);
  const dz = Math.fround(v.co[a * 3 + 2] - v.co[b * 3 + 2]);
  return Math.fround(Math.sqrt(Math.fround(Math.fround(dx * dx) + Math.fround(dy * dy) + Math.fround(dz * dz))));
}

/* extrapolate_uv. */
function __bl2_extrapolate_uv(uvs, fac, l_a_outer, l_a_inner, l_b_outer, l_b_inner) {
  const inner = uvs[l_a_inner];
  const outer = uvs[l_a_outer];
  uvs[l_b_inner] = [inner[0], inner[1]];
  uvs[l_b_outer] = [
    Math.fround(inner[0] + Math.fround(Math.fround(inner[0] - outer[0]) * fac)),
    Math.fround(inner[1] + Math.fround(Math.fround(inner[1] - outer[1]) * fac)),
  ];
}

/* apply_uv: copy f's UVs onto the face across l_prev, spaced by the mode's factor. */
function __bl2_follow_apply_uv(v, uvs, mode, l_prev, edge_lengths) {
  const l_a = [l_prev, 0, 0, 0];
  l_a[1] = __bl2_loop_next(v, l_a[0]);
  l_a[2] = __bl2_loop_next(v, l_a[1]);
  l_a[3] = __bl2_loop_next(v, l_a[2]);
  const l_next = v.radial[l_prev];
  const l_b = [0, 0, 0, 0];
  if (v.loop_vert[l_next] !== v.loop_vert[l_prev]) {
    l_b[1] = l_next;
    l_b[0] = __bl2_loop_next(v, l_b[1]);
    l_b[3] = __bl2_loop_next(v, l_b[0]);
    l_b[2] = __bl2_loop_next(v, l_b[3]);
  } else {
    l_b[0] = l_next;
    l_b[1] = __bl2_loop_next(v, l_b[0]);
    l_b[2] = __bl2_loop_next(v, l_b[1]);
    l_b[3] = __bl2_loop_next(v, l_b[2]);
  }
  let fac = 1.0;
  if (mode === "LENGTH_AVERAGE") {
    const d1 = edge_lengths[v.loop_edge[l_a[1]]][0];
    const d2 = edge_lengths[v.loop_edge[l_b[2]]][0];
    fac = d1 === 0.0 ? 1.0 : Math.fround(d2 / d1);
  } else if (mode === "LENGTH") {
    const a0 = v.loop_vert[l_a[3]];
    const b0 = v.loop_vert[l_a[0]];
    const c0 = v.loop_vert[l_b[3]];
    const a1 = v.loop_vert[l_a[2]];
    const b1 = v.loop_vert[l_a[1]];
    const c1 = v.loop_vert[l_b[2]];
    const len = function (x, y) {
      return __bl2_edge_length(v, v.edge_by_key.get((x < y ? x : y) + ":" + (x < y ? y : x)));
    };
    const d1 = Math.fround(len(a0, b0) + len(a1, b1));
    const d2 = Math.fround(len(b0, c0) + len(b1, c1));
    fac = d1 === 0.0 ? 1.0 : Math.fround(d2 / d1);
  }
  __bl2_extrapolate_uv(uvs, fac, l_a[3], l_a[0], l_b[3], l_b[0]);
  __bl2_extrapolate_uv(uvs, fac, l_a[2], l_a[1], l_b[2], l_b[1]);
}

/* walk_face_init + walk_face: the face pairs to copy UVs across, in stock's order. */
function __bl2_follow_walk(v, faces, f_act) {
  const tag = new Uint8Array(v.np).fill(1);
  for (const f of faces) {
    tag[f] = 0;
  }
  tag[f_act] = 1;
  const trips = [];
  let faces_a = [f_act];
  let faces_b = [];
  while (faces_a.length > 0) {
    for (const f of faces_a) {
      const start = v.pstart[f];
      const total = v.ptotal[f];
      for (let k = 0; k < total; k++) {
        const l = start + k;
        const e = v.loop_edge[l];
        if (e < 0 || v.edge_loops[e].length !== 2 || v.eseam[e]) {
          continue;
        }
        const l_other = v.radial[l];
        if (l_other < 0) {
          continue;
        }
        const f_other = v.lface[l_other];
        if (!tag[f_other]) {
          trips.push([l, f_other]);
          tag[f_other] = 1;
          faces_b.push(f_other);
        }
      }
    }
    const swap = faces_a;
    faces_a = faces_b;
    faces_b = swap;
    faces_b.length = 0;
  }
  return trips;
}

/* extend(): one object's follow-active-quads pass. */
function __bl2_follow_active_extend(C, ob, mode, use_uv_selection) {
  const me = ob.data;
  const v = __bl2_mesh(me);
  let f_act = me.polygons.active;
  if (v.np === 0 || f_act === undefined || f_act === null || f_act < 0) {
    return __BL2_ERR_ACTIVE_FACE;
  }
  if (!v.pselect[f_act]) {
    return __BL2_ERR_NOT_SELECTED;
  }
  if (v.ptotal[f_act] !== 4) {
    return __BL2_ERR_NOT_QUAD;
  }
  if (v.uvs === null) {
    return __BL2_ERR_MISSING_UV_LAYER;
  }
  const faces = [];
  for (let f = 0; f < v.np; f++) {
    if (v.pselect[f] && v.ptotal[f] === 4 && (!use_uv_selection || __bl2_face_uv_selected(C, v, f, false))) {
      faces.push(f);
    }
  }
  if (faces.length === 0) {
    return __BL2_ERR_NO_FACES_SELECTED;
  }

  let edge_lengths = null;
  if (mode === "LENGTH_AVERAGE") {
    edge_lengths = new Array(v.ne);
    for (const f of faces) {
      const start = v.pstart[f];
      for (const l_init of [start, start + 1]) {
        const e_init = v.loop_edge[l_init];
        if (e_init < 0 || edge_lengths[e_init] !== undefined) {
          continue;
        }
        const store = [-1.0];
        let accum = 0.0;
        let total = 0;
        for (const e of __bl2_walk_edgeloop_all(v, e_init)) {
          if (edge_lengths[e] === undefined) {
            edge_lengths[e] = store;
          }
          accum = Math.fround(accum + __bl2_edge_length(v, e));
          total += 1;
        }
        store[0] = Math.fround(accum / total);
      }
    }
  }

  const uvs = v.uvs.map((uv) => [uv[0], uv[1]]);
  for (const trip of __bl2_follow_walk(v, faces, f_act)) {
    __bl2_follow_apply_uv(v, uvs, mode, trip[0], edge_lengths);
  }
  __bl2_write_uvs(me, v, uvs);
  return __BL2_STATUS_OK;
}

__bl_register("uv.follow_active_quads", {
  poll: function (C) {
    return C.mode === "EDIT_MESH";
  },
  exec: function (C, D, p) {
    /* Stock ignores UV selection when called from a 3D viewport, which a headless run never has. */
    const use_uv_selection = !(C.space_data && C.space_data.type === "VIEW_3D");
    const objects = __bl2_objects_in_mode_unique_data(C);
    const state = __bl2_leave_edit(C);
    try {
      for (const ob of objects) {
        __bl2_follow_active_extend(C, ob, p.mode, use_uv_selection);
      }
    } finally {
      __bl2_return_edit(C, state);
    }
    return ["FINISHED"];
  },
});


/* --- shared: node identity, socket lookup and stock's material builder ----------------- */

function __bl2_same_node(a, b) {
  return a !== null && a !== undefined && b !== null && b !== undefined && a.name === b.name;
}

function __bl2_same_socket(a, b) {
  return a !== null && a !== undefined && b !== null && b !== undefined
    && a.name === b.name && a.identifier === b.identifier;
}

function __bl2_get_input_nodes(node, links) {
  const input_links = [];
  for (const link of links) {
    if (__bl2_same_node(link.to_node, node)) {
      input_links.push(link);
    }
  }
  const sorted_nodes = [];
  const done_nodes = [];
  for (const socket of node.inputs) {
    const done_links = [];
    for (const link of input_links) {
      if (done_links.indexOf(link) >= 0) {
        continue;
      }
      const nd = link.from_node;
      if (done_nodes.some((d) => __bl2_same_node(d, nd))) {
        done_links.push(link);
      } else if (__bl2_same_socket(link.to_socket, socket)) {
        sorted_nodes.push(nd);
        done_links.push(link);
        done_nodes.push(nd);
      }
    }
    for (const link of done_links) {
      const at = input_links.indexOf(link);
      if (at >= 0) {
        input_links.splice(at, 1);
      }
    }
  }
  return sorted_nodes;
}

/* auto_align_nodes (image_as_planes.py): lay the tree out left of its output node. */
function __bl2_auto_align_nodes(tree) {
  const x_gap = 200;
  const y_gap = 180;
  let output_node = null;
  for (const node of tree.nodes) {
    if (node.type === "OUTPUT_MATERIAL" || node.type === "GROUP_OUTPUT") {
      output_node = node;
      break;
    }
  }
  if (output_node === null) {
    return;
  }
  const align = function (to_node) {
    const from_nodes = __bl2_get_input_nodes(to_node, tree.links);
    for (let i = 0; i < from_nodes.length; i++) {
      const node = from_nodes[i];
      node.location.x = Math.min(node.location.x, to_node.location.x - x_gap);
      node.location.y = to_node.location.y;
      node.location.y -= i * y_gap;
      node.location.y += ((from_nodes.length - 1) * y_gap) / from_nodes.length;
      align(node);
    }
  };
  align(output_node);
}

function __bl2_texnode(tree, img_spec, p) {
  const tex_image = tree.nodes.new("ShaderNodeTexImage");
  tex_image.image = img_spec.image;
  tex_image.show_texture = true;
  tex_image.interpolation = p.interpolation;
  tex_image.extension = p.extension;
  const image_user = tex_image.image_user;
  image_user.use_auto_refresh = p.use_auto_refresh;
  image_user.frame_start = img_spec.frame_start;
  image_user.frame_offset = img_spec.frame_offset;
  image_user.frame_duration = img_spec.frame_duration;
  if (img_spec.image.source === "SEQUENCE") {
    image_user.use_auto_refresh = true;
  }
  return tex_image;
}

/* get_shadeless_node: the IAP_SHADELESS group, built once. */
function __bl2_shadeless_node(D, dest_node_tree) {
  const node_group_name = "IAP_SHADELESS";
  let tree = D.node_groups.get(node_group_name);
  if (tree === null || tree === undefined) {
    tree = D.node_groups.new(node_group_name, "ShaderNodeTree");
    const output_node = tree.nodes.new("NodeGroupOutput");
    const input_node = tree.nodes.new("NodeGroupInput");
    tree.interface.new_socket("Shader", { in_out: "OUTPUT", socket_type: "NodeSocketShader" });
    tree.interface.new_socket("Color", { in_out: "INPUT", socket_type: "NodeSocketColor" });

    const diffuse_shader = tree.nodes.new("ShaderNodeBsdfDiffuse");
    tree.links.new(diffuse_shader.inputs[0], input_node.outputs[0]);
    const emission_shader = tree.nodes.new("ShaderNodeEmission");
    tree.links.new(emission_shader.inputs[0], input_node.outputs[0]);

    const light_path = tree.nodes.new("ShaderNodeLightPath");
    const is_glossy_ray = light_path.outputs["Is Glossy Ray"];
    const is_shadow_ray = light_path.outputs["Is Shadow Ray"];
    const ray_depth = light_path.outputs["Ray Depth"];
    const transmission_depth = light_path.outputs["Transmission Depth"];

    const unrefracted_depth = tree.nodes.new("ShaderNodeMath");
    unrefracted_depth.operation = "SUBTRACT";
    unrefracted_depth.label = "Bounce Count";
    tree.links.new(unrefracted_depth.inputs[0], ray_depth);
    tree.links.new(unrefracted_depth.inputs[1], transmission_depth);

    const refracted = tree.nodes.new("ShaderNodeMath");
    refracted.operation = "SUBTRACT";
    refracted.label = "Camera or Refracted";
    refracted.inputs[0].default_value = 1.0;
    tree.links.new(refracted.inputs[1], unrefracted_depth.outputs[0]);

    const reflection_limit = tree.nodes.new("ShaderNodeMath");
    reflection_limit.operation = "SUBTRACT";
    reflection_limit.label = "Limit Reflections";
    reflection_limit.inputs[0].default_value = 2.0;
    tree.links.new(reflection_limit.inputs[1], ray_depth);

    const camera_reflected = tree.nodes.new("ShaderNodeMath");
    camera_reflected.operation = "MULTIPLY";
    camera_reflected.label = "Camera Ray to Glossy";
    tree.links.new(camera_reflected.inputs[0], reflection_limit.outputs[0]);
    tree.links.new(camera_reflected.inputs[1], is_glossy_ray);

    const shadow_or_reflect = tree.nodes.new("ShaderNodeMath");
    shadow_or_reflect.operation = "MAXIMUM";
    shadow_or_reflect.label = "Shadow or Reflection?";
    tree.links.new(shadow_or_reflect.inputs[0], camera_reflected.outputs[0]);
    tree.links.new(shadow_or_reflect.inputs[1], is_shadow_ray);

    const shadow_or_reflect_or_refract = tree.nodes.new("ShaderNodeMath");
    shadow_or_reflect_or_refract.operation = "MAXIMUM";
    shadow_or_reflect_or_refract.label = "Shadow, Reflect or Refract?";
    tree.links.new(shadow_or_reflect_or_refract.inputs[0], shadow_or_reflect.outputs[0]);
    tree.links.new(shadow_or_reflect_or_refract.inputs[1], refracted.outputs[0]);

    const mix_shader = tree.nodes.new("ShaderNodeMixShader");
    tree.links.new(mix_shader.inputs[0], shadow_or_reflect_or_refract.outputs[0]);
    tree.links.new(mix_shader.inputs[1], diffuse_shader.outputs[0]);
    tree.links.new(mix_shader.inputs[2], emission_shader.outputs[0]);

    tree.links.new(output_node.inputs[0], mix_shader.outputs[0]);

    __bl2_auto_align_nodes(tree);
  }
  const group_node = dest_node_tree.nodes.new("ShaderNodeGroup");
  group_node.node_tree = tree;
  return group_node;
}

/* create_cycles_material: the textured material both image operators build. */
function __bl2_create_cycles_material(D, p, img_spec, name) {
  let material = null;
  if (p.overwrite_material) {
    material = D.materials.get(name);
  }
  if (material === null || material === undefined) {
    material = D.materials.new(name);
  }
  material.node_tree.nodes.clear();

  material.surface_render_method = p.render_method;
  material.use_backface_culling = p.use_backface_culling;
  material.use_transparency_overlap = p.show_transparent_back;

  const node_tree = material.node_tree;
  const out_node = node_tree.nodes.new("ShaderNodeOutputMaterial");
  const tex_image = __bl2_texnode(node_tree, img_spec, p);

  let core_shader = null;
  if (p.shader === "PRINCIPLED") {
    core_shader = node_tree.nodes.new("ShaderNodeBsdfPrincipled");
  } else if (p.shader === "SHADELESS") {
    core_shader = __bl2_shadeless_node(D, node_tree);
  } else {
    core_shader = node_tree.nodes.new("ShaderNodeBsdfPrincipled");
    core_shader.inputs["Emission Strength"].default_value = p.emit_strength;
    core_shader.inputs["Base Color"].default_value = [0.0, 0.0, 0.0, 1.0];
    core_shader.inputs["Specular IOR Level"].default_value = 0.0;
  }

  if (p.shader === "PRINCIPLED" || p.shader === "SHADELESS") {
    node_tree.links.new(core_shader.inputs[0], tex_image.outputs["Color"]);
  } else {
    node_tree.links.new(core_shader.inputs["Emission Color"], tex_image.outputs["Color"]);
  }

  if (p.use_transparency) {
    if (p.shader === "PRINCIPLED" || p.shader === "EMISSION") {
      node_tree.links.new(core_shader.inputs["Alpha"], tex_image.outputs["Alpha"]);
    } else {
      const bsdf_transparent = node_tree.nodes.new("ShaderNodeBsdfTransparent");
      const mix_shader = node_tree.nodes.new("ShaderNodeMixShader");
      node_tree.links.new(mix_shader.inputs["Fac"], tex_image.outputs["Alpha"]);
      node_tree.links.new(mix_shader.inputs[1], bsdf_transparent.outputs["BSDF"]);
      node_tree.links.new(mix_shader.inputs[2], core_shader.outputs[0]);
      core_shader = mix_shader;
    }
  }

  node_tree.links.new(out_node.inputs["Surface"], core_shader.outputs[0]);
  __bl2_auto_align_nodes(node_tree);
  return material;
}

/* --- node.new_geometry_nodes_modifier, node.new_geometry_node_group_assign and
       object.geometry_nodes_move_to_nodes (geometry_nodes.py) ---------------------------- */

function __bl2_add_empty_geometry_node_group(D, name, add_geometry_input) {
  const group = D.node_groups.new(name, "GeometryNodeTree");
  if (add_geometry_input) {
    group.interface.new_socket("Geometry", { in_out: "INPUT", socket_type: "NodeSocketGeometry" });
  }
  const input_node = group.nodes.new("NodeGroupInput");
  input_node.select = false;
  input_node.location.x = -200 - input_node.width;

  group.interface.new_socket("Geometry", { in_out: "OUTPUT", socket_type: "NodeSocketGeometry" });
  const output_node = group.nodes.new("NodeGroupOutput");
  output_node.is_active_output = true;
  output_node.select = false;
  output_node.location.x = 200;
  return group;
}

function __bl2_geometry_node_group_empty_new(D, name, add_geometry_input) {
  const group = __bl2_add_empty_geometry_node_group(D, name, add_geometry_input);
  if (add_geometry_input) {
    group.links.new(group.nodes.get("Group Input").outputs[0], group.nodes.get("Group Output").inputs[0]);
  }
  return group;
}

function __bl2_geometry_node_group_empty_modifier_new(D, name, add_geometry_input) {
  const group = __bl2_geometry_node_group_empty_new(D, name, add_geometry_input);
  group.is_modifier = true;
  return group;
}

function __bl2_geometry_modifier_poll(C) {
  const ob = C.object;
  if (!ob) {
    return false;
  }
  const types = ["MESH", "POINTCLOUD", "VOLUME", "CURVE", "FONT", "CURVES", "GREASEPENCIL", "EMPTY"];
  return types.indexOf(ob.type) >= 0;
}

/* get_context_modifier: context's own modifier when it has one, else the object's active one. */
function __bl2_context_modifier(C) {
  let modifier = C.modifier;
  if (modifier === undefined) {
    const ob = C.object;
    if (ob === null || ob === undefined) {
      return null;
    }
    modifier = ob.modifiers.active;
  }
  if (modifier === null || modifier === undefined || modifier.type !== "NODES") {
    return null;
  }
  return modifier;
}

function __bl2_edit_geometry_nodes_modifier_poll(C) {
  const modifier = __bl2_context_modifier(C);
  if (modifier === null) {
    return false;
  }
  return !!modifier.id_data.is_editable;
}

/* A modifier's geometry-node inputs. The engine types a modifier's dynamic interface lazily, so
   the first read after the node group changed can still carry the previous group's struct; the
   read that the C setter's property init makes is repeated here, which leaves it typed. */
function __bl2_modifier_inputs(modifier) {
  modifier.properties;
  const props = modifier.properties;
  if (props === null || props === undefined) {
    return null;
  }
  return props.inputs;
}

function __bl2_socket_idname_to_attribute_type(idname) {
  if (idname.startsWith("NodeSocketInt")) {
    return "INT";
  } else if (idname.startsWith("NodeSocketColor")) {
    return "FLOAT_COLOR";
  } else if (idname.startsWith("NodeSocketVector")) {
    return "FLOAT_VECTOR";
  } else if (idname.startsWith("NodeSocketBool")) {
    return "BOOLEAN";
  } else if (idname.startsWith("NodeSocketFloat")) {
    return "FLOAT";
  }
  throw new Error("Unsupported socket type");
}

function __bl2_get_socket_with_identifier(sockets, identifier) {
  for (const socket of sockets) {
    if (socket.identifier === identifier) {
      return socket;
    }
  }
  return null;
}

function __bl2_get_enabled_socket_with_name(sockets, name) {
  for (const socket of sockets) {
    if (socket.name === name && socket.enabled) {
      return socket;
    }
  }
  return null;
}

/* create_wrapper_group: move a modifier's inputs and outputs into a new group. */
function __bl2_create_wrapper_group(D, modifier, old_group) {
  const group = D.node_groups.new(old_group.name + ".wrapper", "GeometryNodeTree");
  group.interface.new_socket("Geometry", { in_out: "OUTPUT", socket_type: "NodeSocketGeometry" });
  group.is_modifier = true;

  let first_geometry_input = null;
  for (const item of old_group.interface.items_tree) {
    if (item.item_type === "SOCKET" && item.in_out === "INPUT"
      && item.bl_socket_idname === "NodeSocketGeometry") {
      first_geometry_input = item;
      break;
    }
  }
  let group_input_node = null;
  if (first_geometry_input) {
    group.interface.new_socket("Geometry", { in_out: "INPUT", socket_type: "NodeSocketGeometry" });
    group_input_node = group.nodes.new("NodeGroupInput");
    group_input_node.location.x = -200 - group_input_node.width;
    group_input_node.select = false;
  }

  const group_output_node = group.nodes.new("NodeGroupOutput");
  group_output_node.is_active_output = true;
  group_output_node.location.x = 200;
  group_output_node.select = false;

  const group_node = group.nodes.new("GeometryNodeGroup");
  group_node.node_tree = old_group;
  group_node.update();

  /* Copy default values for inputs and create named attribute input nodes. */
  const input_nodes = [];
  for (const input_socket of old_group.interface.items_tree) {
    if (input_socket.item_type !== "SOCKET"
      || (input_socket.in_out !== "INPUT" && input_socket.in_out !== "BOTH")) {
      continue;
    }
    const identifier = input_socket.identifier;
    const group_node_input = __bl2_get_socket_with_identifier(group_node.inputs, identifier);
    const prop = __bl2_modifier_inputs(modifier)[identifier];
    if (prop !== undefined && prop !== null && prop.type !== undefined && prop.type === "ATTRIBUTE") {
      const input_node = group.nodes.new("GeometryNodeInputNamedAttribute");
      input_nodes.push(input_node);
      input_node.data_type = __bl2_socket_idname_to_attribute_type(input_socket.bl_socket_idname);
      const attribute_name = prop.attribute_name;
      input_node.inputs["Name"].default_value = attribute_name;
      const output_socket = __bl2_get_enabled_socket_with_name(input_node.outputs, "Attribute");
      group.links.new(output_socket, group_node_input);
    } else if (input_socket.default_value !== undefined) {
      group_node_input.default_value = prop.value;
    }
  }

  if (first_geometry_input) {
    group.links.new(
      group_input_node.outputs[0],
      __bl2_get_socket_with_identifier(group_node.inputs, first_geometry_input.identifier),
    );
    if (input_nodes.length > 0) {
      for (let i = 0; i < input_nodes.length; i++) {
        input_nodes[i].location.x = -175;
        input_nodes[i].location.y = i * -50;
      }
      group_input_node.location.x = -350;
    }
  }

  /* Connect outputs to store named attribute nodes to replace modifier attribute outputs. */
  const store_nodes = [];
  let first_geometry_output = null;
  for (const output_socket of old_group.interface.items_tree) {
    if (output_socket.item_type !== "SOCKET"
      || (output_socket.in_out !== "OUTPUT" && output_socket.in_out !== "BOTH")) {
      continue;
    }
    const identifier = output_socket.identifier;
    const group_node_output = __bl2_get_socket_with_identifier(group_node.outputs, identifier);
    const attribute_name = group_node_output.attribute_name;
    if (attribute_name) {
      const store_node = group.nodes.new("GeometryNodeStoreNamedAttribute");
      store_nodes.push(store_node);
      store_node.data_type = __bl2_socket_idname_to_attribute_type(output_socket.bl_socket_idname);
      store_node.domain = output_socket.attribute_domain;
      store_node.inputs["Name"].default_value = attribute_name;
      const input_socket = __bl2_get_enabled_socket_with_name(store_node.inputs, "Value");
      group.links.new(group_node_output, input_socket);
    } else if (output_socket.bl_socket_idname === "NodeSocketGeometry") {
      if (first_geometry_output === null) {
        first_geometry_output = group_node_output;
      }
    }
  }

  if (store_nodes.length > 0) {
    for (let i = 0; i < store_nodes.length; i++) {
      store_nodes[i].location.x = (i + 1) * 175;
      store_nodes[i].location.y = 0;
    }
    group_output_node.location.x = (store_nodes.length + 1) * 175;
    group.links.new(first_geometry_output, store_nodes[0].inputs["Geometry"]);
    for (let i = 0; i < store_nodes.length - 1; i++) {
      group.links.new(store_nodes[i].outputs["Geometry"], store_nodes[i + 1].inputs["Geometry"]);
    }
    group.links.new(store_nodes[store_nodes.length - 1].outputs["Geometry"], group_output_node.inputs["Geometry"]);
  } else {
    if (first_geometry_output === null) {
      /* Stock warns: Node group must have a geometry output. */
      return null;
    }
    group.links.new(first_geometry_output, group_output_node.inputs["Geometry"]);
  }
  return group;
}

__bl_register("node.new_geometry_nodes_modifier", {
  poll: function (C) {
    return __bl2_geometry_modifier_poll(C);
  },
  exec: function (C, D, p) {
    const ob = C.object;
    const modifier = ob.modifiers.new("GeometryNodes", "NODES");
    if (!modifier) {
      return ["CANCELLED"];
    }
    const is_first_modifier = __bl_same(ob.modifiers[0], modifier);
    /* For empty objects, don't add a geometry input for the first modifier. */
    const add_geometry_input = !(ob.type === "EMPTY" && ob.instance_collection === null && is_first_modifier);
    const group = __bl2_geometry_node_group_empty_modifier_new(D, "Geometry Nodes", add_geometry_input);
    modifier.node_group = group;
    __bl2_modifier_inputs(modifier);
    return ["FINISHED"];
  },
});

__bl_register("node.new_geometry_node_group_assign", {
  poll: function (C) {
    return __bl2_geometry_modifier_poll(C);
  },
  exec: function (C, D, p) {
    const modifier = __bl2_context_modifier(C);
    if (modifier === null) {
      return ["CANCELLED"];
    }
    const ob = C.object;
    const is_first_modifier = __bl_same(ob.modifiers[0], modifier);
    const add_geometry_input = !(ob.type === "EMPTY" && ob.instance_collection === null && is_first_modifier);
    const group = __bl2_geometry_node_group_empty_modifier_new(D, "Geometry Nodes", add_geometry_input);
    modifier.node_group = group;
    __bl2_modifier_inputs(modifier);
    return ["FINISHED"];
  },
});

__bl_register("object.geometry_nodes_move_to_nodes", {
  poll: function (C) {
    return __bl2_edit_geometry_nodes_modifier_poll(C);
  },
  exec: function (C, D, p) {
    const active_modifier = __bl2_context_modifier(C);
    if (active_modifier === null) {
      return ["CANCELLED"];
    }
    const modifier_name = active_modifier.name;
    const objects = p.use_selected_objects ? __bl_selected_editable(C) : [C.object];
    for (const ob of objects) {
      const modifier = ob.modifiers.get(modifier_name);
      if (!modifier) {
        continue;
      }
      const old_group = modifier.node_group;
      if (!old_group) {
        continue;
      }
      const new_group = __bl2_create_wrapper_group(D, modifier, old_group);
      if (new_group) {
        modifier.node_group = new_group;
        __bl2_modifier_inputs(modifier);
      }
    }
    return ["FINISHED"];
  },
});


/* --- paint.vertex_color_dirt (vertexpaint_dirt.py) ------------------------------------ */

/* ensure_active_color_attribute: the active colour attribute, or a new corner colour layer. */
function __bl2_ensure_active_color_attribute(me) {
  const active = me.attributes.active_color;
  if (active !== null && active !== undefined) {
    return active;
  }
  return me.color_attributes.new("Color", "BYTE_COLOR", "CORNER");
}

/* applyVertexDirt: cavity from the angle between a vertex normal and the average direction of its
   connected vertices, blurred over the edge graph, written into the active colour attribute.
   mathutils vectors are single precision and the tones live in a float array, so the arithmetic
   below is rounded the same way. */
function __bl2_apply_vertex_dirt(me, blur_iterations, blur_strength, clamp_dirt, clamp_clean, dirt_only, normalize) {
  const nv = me.vertices.length;
  const ne = me.edges.length;
  const np = me.polygons.length;
  const co = new Float32Array(nv * 3);
  me.vertices.foreach_get("co", co);
  const no = new Float32Array(nv * 3);
  me.vertices.foreach_get("normal", no);
  const edge_verts = new Int32Array(ne * 2);
  me.edges.foreach_get("vertices", edge_verts);
  const loop_vert = new Int32Array(me.loops.length);
  me.loops.foreach_get("vertex_index", loop_vert);

  const con = new Array(nv);
  for (let i = 0; i < nv; i++) {
    con[i] = [];
  }
  for (let e = 0; e < ne; e++) {
    const v0 = edge_verts[e * 2];
    const v1 = edge_verts[e * 2 + 1];
    con[v0].push(v1);
    con[v1].push(v0);
  }

  const fround = Math.fround;
  const tone = new Float32Array(nv);
  for (let i = 0; i < nv; i++) {
    const nx = no[i * 3];
    const ny = no[i * 3 + 1];
    const nz = no[i * 3 + 2];
    let vx = 0.0;
    let vy = 0.0;
    let vz = 0.0;
    const cx = co[i * 3];
    const cy = co[i * 3 + 1];
    const cz = co[i * 3 + 2];
    for (const c of con[i]) {
      const dx = fround(co[c * 3] - cx);
      const dy = fround(co[c * 3 + 1] - cy);
      const dz = fround(co[c * 3 + 2] - cz);
      const length = fround(Math.sqrt(fround(fround(dx * dx) + fround(dy * dy) + fround(dz * dz))));
      if (length === 0.0) {
        continue;
      }
      vx = fround(vx + fround(dx / length));
      vy = fround(vy + fround(dy / length));
      vz = fround(vz + fround(dz / length));
    }
    const total = con[i].length;
    let ang;
    if (total === 0) {
      ang = Math.PI / 2.0;
    } else {
      vx = fround(vx / total);
      vy = fround(vy / total);
      vz = fround(vz / total);
      const dot = fround(fround(fround(nx * vx) + fround(ny * vy)) + fround(nz * vz));
      ang = Math.acos(Math.max(-1.0, Math.min(1.0, dot)));
    }
    ang = Math.max(clamp_dirt, ang);
    if (!dirt_only) {
      ang = Math.min(clamp_clean, ang);
    }
    tone[i] = ang;
  }

  for (let iteration = 0; iteration < blur_iterations; iteration++) {
    const orig = tone.slice();
    for (let j = 0; j < nv; j++) {
      const c = con[j];
      for (const v of c) {
        tone[j] = fround(tone[j] + blur_strength * orig[v]);
      }
      tone[j] = fround(tone[j] / (c.length * blur_strength + 1));
    }
  }

  let min_tone;
  let max_tone;
  if (normalize) {
    min_tone = Infinity;
    max_tone = -Infinity;
    for (let i = 0; i < nv; i++) {
      min_tone = Math.min(min_tone, tone[i]);
      max_tone = Math.max(max_tone, tone[i]);
    }
  } else {
    min_tone = clamp_dirt;
    max_tone = clamp_clean;
  }
  let tone_range = max_tone - min_tone;
  if (tone_range < 0.0001) {
    tone_range = 0.0;
  } else {
    tone_range = 1.0 / tone_range;
  }

  const active = __bl2_ensure_active_color_attribute(me);
  if (!active) {
    return ["CANCELLED"];
  }
  const point_domain = active.domain === "POINT";
  const data = active.data;
  const use_paint_mask = me.use_paint_mask;
  for (let pi = 0; pi < np; pi++) {
    const poly = me.polygons[pi];
    if (poly.hide) {
      continue;
    }
    if (use_paint_mask && !poly.select) {
      continue;
    }
    const start = poly.loop_start;
    const total = poly.loop_total;
    for (let k = 0; k < total; k++) {
      const loop_index = start + k;
      const v = loop_vert[loop_index];
      const col = data[point_domain ? v : loop_index].color;
      let t = (tone[v] - min_tone) * tone_range;
      if (dirt_only) {
        t = Math.min(t, 0.5) * 2.0;
      }
      col[0] = t * col[0];
      col[1] = t * col[1];
      col[2] = t * col[2];
    }
  }
  me.update();
  return ["FINISHED"];
}

__bl_register("paint.vertex_color_dirt", {
  poll: function (C) {
    const obj = C.object;
    return !!obj && obj.type === "MESH";
  },
  exec: function (C, D, p) {
    return __bl2_apply_vertex_dirt(
      C.object.data,
      p.blur_iterations,
      p.blur_strength,
      p.dirt_angle,
      p.clean_angle,
      p.dirt_only,
      p.normalize,
    );
  },
});


/* --- uv.align_rotation and uv.randomize_uv_transform (uvcalc_transform.py) ------------ */

/* Every face touching each vertex, as v.link_faces. */
function __bl2_vertex_faces(v) {
  const faces = new Array(v.nv);
  for (let i = 0; i < v.nv; i++) {
    faces[i] = [];
  }
  for (let p = 0; p < v.np; p++) {
    const start = v.pstart[p];
    const total = v.ptotal[p];
    for (let k = 0; k < total; k++) {
      faces[v.loop_vert[start + k]].push(p);
    }
  }
  return faces;
}

/* bpy_extras.bmesh_utils.bmesh_linked_uv_islands, over the mesh's loops. */
function __bl2_uv_islands(v) {
  const vertex_faces = __bl2_vertex_faces(v);
  const result = [];
  const used = new Uint8Array(v.np);
  for (let seed = 0; seed < v.np; seed++) {
    if (used[seed]) {
      continue;
    }
    used[seed] = 1;
    const island = [seed];
    const stack = [seed];
    while (stack.length > 0) {
      const face = stack.pop();
      const start = v.pstart[face];
      const total = v.ptotal[face];
      for (let k = 0; k < total; k++) {
        const loop = start + k;
        const vert = v.loop_vert[loop];
        const uv = v.uvs[loop];
        for (const other of vertex_faces[vert]) {
          if (other === face || used[other]) {
            continue;
          }
          let matched = false;
          const other_start = v.pstart[other];
          const other_total = v.ptotal[other];
          for (let m = 0; m < other_total; m++) {
            const other_loop = other_start + m;
            if (v.loop_vert[other_loop] === vert) {
              const other_uv = v.uvs[other_loop];
              matched = other_uv[0] === uv[0] && other_uv[1] === uv[1];
              break;
            }
          }
          if (!matched) {
            continue;
          }
          used[other] = 1;
          island.push(other);
          stack.push(other);
        }
      }
    }
    result.push(island);
  }
  return result;
}

function __bl2_island_uv_bounds(island, uvs, v) {
  const minmax = [1e30, 1e30, -1e30, -1e30];
  for (const face of island) {
    const start = v.pstart[face];
    const total = v.ptotal[face];
    for (let k = 0; k < total; k++) {
      const uv = uvs[start + k];
      minmax[0] = Math.min(minmax[0], uv[0]);
      minmax[1] = Math.min(minmax[1], uv[1]);
      minmax[2] = Math.max(minmax[2], uv[0]);
      minmax[3] = Math.max(minmax[3], uv[1]);
    }
  }
  return minmax;
}

function __bl2_island_uv_bounds_center(island, uvs, v) {
  const minmax = __bl2_island_uv_bounds(island, uvs, v);
  return [(minmax[0] + minmax[2]) / 2.0, (minmax[1] + minmax[3]) / 2.0];
}

function __bl2_is_island_uv_selected(C, island, any_edge, v) {
  for (const face of island) {
    if (__bl2_face_uv_selected(C, v, face, any_edge)) {
      return true;
    }
  }
  return false;
}

function __bl2_find_rotation_auto(island, uvs, v, aspect_y) {
  let sum_u = 0.0;
  let sum_v = 0.0;
  for (const face of island) {
    const start = v.pstart[face];
    const total = v.ptotal[face];
    let prev_uv = uvs[start + total - 1];
    for (let k = 0; k < total; k++) {
      const uv = uvs[start + k];
      const du = uv[0] - prev_uv[0];
      const dv = uv[1] - prev_uv[1];
      let edge_angle = Math.atan2(dv, du * aspect_y);
      edge_angle *= 4.0;
      sum_u += Math.cos(edge_angle);
      sum_v += Math.sin(edge_angle);
      prev_uv = uv;
    }
  }
  return -Math.atan2(sum_v, sum_u) / 4.0;
}

function __bl2_find_rotation_edge(C, island, uvs, v, aspect_y) {
  let sum_u = 0.0;
  let sum_v = 0.0;
  for (const face of island) {
    const start = v.pstart[face];
    const total = v.ptotal[face];
    let prev_uv = uvs[start + total - 1];
    let prev_select = __bl2_loop_uv_edge_selected(C, v, start + total - 1);
    for (let k = 0; k < total; k++) {
      const loop = start + k;
      const uv = uvs[loop];
      if (prev_select) {
        const du = uv[0] - prev_uv[0];
        const dv = uv[1] - prev_uv[1];
        let edge_angle = Math.atan2(dv, du * aspect_y);
        edge_angle *= 2.0;
        sum_u += Math.cos(edge_angle);
        sum_v += Math.sin(edge_angle);
      }
      prev_uv = uv;
      prev_select = __bl2_loop_uv_edge_selected(C, v, loop);
    }
  }
  sum_u = -sum_u;
  sum_v = -sum_v;
  return -Math.atan2(sum_v, sum_u) / 2.0;
}

function __bl2_find_rotation_geometry(island, uvs, v, axis, aspect_y) {
  let sum_u_co = Vector([0.0, 0.0, 0.0]);
  let sum_v_co = Vector([0.0, 0.0, 0.0]);
  const co_of = function (loop) {
    const vert = v.loop_vert[loop];
    return Vector([v.co[vert * 3], v.co[vert * 3 + 1], v.co[vert * 3 + 2]]);
  };
  const uv_of = function (loop) {
    return Vector([uvs[loop][0], uvs[loop][1]]);
  };
  for (const face of island) {
    const start = v.pstart[face];
    const total = v.ptotal[face];
    for (let fan = 2; fan < total; fan++) {
      const delta_uv0 = uv_of(start + fan - 1).sub(uv_of(start));
      const delta_uv1 = uv_of(start + fan).sub(uv_of(start));
      delta_uv0[0] *= aspect_y;
      delta_uv1[0] *= aspect_y;
      /* mat = Matrix((delta_uv0, delta_uv1)).invert_safe(): a 2x2 of rows, zero when singular. */
      const det = delta_uv0[0] * delta_uv1[1] - delta_uv0[1] * delta_uv1[0];
      const m00 = det === 0.0 ? 0.0 : delta_uv1[1] / det;
      const m01 = det === 0.0 ? 0.0 : -delta_uv0[1] / det;
      const m10 = det === 0.0 ? 0.0 : -delta_uv1[0] / det;
      const m11 = det === 0.0 ? 0.0 : delta_uv0[0] / det;
      const delta_co0 = co_of(start + fan - 1).sub(co_of(start));
      const delta_co1 = co_of(start + fan).sub(co_of(start));
      const w = Math.fround(delta_co0.cross(delta_co1).length);
      sum_u_co = sum_u_co.add(delta_co0.mul(m00).add(delta_co1.mul(m01)).mul(w));
      sum_v_co = sum_v_co.add(delta_co0.mul(m10).add(delta_co1.mul(m11)).mul(w));
    }
  }
  let axis_index = 0;
  if (axis === "Y") {
    axis_index = 1;
  } else if (axis === "Z") {
    axis_index = 2;
  }
  return Math.atan2(sum_u_co[axis_index], sum_v_co[axis_index]);
}

/* align_uv_rotation_island: rotate one island about its UV bounds centre. */
function __bl2_align_uv_rotation_island(C, island, uvs, v, method, axis, aspect_y) {
  let angle = 0.0;
  if (method === "AUTO") {
    angle = __bl2_find_rotation_auto(island, uvs, v, aspect_y);
  } else if (method === "EDGE") {
    angle = __bl2_find_rotation_edge(C, island, uvs, v, aspect_y);
  } else if (method === "GEOMETRY") {
    angle = __bl2_find_rotation_geometry(island, uvs, v, axis, aspect_y);
  }
  if (angle === 0.0) {
    return false;
  }
  const mid = __bl2_island_uv_bounds_center(island, uvs, v);
  const cos_angle = Math.cos(angle);
  const sin_angle = Math.sin(angle);
  const delta_u = mid[0] - cos_angle * mid[0] + (sin_angle / aspect_y) * mid[1];
  const delta_v = mid[1] - sin_angle * aspect_y * mid[0] - cos_angle * mid[1];
  for (const face of island) {
    const start = v.pstart[face];
    const total = v.ptotal[face];
    for (let k = 0; k < total; k++) {
      const loop = start + k;
      const pre_u = uvs[loop][0];
      const pre_v = uvs[loop][1];
      uvs[loop] = [
        cos_angle * pre_u - (sin_angle / aspect_y) * pre_v + delta_u,
        sin_angle * aspect_y * pre_u + cos_angle * pre_v + delta_v,
      ];
    }
  }
  return true;
}

/* get_aspect_y: only a UV editor's image gives an aspect, which a headless run has not. */
function __bl2_aspect_y(C) {
  const area = C.area;
  if (!area) {
    return 1.0;
  }
  const space = area.spaces.active;
  if (!space || !space.image) {
    return 1.0;
  }
  const width = space.image.size[0];
  const height = space.image.size[1];
  return height ? width / height : 1.0;
}

/* get_random_transform: Python's seeded random draws, five uniforms. */
function __bl2_get_random_transform(transform_params, entropy) {
  const seed = transform_params[0];
  const loc = transform_params[1];
  const rot = transform_params[2];
  const scale = transform_params[3];
  const scale_even = transform_params[4];
  const rng = __bl_random(seed + entropy);
  let offset_u = rng.uniform(0.0, 1.0);
  let offset_v = rng.uniform(0.0, 1.0);
  let angle = rng.uniform(0.0, 1.0);
  let scale_u = rng.uniform(0.0, 1.0);
  let scale_v = rng.uniform(0.0, 1.0);
  if (loc) {
    offset_u *= loc[0];
    offset_v *= loc[1];
  } else {
    offset_u = 0.0;
    offset_v = 0.0;
  }
  if (rot) {
    angle *= rot;
  } else {
    angle = 0.0;
  }
  if (scale) {
    scale_u = scale_u * (2.0 * scale[0] - 2.0) + 2.0 - scale[0];
    scale_v = scale_v * (2.0 * scale[1] - 2.0) + 2.0 - scale[1];
  } else {
    scale_u = 1.0;
    scale_v = 1.0;
  }
  if (scale_even) {
    scale_v = scale_u;
  }
  return [
    [scale_u * Math.cos(angle), -scale_v * Math.sin(angle), offset_u],
    [scale_u * Math.sin(angle), scale_v * Math.cos(angle), offset_v],
  ];
}

/* randomize_uv_transform_island: the island's own entropy is its lowest face index. */
function __bl2_randomize_uv_transform_island(island, uvs, v, transform_params) {
  let entropy = Infinity;
  for (const face of island) {
    entropy = Math.min(entropy, face);
  }
  const transform = __bl2_get_random_transform(transform_params, entropy);
  const mid = __bl2_island_uv_bounds_center(island, uvs, v);
  const del_u = transform[0][2] + mid[0] - transform[0][0] * mid[0] - transform[0][1] * mid[1];
  const del_v = transform[1][2] + mid[1] - transform[1][0] * mid[0] - transform[1][1] * mid[1];
  for (const face of island) {
    const start = v.pstart[face];
    const total = v.ptotal[face];
    for (let k = 0; k < total; k++) {
      const loop = start + k;
      const pre_u = uvs[loop][0];
      const pre_v = uvs[loop][1];
      uvs[loop] = [
        transform[0][0] * pre_u + transform[0][1] * pre_v + del_u,
        transform[1][0] * pre_u + transform[1][1] * pre_v + del_v,
      ];
    }
  }
}

__bl_register("uv.align_rotation", {
  poll: function (C) {
    return C.mode === "EDIT_MESH";
  },
  exec: function (C, D, p) {
    const aspect_y = p.correct_aspect ? __bl2_aspect_y(C) : 1.0;
    const objects = __bl2_objects_in_mode_unique_data(C);
    const state = __bl2_leave_edit(C);
    try {
      for (const ob of objects) {
        const v = __bl2_mesh(ob.data);
        if (v.uvs === null) {
          continue;
        }
        const uvs = v.uvs.map((uv) => [uv[0], uv[1]]);
        let changed = false;
        for (const island of __bl2_uv_islands(v)) {
          if (!__bl2_is_island_uv_selected(C, island, p.method === "EDGE", v)) {
            continue;
          }
          if (__bl2_align_uv_rotation_island(C, island, uvs, v, p.method, p.axis, aspect_y)) {
            changed = true;
          }
        }
        if (changed) {
          __bl2_write_uvs(ob.data, v, uvs);
        }
      }
    } finally {
      __bl2_return_edit(C, state);
    }
    return ["FINISHED"];
  },
});

__bl_register("uv.randomize_uv_transform", {
  poll: function (C) {
    return C.mode === "EDIT_MESH";
  },
  exec: function (C, D, p) {
    const transform_params = [
      p.random_seed,
      p.use_loc ? p.loc : [0.0, 0.0],
      p.use_rot ? p.rot : 0.0,
      p.use_scale ? p.scale : null,
      p.scale_even,
    ];
    const objects = __bl2_objects_in_mode_unique_data(C);
    const state = __bl2_leave_edit(C);
    try {
      for (const ob of objects) {
        const me = ob.data;
        const v = __bl2_mesh(me);
        if (v.uvs === null) {
          /* bm.loops.layers.uv.verify() makes the layer in the bmesh only: the mesh keeps none
             when the edit session ends, so the operator leaves such an object untouched. */
          continue;
        }
        const uvs = v.uvs.map((uv) => [uv[0], uv[1]]);
        for (const island of __bl2_uv_islands(v)) {
          if (!__bl2_is_island_uv_selected(C, island, false, v)) {
            continue;
          }
          __bl2_randomize_uv_transform_island(island, uvs, v, transform_params);
        }
        __bl2_write_uvs(me, v, uvs);
      }
    } finally {
      __bl2_return_edit(C, state);
    }
    return ["FINISHED"];
  },
});


/* --- uv.lightmap_pack (uvcalc_lightmap.py) -------------------------------------------- */

/* BLI_box_pack_2D, ported: the first-fit box packer mathutils.geometry.box_pack_2d runs
   (sort_boxes on, boxes biggest first). Boxes carry x, y, w, h; the caller reads x and y. */
const __BL2_EPSILON = 0.0000001;
const __BL2_EPSILON_MERGE = 0.00001;
const __BL2_EPSILON_BIAS = 0.000001;
const __BL2_BLF = 1;
const __BL2_TRF = 2;
const __BL2_TLF = 4;
const __BL2_BRF = 8;
const __BL2_CORNERFLAGS = __BL2_BLF | __BL2_TRF | __BL2_TLF | __BL2_BRF;

/* Boxes are referred to by id, never by object: a vert's owner would close a cycle. */
function __bl2_box_vert(free_off, box_id) {
  const vert = { x: 0.0, y: 0.0, free: __BL2_CORNERFLAGS & ~free_off, used: false, index: 0, bias: 0.0,
    trb: -1, blb: -1, brb: -1, tlb: -1, isect_cache: [-1, -1, -1, -1] };
  if (free_off === __BL2_TRF) { vert.trb = box_id; }
  else if (free_off === __BL2_BLF) { vert.blb = box_id; }
  else if (free_off === __BL2_BRF) { vert.brb = box_id; }
  else { vert.tlb = box_id; }
  return vert;
}

function __bl2_box_v34x(box) {
  box.v[2].x = box.v[0].x;
  box.v[3].x = box.v[1].x;
}

function __bl2_box_v34y(box) {
  box.v[2].y = box.v[1].y;
  box.v[3].y = box.v[0].y;
}

function __bl2_box_xmin_set(box, f) {
  box.v[1].x = f + box.w;
  box.v[0].x = f;
  __bl2_box_v34x(box);
}

function __bl2_box_xmax_set(box, f) {
  box.v[0].x = f - box.w;
  box.v[1].x = f;
  __bl2_box_v34x(box);
}

function __bl2_box_ymin_set(box, f) {
  box.v[1].y = f + box.h;
  box.v[0].y = f;
  __bl2_box_v34y(box);
}

function __bl2_box_ymax_set(box, f) {
  box.v[0].y = f - box.h;
  box.v[1].y = f;
  __bl2_box_v34y(box);
}

function __bl2_box_xmin(box) { return box.v[0].x; }
function __bl2_box_xmax(box) { return box.v[1].x; }
function __bl2_box_ymin(box) { return box.v[0].y; }
function __bl2_box_ymax(box) { return box.v[1].y; }

function __bl2_box_isect(a, b) {
  return !(__bl2_box_xmin(a) + __BL2_EPSILON >= __bl2_box_xmax(b)
    || __bl2_box_ymin(a) + __BL2_EPSILON >= __bl2_box_ymax(b)
    || __bl2_box_xmax(a) - __BL2_EPSILON <= __bl2_box_xmin(b)
    || __bl2_box_ymax(a) - __BL2_EPSILON <= __bl2_box_ymin(b));
}

function __bl2_vert_bias_update(vert) {
  vert.bias = vert.x * vert.y * __BL2_EPSILON_BIAS;
}

function __bl2_box_pack_2d(boxes) {
  const len = boxes.length;
  if (!len) {
    return [0.0, 0.0];
  }
  /* box_areasort: biggest first; glibc's qsort keeps equal areas in order. */
  boxes.sort(function (b1, b2) {
    const a1 = b1.w * b1.h;
    const a2 = b2.w * b2.h;
    if (a1 < a2) { return 1; }
    if (a1 > a2) { return -1; }
    return 0;
  });

  const by_id = new Map();
  let vert_index = 0;
  let box_id = 0;
  for (const box of boxes) {
    box.id = box_id++;
    by_id.set(box.id, box);
    box.v = [
      __bl2_box_vert(__BL2_TRF, box.id),
      __bl2_box_vert(__BL2_BLF, box.id),
      __bl2_box_vert(__BL2_BRF, box.id),
      __bl2_box_vert(__BL2_TLF, box.id),
    ];
    for (const vert of box.v) {
      vert.index = vert_index++;
    }
  }
  const box_of = function (id) { return id < 0 ? null : by_id.get(id); };

  let tot_x = 0.0;
  let tot_y = 0.0;
  let box = boxes[0];
  box.v[0].free = 0;
  box.v[3].free &= ~(__BL2_BLF | __BL2_BRF);
  box.v[2].free &= ~(__BL2_BLF | __BL2_TLF);
  tot_x = box.w;
  tot_y = box.h;
  __bl2_box_xmin_set(box, 0.0);
  __bl2_box_ymin_set(box, 0.0);
  box.x = 0.0;
  box.y = 0.0;
  for (let i = 0; i < 4; i++) {
    box.v[i].used = true;
    __bl2_vert_bias_update(box.v[i]);
  }

  let vertex_pack_indices = [box.v[1].index, box.v[2].index, box.v[3].index];
  let verts_pack_len = 3;

  for (let box_index = 1; box_index < len; box_index++) {
    box = boxes[box_index];
    const box_width = box.w;
    const box_height = box.h;
    const verts = new Map();
    for (const candidate of boxes) {
      for (const vert of candidate.v) {
        verts.set(vert.index, vert);
      }
    }
    /* vertex_sort sorts the packed verts only: entries past verts_pack_len are stale. */
    const sorted_head = vertex_pack_indices.slice(0, verts_pack_len);
    __bl2_qsort(sorted_head, function (i1, i2) {
      const v1 = verts.get(i1);
      const v2 = verts.get(i2);
      if (v1.free === 0 && v2.free === 0) { return 0; }
      if (v1.free === 0) { return 1; }
      if (v2.free === 0) { return -1; }
      const a1 = Math.max(v1.x + box_width, v1.y + box_height) + v1.bias;
      const a2 = Math.max(v2.x + box_width, v2.y + box_height) + v2.bias;
      if (a1 > a2) { return 1; }
      if (a1 < a2) { return -1; }
      return 0;
    });
    for (let head = 0; head < verts_pack_len; head++) {
      vertex_pack_indices[head] = sorted_head[head];
    }
    let i = verts_pack_len - 1;
    while (i !== 0 && verts.get(vertex_pack_indices[i]).free === 0) {
      i--;
    }
    verts_pack_len = i + 1;

    let isect = true;
    for (let vi = 0; vi < verts_pack_len && isect; vi++) {
      const vert = verts.get(vertex_pack_indices[vi]);
      for (let j = 0; j < 4 && isect; j++) {
        if (!(vert.free & (1 << j))) {
          continue;
        }
        if (j === 0) {
          __bl2_box_xmax_set(box, vert.x);
          __bl2_box_ymax_set(box, vert.y);
        } else if (j === 1) {
          __bl2_box_xmin_set(box, vert.x);
          __bl2_box_ymin_set(box, vert.y);
        } else if (j === 2) {
          __bl2_box_xmax_set(box, vert.x);
          __bl2_box_ymin_set(box, vert.y);
        } else {
          __bl2_box_xmin_set(box, vert.x);
          __bl2_box_ymax_set(box, vert.y);
        }
        isect = false;
        const cached = box_of(vert.isect_cache[j]);
        if (__bl2_box_xmin(box) < 0.0 || __bl2_box_ymin(box) < 0.0
          || (cached !== null && __bl2_box_isect(box, cached))) {
          isect = true;
        } else {
          for (let box_test = 0; box_test < box_index; box_test++) {
            if (__bl2_box_isect(box, boxes[box_test])) {
              vert.isect_cache[j] = boxes[box_test].id;
              isect = true;
              break;
            }
          }
        }
        if (isect) {
          continue;
        }

        tot_x = Math.max(__bl2_box_xmax(box), tot_x);
        tot_y = Math.max(__bl2_box_ymax(box), tot_y);
        vert.free &= ~(1 << j);
        if (j === 1) {
          box.v[0] = vert;
          vert.trb = box.id;
        } else if (j === 2) {
          box.v[3] = vert;
          vert.tlb = box.id;
        } else if (j === 3) {
          box.v[2] = vert;
          vert.brb = box.id;
        } else {
          box.v[1] = vert;
          vert.blb = box.id;
        }

        if (__bl2_box_xmin(box) <= 0) {
          box.v[2].free &= ~(__BL2_TLF | __BL2_BLF);
          box.v[0].free &= ~(__BL2_TLF | __BL2_BLF);
        } else if (__bl2_box_ymin(box) <= 0) {
          box.v[0].free &= ~(__BL2_BRF | __BL2_BLF);
          box.v[3].free &= ~(__BL2_BRF | __BL2_BLF);
        }

        /* The logical checks between two adjacent boxes, with the merge for equal sizes. */
        if (vert.tlb >= 0 && vert.trb >= 0 && (box.id === vert.tlb || box.id === vert.trb)) {
          if (Math.abs(box_of(vert.tlb).h - box_of(vert.trb).h) < __BL2_EPSILON_MERGE) {
            let A = box_of(vert.trb).v[2];
            let B = box_of(vert.tlb).v[1];
            const MASK = __BL2_BLF | __BL2_BRF;
            if (A.used) {
              A.free &= B.free & ~MASK;
              B = A;
            } else {
              B.free &= A.free & ~MASK;
              A = B;
            }
          } else if (box_of(vert.tlb).h > box_of(vert.trb).h) {
            box_of(vert.trb).v[2].free &= ~(__BL2_TLF | __BL2_BLF);
          } else {
            box_of(vert.tlb).v[1].free &= ~(__BL2_TRF | __BL2_BRF);
          }
        } else if (vert.blb >= 0 && vert.brb >= 0 && (box.id === vert.blb || box.id === vert.brb)) {
          if (Math.abs(box_of(vert.blb).h - box_of(vert.brb).h) < __BL2_EPSILON_MERGE) {
            let A = box_of(vert.blb).v[3];
            let B = box_of(vert.brb).v[0];
            const MASK = __BL2_TRF | __BL2_TLF;
            if (A.used) {
              A.free &= B.free & ~MASK;
              B = A;
            } else {
              B.free &= A.free & ~MASK;
              A = B;
            }
          } else if (box_of(vert.blb).h > box_of(vert.brb).h) {
            box_of(vert.brb).v[0].free &= ~(__BL2_TLF | __BL2_BLF);
          } else {
            box_of(vert.blb).v[3].free &= ~(__BL2_TRF | __BL2_BRF);
          }
        }
        if (vert.tlb >= 0 && vert.blb >= 0 && (box.id === vert.tlb || box.id === vert.blb)) {
          if (Math.abs(box_of(vert.tlb).w - box_of(vert.blb).w) < __BL2_EPSILON_MERGE) {
            let A = box_of(vert.blb).v[2];
            let B = box_of(vert.tlb).v[0];
            const MASK = __BL2_TRF | __BL2_BRF;
            if (A.used) {
              A.free &= B.free & ~MASK;
              B = A;
            } else {
              B.free &= A.free & ~MASK;
              A = B;
            }
          } else if (box_of(vert.tlb).w > box_of(vert.blb).w) {
            box_of(vert.blb).v[2].free &= ~(__BL2_TLF | __BL2_TRF);
          } else {
            box_of(vert.tlb).v[0].free &= ~(__BL2_BLF | __BL2_BRF);
          }
        } else if (vert.trb >= 0 && vert.brb >= 0 && (box.id === vert.trb || box.id === vert.brb)) {
          if (Math.abs(box_of(vert.trb).w - box_of(vert.brb).w) < __BL2_EPSILON_MERGE) {
            let A = box_of(vert.brb).v[1];
            let B = box_of(vert.trb).v[3];
            const MASK = __BL2_TLF | __BL2_BLF;
            if (A.used) {
              A.free &= B.free & ~MASK;
              B = A;
            } else {
              B.free &= A.free & ~MASK;
              A = B;
            }
          } else if (box_of(vert.trb).w > box_of(vert.brb).w) {
            box_of(vert.brb).v[1].free &= ~(__BL2_TLF | __BL2_TRF);
          } else {
            box_of(vert.trb).v[3].free &= ~(__BL2_BLF | __BL2_BRF);
          }
        }

        for (let k = 0; k < 4; k++) {
          if (!box.v[k].used) {
            box.v[k].used = true;
            __bl2_vert_bias_update(box.v[k]);
            vertex_pack_indices[verts_pack_len] = box.v[k].index;
            verts_pack_len++;
          }
        }
        box.x = __bl2_box_xmin(box);
        box.y = __bl2_box_ymin(box);
      }
    }
  }
  return [tot_x, tot_y];
}


/* --- mathutils.geometry.box_fit_2d, via the convex hull's edges (its brute force pass) --- */

function __bl2_cross2(o, a, b) {
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

/* BLI_convexhull_2d: the monotone chain over points sorted by (y, x), counter-clockwise. */
function __bl2_convex_hull_2d(points) {
  const n = points.length;
  if (n < 2) {
    return points.map((point, index) => index);
  }
  const order = [];
  for (let i = 0; i < n; i++) {
    order.push(i);
  }
  order.sort(function (ia, ib) {
    const a = points[ia];
    const b = points[ib];
    if (a[1] > b[1]) { return 1; }
    if (a[1] < b[1]) { return -1; }
    if (a[0] > b[0]) { return 1; }
    if (a[0] < b[0]) { return -1; }
    return 0;
  });
  const sorted = order.map((index) => points[index]);
  const hull = [];
  for (let i = 0; i < n; i++) {
    while (hull.length >= 2
      && __bl2_cross2(sorted[hull[hull.length - 2]], sorted[hull[hull.length - 1]], sorted[i]) <= 0) {
      hull.pop();
    }
    hull.push(i);
  }
  const lower = hull.length;
  for (let i = n - 2; i >= 0; i--) {
    while (hull.length > lower
      && __bl2_cross2(sorted[hull[hull.length - 2]], sorted[hull[hull.length - 1]], sorted[i]) <= 0) {
      hull.pop();
    }
    hull.push(i);
  }
  hull.pop();
  return hull.map((index) => order[index]);
}

/* box_fit_2d: the rotation of the tightest axis-aligned box around the hull's edges. */
function __bl2_box_fit_2d(points) {
  const hull = __bl2_convex_hull_2d(points);
  if (hull.length < 2) {
    return 0.0;
  }
  const hull_points = hull.map((index) => points[index]);
  const count = hull_points.length;
  let area_best = Infinity;
  let sincos_best = [0.0, 1.0];
  for (let i = 0; i < count; i++) {
    const i_next = (i + 1) % count;
    let dx = hull_points[i_next][0] - hull_points[i][0];
    let dy = hull_points[i_next][1] - hull_points[i][1];
    const length = Math.sqrt(dx * dx + dy * dy);
    if (length === 0.0) {
      continue;
    }
    dx /= length;
    dy /= length;
    const sincos = [dx, dy];
    let min_u = Infinity;
    let max_u = -Infinity;
    let min_v = Infinity;
    let max_v = -Infinity;
    let area_test = Infinity;
    for (let j = 0; j < count; j++) {
      const u = sincos[0] * hull_points[j][0] + sincos[1] * hull_points[j][1];
      const v = sincos[1] * hull_points[j][0] - sincos[0] * hull_points[j][1];
      min_u = Math.min(min_u, u);
      max_u = Math.max(max_u, u);
      min_v = Math.min(min_v, v);
      max_v = Math.max(max_v, v);
      area_test = (max_u - min_u) * (max_v - min_v);
    }
    if (area_test < area_best) {
      area_best = area_test;
      sincos_best = sincos;
    }
  }
  return Math.atan2(sincos_best[0], sincos_best[1]);
}

/* --- the packer's face boxes ---------------------------------------------------------- */

function __bl2_pf_new() {
  return { uv: null, width: 0.0, height: 0.0, children: [], xoff: 0.0, yoff: 0.0,
    has_parent: false, rot: false, tris: null, md: null };
}

/* prettyface(<polygon>): one quad or ngon face. */
function __bl2_prettyface_face(md, poly) {
  const pf = __bl2_pf_new();
  pf.md = md;
  const v = md.v;
  const uvs = md.uvs;
  const start = v.pstart[poly];
  const total = v.ptotal[poly];
  pf.uv = [];
  for (let k = 0; k < total; k++) {
    pf.uv.push(start + k);
  }
  const cos = [];
  for (let k = 0; k < total; k++) {
    const vert = v.loop_vert[start + k];
    cos.push(Vector([v.co[vert * 3], v.co[vert * 3 + 1], v.co[vert * 3 + 2]]));
  }
  if (total === 4) {
    pf.width = (cos[0].sub(cos[1]).length + cos[2].sub(cos[3]).length) / 2.0;
    pf.height = (cos[1].sub(cos[2]).length + cos[0].sub(cos[3]).length) / 2.0;
  } else {
    /* An ngon stores its normalized projection in the UVs, so place() only scales it. */
    const no = Vector([v.pnormal[poly * 3], v.pnormal[poly * 3 + 1], v.pnormal[poly * 3 + 2]]);
    const r = no.rotation_difference(Vector([0.0, 0.0, 1.0]));
    let cos_2d = cos.map((co) => {
      const rotated = r.matmul(co);
      return [rotated[0], rotated[1]];
    });
    const angle = __bl2_box_fit_2d(cos_2d);
    const mat = Matrix.Rotation(angle, 2);
    cos_2d = cos_2d.map((co) => mat.matmul(Vector(co)).toArray());
    const xs = cos_2d.map((co) => co[0]);
    const ys = cos_2d.map((co) => co[1]);
    const xmin = Math.min.apply(null, xs);
    const ymin = Math.min.apply(null, ys);
    const xmax = Math.max.apply(null, xs);
    const ymax = Math.max.apply(null, ys);
    const xspan = xmax - xmin;
    const yspan = ymax - ymin;
    pf.width = xspan;
    pf.height = yspan;
    if (xspan < 0.0000001 || yspan < 0.0000001) {
      for (let k = 0; k < cos_2d.length; k++) {
        uvs[pf.uv[k]] = [0.0, 0.0];
      }
    } else {
      for (let k = 0; k < cos_2d.length; k++) {
        uvs[pf.uv[k]] = [(cos_2d[k][0] - xmin) / xspan, (cos_2d[k][1] - ymin) / yspan];
      }
    }
  }
  return pf;
}

function __bl2_prettyface_group(children) {
  const pf = __bl2_pf_new();
  pf.uv = null;
  pf.children = children;
  for (const child of children) {
    child.has_parent = true;
  }
  return pf;
}

/* prettyface((tri1, tri2)): a triangle pair, or one triangle against None. */
function __bl2_prettyface_tris(tri1, tri2) {
  const pf = __bl2_pf_new();
  pf.md = tri1.md;
  pf.uv = [tri1, tri2];
  pf.tris = [tri1, tri2];
  const lens1 = tri1.lens;
  const o1 = tri1.order;
  if (tri2) {
    const lens2 = tri2.lens;
    const o2 = tri2.order;
    pf.width = (lens1[o1[0]] + lens2[o2[0]]) / 2.0;
    pf.height = (lens1[o1[1]] + lens2[o2[1]]) / 2.0;
  } else {
    pf.width = lens1[0];
    pf.height = lens1[1];
  }
  return pf;
}

function __bl2_pf_spin(pf) {
  if (pf.uv && pf.uv.length === 4 && pf.tris === null) {
    pf.uv = [pf.uv[1], pf.uv[2], pf.uv[3], pf.uv[0]];
  }
  const width = pf.width;
  pf.width = pf.height;
  pf.height = width;
  const xoff = pf.xoff;
  pf.xoff = pf.yoff;
  pf.yoff = xoff;
  pf.rot = !pf.rot;
  for (const child of pf.children) {
    __bl2_pf_spin(child);
  }
}

function __bl2_tri_angles(v1, v2, v3) {
  const a1 = v2.sub(v1).angle(v3.sub(v1), Math.PI);
  const a2 = v1.sub(v2).angle(v3.sub(v2), Math.PI);
  const a3 = Math.PI - (a1 + a2);
  return [[a1, 0], [a2, 1], [a3, 2]];
}

/* set_uv: the triangle's own loop UVs, in its smallest-angle-first order. */
function __bl2_pf_set_tri_uv(pf, tri, p1, p2, p3) {
  const md = tri.md;
  const v = md.v;
  const uvs = md.uvs;
  const start = v.pstart[tri.poly];
  const total = v.ptotal[tri.poly];
  const cos = [];
  for (let k = 0; k < total; k++) {
    const vert = v.loop_vert[start + k];
    cos.push(Vector([v.co[vert * 3], v.co[vert * 3 + 1], v.co[vert * 3 + 2]]));
  }
  const angles = __bl2_tri_angles(cos[0], cos[1], cos[2]);
  angles.sort(function (x, y) { return x[0] - y[0]; });
  const I = angles.map((pair) => pair[1]);
  if (pf.rot) {
    uvs[start + I[2]] = [p1[0], p1[1]];
    uvs[start + I[1]] = [p2[0], p2[1]];
    uvs[start + I[0]] = [p3[0], p3[1]];
  } else {
    uvs[start + I[2]] = [p1[0], p1[1]];
    uvs[start + I[0]] = [p2[0], p2[1]];
    uvs[start + I[1]] = [p3[0], p3[1]];
  }
}

/* place: write the packed box into the face's UVs. */
function __bl2_pf_place(pf, xoff, yoff, xfac, yfac, margin_w, margin_h) {
  xoff += pf.xoff;
  yoff += pf.yoff;
  for (const child of pf.children) {
    __bl2_pf_place(child, xoff, yoff, xfac, yfac, margin_w, margin_h);
  }
  if (!pf.uv) {
    return;
  }
  let x1 = xoff;
  let y1 = yoff;
  let x2 = xoff + pf.width;
  let y2 = yoff + pf.height;
  x1 = x1 / xfac + margin_w;
  x2 = x2 / xfac - margin_w;
  y1 = y1 / yfac + margin_h;
  y2 = y2 / yfac - margin_h;
  if (pf.tris !== null) {
    const tri1 = pf.tris[0];
    const tri2 = pf.tris[1];
    __bl2_pf_set_tri_uv(pf, tri1, [x1, y1], [x1, y2 - margin_h], [x2 - margin_w, y1]);
    if (tri2) {
      __bl2_pf_set_tri_uv(pf, tri2, [x2, y2], [x2, y1 + margin_h], [x1 + margin_w, y2]);
    }
    return;
  }
  const uvs = pf.md.uvs;
  if (pf.uv.length === 4) {
    uvs[pf.uv[1]] = [x1, y1];
    uvs[pf.uv[2]] = [x1, y2];
    uvs[pf.uv[3]] = [x2, y2];
    uvs[pf.uv[0]] = [x2, y1];
  } else {
    const xspan = x2 - x1;
    const yspan = y2 - y1;
    for (const loop of pf.uv) {
      const uv = uvs[loop];
      uvs[loop] = [x1 + uv[0] * xspan, y1 + uv[1] * yspan];
    }
  }
}


/* lightmap_uvpack: every face's box, packed into the UV square. */
function __bl2_lightmap_uvpack(meshes, PREF_SEL_ONLY, PREF_NEW_UVLAYER, PREF_PACK_IN_ONE, PREF_BOX_DIV, PREF_MARGIN_DIV) {
  if (meshes.length === 0) {
    return;
  }
  const mds = [];
  for (const me of meshes) {
    if (PREF_NEW_UVLAYER) {
      me.uv_layers.new();
    }
    if (me.uv_layers.length === 0) {
      me.uv_layers.new();
    }
    const v = __bl2_mesh(me);
    mds.push({ me: me, v: v, uvs: v.uvs.map((uv) => [uv[0], uv[1]]) });
  }

  const face_groups = PREF_PACK_IN_ONE ? [[]] : [];
  for (const md of mds) {
    const faces = [];
    for (let poly = 0; poly < md.v.np; poly++) {
      if (PREF_SEL_ONLY && !md.v.pselect[poly]) {
        continue;
      }
      faces.push({ md: md, poly: poly });
    }
    if (PREF_PACK_IN_ONE) {
      for (const face of faces) {
        face_groups[0].push(face);
      }
    } else {
      face_groups.push(faces);
    }
  }

  for (const face_sel of face_groups) {
    if (face_sel.length === 0) {
      continue;
    }
    const pretty_faces = [];
    for (const face of face_sel) {
      if (face.md.v.ptotal[face.poly] >= 4) {
        pretty_faces.push(__bl2_prettyface_face(face.md, face.poly));
      }
    }

    if (pretty_faces.length !== face_sel.length) {
      /* Triangles pair up: the closest sorted edge-length triples share a box. */
      const trylens = function (face) {
        const md = face.md;
        const v = md.v;
        const start = v.pstart[face.poly];
        const cos = [];
        for (let k = 0; k < 3; k++) {
          const vert = v.loop_vert[start + k];
          cos.push(Vector([v.co[vert * 3], v.co[vert * 3 + 1], v.co[vert * 3 + 2]]));
        }
        const lens = [cos[0].sub(cos[1]).length, cos[1].sub(cos[2]).length, cos[2].sub(cos[0]).length];
        const lens_min = lens.indexOf(Math.min.apply(null, lens));
        const lens_max = lens.indexOf(Math.max.apply(null, lens));
        let lens_mid = 0;
        for (let i = 0; i < 3; i++) {
          if (i !== lens_min && i !== lens_max) {
            lens_mid = i;
            break;
          }
        }
        return { md: md, poly: face.poly, lens: lens, order: [lens_min, lens_mid, lens_max] };
      };
      const tri_lengths = [];
      for (const face of face_sel) {
        if (face.md.v.ptotal[face.poly] === 3) {
          tri_lengths.push(trylens(face));
        }
      }
      const kd = tri_lengths.map((tri) => [tri.lens[tri.order[0]], tri.lens[tri.order[1]], tri.lens[tri.order[2]]]);
      const added_ids = new Array(tri_lengths.length).fill(false);
      const tri_equality_threshold = 0.00001;
      for (let i = 0; i < tri_lengths.length; i++) {
        if (added_ids[i]) {
          continue;
        }
        const tri1 = tri_lengths[i];
        const lens1 = tri1.lens;
        const lo1 = tri1.order;
        const sorted_l = [lens1[lo1[0]], lens1[lo1[1]], lens1[lo1[2]]];
        added_ids[i] = true;
        let nearest = null;
        let dist = 0.0;
        for (let j = 0; j < kd.length; j++) {
          if (added_ids[j]) {
            continue;
          }
          const point = kd[j];
          const d = (point[0] - sorted_l[0]) * (point[0] - sorted_l[0])
            + (point[1] - sorted_l[1]) * (point[1] - sorted_l[1])
            + (point[2] - sorted_l[2]) * (point[2] - sorted_l[2]);
          if (nearest === null || d < dist * dist) {
            nearest = j;
            dist = Math.sqrt(d);
          }
        }
        /* Stock's "if not nearest": index 0 also takes the single-triangle branch. */
        if (!nearest) {
          pretty_faces.push(__bl2_prettyface_tris(tri1, null));
          break;
        }
        const tri2 = tri_lengths[nearest];
        pretty_faces.push(__bl2_prettyface_tris(tri1, tri2));
        added_ids[nearest] = true;

        if (dist < tri_equality_threshold) {
          const cluster = [];
          for (let j = 0; j < kd.length; j++) {
            if (added_ids[j]) {
              continue;
            }
            const point = kd[j];
            const d = (point[0] - sorted_l[0]) * (point[0] - sorted_l[0])
              + (point[1] - sorted_l[1]) * (point[1] - sorted_l[1])
              + (point[2] - sorted_l[2]) * (point[2] - sorted_l[2]);
            if (d <= tri_equality_threshold * tri_equality_threshold) {
              cluster.push([d, j]);
            }
          }
          cluster.sort(function (x, y) { return x[0] - y[0] || x[1] - y[1]; });
          const cluster_tri_ids = cluster.map((pair) => pair[1]);
          if (cluster_tri_ids.length > 1) {
            for (let ci = 0; ci < cluster_tri_ids.length - (cluster_tri_ids.length % 2); ci += 2) {
              pretty_faces.push(__bl2_prettyface_tris(
                tri_lengths[cluster_tri_ids[ci]],
                tri_lengths[cluster_tri_ids[ci + 1]],
              ));
              added_ids[cluster_tri_ids[ci]] = true;
              added_ids[cluster_tri_ids[ci + 1]] = true;
            }
          }
        }
      }
    }

    /* Areas, and the power-of-two lengths a box may take. */
    let max_area = 0.0;
    let min_area = 100000000.0;
    let tot_area = 0.0;
    for (const face of face_sel) {
      const area = face.md.v.parea[face.poly];
      max_area = Math.max(max_area, area);
      min_area = Math.min(min_area, area);
      tot_area += area;
    }
    const max_len = Math.sqrt(max_area);
    const min_len = Math.sqrt(min_area);
    const side_len = Math.sqrt(tot_area);

    let curr_len = max_len;
    const lengths = [];
    while (curr_len > min_len) {
      lengths.push(curr_len);
      curr_len = curr_len / 2.0;
      if (curr_len / 4.0 < side_len / PREF_MARGIN_DIV) {
        break;
      }
    }
    if (lengths.length === 0) {
      lengths.push(curr_len);
    }

    const lengths_to_ints = new Map();
    let l_int = 1;
    for (let i = lengths.length - 1; i >= 0; i--) {
      lengths_to_ints.set(lengths[i], l_int);
      l_int *= 2;
    }
    const length_pairs = Array.from(lengths_to_ints.entries());
    length_pairs.sort(function (x, y) { return x[0] - y[0]; });

    for (const pf of pretty_faces) {
      let bestw_diff = 1000000000.0;
      let besth_diff = 1000000000.0;
      let new_w = 0.0;
      let new_h = 0.0;
      for (const pair of length_pairs) {
        const l = pair[0];
        const i = pair[1];
        let d = Math.abs(l - pf.width);
        if (d < bestw_diff) {
          bestw_diff = d;
          new_w = i;
        }
        d = Math.abs(l - pf.height);
        if (d < besth_diff) {
          besth_diff = d;
          new_h = i;
        }
      }
      pf.width = new_w;
      pf.height = new_h;
      if (new_w > new_h) {
        __bl2_pf_spin(pf);
      }
    }

    /* Consolidate boxes into bigger squares, hierarchically. */
    const even_dict = new Map();
    const odd_dict = new Map();
    for (const pf of pretty_faces) {
      const w = pf.width;
      const h = pf.height;
      if (w === h) {
        if (!even_dict.has(w)) { even_dict.set(w, []); }
        even_dict.get(w).push(pf);
      } else {
        const key = w + ":" + h;
        if (!odd_dict.has(key)) { odd_dict.set(key, []); }
        odd_dict.get(key).push(pf);
      }
    }

    const float_to_int_factor = length_pairs[0][0];
    let max_int_dimension = 0.0;
    let ok = false;
    if (float_to_int_factor > 0) {
      max_int_dimension = Math.trunc((side_len / float_to_int_factor) / PREF_BOX_DIV);
      ok = true;
    }

    while (ok) {
      ok = false;
      for (const entry of Array.from(odd_dict.entries())) {
        const h = Number(entry[0].split(":")[1]);
        const boxes = entry[1];
        if (h < max_int_dimension) {
          while (boxes.length >= 2) {
            ok = true;
            /* prettyface([a, b]): two vertical blocks. */
            const parent = __bl2_prettyface_group([boxes.pop(), boxes.pop()]);
            parent.children[1].xoff = parent.children[0].width;
            parent.width = parent.children[0].width * 2;
            parent.height = parent.children[0].height;
            pretty_faces.push(parent);
            const w = parent.width;
            const ph = parent.height;
            if (w === ph) {
              if (!even_dict.has(w)) { even_dict.set(w, []); }
              even_dict.get(w).push(parent);
            } else {
              const key = w + ":" + ph;
              if (!odd_dict.has(key)) { odd_dict.set(key, []); }
              odd_dict.get(key).push(parent);
            }
          }
        }
      }
      for (const entry of Array.from(even_dict.entries())) {
        const d = entry[0];
        const boxes = entry[1];
        if (d < max_int_dimension) {
          boxes.sort(function (a, b) { return a.children.length - b.children.length; });
          while (boxes.length >= 4) {
            ok = true;
            const children = [boxes.pop(), boxes.pop(), boxes.pop(), boxes.pop()];
            const parent = __bl2_prettyface_group(children);
            const dim = children[0].width;
            children[1].xoff += dim;
            children[2].yoff += dim;
            children[3].xoff += dim;
            children[3].yoff += dim;
            parent.width = dim * 2;
            parent.height = dim * 2;
            pretty_faces.push(parent);
            const w = parent.width;
            if (!even_dict.has(w)) { even_dict.set(w, []); }
            even_dict.get(w).push(parent);
          }
        }
      }
    }

    const roots = pretty_faces.filter((pf) => !pf.has_parent);

    let i = roots.length;
    let d = 0;
    while (i) {
      i -= 1;
      const pf = roots[i];
      if (pf.width !== pf.height) {
        d += 1;
        if (d % 2) {
          __bl2_pf_spin(pf);
        }
      }
    }

    const boxes2pack = roots.map((pf, index) => ({ x: 0.0, y: 0.0, w: pf.width, h: pf.height, order: index }));
    const packed = __bl2_box_pack_2d(boxes2pack);
    const packWidth = packed[0];
    const packHeight = packed[1];
    const margin_w = (packWidth / PREF_MARGIN_DIV) / packWidth;
    const margin_h = (packHeight / PREF_MARGIN_DIV) / packHeight;
    for (const box of boxes2pack) {
      __bl2_pf_place(roots[box.order], box.x, box.y, packWidth, packHeight, margin_w, margin_h);
    }
  }

  for (const md of mds) {
    __bl2_write_uvs(md.me, md.v, md.uvs);
  }
}

__bl_register("uv.lightmap_pack", {
  poll: function (C) {
    const ob = C.active_object;
    return !!ob && ob.type === "MESH";
  },
  exec: function (C, D, p) {
    const is_editmode = C.active_object.mode === "EDIT";
    let pref_sel_only;
    if (!is_editmode) {
      pref_sel_only = false;
    } else if (p.PREF_CONTEXT === "SEL_FACES") {
      pref_sel_only = true;
    } else if (p.PREF_CONTEXT === "ALL_FACES") {
      pref_sel_only = false;
    } else {
      throw new Error("invalid context");
    }
    const margin_div = Math.trunc(1.0 / (p.PREF_MARGIN_DIV / 100.0));

    const state = __bl2_leave_edit(C);
    let result = ["FINISHED"];
    try {
      const objects = state === null ? __bl_selected(C) : state.selected;
      const meshes = [];
      const seen = new Set();
      for (const ob of objects) {
        if (ob.type !== "MESH") {
          continue;
        }
        const me = ob.data;
        if (me.polygons.length === 0 || !me.is_editable) {
          continue;
        }
        if (seen.has(me.__h)) {
          continue;
        }
        seen.add(me.__h);
        meshes.push(me);
      }
      if (meshes.length === 0) {
        result = ["CANCELLED"];
      } else {
        __bl2_lightmap_uvpack(
          meshes,
          pref_sel_only,
          p.PREF_NEW_UVLAYER,
          p.PREF_PACK_IN_ONE,
          p.PREF_BOX_DIV,
          margin_div,
        );
      }
    } finally {
      __bl2_return_edit(C, state);
    }
    return result;
  },
});


/* BLI_qsort_r (FreeBSD's quicksort, unstable above 7 elements): the vertex order the packer
   depends on comes from this exact algorithm, not from a stable sort. */
function __bl2_qsort_swap(a, i, j) {
  const t = a[i];
  a[i] = a[j];
  a[j] = t;
}

function __bl2_qsort_vecswap(a, i, j, n) {
  for (let k = 0; k < n; k++) {
    __bl2_qsort_swap(a, i + k, j + k);
  }
}

function __bl2_qsort_med3(a, x, y, z, cmp) {
  return cmp(a[x], a[y]) < 0
    ? (cmp(a[y], a[z]) < 0 ? y : (cmp(a[x], a[z]) < 0 ? z : x))
    : (cmp(a[y], a[z]) > 0 ? y : (cmp(a[x], a[z]) < 0 ? x : z));
}

function __bl2_qsort_insertion(a, start, n, cmp) {
  for (let pm = start + 1; pm < start + n; pm++) {
    for (let pl = pm; pl > start && cmp(a[pl - 1], a[pl]) > 0; pl--) {
      __bl2_qsort_swap(a, pl, pl - 1);
    }
  }
}

function __bl2_qsort_range(a, start, n, cmp) {
  for (;;) {
    if (n < 7) {
      __bl2_qsort_insertion(a, start, n, cmp);
      return;
    }
    let pm = start + Math.floor(n / 2);
    if (n > 7) {
      let pl = start;
      let pn = start + n - 1;
      if (n > 40) {
        const d = Math.floor(n / 8);
        pl = __bl2_qsort_med3(a, pl, pl + d, pl + 2 * d, cmp);
        pm = __bl2_qsort_med3(a, pm - d, pm, pm + d, cmp);
        pn = __bl2_qsort_med3(a, pn - 2 * d, pn - d, pn, cmp);
      }
      pm = __bl2_qsort_med3(a, pl, pm, pn, cmp);
    }
    __bl2_qsort_swap(a, start, pm);
    let pa = start + 1;
    let pb = start + 1;
    let pc = start + n - 1;
    let pd = start + n - 1;
    let swap_cnt = false;
    for (;;) {
      let r = 0;
      while (pb <= pc && (r = cmp(a[pb], a[start])) <= 0) {
        if (r === 0) {
          swap_cnt = true;
          __bl2_qsort_swap(a, pa, pb);
          pa++;
        }
        pb++;
      }
      while (pb <= pc && (r = cmp(a[pc], a[start])) >= 0) {
        if (r === 0) {
          swap_cnt = true;
          __bl2_qsort_swap(a, pc, pd);
          pd--;
        }
        pc--;
      }
      if (pb > pc) {
        break;
      }
      __bl2_qsort_swap(a, pb, pc);
      swap_cnt = true;
      pb++;
      pc--;
    }
    if (!swap_cnt) {
      __bl2_qsort_insertion(a, start, n, cmp);
      return;
    }
    const pn = start + n;
    let r = Math.min(pa - start, pb - pa);
    __bl2_qsort_vecswap(a, start, pb - r, r);
    r = Math.min(pd - pc, pn - pd - 1);
    __bl2_qsort_vecswap(a, pb, pn - r, r);
    r = pb - pa;
    if (r > 1) {
      __bl2_qsort_range(a, start, r, cmp);
    }
    r = pd - pc;
    if (r > 1) {
      start = pn - r;
      n = r;
      continue;
    }
    return;
  }
}

function __bl2_qsort(a, cmp) {
  __bl2_qsort_range(a, 0, a.length, cmp);
}

/* --- image.import_as_mesh_planes and image.convert_to_mesh_plane (image_as_planes.py) --- */

/* bpy.path.abspath for an already joined path ("//" against the open file). */
function __bl2_abspath(path) {
  return __bl_bpy_().path.abspath(path);
}

/* bpy_extras.image_utils.load_image, headless: the image already open at that path, or a new one. */
function __bl2_load_image(filename, directory, force_reload) {
  const joined = directory === null || directory === "" ? filename : directory + "/" + filename;
  const full = __bl2_abspath(joined);
  if (!force_reload) {
    for (const image of __bl_bpy_().data.images) {
      if (image.filepath === full) {
        return image;
      }
    }
  }
  return __bl_bpy_().data.images.load(full, { check_existing: false });
}

/* load_images: one ImageSpec per file, with its size read before any sequence source change. */
function __bl2_load_images(files, directory, force_reload) {
  const specs = [];
  for (const element of files) {
    const filename = element && typeof element === "object" ? element.name : String(element);
    if (typeof filename !== "string" || filename === "") {
      continue;
    }
    const image = __bl2_load_image(filename, directory, force_reload);
    specs.push({
      image: image,
      size: [image.size[0], image.size[1]],
      frame_start: 1,
      frame_offset: 0,
      frame_duration: 1,
    });
  }
  return specs;
}

/* world_to_camera_view (bpy_extras.object_utils), for the camera size mode. */
function __bl2_world_to_camera_view(scene, obj, coord) {
  const co_local = obj.matrix_world.normalized().inverted().matmul(Vector(coord));
  const z = -co_local[2];
  const camera = obj.data;
  let frame = camera.view_frame({ scene: scene }).slice(0, 3);
  if (camera.type !== "ORTHO") {
    if (z === 0.0) {
      return Vector([0.5, 0.5, 0.0]);
    }
    frame = frame.map((v) => v.div(v[2] / z).neg());
  }
  const min_x = frame[2][0];
  const max_x = frame[1][0];
  const min_y = frame[1][1];
  const max_y = frame[0][1];
  return Vector([(co_local[0] - min_x) / (max_x - min_x), (co_local[1] - min_y) / (max_y - min_y), z]);
}

/* compute_camera_size: the camera frame at the centre, fit or fill. */
function __bl2_compute_camera_size(C, center, fill_mode, aspect) {
  const scene = C.scene;
  const camera = scene.camera;
  const view_frame = camera.data.view_frame({ scene: scene });
  const maxes = [0, 1, 2].map((i) => Math.max.apply(null, view_frame.map((v) => v[i])));
  const mins = [0, 1, 2].map((i) => Math.min.apply(null, view_frame.map((v) => v[i])));
  let frame_size = Vector([maxes[0] - mins[0], maxes[1] - mins[1], maxes[2] - mins[2]]);
  const camera_aspect = frame_size[0] / frame_size[1];
  if (camera.type === "ORTHO") {
    frame_size = Vector([frame_size[0], frame_size[1], 0.0]);
  } else {
    const distance = __bl2_world_to_camera_view(scene, camera, center)[2];
    frame_size = Vector([distance * frame_size[0], distance * frame_size[1], 0.0]).div(-view_frame[0][2]);
  }
  let match_axis = 0;
  let match_aspect = aspect;
  if ((fill_mode === "FILL" && aspect > camera_aspect)
    || (fill_mode === "FIT" && aspect < camera_aspect)) {
    match_axis = 1;
    match_aspect = 1.0 / aspect;
  }
  frame_size[1 - match_axis] = frame_size[match_axis] / match_aspect;
  return [frame_size[0], frame_size[1]];
}

/* center_in_camera: shift the plane's location onto the camera's local axis. */
function __bl2_center_in_camera(camera, ob, axis) {
  const matrix = camera.matrix_world;
  const col3 = matrix.col[3];
  const location = ob.location;
  const delta = Vector([col3[0] - location[0], col3[1] - location[1], col3[2] - location[2]]);
  const col0 = matrix.col[0];
  const col1 = matrix.col[1];
  const camera_x_mag = (delta[0] * col0[0] + delta[1] * col0[1] + delta[2] * col0[2]) * axis[0];
  const camera_y_mag = (delta[0] * col1[0] + delta[1] * col1[1] + delta[2] * col1[2]) * axis[1];
  ob.location = [
    location[0] + col0[0] * camera_x_mag + col1[0] * camera_y_mag,
    location[1] + col0[1] * camera_x_mag + col1[1] * camera_y_mag,
    location[2] + col0[2] * camera_x_mag + col1[2] * camera_y_mag,
  ];
}

/* get_ref_object_space_coord: the image empty's corners, in its own space. */
function __bl2_ref_object_space_coord(ob) {
  const size = ob.empty_display_size;
  const offset = ob.empty_image_offset;
  const img = ob.data;
  const res_x = img.size[0];
  const res_y = img.size[1];
  const scaling = 1.0 / Math.max(res_x, res_y);
  const corners = [[0.0, 0.0], [res_x, 0.0], [0.0, res_y], [res_x, res_y]];
  return corners.map((co) => [
    (co[0] + offset[0] * res_x) * size * scaling,
    (co[1] + offset[1] * res_y) * size * scaling,
    0.0,
  ]);
}

const __BL2_AXIS_VECTORS = {
  "+X": [1.0, 0.0, 0.0], "+Y": [0.0, 1.0, 0.0], "+Z": [0.0, 0.0, 1.0],
  "-X": [-1.0, 0.0, 0.0], "-Y": [0.0, -1.0, 0.0], "-Z": [0.0, 0.0, -1.0],
};

/* offset_planes: stack the planes along a local axis, by their own sizes. */
function __bl2_offset_planes(planes, gap, axis) {
  let prior = planes[0];
  const offset = Vector([0.0, 0.0, 0.0]);
  for (let i = 1; i < planes.length; i++) {
    const current = planes[i];
    const a = prior.dimensions;
    const b = current.dimensions;
    const dot = (a[0] + b[0]) * axis[0] + (a[1] + b[1]) * axis[1] + (a[2] + b[2]) * axis[2];
    const local_offset = Math.abs(dot) / 2.0 + gap;
    offset[0] += local_offset * axis[0];
    offset[1] += local_offset * axis[1];
    offset[2] += local_offset * axis[2];
    current.location = current.matrix_world.matmul(offset).toArray();
    prior = current;
  }
}

/* compute_plane_size: the plane's x and y for the size mode. */
function __bl2_compute_plane_size(C, p, img_spec) {
  let px = img_spec.size[0];
  let py = img_spec.size[1];
  if (px === 0 || py === 0) {
    px = 1;
    py = 1;
  }
  let x;
  let y;
  if (p.size_mode === "ABSOLUTE") {
    y = p.height;
    x = (px / py) * y;
  } else if (p.size_mode === "CAMERA") {
    const size = __bl2_compute_camera_size(C, C.scene.cursor.location, p.fill_mode, px / py);
    x = size[0];
    y = size[1];
  } else if (p.size_mode === "DPI") {
    const fact = (1 / p.factor / C.scene.unit_settings.scale_length) * 0.0254;
    x = px * fact;
    y = py * fact;
  } else {
    const fact = 1 / p.factor;
    x = px * fact;
    y = py * fact;
  }
  return [x, y];
}

/* align_plane: face the axis, the camera's dominant axis, or track the camera. */
function __bl2_align_plane(C, p, plane) {
  let axis;
  let camera = null;
  if (p.align_axis === "CAM" || p.align_axis === "CAM_AX") {
    camera = C.scene.camera;
    if (camera !== null && camera !== undefined) {
      const m = camera.matrix_world;
      const z = [m.col[2][0], m.col[2][1], m.col[2][2]];
      axis = [z[0] - m.col[3][0], z[1] - m.col[3][1], z[2] - m.col[3][2]];
      const mag = Math.max(Math.abs(axis[0]), Math.abs(axis[1]), Math.abs(axis[2]));
      axis = axis.map((n) => (Math.abs(n) === mag ? n / mag : 0.0));
    } else {
      axis = [0.0, 0.0, 1.0];
      p.align_axis = "+Z";
    }
  } else {
    axis = __BL2_AXIS_VECTORS[p.align_axis];
  }
  if (axis[2] === 0.0) {
    plane.rotation_euler[0] = Math.PI / 2;
    if (axis[1] > 0) {
      plane.rotation_euler[2] = Math.PI;
    } else if (axis[1] < 0) {
      plane.rotation_euler[2] = 0.0;
    } else if (axis[0] > 0) {
      plane.rotation_euler[2] = Math.PI / 2;
    } else if (axis[0] < 0) {
      plane.rotation_euler[2] = -Math.PI / 2;
    }
  } else if (axis[2] < 0) {
    plane.rotation_euler[1] = Math.PI;
  }
  if (p.align_axis === "CAM") {
    const constraint = plane.constraints.new("COPY_ROTATION");
    constraint.target = camera;
    constraint.use_x = true;
    constraint.use_y = true;
    constraint.use_z = true;
    if (!p.align_track) {
      __bl_bpy_().ops.object.visual_transform_apply({});
      plane.constraints.clear();
    }
  }
  if (p.align_axis === "CAM_AX" && p.align_track) {
    const constraint = plane.constraints.new("LOCKED_TRACK");
    constraint.target = camera;
    constraint.track_axis = "TRACK_Z";
    constraint.lock_axis = "LOCK_Y";
  }
}

/* apply_image_options: alpha and the relative path. */
function __bl2_apply_image_options(p, image) {
  if (!p.use_transparency) {
    image.alpha_mode = "NONE";
  }
  if (p.relative) {
    try {
      image.filepath = __bl_bpy_().path.relpath(image.filepath);
    } catch (error) {
      /* A path that cannot be relative stays absolute, as stock's ValueError. */
    }
  }
}

/* create_image_plane: a one-unit plane sized to the image, then aligned. */
function __bl2_create_image_plane(C, D, p, name, img_spec, material) {
  const size = __bl2_compute_plane_size(C, p, img_spec);
  __bl_bpy_().ops.mesh.primitive_plane_add({});
  const plane = C.active_object;
  if (plane.mode !== "OBJECT") {
    __bl_bpy_().ops.object.mode_set({ mode: "OBJECT", toggle: false });
  }
  plane.dimensions = [size[0], size[1], 0.0];
  plane.data.name = name;
  plane.name = name;
  __bl_bpy_().ops.object.transform_apply({ location: false, rotation: false, scale: true });

  if (p.size_mode === "CAMERA") {
    const offset_axis = __BL2_AXIS_VECTORS[p.offset_axis];
    const translate_axis = [offset_axis[0] ? 0 : 1, offset_axis[1] ? 0 : 1];
    __bl2_center_in_camera(C.scene.camera, plane, translate_axis);
  }
  __bl2_align_plane(C, p, plane);
  plane.data.materials.append(material);
  return plane;
}

__bl_register("image.import_as_mesh_planes", {
  poll: function (C) {
    return true;
  },
  exec: function (C, D, p) {
    if (D.is_saved !== true) {
      /* An unsaved file cannot hold relative paths. */
      p.relative = false;
    }
    const images = __bl2_load_images(p.files || [], p.directory, p.force_reload);
    if (images.length === 0) {
      /* Stock warns: Please select at least one image. */
      return ["CANCELLED"];
    }
    const planes = [];
    for (const img_spec of images) {
      const name = __bl_bpy_().path.display_name_from_filepath(img_spec.image.filepath);
      __bl2_apply_image_options(p, img_spec.image);
      const material = __bl2_create_cycles_material(D, p, img_spec, name);
      planes.push(__bl2_create_image_plane(C, D, p, name, img_spec, material));
    }
    C.view_layer.update();

    if (p.offset) {
      const offset_axis = __BL2_AXIS_VECTORS[p.offset_axis];
      __bl2_offset_planes(planes, p.offset_amount, offset_axis);
      if (p.size_mode === "CAMERA" && offset_axis[2]) {
        for (const plane of planes) {
          const size = __bl2_compute_camera_size(
            C,
            plane.location,
            p.fill_mode,
            plane.dimensions[0] / plane.dimensions[1],
          );
          plane.dimensions = [size[0], size[1], 0.0];
        }
      }
    }
    for (const plane of planes) {
      plane.select_set(true);
    }
    return ["FINISHED"];
  },
});

__bl_register("image.convert_to_mesh_plane", {
  poll: function (C) {
    const ob = C.object;
    return !!ob && ob.select_get() && __bl2_is_object_empty_image(ob);
  },
  exec: function (C, D, p) {
    const selected_objects = __bl_selected(C);
    let converted = 0;
    for (const ob of selected_objects) {
      if (!__bl2_is_object_empty_image(ob)) {
        continue;
      }
      const img = ob.data;
      const img_user = ob.image_user;
      const ob_name = ob.name;
      let name;
      if (p.name_from === "IMAGE") {
        name = __bl_bpy_().path.display_name(img.name, { title_case: false });
      } else {
        name = ob.name;
      }

      const corners = __bl2_ref_object_space_coord(ob);
      const mesh = D.meshes.new(name);
      mesh.from_pydata(corners, [], [[0, 1, 3, 2]]);
      const plane = D.objects.new(name, mesh);
      mesh.uv_layers.new({ name: "UVMap" });

      const users_collection = ob.users_collection;
      for (const collection of users_collection) {
        collection.objects.link(plane);
      }

      plane.parent = ob.parent;
      plane.matrix_local = ob.matrix_local;
      plane.matrix_parent_inverse = ob.matrix_parent_inverse;

      const img_spec = {
        image: img,
        size: [img.size[0], img.size[1]],
        frame_start: img_user.frame_start,
        frame_offset: img_user.frame_offset,
        frame_duration: img_user.frame_duration,
      };
      const material = __bl2_create_cycles_material(D, p, img_spec, name);
      plane.data.materials.append(material);

      if (p.delete_ref) {
        for (const collection of users_collection) {
          collection.objects.unlink(ob);
        }
        mesh.name = ob_name;
        plane.name = ob_name;
      }
      plane.select_set(true);
      converted += 1;
    }
    if (converted === 0) {
      /* Stock reports: No images converted. */
      return ["CANCELLED"];
    }
    return ["FINISHED"];
  },
});

/* _is_object_empty_image: an empty showing an image. */
function __bl2_is_object_empty_image(ob) {
  return ob.type === "EMPTY" && ob.empty_display_type === "IMAGE"
    && ob.data !== null && ob.data !== undefined;
}
