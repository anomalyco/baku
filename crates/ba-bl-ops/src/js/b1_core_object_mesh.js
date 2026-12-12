/*
 * Batch 1: the 23 headless-useful operators of startup/bl_operators/{add_mesh_torus,
 * object, object_align, object_randomize_transform, mesh, render, world, file}.py,
 * ported one-to-one onto the RNA runtime. Comments name the stock function each block follows.
 */

/* --- mesh.primitive_torus_add (add_mesh_torus.py) ------------------------------------- */

function __bl_torus_verts(major_rad, minor_rad, major_seg, minor_seg) {
  const pi_2 = Math.PI * 2.0;
  const verts = [];
  const faces = [];
  let i1 = 0;
  const tot_verts = major_seg * minor_seg;
  for (let major_index = 0; major_index < major_seg; major_index++) {
    const matrix = Matrix.Rotation((major_index / major_seg) * pi_2, 3, "Z");
    for (let minor_index = 0; minor_index < minor_seg; minor_index++) {
      const angle = (pi_2 * minor_index) / minor_seg;
      const vec = matrix.matmul(Vector([
        major_rad + Math.cos(angle) * minor_rad,
        0.0,
        Math.sin(angle) * minor_rad,
      ]));
      verts.push(vec[0], vec[1], vec[2]);
      let i2;
      let i3;
      let i4;
      if (minor_index + 1 === minor_seg) {
        i2 = major_index * minor_seg;
        i3 = i1 + minor_seg;
        i4 = i2 + minor_seg;
      } else {
        i2 = i1 + 1;
        i3 = i1 + minor_seg;
        i4 = i3 + 1;
      }
      if (i2 >= tot_verts) {
        i2 -= tot_verts;
      }
      if (i3 >= tot_verts) {
        i3 -= tot_verts;
      }
      if (i4 >= tot_verts) {
        i4 -= tot_verts;
      }
      faces.push(i1, i3, i4, i2);
      i1 += 1;
    }
  }
  return { verts: verts, faces: faces };
}

/* add_uvs: one UV per loop, wrapping every major/minor step under 1.0. */
function __bl_torus_add_uvs(mesh, minor_seg, major_seg) {
  mesh.uv_layers.new();
  const uv_data = mesh.uv_layers.active.data;
  const polygons = mesh.polygons;
  const u_step = 1.0 / major_seg;
  const v_step = 1.0 / minor_seg;
  const u_init = 0.5 + (0.5 % u_step);
  const v_init = 0.5 + (0.5 % v_step);
  const u_wrap = 1.0 - u_step / 2.0;
  const v_wrap = 1.0 - v_step / 2.0;
  let vertex_index = 0;
  let u_prev = u_init;
  let u_next = u_prev + u_step;
  for (let major_index = 0; major_index < major_seg; major_index++) {
    let v_prev = v_init;
    let v_next = v_prev + v_step;
    for (let minor_index = 0; minor_index < minor_seg; minor_index++) {
      const loops = polygons[vertex_index].loop_indices;
      uv_data[loops[0]].uv = [u_prev, v_prev];
      uv_data[loops[1]].uv = [u_next, v_prev];
      uv_data[loops[3]].uv = [u_prev, v_next];
      uv_data[loops[2]].uv = [u_next, v_next];
      if (v_next > v_wrap) {
        v_prev = v_next - 1.0;
      } else {
        v_prev = v_next;
      }
      v_next = v_prev + v_step;
      vertex_index += 1;
    }
    if (u_next > u_wrap) {
      u_prev = u_next - 1.0;
    } else {
      u_prev = u_next;
    }
    u_next = u_prev + u_step;
  }
}

__bl_register("mesh.primitive_torus_add", {
  poll: function (C) {
    return C.scene.library === null;
  },
  exec: function (C, D, p, given) {
    let major_radius = p.major_radius;
    let minor_radius = p.minor_radius;
    if (p.mode === "EXT_INT") {
      const extra_helper = (p.abso_major_rad - p.abso_minor_rad) * 0.5;
      major_radius = p.abso_minor_rad + extra_helper;
      minor_radius = extra_helper;
    }
    const torus = __bl_torus_verts(major_radius, minor_radius, p.major_segments, p.minor_segments);
    const mesh = D.meshes.new("Torus");
    const nbr_loops = torus.faces.length;
    const nbr_polys = nbr_loops / 4;
    mesh.vertices.add(torus.verts.length / 3);
    mesh.loops.add(nbr_loops);
    mesh.polygons.add(nbr_polys);
    mesh.vertices.foreach_set("co", new Float32Array(torus.verts));
    const loop_start = new Int32Array(nbr_polys);
    for (let i = 0; i < nbr_polys; i++) {
      loop_start[i] = i * 4;
    }
    mesh.polygons.foreach_set("loop_start", loop_start);
    mesh.loops.foreach_set("vertex_index", new Int32Array(torus.faces));
    mesh.shade_flat();
    if (p.generate_uvs) {
      __bl_torus_add_uvs(mesh, p.minor_segments, p.major_segments);
    }
    mesh.update();
    __bl_object_data_add(C, D, mesh, p, given);
    return ["FINISHED"];
  },
});

/* --- object.select_pattern (object.py:19) --------------------------------------------- */

__bl_register("object.select_pattern", {
  poll: function (C) {
    const obj = C.object;
    return !obj || obj.mode === "OBJECT" || obj.type === "ARMATURE";
  },
  exec: function (C, D, p) {
    let is_ebone = false;
    let is_pbone = false;
    let items;
    const obj = C.object;
    if (obj && obj.mode === "POSE") {
      items = obj.pose.bones;
      if (!p.extend) {
        for (const bone of items) {
          bone.select = false;
        }
      }
      is_pbone = true;
    } else if (obj && obj.type === "ARMATURE" && obj.mode === "EDIT") {
      items = obj.data.edit_bones;
      if (!p.extend) {
        for (const bone of items) {
          bone.select = false;
          bone.select_head = false;
          bone.select_tail = false;
        }
      }
      is_ebone = true;
    } else {
      items = __bl_visible(C);
      if (!p.extend) {
        __bl_deselect_all(C);
      }
    }
    for (const item of items) {
      if (!__bl_fnmatch(item.name, p.pattern, p.case_sensitive)) {
        continue;
      }
      if (is_ebone) {
        item.select = true;
        item.select_head = true;
        item.select_tail = true;
        if (item.use_connect) {
          const item_parent = item.parent;
          if (item_parent !== null) {
            item_parent.select_tail = true;
          }
        }
      } else if (is_pbone) {
        item.select = true;
      } else {
        item.select_set(true);
      }
    }
    return ["FINISHED"];
  },
});

/* --- object.select_camera (object.py:112) --------------------------------------------- */

__bl_register("object.select_camera", {
  exec: function (C, D, p) {
    const scene = C.scene;
    const view_layer = C.view_layer;
    const camera = scene.camera;
    if (camera === null) {
      return ["CANCELLED"];
    }
    if (scene.objects.get(camera.name) === null) {
      return ["CANCELLED"];
    }
    if (!p.extend) {
      __bl_deselect_all(C);
    }
    view_layer.objects.active = camera;
    camera.select_set(true);
    return ["FINISHED"];
  },
});

/* --- object.select_hierarchy (object.py:148) ------------------------------------------ */

__bl_register("object.select_hierarchy", {
  poll: function (C) {
    return !!C.object;
  },
  exec: function (C, D, p) {
    const view_layer = C.view_layer;
    const select_new = [];
    let act_new = null;
    const selected_objects = __bl_selected(C).slice();
    const obj_act = C.object;
    if (!selected_objects.some(function (ob) { return __bl_same(ob, obj_act); })) {
      selected_objects.push(obj_act);
    }
    if (p.direction === "PARENT") {
      for (const obj of selected_objects) {
        const parent = obj.parent;
        if (parent && parent.visible_get()) {
          if (__bl_same(obj_act, obj)) {
            act_new = parent;
          }
          select_new.push(parent);
        }
      }
    } else {
      for (const obj of selected_objects) {
        for (const child of obj.children) {
          if (child.visible_get()) {
            select_new.push(child);
          }
        }
      }
      if (select_new.length > 0) {
        select_new.sort(function (a, b) { return a.name < b.name ? -1 : a.name > b.name ? 1 : 0; });
        act_new = select_new[0];
      }
    }
    if (select_new.length > 0) {
      if (!p.extend) {
        __bl_deselect_all(C);
      }
      for (const obj of select_new) {
        obj.select_set(true);
      }
      view_layer.objects.active = act_new;
      return ["FINISHED"];
    }
    return ["CANCELLED"];
  },
});

/* --- object.subdivision_set (object.py:217) ------------------------------------------- */

__bl_register("object.subdivision_set", {
  exec: function (C, D, p) {
    let level = p.level;
    const relative = p.relative;
    const ensure_modifier = p.ensure_modifier;
    const active_object = C.active_object;
    const paint_modes = ["SCULPT", "VERTEX_PAINT", "WEIGHT_PAINT", "TEXTURE_PAINT"];
    let objs;
    if (active_object && paint_modes.indexOf(active_object.mode) >= 0) {
      objs = [active_object];
    } else {
      objs = __bl_selected_editable(C);
    }
    if (objs.length === 0) {
      return ["CANCELLED"];
    }
    if (relative && level === 0) {
      return ["CANCELLED"];
    }
    if (!ensure_modifier) {
      let any_object_has_relevant_modifier = false;
      for (const obj of objs) {
        if (obj.mode === "SCULPT") {
          for (const mod of obj.modifiers) {
            if (mod.type === "MULTIRES") {
              any_object_has_relevant_modifier = true;
              break;
            }
          }
        } else if (obj.mode === "OBJECT") {
          for (const mod of obj.modifiers) {
            if (mod.type === "SUBSURF") {
              any_object_has_relevant_modifier = true;
              break;
            }
          }
        }
        if (any_object_has_relevant_modifier) {
          break;
        }
      }
      if (!any_object_has_relevant_modifier) {
        return ["CANCELLED"];
      }
    }
    if (!relative && level < 0) {
      level = 0;
    }
    for (const obj of objs) {
      let handled = false;
      for (const mod of obj.modifiers) {
        if (mod.type === "MULTIRES") {
          if (!relative) {
            if (level > mod.total_levels) {
              const sub = level - mod.total_levels;
              for (let i = 0; i < sub; i++) {
                __bl_bpy_().ops.object.multires_subdivide({ modifier: "Multires" });
              }
            }
            if (obj.mode === "SCULPT") {
              if (mod.sculpt_levels !== level) {
                mod.sculpt_levels = level;
              }
            } else if (obj.mode === "OBJECT") {
              if (mod.levels !== level) {
                mod.levels = level;
              }
            }
          } else if (obj.mode === "SCULPT") {
            if (mod.sculpt_levels + level <= mod.total_levels) {
              mod.sculpt_levels = mod.sculpt_levels + level;
            }
          } else if (obj.mode === "OBJECT") {
            if (mod.levels + level <= mod.total_levels) {
              mod.levels = mod.levels + level;
            }
          }
          handled = true;
          break;
        }
        if (mod.type === "SUBSURF") {
          if (relative) {
            mod.levels = mod.levels + level;
          } else if (mod.levels !== level) {
            mod.levels = level;
          }
          handled = true;
          break;
        }
      }
      if (handled) {
        continue;
      }
      if (ensure_modifier) {
        try {
          if (obj.mode === "SCULPT") {
            obj.modifiers.new("Multires", "MULTIRES");
            if (level > 0) {
              for (let i = 0; i < level; i++) {
                __bl_bpy_().ops.object.multires_subdivide({ modifier: "Multires" });
              }
            }
          } else {
            const mod = obj.modifiers.new("Subdivision", "SUBSURF");
            mod.levels = level;
          }
        } catch (error) {
          /* Stock reports "Modifiers cannot be added to object: <name>" and moves on. */
        }
      }
    }
    return ["FINISHED"];
  },
});

/* --- object.shape_key_transfer (object.py:340) ---------------------------------------- */

function __bl_co_array(verts) {
  const out = [];
  for (const vert of verts) {
    out.push(Vector(vert.co.toArray()));
  }
  return out;
}

function __bl_normal_array(verts) {
  const out = [];
  for (const vert of verts) {
    out.push(Vector(vert.normal.toArray()));
  }
  return out;
}

__bl_register("object.shape_key_transfer", {
  poll: function (C) {
    const obj = C.active_object;
    return !!obj && obj.type === "MESH" && obj.mode !== "EDIT";
  },
  exec: function (C, D, p) {
    const ob_act = C.active_object;
    let objects = __bl_selected_editable(C).filter(function (ob) { return !__bl_same(ob, ob_act); });
    if (objects.length !== 1) {
      return ["CANCELLED"];
    }
    const source = objects[0];
    if (source.type !== "MESH" || ob_act.type !== "MESH") {
      return ["CANCELLED"];
    }
    if (source.active_shape_key === null) {
      return ["CANCELLED"];
    }
    return __bl_shape_key_transfer(source, ob_act, p.mode, p.use_clamp);
  },
});

function __bl_shape_key_transfer(ob_act, ob_target, mode, use_clamp) {
  const ob_add_shape = function (ob, name) {
    const me = ob.data;
    let key = ob.shape_key_add({ from_mix: false });
    if (me.shape_keys.key_blocks.length === 1) {
      key.name = "Basis";
      key = ob.shape_key_add({ from_mix: false });
    }
    key.value = 0.0;
    key.name = name;
    ob.active_shape_key_index = me.shape_keys.key_blocks.length - 1;
    ob.show_only_shape_key = true;
  };
  if (use_clamp && mode === "OFFSET") {
    use_clamp = false;
  }
  const me = ob_act.data;
  const orig_key_name = ob_act.active_shape_key.name;
  const orig_shape_coords = __bl_co_array(ob_act.active_shape_key.data);
  const orig_normals = __bl_normal_array(me.vertices);
  const orig_coords = __bl_co_array(me.shape_keys.key_blocks[0].data);
  const me_other = ob_target.data;
  if (me_other.vertices.length !== me.vertices.length) {
    return ["FINISHED"];
  }
  const target_normals = __bl_normal_array(me_other.vertices);
  const target_coords = me_other.shape_keys
    ? __bl_co_array(me_other.shape_keys.key_blocks[0].data)
    : __bl_co_array(me_other.vertices);
  ob_add_shape(ob_target, orig_key_name);
  const target_shape_coords = [];
  for (const vert of ob_target.active_shape_key.data) {
    target_shape_coords.push(vert.co);
  }
  const median_coords = [];
  for (let i = 0; i < me.vertices.length; i++) {
    median_coords.push([]);
  }
  if (mode === "OFFSET") {
    for (let i = 0; i < median_coords.length; i++) {
      median_coords[i].push(target_coords[i].add(orig_shape_coords[i].sub(orig_coords[i])));
    }
  } else if (mode === "RELATIVE_FACE") {
    for (const poly of me.polygons) {
      const idxs = poly.vertices.toArray();
      let v_before = idxs[idxs.length - 2];
      let v = idxs[idxs.length - 1];
      for (const v_after of idxs) {
        const pt = __bl_barycentric_transform(
          orig_shape_coords[v].toArray(),
          orig_coords[v_before].toArray(),
          orig_coords[v].toArray(),
          orig_coords[v_after].toArray(),
          target_coords[v_before].toArray(),
          target_coords[v].toArray(),
          target_coords[v_after].toArray(),
        );
        median_coords[v].push(pt);
        v_before = v;
        v = v_after;
      }
    }
  } else if (mode === "RELATIVE_EDGE") {
    for (const ed of me.edges) {
      const pair = ed.vertices.toArray();
      const i1 = pair[0];
      const i2 = pair[1];
      const v1 = orig_coords[i1];
      const v2 = orig_coords[i2];
      const edge_length = v1.sub(v2).length;
      const n1loc = v1.add(orig_normals[i1].mul(edge_length));
      const n2loc = v2.add(orig_normals[i2].mul(edge_length));
      const v1_to = target_coords[i1];
      const v2_to = target_coords[i2];
      const edlen_to = v1_to.sub(v2_to).length;
      const n1loc_to = v1_to.add(target_normals[i1].mul(edlen_to));
      const n2loc_to = v2_to.add(target_normals[i2].mul(edlen_to));
      median_coords[i1].push(__bl_barycentric_transform(
        orig_shape_coords[i1].toArray(),
        v2.toArray(), v1.toArray(), n1loc.toArray(),
        v2_to.toArray(), v1_to.toArray(), n1loc_to.toArray(),
      ));
      median_coords[i2].push(__bl_barycentric_transform(
        orig_shape_coords[i2].toArray(),
        v1.toArray(), v2.toArray(), n2loc.toArray(),
        v1_to.toArray(), v2_to.toArray(), n2loc_to.toArray(),
      ));
    }
  }
  for (let i = 0; i < median_coords.length; i++) {
    const vert_cos = median_coords[i];
    if (vert_cos.length === 0) {
      continue;
    }
    let sum = Vector([0.0, 0.0, 0.0]);
    for (const co of vert_cos) {
      sum = sum.add(co);
    }
    let co = sum.div(vert_cos.length);
    if (use_clamp) {
      const len_from = orig_shape_coords[i].sub(orig_coords[i]).length;
      let ofs = co.sub(target_coords[i]);
      ofs = ofs.length === 0.0 ? Vector([0.0, 0.0, 0.0]) : ofs.normalized().mul(len_from);
      co = target_coords[i].add(ofs);
    }
    const target = target_shape_coords[i];
    target[0] = co[0];
    target[1] = co[1];
    target[2] = co[2];
  }
  return ["FINISHED"];
}

/* --- object.join_uvs (object.py:538) -------------------------------------------------- */

__bl_register("object.join_uvs", {
  poll: function (C) {
    const obj = C.active_object;
    return !!obj && obj.type === "MESH";
  },
  exec: function (C, D, p) {
    const obj = C.active_object;
    const mesh = obj.data;
    const is_editmode = obj.mode === "EDIT";
    if (is_editmode) {
      __bl_bpy_().ops.object.mode_set({ mode: "OBJECT", toggle: false });
    }
    if (mesh.uv_layers.length === 0) {
      /* Stock warns: Object, Mesh has no UVs. */
    } else {
      const nbr_loops = mesh.loops.length;
      const uv_array = new Float32Array(nbr_loops * 2);
      mesh.uv_layers.active.data.foreach_get("uv", uv_array);
      const objects = __bl_selected_editable(C);
      for (const obj_other of objects) {
        if (obj_other.type === "MESH") {
          obj_other.data.tag = 0;
        }
      }
      for (const obj_other of objects) {
        if (!(!__bl_same(obj_other, obj) && obj_other.type === "MESH")) {
          continue;
        }
        const mesh_other = obj_other.data;
        if (__bl_same(mesh_other, mesh)) {
          continue;
        }
        if (mesh_other.tag) {
          continue;
        }
        mesh_other.tag = 1;
        if (mesh_other.loops.length !== nbr_loops) {
          /* Stock warns about the loop count. */
        } else {
          let uv_other = mesh_other.uv_layers.active;
          if (!uv_other) {
            mesh_other.uv_layers.new();
            uv_other = mesh_other.uv_layers.active;
          }
          if (uv_other) {
            uv_other.data.foreach_set("uv", uv_array);
            mesh_other.update();
          }
        }
      }
    }
    if (is_editmode) {
      __bl_bpy_().ops.object.mode_set({ mode: "EDIT", toggle: false });
    }
    return ["FINISHED"];
  },
});

/* --- object.make_dupli_face (object.py:628) ------------------------------------------- */

__bl_register("object.make_dupli_face", {
  exec: function (C, D) {
    const SCALE_FAC = 0.01;
    const offset = 0.5 * SCALE_FAC;
    const base_tri = [
      Vector([-offset, -offset, 0.0]),
      Vector([offset, -offset, 0.0]),
      Vector([offset, offset, 0.0]),
      Vector([-offset, offset, 0.0]),
    ];
    const matrix_to_quad = function (matrix) {
      const trans = matrix.to_translation();
      const rot = matrix.to_3x3();
      const out = [];
      for (const corner of base_tri) {
        out.push(rot.matmul(corner).add(trans));
      }
      return out;
    };
    const linked = new Map();
    const order = [];
    for (const obj of __bl_selected(C)) {
      let key = null;
      let kind = null;
      let data = null;
      if (obj.type === "MESH") {
        key = "M:" + obj.data.name;
        kind = "MESH";
        data = obj.data;
      } else if (obj.type === "EMPTY" && obj.instance_type === "COLLECTION" && obj.instance_collection) {
        key = "C:" + obj.instance_collection.name;
        kind = "COLLECTION";
        data = obj.instance_collection;
      }
      if (key === null) {
        continue;
      }
      if (!linked.has(key)) {
        linked.set(key, { kind: kind, data: data, objects: [] });
        order.push(key);
      }
      linked.get(key).objects.push(obj);
    }
    for (const key of order) {
      const group = linked.get(key);
      const data = group.data;
      const objects = group.objects;
      const face_verts = [];
      for (const obj of objects) {
        for (const v of matrix_to_quad(obj.matrix_world)) {
          face_verts.push(v[0], v[1], v[2]);
        }
      }
      const nbr_verts = face_verts.length / 3;
      const nbr_faces = nbr_verts / 4;
      const faces = [];
      for (let i = 0; i < nbr_verts; i++) {
        faces.push(i);
      }
      const mesh = D.meshes.new(data.name + "_dupli");
      mesh.vertices.add(nbr_verts);
      mesh.loops.add(nbr_faces * 4);
      mesh.polygons.add(nbr_faces);
      mesh.vertices.foreach_set("co", new Float32Array(face_verts));
      mesh.loops.foreach_set("vertex_index", new Int32Array(faces));
      const loop_start = new Int32Array(nbr_faces);
      for (let i = 0; i < nbr_faces; i++) {
        loop_start[i] = i * 4;
      }
      mesh.polygons.foreach_set("loop_start", loop_start);
      mesh.update();
      const ob_new = D.objects.new(mesh.name, mesh);
      C.collection.objects.link(ob_new);
      let ob_inst;
      if (group.kind === "COLLECTION") {
        ob_inst = D.objects.new(data.name, null);
        ob_inst.instance_type = "COLLECTION";
        ob_inst.instance_collection = data;
      } else {
        ob_inst = D.objects.new(data.name, data);
      }
      C.collection.objects.link(ob_inst);
      ob_new.instance_type = "FACES";
      ob_inst.parent = ob_new;
      ob_new.use_instance_faces_scale = true;
      ob_new.instance_faces_scale = 1.0 / SCALE_FAC;
      ob_inst.select_set(true);
      ob_new.select_set(true);
      for (const obj of objects) {
        for (const collection of obj.users_collection) {
          collection.objects.unlink(obj);
        }
      }
    }
    return ["FINISHED"];
  },
});

/* --- object.isolate_type_render / object.hide_render_clear_all (object.py:711,737) ----- */

__bl_register("object.isolate_type_render", {
  poll: function (C) {
    return C.object !== null;
  },
  exec: function (C) {
    const act_type = C.object.type;
    for (const obj of __bl_visible(C)) {
      if (obj.select_get()) {
        obj.hide_render = false;
      } else if (obj.type === act_type) {
        obj.hide_render = true;
      }
    }
    return ["FINISHED"];
  },
});

__bl_register("object.hide_render_clear_all", {
  exec: function (C) {
    for (const obj of C.scene.objects) {
      obj.hide_render = false;
    }
    return ["FINISHED"];
  },
});

/* --- object.transforms_to_deltas (object.py:749) -------------------------------------- */

__bl_register("object.transforms_to_deltas", {
  poll: function (C) {
    return C.scene.is_editable;
  },
  exec: function (C, D, p) {
    const objects = __bl_selected_editable(C);
    if (objects.length === 0) {
      return ["CANCELLED"];
    }
    for (const obj of objects) {
      if (p.mode === "ALL" || p.mode === "LOC") {
        const delta = obj.delta_location;
        const loc = obj.location;
        obj.delta_location = [delta[0] + loc[0], delta[1] + loc[1], delta[2] + loc[2]];
        if (p.reset_values) {
          obj.location = [0.0, 0.0, 0.0];
        }
      }
      if (p.mode === "ALL" || p.mode === "ROT") {
        if (obj.rotation_mode === "QUATERNION") {
          const delta = Quaternion(obj.delta_rotation_quaternion.toArray());
          obj.delta_rotation_quaternion = obj.rotation_quaternion;
          const rotated = delta.matmul(Quaternion(obj.delta_rotation_quaternion.toArray()));
          obj.delta_rotation_quaternion = rotated.toArray();
          if (p.reset_values) {
            obj.rotation_quaternion = [1.0, 0.0, 0.0, 0.0];
          }
        } else if (obj.rotation_mode === "AXIS_ANGLE") {
          /* Unsupported, as stock. */
        } else if (obj.rotation_mode !== "AXIS_ANGLE") {
          const delta = Euler(obj.delta_rotation_euler.toArray());
          obj.delta_rotation_euler = obj.rotation_euler;
          obj.delta_rotation_euler.rotate(delta);
          if (p.reset_values) {
            obj.rotation_euler = [0.0, 0.0, 0.0];
          }
        }
      }
      if (p.mode === "ALL" || p.mode === "SCALE") {
        const delta = obj.delta_scale;
        const scale = obj.scale;
        obj.delta_scale = [delta[0] * scale[0], delta[1] * scale[1], delta[2] * scale[2]];
        if (p.reset_values) {
          obj.scale = [1.0, 1.0, 1.0];
        }
      }
    }
    return ["FINISHED"];
  },
});

/* --- object.anim_transforms_to_deltas (object.py:829) --------------------------------- */

function __bl_channelbag(adt) {
  const action = adt.action;
  const slot = adt.action_slot;
  if (!action || !slot) {
    return null;
  }
  for (const layer of action.layers) {
    for (const strip of layer.strips) {
      const channelbag = strip.channelbag(slot);
      if (channelbag) {
        return channelbag;
      }
    }
  }
  return null;
}

const __BL_STANDARD_TO_DELTA = {
  location: "delta_location",
  rotation_euler: "delta_rotation_euler",
  rotation_quaternion: "delta_rotation_quaternion",
  scale: "delta_scale",
};

const __BL_TRANSFORM_DEFAULTS = {
  location: [0.0, 0.0, 0.0],
  rotation_euler: [0.0, 0.0, 0.0],
  rotation_quaternion: [1.0, 0.0, 0.0, 0.0],
  scale: [1.0, 1.0, 1.0],
};

__bl_register("object.anim_transforms_to_deltas", {
  poll: function (C) {
    return C.scene.is_editable;
  },
  exec: function (C) {
    const objects = __bl_selected_editable(C);
    if (objects.length === 0) {
      return ["CANCELLED"];
    }
    const delta_paths = Object.keys(__BL_STANDARD_TO_DELTA).map(function (key) {
      return __BL_STANDARD_TO_DELTA[key];
    });
    for (const obj of objects) {
      const adt = obj.animation_data;
      if (!adt || !adt.action) {
        continue;
      }
      const channelbag = __bl_channelbag(adt);
      if (!channelbag) {
        continue;
      }
      const existing = {};
      for (const fcu of channelbag.fcurves) {
        const path = fcu.data_path;
        let dpath;
        if (__BL_STANDARD_TO_DELTA[path] !== undefined) {
          dpath = __BL_STANDARD_TO_DELTA[path];
        } else if (delta_paths.indexOf(path) >= 0) {
          dpath = path;
        } else {
          continue;
        }
        if (existing[dpath] !== undefined) {
          if (existing[dpath].indexOf(fcu.array_index) >= 0) {
            return ["CANCELLED"];
          }
          existing[dpath].push(fcu.array_index);
        } else {
          existing[dpath] = [fcu.array_index];
        }
      }
      for (const fcu of channelbag.fcurves) {
        const standard_path = fcu.data_path;
        const delta_path = __BL_STANDARD_TO_DELTA[standard_path];
        if (delta_path === undefined) {
          continue;
        }
        const array_index = fcu.array_index;
        fcu.data_path = delta_path;
        const default_array = __BL_TRANSFORM_DEFAULTS[standard_path];
        const property_array = obj[standard_path];
        property_array[array_index] = default_array[array_index];
      }
    }
    C.scene.frame_set(C.scene.frame_current);
    return ["FINISHED"];
  },
});

/* --- object.assign_property_defaults (object.py:976) ---------------------------------- */

function __bl_assign_defaults(obj) {
  if (!obj) {
    return;
  }
  for (const entry of obj.items()) {
    try {
      obj.id_properties_ui(entry[0]).update({ default: entry[1] });
    } catch (error) {
      /* Stock skips a property that does not support UI data. */
    }
  }
}

__bl_register("object.assign_property_defaults", {
  poll: function (C) {
    const obj = C.active_object;
    return !!obj && obj.is_editable && (obj.mode === "POSE" || obj.mode === "OBJECT");
  },
  exec: function (C, D, p) {
    const obj = C.active_object;
    __bl_assign_defaults(obj);
    if (p.process_bones && obj.pose) {
      for (const pbone of obj.pose.bones) {
        __bl_assign_defaults(pbone);
      }
    }
    if (p.process_data && obj.data && obj.data.is_editable) {
      __bl_assign_defaults(obj.data);
      if (p.process_bones && obj.data.__type === "Armature") {
        for (const bone of obj.data.bones) {
          __bl_assign_defaults(bone);
        }
      }
    }
    return ["FINISHED"];
  },
});

/* --- object.instance_offset_* (object.py:930,945,958) --------------------------------- */

__bl_register("object.instance_offset_from_cursor", {
  exec: function (C) {
    C.collection.instance_offset = C.scene.cursor.location;
    return ["FINISHED"];
  },
});

__bl_register("object.instance_offset_to_cursor", {
  exec: function (C) {
    C.scene.cursor.location = C.collection.instance_offset;
    return ["FINISHED"];
  },
});

__bl_register("object.instance_offset_from_object", {
  poll: function (C) {
    return C.active_object !== null;
  },
  exec: function (C) {
    /* bpy.ops flushes the depsgraph before the operator runs; script.run does not, so the
       evaluated location would still be the object's creation transform. */
    C.view_layer.update();
    const ob_eval = C.active_object.evaluated_get(C.view_layer.depsgraph);
    const world_loc = ob_eval.matrix_world.to_translation();
    C.collection.instance_offset = world_loc.toArray();
    return ["FINISHED"];
  },
});

/* --- render.swap_dimensions (render.py:8) --------------------------------------------- */

__bl_register("render.swap_dimensions", {
  exec: function (C) {
    const rd = C.scene.render;
    const x = rd.resolution_x;
    rd.resolution_x = rd.resolution_y;
    rd.resolution_y = x;
    return ["FINISHED"];
  },
});

/* --- world.convert_volume_to_mesh (world.py:9) ---------------------------------------- */

const __BL_ICO_VERT = [
  [0.0, 0.0, -200.0],
  [144.72, -105.144, -89.443],
  [-55.277, -170.128, -89.443],
  [-178.885, 0.0, -89.443],
  [-55.277, 170.128, -89.443],
  [144.72, 105.144, -89.443],
  [55.277, -170.128, 89.443],
  [-144.72, -105.144, 89.443],
  [-144.72, 105.144, 89.443],
  [55.277, 170.128, 89.443],
  [178.885, 0.0, 89.443],
  [0.0, 0.0, 200.0],
];

const __BL_ICO_FACE = [
  [0, 1, 2], [1, 0, 5], [0, 2, 3], [0, 3, 4], [0, 4, 5], [1, 5, 10], [2, 1, 6],
  [3, 2, 7], [4, 3, 8], [5, 4, 9], [1, 10, 6], [2, 6, 7], [3, 7, 8], [4, 8, 9],
  [5, 9, 10], [6, 10, 11], [7, 6, 11], [8, 7, 11], [9, 8, 11], [10, 9, 11],
];


/* bmesh.ops.create_icosphere(subdivisions=0, radius=1e5): bmo_create_icosphere_exec. */
function __bl_icosphere_mesh(mesh, radius) {
  const rad_div = radius / 200.0;
  const verts = [];
  for (const corner of __BL_ICO_VERT) {
    verts.push(corner[0] * rad_div, corner[1] * rad_div, corner[2] * rad_div);
  }
  const face_indices = [];
  for (const face of __BL_ICO_FACE) {
    face_indices.push(face[0], face[1], face[2]);
  }
  mesh.vertices.add(12);
  mesh.loops.add(60);
  mesh.polygons.add(20);
  mesh.vertices.foreach_set("co", new Float32Array(verts));
  const loop_start = new Int32Array(20);
  for (let i = 0; i < 20; i++) {
    loop_start[i] = i * 3;
  }
  mesh.polygons.foreach_set("loop_start", loop_start);
  mesh.loops.foreach_set("vertex_index", new Int32Array(face_indices));
  mesh.update();
  /* bm.to_mesh leaves no active polygon, no UV layer and no selection attributes; the mesh
     built here would carry the latter, so drop them before the operator's own cleanup. */
  mesh.polygons.active = -1;
  for (const name of [".select_vert", ".select_edge", ".select_poly"]) {
    const attribute = mesh.attributes.get(name);
    if (attribute) {
      mesh.attributes.remove(attribute);
    }
  }
}

const __BL_NODE_PROPS = ["name", "label", "location", "width", "height", "mute", "hide", "show_options", "show_preview", "show_texture", "use_custom_color", "color", "width_hidden"];
const __BL_SOCKET_PROPS = ["default_value", "enabled", "hide_value", "show_expanded", "is_unavailable"];

function __bl_copy_node_props(dst, src, names) {
  for (const name of names) {
    try {
      const value = src[name];
      if (value === undefined) {
        continue;
      }
      dst[name] = value;
    } catch (error) {
      /* A read-only or type-incompatible property, as stock's is_readonly check skips. */
    }
  }
}

/* The shim retires an RNA pointer once a call may have moved its owner, so every step re-fetches
   the source node, destination node and socket by name or index, as bpy code may not need to. */
function __bl_node_position(tree, name) {
  let at = 0;
  for (const node of tree.nodes) {
    if (node.name === name) {
      return at;
    }
    at++;
  }
  return -1;
}

function __bl_socket_position(sockets, name) {
  let at = 0;
  for (const socket of sockets) {
    if (socket.name === name) {
      return at;
    }
    at++;
  }
  return -1;
}

function __bl_sync_node_input(tree, dst_index, socket_index, src_tree, src_name) {
  let dst_node = tree.nodes[dst_index];
  let src_node = src_tree.nodes.get(src_name);
  __bl_copy_node_props(dst_node.inputs[socket_index], src_node.inputs[socket_index], __BL_SOCKET_PROPS);
  src_node = src_tree.nodes.get(src_name);
  const pending = [];
  for (const link of src_node.inputs[socket_index].links) {
    pending.push([link.from_node.name, link.from_socket.name]);
  }
  for (const pair of pending) {
    const dst_linked = __bl_sync_node(tree, src_tree, pair[0]);
    src_node = src_tree.nodes.get(src_name);
    const from_index = src_node.outputs.find(pair[1]);
    dst_node = tree.nodes[dst_index];
    tree.links.new(tree.nodes[dst_linked].outputs[from_index], dst_node.inputs[socket_index]);
  }
}

function __bl_sync_node(tree, src_tree, src_name) {
  if (tree.nodes.get(src_name)) {
    return __bl_node_position(tree, src_name);
  }
  let src_node = src_tree.nodes.get(src_name);
  tree.nodes.new(src_node.bl_idname);
  const index = tree.nodes.length - 1;
  src_node = src_tree.nodes.get(src_name);
  __bl_copy_node_props(tree.nodes[index], src_node, __BL_NODE_PROPS);
  src_node = src_tree.nodes.get(src_name);
  const inputs = src_node.inputs.length;
  for (let i = 0; i < inputs; i++) {
    __bl_sync_node_input(tree, index, i, src_tree, src_name);
  }
  return index;
}

__bl_register("world.convert_volume_to_mesh", {
  poll: function (C) {
    const world = C.world || C.scene.world;
    if (!world || !world.node_tree) {
      return false;
    }
    const node = world.node_tree.get_output_node("EEVEE");
    if (!node) {
      return false;
    }
    const volume = node.inputs.get("Volume");
    return !!(volume && volume.links.length > 0);
  },
  exec: function (C, D) {
    const world = C.world || C.scene.world;
    const view_layer = C.view_layer;
    const name = world.name + "_volume";
    const collection = D.collections.new(name);
    view_layer.layer_collection.collection.children.link(collection);
    const mesh = D.meshes.new(name);
    const object = D.objects.new(name, mesh);
    object.display.show_shadows = false;
    __bl_icosphere_mesh(mesh, 1e5);
    for (;;) {
      let target = null;
      for (const attribute of mesh.attributes) {
        if (!attribute.is_internal && !attribute.is_required) {
          target = attribute;
          break;
        }
      }
      if (target === null) {
        break;
      }
      mesh.attributes.remove(target);
    }
    const material = D.materials.new(name);
    mesh.materials.append(material);
    const volume_tree = material.node_tree;
    volume_tree.nodes.clear();
    volume_tree.nodes.new("ShaderNodeOutputMaterial");
    const world_tree = world.node_tree;
    let volume_output = volume_tree.get_output_node("EEVEE");
    const volume_output_name = volume_output.name;
    /* get_output_node() is an RNA call, which retires pointers fetched before it: read the source
       first, then re-fetch the destination by name and write it. */
    const source_output = world_tree.get_output_node("EEVEE");
    const world_output_name = source_output.name;
    const source_values = {};
    for (const name of __BL_NODE_PROPS) {
      try {
        source_values[name] = source_output[name];
      } catch (error) {
        /* A property this build does not expose. */
      }
    }
    volume_output = volume_tree.nodes.get(volume_output_name);
    for (const name of __BL_NODE_PROPS) {
      try {
        if (source_values[name] !== undefined) {
          volume_output[name] = source_values[name];
        }
      } catch (error) {
        /* Read-only or type-incompatible, as stock skips. */
      }
    }
    let volume_input = __bl_socket_position(volume_tree.get_output_node("EEVEE").inputs, "Volume");
    __bl_sync_node_input(volume_tree, __bl_node_position(volume_tree, volume_tree.get_output_node("EEVEE").name), volume_input, world_tree, world_output_name);
    volume_output = volume_tree.get_output_node("EEVEE");
    if (volume_output.target === "EEVEE") {
      const all_output = volume_tree.nodes.new("ShaderNodeOutputMaterial");
      const transparent = volume_tree.nodes.new("ShaderNodeBsdfTransparent");
      volume_tree.links.new(transparent.outputs[0], all_output.inputs[0]);
    }
    for (;;) {
      const source = world_tree.get_output_node("EEVEE");
      volume_input = __bl_socket_position(source.inputs, "Volume");
      const links = source.inputs[volume_input].links;
      if (links.length === 0) {
        break;
      }
      world_tree.links.remove(links[0]);
    }
    collection.objects.link(object);
    object.select_set(true);
    view_layer.objects.active = object;
    world.use_eevee_finite_volume = false;
    return ["FINISHED"];
  },
});

/* --- wm.blend_strings_utf8_validate (file.py:247) ------------------------------------- */

/* Whether the string is valid UTF-8: no unpaired surrogate. RNA gives JavaScript strings, so a
   value that came from the library is already decoded; this only catches a lone surrogate. */
function __bl_string_is_utf8_valid(text) {
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff) {
      if (i + 1 >= text.length) {
        return false;
      }
      const next = text.charCodeAt(i + 1);
      if (next < 0xdc00 || next > 0xdfff) {
        return false;
      }
      i++;
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      return false;
    }
  }
  return true;
}

function __bl_type_info(handle) {
  return JSON.parse(__rna.type(handle % 65536));
}

function __bl_validate_strings(item, visited, state, depth) {
  if (item === null || item === undefined) {
    return;
  }
  /* The RNA shim crashes reading the internal structs past this depth (asset references and
     their like); the strings of the file live well within it. */
  if (depth > 2) {
    return;
  }
  const handle = item.__h;
  if (handle === undefined || visited.has(handle)) {
    return;
  }
  visited.add(handle);
  const info = __bl_type_info(handle);
  /* Only data-blocks carry a library, and only they can be overridden from one. */
  let has_library = false;
  for (const prop of info.props) {
    if (prop[0] === "library") {
      has_library = true;
      break;
    }
  }
  if (has_library) {
    let library = null;
    try {
      library = item.library;
    } catch (error) {
      library = null;
    }
    if (library !== null && library !== undefined) {
      return;
    }
  }
  /* All reads of this struct happen before any recursion: an RNA function call retires the
     pointers fetched before it, so a parent must not be read after a child's walk. */
  const children = [];
  for (const prop of info.props) {
    const name = prop[0];
    if (name === "rna_type" || name === "bl_rna" || name === "rna_properties") {
      continue;
    }
    const kind = prop[1];
    try {
      if (kind === "s") {
        const value = item[name];
        if (typeof value === "string" && !__bl_string_is_utf8_valid(value)) {
          state.changed = true;
        }
      } else if (kind === "p") {
        const value = item[name];
        if (value !== null && value !== undefined) {
          children.push(value);
        }
      } else if (kind === "c") {
        const values = item[name];
        if (values !== null && values !== undefined) {
          for (const value of values) {
            children.push(value);
          }
        }
      }
    } catch (error) {
      /* A property this struct does not expose in this context; stock's path_resolve would raise
         too, so skip it as the library path does. */
    }
  }
  for (const child of children) {
    __bl_validate_strings(child, visited, state, depth + 1);
  }
}

__bl_register("wm.blend_strings_utf8_validate", {
  exec: function (C, D) {
    const visited = new Set();
    const state = { changed: false };
    /* The data-block collections; screens, workspaces and window managers are the window
       manager's UI state, not file strings, and their RNA getters need a live window. */
    const collections = ["actions", "armatures", "brushes", "cache_files", "cameras", "collections", "curves", "fonts", "grease_pencils", "hair_curves", "images", "lattices", "lightprobes", "lights", "linestyles", "masks", "materials", "meshes", "metaballs", "movieclips", "node_groups", "objects", "paint_curves", "palettes", "particle_settings", "pointclouds", "scenes", "sounds", "speakers", "texts", "textures", "volumes", "worlds"];
    for (const name of collections) {
      if (D[name] === undefined || D[name] === null) {
        continue;
      }
      const values = D[name];
      if (values === null || values === undefined) {
        continue;
      }
      for (const value of values) {
        __bl_validate_strings(value, visited, state, 0);
      }
    }
    return ["FINISHED"];
  },
});

/* --- object.align (object_align.py) ---------------------------------------------------- */

function __bl_worldspace_bounds_from_object_bounds(bb_world) {
  let left = bb_world[7][0];
  let right = left;
  let front = bb_world[7][1];
  let back = front;
  let down = bb_world[7][2];
  let up = down;
  for (let i = 0; i < 7; i++) {
    const val = bb_world[i][0];
    if (val < left) { left = val; }
    if (val > right) { right = val; }
    const val_y = bb_world[i][1];
    if (val_y < front) { front = val_y; }
    if (val_y > back) { back = val_y; }
    const val_z = bb_world[i][2];
    if (val_z < down) { down = val_z; }
    if (val_z > up) { up = val_z; }
  }
  return [Vector([left, front, up]), Vector([right, back, down])];
}

function __bl_worldspace_bounds_from_object_data(depsgraph, obj) {
  const matrix_world = obj.matrix_world;
  const ob_eval = obj.evaluated_get(depsgraph);
  const me = ob_eval.to_mesh();
  const verts = me.vertices;
  const last = verts.length ? verts[verts.length - 1].co : Vector([0.0, 0.0, 0.0]);
  const val = matrix_world.matmul(Vector(last.toArray ? last.toArray() : last));
  let left = val[0];
  let right = left;
  let front = val[1];
  let back = front;
  let down = val[2];
  let up = down;
  for (const v of verts) {
    const vco = matrix_world.matmul(Vector(v.co.toArray()));
    if (vco[0] < left) { left = vco[0]; }
    if (vco[0] > right) { right = vco[0]; }
    if (vco[1] < front) { front = vco[1]; }
    if (vco[1] > back) { back = vco[1]; }
    if (vco[2] < down) { down = vco[2]; }
    if (vco[2] > up) { up = vco[2]; }
  }
  ob_eval.to_mesh_clear();
  return [Vector([left, front, up]), Vector([right, back, down])];
}

function __bl_align_objects(C, align_x, align_y, align_z, align_mode, relative_to, bb_quality) {
  const depsgraph = typeof C.evaluated_depsgraph_get === "function" ? C.evaluated_depsgraph_get() : C.view_layer.depsgraph;
  const scene = C.scene;
  const cursor = scene.cursor.location;
  C.view_layer.update();
  const Left_Front_Up_SEL = [0.0, 0.0, 0.0];
  const Right_Back_Down_SEL = [0.0, 0.0, 0.0];
  let flag_first = true;
  const objects = [];
  for (const obj of __bl_selected(C)) {
    const matrix_world = obj.matrix_world;
    const bb_world = [];
    for (const v of obj.bound_box) {
      bb_world.push(matrix_world.matmul(Vector(v)));
    }
    objects.push([obj, bb_world]);
  }
  if (objects.length === 0) {
    return false;
  }
  let center_active_x = 0.0;
  let center_active_y = 0.0;
  let center_active_z = 0.0;
  let size_active_x = 0.0;
  let size_active_y = 0.0;
  let size_active_z = 0.0;
  for (const entry of objects) {
    const obj = entry[0];
    const bb_world = entry[1];
    const GBB = bb_quality && obj.type === "MESH"
      ? __bl_worldspace_bounds_from_object_data(depsgraph, obj)
      : __bl_worldspace_bounds_from_object_bounds(bb_world);
    const Left_Front_Up = GBB[0];
    const Right_Back_Down = GBB[1];
    if (__bl_same(obj, C.active_object)) {
      center_active_x = (Left_Front_Up[0] + Right_Back_Down[0]) / 2.0;
      center_active_y = (Left_Front_Up[1] + Right_Back_Down[1]) / 2.0;
      center_active_z = (Left_Front_Up[2] + Right_Back_Down[2]) / 2.0;
      size_active_x = (Right_Back_Down[0] - Left_Front_Up[0]) / 2.0;
      size_active_y = (Right_Back_Down[1] - Left_Front_Up[1]) / 2.0;
      size_active_z = (Left_Front_Up[2] - Right_Back_Down[2]) / 2.0;
    }
    if (flag_first) {
      flag_first = false;
      Left_Front_Up_SEL[0] = Left_Front_Up[0];
      Left_Front_Up_SEL[1] = Left_Front_Up[1];
      Left_Front_Up_SEL[2] = Left_Front_Up[2];
      Right_Back_Down_SEL[0] = Right_Back_Down[0];
      Right_Back_Down_SEL[1] = Right_Back_Down[1];
      Right_Back_Down_SEL[2] = Right_Back_Down[2];
    } else {
      if (Left_Front_Up[0] < Left_Front_Up_SEL[0]) { Left_Front_Up_SEL[0] = Left_Front_Up[0]; }
      if (Left_Front_Up[1] < Left_Front_Up_SEL[1]) { Left_Front_Up_SEL[1] = Left_Front_Up[1]; }
      if (Left_Front_Up[2] > Left_Front_Up_SEL[2]) { Left_Front_Up_SEL[2] = Left_Front_Up[2]; }
      if (Right_Back_Down[0] > Right_Back_Down_SEL[0]) { Right_Back_Down_SEL[0] = Right_Back_Down[0]; }
      if (Right_Back_Down[1] > Right_Back_Down_SEL[1]) { Right_Back_Down_SEL[1] = Right_Back_Down[1]; }
      if (Right_Back_Down[2] < Right_Back_Down_SEL[2]) { Right_Back_Down_SEL[2] = Right_Back_Down[2]; }
    }
  }
  const center_sel_x = (Left_Front_Up_SEL[0] + Right_Back_Down_SEL[0]) / 2.0;
  const center_sel_y = (Left_Front_Up_SEL[1] + Right_Back_Down_SEL[1]) / 2.0;
  const center_sel_z = (Left_Front_Up_SEL[2] + Right_Back_Down_SEL[2]) / 2.0;
  for (const entry of objects) {
    const obj = entry[0];
    const matrix_world = obj.matrix_world;
    const bb_world = [];
    for (const v of obj.bound_box) {
      bb_world.push(matrix_world.matmul(Vector(v)));
    }
    const GBB = bb_quality && obj.type === "MESH"
      ? __bl_worldspace_bounds_from_object_data(depsgraph, obj)
      : __bl_worldspace_bounds_from_object_bounds(bb_world);
    const Left_Front_Up = GBB[0];
    const Right_Back_Down = GBB[1];
    const center_x = (Left_Front_Up[0] + Right_Back_Down[0]) / 2.0;
    const center_y = (Left_Front_Up[1] + Right_Back_Down[1]) / 2.0;
    const center_z = (Left_Front_Up[2] + Right_Back_Down[2]) / 2.0;
    const positive_x = Right_Back_Down[0];
    const positive_y = Right_Back_Down[1];
    const positive_z = Left_Front_Up[2];
    const negative_x = Left_Front_Up[0];
    const negative_y = Left_Front_Up[1];
    const negative_z = Right_Back_Down[2];
    const obj_loc = [obj.location[0], obj.location[1], obj.location[2]];
    if (align_x) {
      let obj_x;
      if (relative_to === "OPT_4") {
        if (align_mode === "OPT_1") { obj_x = obj_loc[0] - negative_x - size_active_x; }
        else if (align_mode === "OPT_3") { obj_x = obj_loc[0] - positive_x + size_active_x; }
      } else {
        if (align_mode === "OPT_1") { obj_x = obj_loc[0] - negative_x; }
        else if (align_mode === "OPT_3") { obj_x = obj_loc[0] - positive_x; }
      }
      if (align_mode === "OPT_2") { obj_x = obj_loc[0] - center_x; }
      let loc_x;
      if (relative_to === "OPT_1") { loc_x = obj_x; }
      else if (relative_to === "OPT_2") { loc_x = obj_x + cursor[0]; }
      else if (relative_to === "OPT_3") { loc_x = obj_x + center_sel_x; }
      else if (relative_to === "OPT_4") { loc_x = obj_x + center_active_x; }
      obj.location[0] = loc_x;
    }
    if (align_y) {
      let obj_y;
      if (relative_to === "OPT_4") {
        if (align_mode === "OPT_1") { obj_y = obj_loc[1] - negative_y - size_active_y; }
        else if (align_mode === "OPT_3") { obj_y = obj_loc[1] - positive_y + size_active_y; }
      } else {
        if (align_mode === "OPT_1") { obj_y = obj_loc[1] - negative_y; }
        else if (align_mode === "OPT_3") { obj_y = obj_loc[1] - positive_y; }
      }
      if (align_mode === "OPT_2") { obj_y = obj_loc[1] - center_y; }
      let loc_y;
      if (relative_to === "OPT_1") { loc_y = obj_y; }
      else if (relative_to === "OPT_2") { loc_y = obj_y + cursor[1]; }
      else if (relative_to === "OPT_3") { loc_y = obj_y + center_sel_y; }
      else if (relative_to === "OPT_4") { loc_y = obj_y + center_active_y; }
      obj.location[1] = loc_y;
    }
    if (align_z) {
      let obj_z;
      if (relative_to === "OPT_4") {
        if (align_mode === "OPT_1") { obj_z = obj_loc[2] - negative_z - size_active_z; }
        else if (align_mode === "OPT_3") { obj_z = obj_loc[2] - positive_z + size_active_z; }
      } else {
        if (align_mode === "OPT_1") { obj_z = obj_loc[2] - negative_z; }
        else if (align_mode === "OPT_3") { obj_z = obj_loc[2] - positive_z; }
      }
      if (align_mode === "OPT_2") { obj_z = obj_loc[2] - center_z; }
      let loc_z;
      if (relative_to === "OPT_1") { loc_z = obj_z; }
      else if (relative_to === "OPT_2") { loc_z = obj_z + cursor[2]; }
      else if (relative_to === "OPT_3") { loc_z = obj_z + center_sel_z; }
      else if (relative_to === "OPT_4") { loc_z = obj_z + center_active_z; }
      obj.location[2] = loc_z;
    }
  }
  return true;
}

__bl_register("object.align", {
  poll: function (C) {
    return C.mode === "OBJECT";
  },
  exec: function (C, D, p) {
    const axis = p.align_axis;
    const done = __bl_align_objects(C, axis.indexOf("X") >= 0, axis.indexOf("Y") >= 0, axis.indexOf("Z") >= 0, p.align_mode, p.relative_to, p.bb_quality);
    return done ? ["FINISHED"] : ["CANCELLED"];
  },
});

/* --- object.randomize_transform (object_randomize_transform.py) ----------------------- */

__bl_register("object.randomize_transform", {
  poll: function (C) {
    return C.mode === "OBJECT";
  },
  exec: function (C, D, p) {
    const random = __bl_random(p.random_seed);
    const delta = p.use_delta;
    const rand_vec = function (range) {
      return Vector([
        random.uniform(-range[0], range[0]),
        random.uniform(-range[1], range[1]),
        random.uniform(-range[2], range[2]),
      ]);
    };
    for (const obj of __bl_selected(C)) {
      if (p.use_loc) {
        const vec = rand_vec(p.loc);
        const base = delta ? obj.delta_location : obj.location;
        const value = [base[0] + vec[0], base[1] + vec[1], base[2] + vec[2]];
        if (delta) { obj.delta_location = value; } else { obj.location = value; }
      } else {
        random.uniform(0.0, 0.0);
        random.uniform(0.0, 0.0);
        random.uniform(0.0, 0.0);
      }
      if (p.use_rot) {
        const vec = rand_vec(p.rot);
        const rotation_mode = obj.rotation_mode;
        if (rotation_mode === "QUATERNION" || rotation_mode === "AXIS_ANGLE") {
          obj.rotation_mode = "XYZ";
        }
        if (delta) {
          obj.delta_rotation_euler[0] = obj.delta_rotation_euler[0] + vec[0];
          obj.delta_rotation_euler[1] = obj.delta_rotation_euler[1] + vec[1];
          obj.delta_rotation_euler[2] = obj.delta_rotation_euler[2] + vec[2];
        } else {
          obj.rotation_euler[0] = obj.rotation_euler[0] + vec[0];
          obj.rotation_euler[1] = obj.rotation_euler[1] + vec[1];
          obj.rotation_euler[2] = obj.rotation_euler[2] + vec[2];
        }
        obj.rotation_mode = rotation_mode;
      } else {
        random.uniform(0.0, 0.0);
        random.uniform(0.0, 0.0);
        random.uniform(0.0, 0.0);
      }
      if (p.use_scale) {
        const org = delta ? obj.delta_scale : obj.scale;
        const sca_x = random.uniform(-p.scale[0] + 2.0, p.scale[0]);
        const sca_y = random.uniform(-p.scale[1] + 2.0, p.scale[1]);
        const sca_z = random.uniform(-p.scale[2] + 2.0, p.scale[2]);
        let aX;
        let aY;
        let aZ;
        if (p.scale_even) {
          aX = sca_x * org[0];
          aY = sca_x * org[1];
          aZ = sca_x * org[2];
        } else {
          aX = sca_x * org[0];
          aY = sca_y * org[1];
          aZ = sca_z * org[2];
        }
        if (delta) { obj.delta_scale = [aX, aY, aZ]; } else { obj.scale = [aX, aY, aZ]; }
      } else {
        random.uniform(0.0, 0.0);
        random.uniform(0.0, 0.0);
        random.uniform(0.0, 0.0);
      }
    }
    return ["FINISHED"];
  },
});

/* --- mesh.select_next_item / mesh.select_prev_item (mesh.py:8,33) --------------------- */

/* bmesh's select_history is the one piece of state RNA does not expose; a program seeds
   globalThis.__ba_select_history = { "MeshName": [{kind: "FACE", index: 0}, ...] } and the
   operators keep it up to date, so the ported find_adjacent algorithm is exercised exactly. */
function __bl_select_history(C) {
  if (globalThis.__ba_select_history === undefined) {
    globalThis.__ba_select_history = {};
  }
  const mesh = C.active_object.data;
  if (globalThis.__ba_select_history[mesh.name] === undefined) {
    globalThis.__ba_select_history[mesh.name] = [];
  }
  return globalThis.__ba_select_history[mesh.name];
}

/* The mesh as bmesh's find_adjacent helpers see it. Elements hold indices only: the JS values
   the VM passes around stay acyclic. */
function __bl_topology(mesh) {
  const topo = { verts: [], edges: [], faces: [] };
  for (let i = 0; i < mesh.vertices.length; i++) {
    topo.verts.push({ kind: "VERT", index: i, link_edge_indices: [], face_indices: [] });
  }
  const by_pair = new Map();
  for (let i = 0; i < mesh.edges.length; i++) {
    const pair = mesh.edges[i].vertices.toArray();
    topo.edges.push({ kind: "EDGE", index: i, verts: [pair[0], pair[1]], face_indices: [], loops: [], is_wire: true });
    by_pair.set(pair[0] < pair[1] ? pair[0] + ":" + pair[1] : pair[1] + ":" + pair[0], i);
    topo.verts[pair[0]].link_edge_indices.push(i);
    topo.verts[pair[1]].link_edge_indices.push(i);
  }
  for (let i = 0; i < mesh.polygons.length; i++) {
    const indices = mesh.polygons[i].vertices.toArray();
    const face = { kind: "FACE", index: i, vert_indices: indices, edge_indices: [], loops: [] };
    for (let corner = 0; corner < indices.length; corner++) {
      const a = indices[corner];
      const b = indices[(corner + 1) % indices.length];
      const key = a < b ? a + ":" + b : b + ":" + a;
      const edge_index = by_pair.get(key);
      face.edge_indices.push(edge_index);
      face.loops.push({ vert: a, edge: edge_index });
      const edge = topo.edges[edge_index];
      edge.loops.push({ face: i, at: corner });
      edge.face_indices.push(i);
      edge.is_wire = false;
    }
    for (const vert of indices) {
      if (topo.verts[vert].face_indices.indexOf(i) < 0) {
        topo.verts[vert].face_indices.push(i);
      }
    }
    topo.faces.push(face);
  }
  return topo;
}

function __bl_elem_verts(ele, topo) {
  if (ele.kind === "FACE") {
    return ele.vert_indices.map(function (index) { return topo.verts[index]; });
  }
  if (ele.kind === "EDGE") {
    return ele.verts.map(function (index) { return topo.verts[index]; });
  }
  return [ele];
}

function __bl_elem_edges(ele, topo) {
  if (ele.kind === "FACE") {
    return ele.edge_indices.map(function (index) { return topo.edges[index]; });
  }
  if (ele.kind === "EDGE") {
    return [ele];
  }
  return ele.link_edge_indices.map(function (index) { return topo.edges[index]; });
}

function __bl_other_edges_over_face(e, topo) {
  const out = [];
  for (const loop of e.loops) {
    const face = topo.faces[loop.face];
    const count = face.loops.length;
    out.push(topo.edges[face.loops[(loop.at + 1) % count].edge]);
    out.push(topo.edges[face.loops[(loop.at + count - 1) % count].edge]);
  }
  return out;
}

/* Stock's own quirk: the wire test is on e, the source edge, not the neighbour. */
function __bl_other_edges_over_edge(e, topo) {
  const out = [];
  for (const vert of e.verts) {
    for (const index of topo.verts[vert].link_edge_indices) {
      const other = topo.edges[index];
      if (other !== e && !e.is_wire) {
        out.push(other);
      }
    }
  }
  return out;
}

function __bl_elems_depth_search(ele_init, depths, over, results_init, topo) {
  const depth_max = Math.max.apply(null, depths);
  const depth_min = Math.min.apply(null, depths);
  const sorted_depths = depths.slice().sort(function (a, b) { return a - b; });
  let stack_old = __bl_elem_edges(ele_init, topo);
  let stack_new = [];
  const visit = new Set();
  for (const ele of stack_old) {
    visit.add(ele);
  }
  const vert_depths = new Map();
  let depth = 0;
  while (stack_old.length > 0 && depth <= depth_max) {
    for (const ele of stack_old) {
      for (const v of __bl_elem_verts(ele, topo)) {
        if (!vert_depths.has(v.index)) {
          vert_depths.set(v.index, depth);
        }
      }
      for (const other of over(ele, topo)) {
        const before = visit.size;
        visit.add(other);
        if (visit.size !== before) {
          stack_new.push(other);
        }
      }
    }
    const swap = stack_old;
    stack_old = stack_new;
    stack_new = swap;
    stack_new.length = 0;
    depth += 1;
  }
  const test_ele = new Set();
  for (const entry of vert_depths) {
    if (entry[1] < depth_min) {
      continue;
    }
    if (ele_init.kind === "FACE") {
      for (const index of topo.verts[entry[0]].face_indices) {
        test_ele.add(topo.faces[index]);
      }
    } else if (ele_init.kind === "EDGE") {
      for (const index of topo.verts[entry[0]].link_edge_indices) {
        const edge = topo.edges[index];
        if (!edge.is_wire) {
          test_ele.add(edge);
        }
      }
    } else {
      test_ele.add(topo.verts[entry[0]]);
    }
  }
  const result = new Set();
  for (const ele of test_ele) {
    const verts_test = __bl_elem_verts(ele, topo);
    if (verts_test.length !== depths.length) {
      continue;
    }
    if (results_init !== null && results_init !== undefined && !results_init.has(ele)) {
      continue;
    }
    if (result.has(ele)) {
      continue;
    }
    const depths_test = [];
    let ok = true;
    for (const v of verts_test) {
      const found = vert_depths.get(v.index);
      if (found !== undefined) {
        depths_test.push(found);
      } else {
        ok = false;
        break;
      }
    }
    if (!ok) {
      continue;
    }
    const sorted_test = depths_test.slice().sort(function (a, b) { return a - b; });
    if (sorted_depths.join(",") === sorted_test.join(",")) {
      result.add(ele);
    }
  }
  return result;
}

function __bl_elems_depth_measure(ele_dst, ele_src, over, topo) {
  let stack_old = __bl_elem_edges(ele_src, topo);
  let stack_new = [];
  const visit = new Set();
  for (const ele of stack_old) {
    visit.add(ele);
  }
  const ele_dst_verts = __bl_elem_verts(ele_dst, topo);
  const all_dst = new Set();
  for (const v of ele_dst_verts) {
    all_dst.add(v.index);
  }
  const vert_depths = new Map();
  let depth = 0;
  while (stack_old.length > 0 && all_dst.size > 0) {
    for (const ele of stack_old) {
      for (const v of __bl_elem_verts(ele, topo)) {
        const prev = all_dst.size;
        all_dst.delete(v.index);
        if (all_dst.size !== prev) {
          vert_depths.set(v.index, depth);
        }
      }
      for (const other of over(ele, topo)) {
        const before = visit.size;
        visit.add(other);
        if (visit.size !== before) {
          stack_new.push(other);
        }
      }
    }
    const swap = stack_old;
    stack_old = stack_new;
    stack_new = swap;
    stack_new.length = 0;
    depth += 1;
  }
  if (all_dst.size === 0) {
    return ele_dst_verts.map(function (v) { return vert_depths.get(v.index); });
  }
  return null;
}

function __bl_find_next(ele_dst, ele_src, topo) {
  const over_edge = function (ele) { return __bl_other_edges_over_edge(ele, topo); };
  const over_face = function (ele) { return __bl_other_edges_over_face(ele, topo); };
  const depth_src_a = __bl_elems_depth_measure(ele_dst, ele_src, over_edge, topo);
  const depth_src_b = __bl_elems_depth_measure(ele_dst, ele_src, over_face, topo);
  if (depth_src_a === null || depth_src_b === null) {
    return [];
  }
  const depth_src = depth_src_a.map(function (a, i) { return [a, depth_src_b[i]]; });
  let candidates = __bl_elems_depth_search(ele_dst, depth_src_a, over_edge, null, topo);
  candidates = __bl_elems_depth_search(ele_dst, depth_src_b, over_face, candidates, topo);
  candidates.delete(ele_src);
  candidates.delete(ele_dst);
  if (candidates.size === 0) {
    return [];
  }
  let diff_best = 0;
  let ele_best = null;
  let ele_best_ls = [];
  for (const ele_test of candidates) {
    const depth_test_a = __bl_elems_depth_measure(ele_dst, ele_test, over_edge, topo);
    const depth_test_b = __bl_elems_depth_measure(ele_dst, ele_test, over_face, topo);
    if (depth_test_a === null || depth_test_b === null) {
      continue;
    }
    let diff_test = 0;
    for (let i = 0; i < depth_src.length; i++) {
      diff_test += Math.pow(Math.abs(depth_src[i][0] - depth_test_a[i]), 2) + Math.pow(Math.abs(depth_src[i][1] - depth_test_b[i]), 2);
    }
    if (diff_test > diff_best) {
      diff_best = diff_test;
      ele_best = ele_test;
      ele_best_ls = [ele_best];
    } else if (diff_test === diff_best) {
      if (ele_best === null) {
        ele_best = ele_test;
      }
      ele_best_ls.push(ele_test);
    }
  }
  if (ele_best_ls.length > 1) {
    const init = ele_best_ls;
    ele_best_ls = [];
    let depth_accum_max = -1;
    for (const ele_test of init) {
      const depth_test_a = __bl_elems_depth_measure(ele_src, ele_test, over_edge, topo);
      const depth_test_b = __bl_elems_depth_measure(ele_src, ele_test, over_face, topo);
      if (depth_test_a === null || depth_test_b === null) {
        continue;
      }
      let accum = 0;
      for (const a of depth_test_a) {
        accum += a;
      }
      for (const b of depth_test_b) {
        accum += b;
      }
      if (accum > depth_accum_max) {
        depth_accum_max = accum;
        ele_best = ele_test;
        ele_best_ls = [ele_best];
      } else if (accum === depth_accum_max) {
        ele_best_ls.push(ele_test);
      }
    }
  }
  return ele_best_ls;
}

function __bl_ele_uuid(ele, topo) {
  let values = [];
  if (ele.kind === "FACE") {
    for (const loop of ele.loops) {
      const edge = topo.edges[loop.edge];
      for (const face_index of edge.face_indices) {
        if (face_index !== ele.index) {
          values.push(topo.faces[face_index].vert_indices.length);
        }
      }
    }
  } else if (ele.kind === "EDGE") {
    for (const loop of ele.loops) {
      values.push(topo.faces[loop.face].vert_indices.length);
    }
  } else {
    for (const face_index of ele.face_indices) {
      values.push(topo.faces[face_index].vert_indices.length);
    }
  }
  return values.slice().sort(function (a, b) { return a - b; });
}

function __bl_ele_uuid_filter(ele_pair, ele_pair_next, topo) {
  const uuid_cmp = __bl_ele_uuid(ele_pair[0], topo);
  let candidates = ele_pair_next.map(function (ele) { return [ele, __bl_ele_uuid(ele, topo)]; });
  const utils = [
    function (seq) { return seq.join(","); },
    function (seq) { return Array.from(new Set(seq)).sort(function (a, b) { return a - b; }).join(","); },
    function (seq) { return Array.from(new Set(seq)).reduce(function (a, b) { return a + b; }, 0); },
    function (seq) { return seq.length; },
  ];
  for (let at = 0; at < utils.length; at++) {
    const fn = utils[at];
    const cmp = fn(uuid_cmp);
    const filtered = candidates.filter(function (entry) { return cmp === fn(entry[1]); });
    if (filtered.length > 1) {
      candidates = filtered;
    } else if (filtered.length === 1) {
      return [filtered[0][0]];
    }
  }
  return [];
}

function __bl_history_element(entry, topo) {
  if (entry.kind === "FACE") {
    return topo.faces[entry.index];
  }
  if (entry.kind === "EDGE") {
    return topo.edges[entry.index];
  }
  return topo.verts[entry.index];
}

function __bl_select_next(C) {
  const mesh = C.active_object.data;
  const topo = __bl_topology(mesh);
  const history = __bl_select_history(C);
  const pair = [null, null];
  let at = 0;
  for (let i = history.length - 1; i >= 0; i--) {
    pair[at] = __bl_history_element(history[i], topo);
    at++;
    if (at === 2) {
      break;
    }
  }
  if (pair[1] === null) {
    return false;
  }
  let next = __bl_find_next(pair[0], pair[1], topo);
  if (next.length > 1) {
    next = __bl_ele_uuid_filter(pair, next, topo);
  }
  if (next.length !== 1) {
    return false;
  }
  const ele = next[0];
  if (ele.kind === "FACE") {
    mesh.polygons.active = ele.index;
  }
  for (let i = history.length - 1; i >= 0; i--) {
    if (history[i].kind === ele.kind && history[i].index === ele.index) {
      history.splice(i, 1);
    }
  }
  history.push({ kind: ele.kind, index: ele.index });
  __bl_mark_selected(mesh, ele, topo);
  mesh.update();
  return true;
}

/* select_flush_mode: the new element and what it contains are selected. */
function __bl_mark_selected(mesh, ele, topo) {
  if (ele.kind === "FACE") {
    mesh.polygons[ele.index].select = true;
    for (const index of ele.vert_indices) {
      mesh.vertices[index].select = true;
    }
    for (const index of ele.edge_indices) {
      mesh.edges[index].select = true;
    }
  } else if (ele.kind === "EDGE") {
    mesh.edges[ele.index].select = true;
    for (const index of ele.verts) {
      mesh.vertices[index].select = true;
    }
  } else {
    mesh.vertices[ele.index].select = true;
  }
}

function __bl_select_prev(C) {
  const mesh = C.active_object.data;
  const history = __bl_select_history(C);
  if (history.length === 0) {
    return false;
  }
  const last = history[history.length - 1];
  if (last.kind === "FACE") {
    mesh.polygons[last.index].select = false;
  } else if (last.kind === "EDGE") {
    mesh.edges[last.index].select = false;
  } else {
    mesh.vertices[last.index].select = false;
  }
  for (let i = history.length - 2; i >= 0; i--) {
    if (history[i].kind === "FACE") {
      mesh.polygons.active = history[i].index;
    }
    break;
  }
  mesh.update();
  return true;
}

__bl_register("mesh.select_next_item", {
  poll: function (C) {
    return C.mode === "EDIT_MESH";
  },
  exec: function (C) {
    __bl_select_next(C);
    return ["FINISHED"];
  },
});

__bl_register("mesh.select_prev_item", {
  poll: function (C) {
    return C.mode === "EDIT_MESH";
  },
  exec: function (C) {
    __bl_select_prev(C);
    return ["FINISHED"];
  },
});
