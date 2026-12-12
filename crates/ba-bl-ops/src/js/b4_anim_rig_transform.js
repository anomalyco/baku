/*
 * Batch 4: NLA bake, action-slot, bone-color/collection, selection-set and global-transform
 * operators of startup/bl_operators/{anim,bone_selection_sets,copy_global_transform}.py and
 * bpy_extras/anim_utils.py, ported one-to-one onto the RNA runtime. Comments name the stock
 * function each block follows.
 */

/* --- shared context helpers ------------------------------------------------------------ */

/* bpy_types.Context conveniences the runtime has not: the active pose bone is the armature's
   active bone, and the selected/visible pose bones are the pose bones of the active armature. */
function __b4_active_pose_bone(C) {
  const ob = C.object;
  if (!ob || ob.type !== "ARMATURE" || ob.mode !== "POSE") {
    return null;
  }
  const active = ob.data.bones.active;
  if (!active) {
    return null;
  }
  return ob.pose.bones.get(active.name);
}

function __b4_active_edit_bone(C) {
  const ob = C.object;
  if (!ob || ob.type !== "ARMATURE" || ob.mode !== "EDIT_ARMATURE") {
    return null;
  }
  const bones = ob.data.edit_bones;
  const active = bones.active;
  if (!active) {
    return null;
  }
  return bones.get(active.name);
}

/* context.active_bone: the armature's active Bone (a pose bone's bone outside edit mode). */
function __b4_active_bone(C) {
  const ob = C.object;
  if (!ob || ob.type !== "ARMATURE") {
    return null;
  }
  const active = ob.data.bones.active;
  if (!active) {
    return null;
  }
  return ob.data.bones.get(active.name);
}

function __b4_selected_pose_bones(C) {
  const ob = C.object;
  if (!ob || ob.type !== "ARMATURE" || ob.mode !== "POSE") {
    return [];
  }
  const out = [];
  for (const bone of ob.pose.bones) {
    if (bone.select) {
      out.push(bone);
    }
  }
  return out;
}

function __b4_visible_pose_bones(C) {
  const ob = C.object;
  if (!ob || ob.type !== "ARMATURE" || ob.mode !== "POSE") {
    return [];
  }
  const out = [];
  for (const bone of ob.pose.bones) {
    if (!bone.bone.hide) {
      out.push(bone);
    }
  }
  return out;
}

function __b4_selected_bones(C) {
  const ob = C.object;
  if (!ob || ob.type !== "ARMATURE" || ob.mode !== "EDIT_ARMATURE") {
    return [];
  }
  const out = [];
  for (const bone of ob.data.edit_bones) {
    if (bone.select) {
      out.push(bone);
    }
  }
  return out;
}

/* stock _armature_from_context: the pinned armature, else the active object's. */
function __b4_armature(C) {
  const pinned = C.armature;
  if (pinned) {
    return pinned;
  }
  const ob = C.object;
  if (ob && ob.type === "ARMATURE") {
    return ob.data;
  }
  return null;
}

/* bpy.utils.escape_identifier: backslash-escape the two characters Python's path syntax needs. */
function __b4_escape(name) {
  return String(name).replace(/\\/g, "\\\\").replace(/"/g, '\\"');
}

/* --- the headless clipboard ------------------------------------------------------------
 * There is no window system in a headless session, so the window manager's clipboard is kept
 * as one ID property on it: the same text bpy's wm.clipboard would hold, and no file data. */

const __B4_CLIP = "ba_clipboard";

function __b4_clipboard_get(C) {
  const wm = C.window_manager;
  const value = wm[__B4_CLIP];
  return value === undefined || value === null ? "" : String(value);
}

function __b4_clipboard_set(C, text) {
  C.window_manager[__B4_CLIP] = String(text);
}

/* --- action / channelbag access, as bpy_extras.anim_utils ----------------------------- */

/* action_get_channelbag_for_slot: the first layer and strip with a channelbag for the slot. */
function __b4_channelbag_for(action, slot) {
  if (!action || !slot) {
    return null;
  }
  for (const layer of action.layers) {
    for (const strip of layer.strips) {
      const bag = strip.channelbag(slot);
      if (bag) {
        return bag;
      }
    }
  }
  return null;
}

function __b4_channelbag(id) {
  const adt = id.animation_data;
  if (!adt || !adt.action || !adt.action_slot) {
    return null;
  }
  return __b4_channelbag_for(adt.action, adt.action_slot);
}

/* action_ensure_channelbag_for_slot: layer 0 (new when empty), a KEYFRAME strip, a bag. */
function __b4_ensure_channelbag(action, slot) {
  let layer;
  if (action.layers.length > 0) {
    layer = action.layers[0];
  } else {
    layer = action.layers.new("Layer");
  }
  let strip;
  if (layer.strips.length > 0) {
    strip = layer.strips[0];
  } else {
    strip = layer.strips.new({ type: "KEYFRAME" });
  }
  return strip.channelbag(slot, { ensure: true });
}

/* --- id properties as a map, for the bake's custom properties ------------------------- */

function __b4_id_items(item) {
  const out = [];
  const entries = item.items();
  for (const entry of entries) {
    out.push([entry[0], entry[1]]);
  }
  return out;
}

function __b4_can_be_keyed(value) {
  if (typeof value === "number" || typeof value === "boolean") {
    return true;
  }
  if (Array.isArray(value) || (value !== null && typeof value === "object")) {
    return false;
  }
  return null;
}

/* clean_custom_properties: the ID properties that keep a scalar value. */
function __b4_clean_custom_properties(item, do_props) {
  const out = {};
  if (!do_props) {
    return out;
  }
  for (const entry of __b4_id_items(item)) {
    if (__b4_can_be_keyed(entry[1]) !== false) {
      out[entry[0]] = entry[1];
    }
  }
  return out;
}

/* The group an autokeyed channel belongs to, created when missing, as keyframe_insert's. */
function __b4_set_group(id, data_path, group) {
  if (!group) {
    return;
  }
  const bag = __b4_channelbag(id);
  if (!bag) {
    return;
  }
  const fcurve = bag.fcurves.find(data_path);
  if (!fcurve) {
    return;
  }
  let target = bag.groups.get(group);
  if (!target) {
    target = bag.groups.new(group);
  }
  fcurve.group = target;
}

/* --- AutoKeying (bpy_extras/anim_utils.py:837) ---------------------------------------- */

/* get_4d_rotlock: W is locked alone when the 4D locks are on, else all four share the XYZ lock. */
function __b4_rotlock_4d(bone) {
  if (bone.lock_rotations_4d) {
    return [bone.lock_rotation_w, bone.lock_rotation[0], bone.lock_rotation[1], bone.lock_rotation[2]];
  }
  const locked = bone.lock_rotation[0] && bone.lock_rotation[1] && bone.lock_rotation[2];
  return [locked, locked, locked, locked];
}

/* keying_options: the preference flags a plain keyframe insert uses. */
function __b4_keying_options(C) {
  const prefs = C.preferences.edit;
  const options = [];
  if (prefs.use_visual_keying) {
    options.push("INSERTKEY_VISUAL");
  }
  if (prefs.use_keyframe_insert_needed) {
    options.push("INSERTKEY_NEEDED");
  }
  if (C.scene.tool_settings.use_keyframe_cycle_aware) {
    options.push("INSERTKEY_CYCLE_AWARE");
  }
  return options;
}

/* autokeying_options: the options when auto-keying is enabled, else null. */
function __b4_autokeying_options(C, force) {
  const ts = C.scene.tool_settings;
  if (!(force || ts.use_keyframe_insert_auto)) {
    return null;
  }
  const active = C.scene.keying_sets_all.active;
  if (ts.use_keyframe_insert_keyingset && active) {
    /* Keying sets are not carried over: an absolute path cannot be keyed headless. */
    return __b4_keying_options(C);
  }
  const options = __b4_keying_options(C);
  if (C.preferences.edit.use_keyframe_insert_available) {
    options.push("INSERTKEY_AVAILABLE");
  }
  if (ts.auto_keying_mode === "REPLACE_KEYS") {
    options.push("INSERTKEY_REPLACE");
  }
  return options;
}

/* One channel of a transformation, through keyframe_insert as AutoKeying.keyframe_channels
   does: all-locked channels are skipped, an unlocked set keys every index. The Auto Keying
   preferences decide which of them an insert touches: INSERTKEY_AVAILABLE keeps to channels
   that are already animated, INSERTKEY_NEEDED only writes a value that differs. */
function __b4_keyframe_channels(target, data_path, group, locks, keytype, frame, options) {
  let locked = 0;
  for (const lock of locks) {
    if (lock) {
      locked++;
    }
  }
  if (locked === locks.length) {
    return;
  }
  const id = target.__type === "PoseBone" ? target.id_data : target;
  const full = target.__type === "PoseBone" ? target.path_from_id() + "." + data_path : data_path;
  /* keyframe_insert creates the ID's animation data before it decides what to key. */
  const adt = id.animation_data_create();
  const available = (options || []).indexOf("INSERTKEY_AVAILABLE") >= 0;
  const needed = (options || []).indexOf("INSERTKEY_NEEDED") >= 0;
  const bag = available || needed ? (adt.action && adt.action_slot ? __b4_channelbag_for(adt.action, adt.action_slot) : null) : null;
  const insert = function (index) {
    if (available) {
      const fcurve = bag ? bag.fcurves.find(full, index) : null;
      if (!fcurve) {
        return;
      }
    }
    target.keyframe_insert(data_path, index, frame);
    __b4_retag_keys(id, full, index, group, keytype, frame);
  };
  if (locked === 0) {
    if (available || needed) {
      for (let index = 0; index < locks.length; index++) {
        insert(index);
      }
    } else {
      target.keyframe_insert(data_path, -1, frame);
      for (let index = 0; index < locks.length; index++) {
        __b4_retag_keys(id, full, index, group, keytype, frame);
      }
    }
    return;
  }
  for (let index = 0; index < locks.length; index++) {
    if (locks[index]) {
      continue;
    }
    insert(index);
  }
}

/* keyframe_insert's keytype/group arguments, which the runtime's insert does not take: the
   keys at the frame get the type, and the curve the group. */
function __b4_retag_keys(id, full_path, index, group, keytype, frame) {
  const bag = __b4_channelbag(id);
  if (!bag) {
    return;
  }
  const fcurve = bag.fcurves.find(full_path, index);
  if (!fcurve) {
    return;
  }
  if (group) {
    let target = bag.groups.get(group);
    if (!target) {
      target = bag.groups.new(group);
    }
    if (!fcurve.group) {
      fcurve.group = target;
    }
  }
  if (keytype && keytype !== "KEYFRAME") {
    for (const point of fcurve.keyframe_points) {
      if (Math.abs(point.co[0] - frame) < 0.5) {
        point.type = keytype;
      }
    }
  }
}

/* key_transformation: location, rotation in the target's mode, scale. */
function __b4_key_transformation(target, keytype, use_loc, use_rot, use_scale, frame, options) {
  const is_bone = target.__type === "PoseBone";
  const group = is_bone ? target.name : "Object Transforms";
  const keyframe = function (path, locks) {
    __b4_keyframe_channels(target, path, group, locks, keytype, frame, options);
  };
  if (use_loc && !(is_bone && target.bone.use_connect)) {
    keyframe("location", target.lock_location);
  }
  if (use_rot) {
    if (target.rotation_mode === "QUATERNION") {
      keyframe("rotation_quaternion", is_bone ? __b4_rotlock_4d(target) : [false, false, false, false]);
    } else if (target.rotation_mode === "AXIS_ANGLE") {
      keyframe("rotation_axis_angle", is_bone ? __b4_rotlock_4d(target) : [false, false, false, false]);
    } else {
      keyframe("rotation_euler", target.lock_rotation);
    }
  }
  if (use_scale) {
    keyframe("scale", target.lock_scale);
  }
}

/* autokey_transformation: key the target at the scene's current frame. */
function __b4_autokey(C, target, keytype, force) {
  const options = __b4_autokeying_options(C, force);
  if (options === null) {
    return;
  }
  __b4_key_transformation(target, keytype, true, true, true, C.scene.frame_current, options);
}

/* --- Matrix helpers ------------------------------------------------------------------- */

/* Matrix.inverted_safe(): the inverse, or the identity when the matrix is singular. */
function __b4_inverted_safe(matrix) {
  try {
    return matrix.inverted();
  } catch (error) {
    const out = Matrix.Identity(matrix.length);
    return out;
  }
}

/* Euler_from_matrix with the previous rotation: the 2*pi-compatible solution closest to the
   previous one (blenlib's compatible_eul). */
function __b4_compatible_eul(euler, ref) {
  const pi = Math.PI;
  const pi2 = 2.0 * pi;
  const out = [euler[0], euler[1], euler[2]];
  for (let i = 0; i < 3; i++) {
    let d = out[i] - ref[i];
    if (d > pi) {
      out[i] -= Math.floor(d / pi2 + 0.5) * pi2;
      d = out[i] - ref[i];
    } else if (d < -pi) {
      out[i] += Math.floor(-d / pi2 + 0.5) * pi2;
      d = out[i] - ref[i];
    }
  }
  let j = 1;
  let k = 2;
  for (let i = 0; i < 3; j = k, k = i++) {
    const di = out[i] - ref[i];
    const dj = out[j] - ref[j];
    const dk = out[k] - ref[k];
    if (Math.abs(di) > pi && Math.abs(dj) < pi / 2 && Math.abs(dk) < pi / 2) {
      if (di > 0) {
        out[i] -= pi2;
      } else {
        out[i] += pi2;
      }
    }
  }
  return out;
}

/* matrix.to_euler(mode, previous): Euler continuity for bakes. */
function __b4_matrix_to_euler(matrix, order, previous) {
  const euler = matrix.to_euler(order);
  if (!previous) {
    return [euler[0], euler[1], euler[2]];
  }
  const fixed = __b4_compatible_eul([euler[0], euler[1], euler[2]], [previous[0], previous[1], previous[2]]);
  return [fixed[0], fixed[1], fixed[2]];
}

function __b4_quat_compat(quat, previous) {
  const dot = quat[0] * previous[0] + quat[1] * previous[1] + quat[2] * previous[2] + quat[3] * previous[3];
  if (dot < 0.0) {
    return [-quat[0], -quat[1], -quat[2], -quat[3]];
  }
  return [quat[0], quat[1], quat[2], quat[3]];
}

function __b4_vec(value) {
  const out = [];
  for (let i = 0; i < value.length; i++) {
    out.push(Number(value[i]));
  }
  return out;
}

/* --- KeyframesCo (bpy_extras/anim_utils.py:711) --------------------------------------- */

/* Psychoscript functions have no .prototype, so this is a factory: a map plus its methods. */
function __B4Keyframes() {
  const self = {
    map: new Map(),
    key: function (path, index) {
      return path + "\u0000" + index;
    },
    add_paths: function (path, total) {
      for (let index = 0; index < total; index++) {
        self.map.set(self.key(path, index), []);
      }
    },
    extend_co_values: function (path, total, frame, values) {
      for (let index = 0; index < total; index++) {
        self.map.get(self.key(path, index)).push(frame, Number(values[index]));
      }
    },
    extend_co_value: function (path, frame, value) {
      self.map.get(self.key(path, 0)).push(frame, Number(value));
    },
    insert_new: function (total, bag, group) {
      for (const entry of self.map) {
        const values = entry[1];
        if (values.length === 0) {
          continue;
        }
        const split = entry[0].lastIndexOf("\u0000");
        const fcurve = bag.fcurves.new(entry[0].slice(0, split), {
          index: Number(entry[0].slice(split + 1)),
          group_name: group,
        });
        const points = fcurve.keyframe_points;
        points.add(total);
        points.foreach_set("co", new Float32Array(values));
        const interpolation = new Int32Array(total);
        interpolation.fill(1); /* LINEAR */
        points.foreach_set("interpolation", interpolation);
      }
    },
    insert_existing: function (lookup, total, bag) {
      for (const entry of self.map) {
        const values = entry[1];
        if (values.length === 0) {
          continue;
        }
        const split = entry[0].lastIndexOf("\u0000");
        const data_path = entry[0].slice(0, split);
        const array_index = Number(entry[0].slice(split + 1));
        let fcurve = lookup.get(entry[0]);
        if (!fcurve) {
          fcurve = bag.fcurves.new(data_path, { index: array_index });
        }
        const points = fcurve.keyframe_points;
        const co = new Float32Array(points.length * 2);
        points.foreach_get("co", co);
        const all_co = Array.from(co).concat(values);
        const ipo = new Int32Array(points.length);
        points.foreach_get("interpolation", ipo);
        const ipo_list = [];
        for (let i = 0; i < ipo.length; i++) {
          ipo_list.push(ipo[i]);
        }
        for (let i = 0; i < total; i++) {
          ipo_list.push(1); /* LINEAR */
        }
        points.add(total);
        points.foreach_set("co", new Float32Array(all_co));
        points.foreach_set("interpolation", new Int32Array(ipo_list));
        fcurve.update();
      }
    },
  };
  return self;
}

/* --- nla.bake (anim.py:191 + bpy_extras/anim_utils.py bake_action_*) ------------------ */

const __B4_BBONE_PROPS = [
  "bbone_curveinx", "bbone_curveoutx", "bbone_curveinz", "bbone_curveoutz",
  "bbone_rollin", "bbone_rollout", "bbone_scalein", "bbone_scaleout",
  "bbone_easein", "bbone_easeout",
];
const __B4_BBONE_LENGTHS = {
  bbone_curveinx: 1, bbone_curveoutx: 1, bbone_curveinz: 1, bbone_curveoutz: 1,
  bbone_rollin: 1, bbone_rollout: 1, bbone_scalein: 3, bbone_scaleout: 3,
  bbone_easein: 1, bbone_easeout: 1,
};

/* bake_custom_properties: write each remembered value and key it at the frame. */
function __b4_bake_custom_properties(C, item, custom_props, frame, group) {
  if (frame === null || Object.keys(custom_props).length === 0) {
    return;
  }
  const names = item.__names || [];
  for (const key of Object.keys(custom_props)) {
    item[key] = custom_props[key];
    const runtime = names.indexOf(key) >= 0;
    const path = runtime ? key : "[\"" + __b4_escape(key) + "\"]";
    try {
      item.keyframe_insert(path, -1, frame);
    } catch (error) {
      continue;
    }
    const id = item.__type === "PoseBone" ? item.id_data : item;
    const full = item.__type === "PoseBone" ? item.path_from_id() + "." + path : path;
    __b4_retag_keys(id, full, -1, group, "KEYFRAME", frame);
  }
}

/* bake_action_iter, minus the coroutine: the same collection and insertion steps. */
function __b4_bake_action_iter(C, D, obj, action_in, options) {
  if (!obj.pose) {
    options.do_pose = false;
  }
  if (!(options.do_pose || options.do_object)) {
    return null;
  }

  function pose_frame_info() {
    const matrix = {};
    const bbones = {};
    const custom = {};
    for (const pbone of obj.pose.bones) {
      if (options.do_visual_keying) {
        matrix[pbone.name] = obj.convert_space({
          pose_bone: pbone,
          matrix: pbone.matrix,
          from_space: "POSE",
          to_space: "LOCAL",
        });
      } else {
        matrix[pbone.name] = pbone.matrix_basis.copy();
      }
      if (pbone.bone.bbone_segments > 1) {
        const shape = {};
        for (const prop of __B4_BBONE_PROPS) {
          const value = pbone[prop];
          shape[prop] = __B4_BBONE_LENGTHS[prop] > 1 ? __b4_vec(value) : Number(value);
        }
        bbones[pbone.name] = shape;
      }
      custom[pbone.name] = __b4_clean_custom_properties(pbone, options.do_custom_props);
    }
    return [matrix, bbones, custom];
  }

  function obj_frame_info() {
    const custom = __b4_clean_custom_properties(obj, options.do_custom_props);
    if (options.do_parents_clear) {
      if (options.do_visual_keying) {
        return [obj.matrix_world.copy(), custom];
      }
      const parent = obj.parent;
      if (parent) {
        return [parent.matrix_world.matmul(obj.matrix_basis), custom];
      }
      return [obj.matrix_basis.copy(), custom];
    }
    if (options.do_visual_keying) {
      const parent = obj.parent;
      const matrix = obj.matrix_world.copy();
      if (parent) {
        return [__b4_inverted_safe(parent.matrix_world).matmul(matrix), custom];
      }
      return [matrix, custom];
    }
    return [obj.matrix_basis.copy(), custom];
  }

  const pose_info = [];
  const armature_info = [];
  const obj_info = [];
  for (const frame of options.frames) {
    C.scene.frame_set(frame, 0.0);
    C.view_layer.update();
    if (options.do_pose) {
      const info = pose_frame_info();
      pose_info.push([frame, info[0], info[1], info[2]]);
      armature_info.push([frame, __b4_clean_custom_properties(obj, options.do_custom_props)]);
    }
    if (options.do_object) {
      const info = obj_frame_info();
      obj_info.push([frame, info[0], info[1]]);
    }
  }

  const adt = obj.animation_data_create();
  const old_slot_name = adt.last_slot_identifier.slice(2);
  let action = action_in;
  const is_new_action = action === null || action === undefined;
  if (is_new_action) {
    action = D.actions.new("Action");
  }
  if (!adt.action || adt.action.name !== action.name) {
    if (adt.use_tweak_mode) {
      adt.use_tweak_mode = false;
    }
    adt.action = action;
  }
  if (!adt.action_slot) {
    const slot = action.slots.new(obj.id_type, old_slot_name || obj.name);
    adt.action_slot = slot;
  }
  if (!adt.use_tweak_mode) {
    adt.action_blend_type = "REPLACE";
  }
  const channelbag = __b4_ensure_channelbag(adt.action, adt.action_slot);

  let clean_orig_data = null;
  if (options.do_clean) {
    clean_orig_data = new Map();
    for (const fcurve of channelbag.fcurves) {
      const values = new Set();
      for (const point of fcurve.keyframe_points) {
        values.add(point.co[1]);
      }
      clean_orig_data.set(fcurve.data_path + "\u0000" + fcurve.array_index, values);
    }
  }

  const lookup = new Map();
  for (const fcurve of channelbag.fcurves) {
    lookup.set(fcurve.data_path + "\u0000" + fcurve.array_index, fcurve);
  }

  if (options.do_pose) {
    for (const entry of armature_info) {
      __b4_bake_custom_properties(C, obj, entry[1], entry[0], "Armature Custom Properties");
    }
    for (const pbone of obj.pose.bones) {
      if (options.only_selected && !pbone.select) {
        continue;
      }
      if (options.do_constraint_clear) {
        const constraints = __b4_vec_range(pbone.constraints);
        for (const constraint of constraints) {
          if (!constraint.is_override_data) {
            pbone.constraints.remove(constraint);
          }
        }
      }
      let euler_prev = null;
      let quat_prev = null;
      const base = pbone.path_from_id() + ".";
      const path_location = base + "location";
      const path_quaternion = base + "rotation_quaternion";
      const path_axis_angle = base + "rotation_axis_angle";
      const path_euler = base + "rotation_euler";
      const path_scale = base + "scale";
      const keys = __B4Keyframes();
      if (options.do_location) {
        keys.add_paths(path_location, 3);
      }
      if (options.do_rotation) {
        keys.add_paths(path_quaternion, 4);
        keys.add_paths(path_axis_angle, 4);
        keys.add_paths(path_euler, 3);
      }
      if (options.do_scale) {
        keys.add_paths(path_scale, 3);
      }
      const bb_paths = [];
      if (options.do_bbone && pbone.bone.bbone_segments > 1) {
        for (const prop of __B4_BBONE_PROPS) {
          const path = base + prop;
          bb_paths.push(path);
          keys.add_paths(path, __B4_BBONE_LENGTHS[prop]);
        }
      }
      const rotation_mode = pbone.rotation_mode;
      const total = pose_info.length;
      for (const info of pose_info) {
        const frame = info[0];
        const shape = info[2][pbone.name];
        const custom = info[3][pbone.name];
        pbone.matrix_basis = info[1][pbone.name].copy();
        if (options.do_location) {
          keys.extend_co_values(path_location, 3, frame, pbone.location);
        }
        if (options.do_rotation) {
          if (rotation_mode === "QUATERNION") {
            let quat = pbone.rotation_quaternion.copy();
            if (quat_prev !== null) {
              const fixed = __b4_quat_compat(quat, quat_prev);
              pbone.rotation_quaternion = fixed;
              quat = pbone.rotation_quaternion.copy();
            }
            quat_prev = pbone.rotation_quaternion.copy();
            keys.extend_co_values(path_quaternion, 4, frame, pbone.rotation_quaternion);
          } else if (rotation_mode === "AXIS_ANGLE") {
            keys.extend_co_values(path_axis_angle, 4, frame, pbone.rotation_axis_angle);
          } else {
            if (euler_prev !== null) {
              pbone.rotation_euler = __b4_matrix_to_euler(pbone.matrix_basis, pbone.rotation_mode, euler_prev);
            }
            euler_prev = pbone.rotation_euler.copy();
            keys.extend_co_values(path_euler, 3, frame, pbone.rotation_euler);
          }
        }
        if (options.do_scale) {
          keys.extend_co_values(path_scale, 3, frame, pbone.scale);
        }
        if (bb_paths.length > 0) {
          const bbone_shape = info[2][pbone.name];
          for (let i = 0; i < __B4_BBONE_PROPS.length; i++) {
            const prop = __B4_BBONE_PROPS[i];
            if (__B4_BBONE_LENGTHS[prop] > 1) {
              keys.extend_co_values(bb_paths[i], __B4_BBONE_LENGTHS[prop], frame, bbone_shape[prop]);
            } else {
              keys.extend_co_value(bb_paths[i], frame, bbone_shape[prop]);
            }
          }
        }
        if (options.do_custom_props) {
          __b4_bake_custom_properties(C, pbone, custom, frame, pbone.name);
        }
      }
      if (is_new_action) {
        keys.insert_new(total, channelbag, pbone.name);
      } else {
        keys.insert_existing(lookup, total, channelbag);
      }
    }
  }

  if (options.do_object) {
    if (options.do_constraint_clear) {
      const constraints = __b4_vec_range(obj.constraints);
      for (const constraint of constraints) {
        if (!constraint.is_override_data) {
          obj.constraints.remove(constraint);
        }
      }
    }
    let euler_prev = null;
    let quat_prev = null;
    const path_location = "location";
    const path_quaternion = "rotation_quaternion";
    const path_axis_angle = "rotation_axis_angle";
    const path_euler = "rotation_euler";
    const path_scale = "scale";
    const keys = __B4Keyframes();
    if (options.do_location) {
      keys.add_paths(path_location, 3);
    }
    if (options.do_rotation) {
      keys.add_paths(path_quaternion, 4);
      keys.add_paths(path_axis_angle, 4);
      keys.add_paths(path_euler, 3);
    }
    if (options.do_scale) {
      keys.add_paths(path_scale, 3);
    }
    const rotation_mode = obj.rotation_mode;
    const total = obj_info.length;
    for (const info of obj_info) {
      const frame = info[0];
      obj.matrix_basis = info[1].copy();
      if (options.do_location) {
        keys.extend_co_values(path_location, 3, frame, obj.location);
      }
      if (options.do_rotation) {
        if (rotation_mode === "QUATERNION") {
          let quat = obj.rotation_quaternion.copy();
          if (quat_prev !== null) {
            const fixed = __b4_quat_compat(quat, quat_prev);
            obj.rotation_quaternion = fixed;
            quat = obj.rotation_quaternion.copy();
          }
          quat_prev = obj.rotation_quaternion.copy();
          keys.extend_co_values(path_quaternion, 4, frame, obj.rotation_quaternion);
        } else if (rotation_mode === "AXIS_ANGLE") {
          keys.extend_co_values(path_axis_angle, 4, frame, obj.rotation_axis_angle);
        } else {
          if (euler_prev !== null) {
            obj.rotation_euler = __b4_matrix_to_euler(info[1], obj.rotation_mode, euler_prev);
          }
          euler_prev = obj.rotation_euler.copy();
          keys.extend_co_values(path_euler, 3, frame, obj.rotation_euler);
        }
      }
      if (options.do_scale) {
        keys.extend_co_values(path_scale, 3, frame, obj.scale);
      }
      if (options.do_custom_props) {
        __b4_bake_custom_properties(C, obj, info[2], frame, "Action Bake");
      }
    }
    if (is_new_action) {
      keys.insert_new(total, channelbag, "Action Bake");
    } else {
      keys.insert_existing(lookup, total, channelbag);
    }
    if (options.do_parents_clear) {
      obj.parent = null;
    }
  }

  if (options.do_clean) {
    for (const fcurve of channelbag.fcurves) {
      const original = clean_orig_data.get(fcurve.data_path + "\u0000" + fcurve.array_index) || new Set();
      const points = fcurve.keyframe_points;
      let i = 1;
      while (i < points.length - 1) {
        const value = points[i].co[1];
        if (original.has(value)) {
          i++;
          continue;
        }
        const prev = points[i - 1].co[1];
        const next = points[i + 1].co[1];
        if (Math.abs(value - prev) + Math.abs(value - next) < 0.0001) {
          points.remove(points[i]);
        } else {
          i++;
        }
      }
    }
  }

  return action;
}

/* A snapshot of a collection, so items can be removed while iterating (bpy's list()). */
function __b4_vec_range(collection) {
  const out = [];
  for (const item of collection) {
    out.push(item);
  }
  return out;
}

function __b4_bake_action_objects(C, D, pairs, frames, options) {
  const actions = [];
  const frame_back = C.scene.frame_current;
  const opts = {
    only_selected: options.only_selected,
    do_pose: options.do_pose,
    do_object: options.do_object,
    do_visual_keying: options.do_visual_keying,
    do_constraint_clear: options.do_constraint_clear,
    do_parents_clear: options.do_parents_clear,
    do_clean: options.do_clean,
    do_location: options.do_location,
    do_rotation: options.do_rotation,
    do_scale: options.do_scale,
    do_bbone: options.do_bbone,
    do_custom_props: options.do_custom_props,
    frames: frames,
  };
  try {
    for (const pair of pairs) {
      actions.push(__b4_bake_action_iter(C, D, pair[0], pair[1], opts));
    }
  } finally {
    C.scene.frame_set(frame_back, 0.0);
  }
  return actions;
}

__bl_register("nla.bake", {
  exec: function (C, D, p) {
    const options = {
      only_selected: p.only_selected,
      do_pose: p.bake_types.indexOf("POSE") >= 0,
      do_object: p.bake_types.indexOf("OBJECT") >= 0,
      do_visual_keying: p.visual_keying,
      do_constraint_clear: p.clear_constraints,
      do_parents_clear: p.clear_parents,
      do_clean: p.clean_curves,
      do_location: p.channel_types.indexOf("LOCATION") >= 0,
      do_rotation: p.channel_types.indexOf("ROTATION") >= 0,
      do_scale: p.channel_types.indexOf("SCALE") >= 0,
      do_bbone: p.channel_types.indexOf("BBONE") >= 0,
      do_custom_props: p.channel_types.indexOf("PROPS") >= 0,
    };
    let objects;
    if (options.do_pose && p.only_selected) {
      const pose_bones = __b4_selected_pose_bones(C);
      const armatures = [];
      const seen = new Set();
      for (const pose_bone of pose_bones) {
        const id = pose_bone.id_data;
        if (!seen.has(id.name)) {
          seen.add(id.name);
          armatures.push(id);
        }
      }
      objects = armatures;
    } else {
      objects = __bl_selected_editable(C).slice();
      if (options.do_pose && !options.do_object) {
        const pose_object = C.pose_object || (C.mode === "POSE" ? C.object : null);
        if (pose_object && !objects.some(function (ob) { return __bl_same(ob, pose_object); })) {
          objects.push(pose_object);
        }
        objects = objects.filter(function (ob) { return !!ob.pose; });
      }
    }
    const pairs = [];
    for (const obj of objects) {
      let action = null;
      if (p.use_current_action) {
        const adt = obj.animation_data;
        action = adt ? adt.action : null;
      }
      pairs.push([obj, action]);
    }
    const frames = [];
    for (let frame = p.frame_start; frame <= p.frame_end; frame += p.step) {
      frames.push(frame);
    }
    const actions = __b4_bake_action_objects(C, D, pairs, frames, options);
    let any = false;
    for (const action of actions) {
      if (action) {
        any = true;
      }
    }
    if (!any) {
      return ["CANCELLED"];
    }
    return ["FINISHED"];
  },
});

/* --- anim.clear_useless_actions (anim.py:338) ----------------------------------------- */

__bl_register("anim.clear_useless_actions", {
  poll: function (C, D) {
    return D.actions.length > 0;
  },
  exec: function (C, D, p) {
    const has_fcurves = function (action) {
      for (const layer of action.layers) {
        for (const strip of layer.strips) {
          for (const bag of strip.channelbags) {
            if (bag.fcurves.length > 0) {
              return true;
            }
          }
        }
      }
      return false;
    };
    for (const action of D.actions) {
      if (p.only_unused === false || (action.use_fake_user && action.users === 1)) {
        if (!has_fcurves(action)) {
          action.user_clear();
        }
      }
    }
    return ["FINISHED"];
  },
});

/* --- anim.slot_new_for_id / slot_unassign_* (anim.py:606-715) ------------------------- */

__bl_register("anim.slot_new_for_id", {
  poll: function (C) {
    const animated_id = C.animated_id;
    if (!animated_id) {
      return false;
    }
    if (!animated_id.animation_data || !animated_id.animation_data.action) {
      return false;
    }
    return !!animated_id.animation_data.action.is_editable;
  },
  exec: function (C) {
    const animated_id = C.animated_id;
    const adt = animated_id.animation_data;
    let slot;
    if (adt.action_slot) {
      slot = adt.action_slot.duplicate();
    } else {
      const name = adt.last_slot_identifier.slice(2) || animated_id.name;
      slot = adt.action.slots.new(animated_id.id_type, name);
    }
    adt.action_slot = slot;
    return ["FINISHED"];
  },
});

__bl_register("anim.slot_unassign_from_id", {
  poll: function (C) {
    const animated_id = C.animated_id;
    if (!animated_id) {
      return false;
    }
    return !!(animated_id.animation_data && animated_id.animation_data.action_slot);
  },
  exec: function (C) {
    C.animated_id.animation_data.action_slot = null;
    return ["FINISHED"];
  },
});

function __b4_register_slot_unassign(id, property_name) {
  __bl_register(id, {
    poll: function (C) {
      const slot_user = C[property_name];
      if (!slot_user) {
        return false;
      }
      return !!slot_user.action_slot;
    },
    exec: function (C) {
      const slot_user = C[property_name];
      slot_user.action_slot = null;
      return ["FINISHED"];
    },
  });
}

__b4_register_slot_unassign("anim.slot_unassign_from_nla_strip", "nla_strip");
__b4_register_slot_unassign("anim.slot_unassign_from_constraint", "constraint");

/* --- anim.version_bone_hide_property (anim.py:732) ------------------------------------ */

__bl_register("anim.version_bone_hide_property", {
  poll: function (C) {
    return C.selected_objects.length > 0;
  },
  exec: function (C, D) {
    const selected_armatures = [];
    for (const arm_ob of C.selected_objects) {
      if (arm_ob.type !== "ARMATURE" || !arm_ob.data) {
        continue;
      }
      if (!__b4_channelbag(arm_ob.data)) {
        continue;
      }
      selected_armatures.push(arm_ob);
    }
    if (selected_armatures.length === 0) {
      return ["CANCELLED"];
    }
    const modified = [];
    let warn = true;
    for (const arm_ob of selected_armatures) {
      const ob_adt = arm_ob.animation_data;
      const arm_adt = arm_ob.data.animation_data;
      if (warn && (!ob_adt || !ob_adt.action || !ob_adt.action_slot)) {
        warn = false;
        continue;
      }
      if (!arm_adt) {
        continue;
      }
      const armature_bag = __b4_channelbag_for(arm_adt.action, arm_adt.action_slot);
      if (!armature_bag) {
        continue;
      }
      const fcurves = [];
      for (const fcurve of armature_bag.fcurves) {
        if (fcurve.data_path.startsWith("bones[") && fcurve.data_path.endsWith("].hide")) {
          fcurves.push(fcurve);
        }
      }
      if (fcurves.length === 0) {
        continue;
      }
      const ob_bag = __b4_ensure_channelbag(ob_adt.action, ob_adt.action_slot);
      for (const fcurve of fcurves) {
        const new_path = "pose." + fcurve.data_path;
        if (ob_bag.fcurves.find(new_path)) {
          continue;
        }
        ob_bag.fcurves.new_from_fcurve(fcurve, { data_path: new_path });
      }
      modified.push(arm_ob);
    }
    return modified.length > 0 ? ["FINISHED"] : ["CANCELLED"];
  },
});

/* --- armature.copy_bone_color_to_selected (anim.py:387) ------------------------------- */

__bl_register("armature.copy_bone_color_to_selected", {
  poll: function (C) {
    return C.mode === "EDIT_ARMATURE" || C.mode === "POSE";
  },
  exec: function (C, D, p) {
    let bone_source = null;
    let bones_dest = [];
    let pose_bones_to_check = [];
    if (p.bone_type === "POSE" && C.mode === "EDIT_ARMATURE") {
      /* Stock returns {'OPERATOR_CANCELLED'}, which bpy rejects as not a status; the operator
         reports "Go to pose mode" and cancels, so that is the status it has. */
      return ["CANCELLED"];
    }
    if (p.bone_type === "EDIT" && C.mode === "EDIT_ARMATURE") {
      bone_source = __b4_active_edit_bone(C);
      bones_dest = __b4_selected_bones(C);
      pose_bones_to_check = [];
    } else if (p.bone_type === "POSE" && C.mode === "POSE") {
      bone_source = __b4_active_pose_bone(C);
      bones_dest = __b4_selected_pose_bones(C);
      pose_bones_to_check = [];
    } else if (p.bone_type === "EDIT" && C.mode === "POSE") {
      bone_source = __b4_active_bone(C);
      pose_bones_to_check = __b4_selected_pose_bones(C);
      bones_dest = pose_bones_to_check.map(function (bone) { return bone.bone; });
    } else {
      return ["CANCELLED"];
    }
    if (!bone_source) {
      return ["CANCELLED"];
    }
    if (bones_dest.length === 0) {
      return ["CANCELLED"];
    }
    for (let index = 0; index < bones_dest.length; index++) {
      const bone_dest = bones_dest[index];
      bone_dest.color.palette = bone_source.color.palette;
      for (const field of ["normal", "select", "active"]) {
        bone_dest.color.custom[field] = __b4_vec(bone_source.color.custom[field]);
      }
    }
    return ["FINISHED"];
  },
});

/* --- armature.collection_show_all / unsolo_all / remove_unused (anim.py:478-604) ----- */

__bl_register("armature.collection_show_all", {
  poll: function (C) {
    return __b4_armature(C) !== null;
  },
  exec: function (C) {
    const arm = __b4_armature(C);
    for (const collection of arm.collections_all) {
      collection.is_visible = true;
    }
    return ["FINISHED"];
  },
});

__bl_register("armature.collection_unsolo_all", {
  poll: function (C) {
    const arm = __b4_armature(C);
    if (!arm) {
      return false;
    }
    return !!arm.collections.is_solo_active;
  },
  exec: function (C) {
    const arm = __b4_armature(C);
    for (const collection of arm.collections_all) {
      collection.is_solo = false;
    }
    return ["FINISHED"];
  },
});

/* Names, re-resolved before each removal: removing a collection can invalidate the handles of
   the ones that were collected with it. */
function __b4_find_bone_collection(arm, name) {
  for (const collection of arm.collections_all) {
    if (collection.name === name) {
      return collection;
    }
  }
  return null;
}

function __b4_remove_bone_collections(arm, names) {
  const reversed = names.slice();
  reversed.reverse();
  for (const name of reversed) {
    const collection = __b4_find_bone_collection(arm, name);
    if (collection) {
      arm.collections.remove(collection);
    }
  }
}

/* visit: the collection has a bone, or a child that has one. */
function __b4_visit_bone_collection(collection, with_bones, to_remove) {
  let has_bones = with_bones.has(collection.name);
  const children = __b4_vec_range(collection.children);
  for (const child of children) {
    const child_has = __b4_visit_bone_collection(child, with_bones, to_remove);
    has_bones = has_bones || child_has;
  }
  if (!has_bones) {
    to_remove.push(collection.name);
  }
  return has_bones;
}

__bl_register("armature.collection_remove_unused", {
  poll: function (C) {
    const arm = __b4_armature(C);
    if (!arm) {
      return false;
    }
    return arm.collections.length > 0;
  },
  exec: function (C) {
    const arm = __b4_armature(C);
    let to_remove = [];
    if (C.mode === "EDIT_ARMATURE") {
      const with_bones = new Set();
      for (const bone of arm.edit_bones) {
        for (const collection of bone.collections) {
          with_bones.add(collection.name);
        }
      }
      for (const root of arm.collections) {
        __b4_visit_bone_collection(root, with_bones, to_remove);
      }
    } else {
      for (const collection of arm.collections_all) {
        if (collection.bones_recursive.length === 0) {
          to_remove.push(collection.name);
        }
      }
    }
    if (to_remove.length === 0) {
      return ["CANCELLED"];
    }
    __b4_remove_bone_collections(arm, to_remove);
    return ["FINISHED"];
  },
});

/* --- pose selection sets (bone_selection_sets.py) --------------------------------------
 * The pieces of bpy.types.Object that module registers (selection_sets, active_selection_set)
 * are Python-owned RNA. active_selection_set is real RNA here; the sets themselves are kept as
 * one JSON ID property on the armature object, so they save with the file and every operator
 * reads and writes the same list. */

const __B4_SELSETS = "ba_selection_sets";

function __b4_selsets(arm) {
  const raw = arm[__B4_SELSETS];
  if (raw === undefined || raw === null || raw === "") {
    return [];
  }
  let parsed;
  try {
    parsed = JSON.parse(String(raw));
  } catch (error) {
    return [];
  }
  if (!Array.isArray(parsed)) {
    return [];
  }
  const out = [];
  for (const entry of parsed) {
    const bones = Array.isArray(entry.bone_ids) ? entry.bone_ids.map(String) : [];
    out.push({ name: String(entry.name), bone_ids: bones, is_selected: !!entry.is_selected });
  }
  return out;
}

function __b4_store_selsets(arm, sets) {
  arm[__B4_SELSETS] = JSON.stringify(sets);
}

/* _uniqify: name, then name.001, name.002, ... past the numbers already in use. */
function __b4_uniqify(name, other_names) {
  if (other_names.indexOf(name) < 0) {
    return name;
  }
  const offset = name.length + 1;
  const numbers = [];
  for (const other of other_names) {
    if (!other.startsWith(name + ".")) {
      continue;
    }
    const suffix = other.slice(offset);
    if (/^\d+$/.test(suffix)) {
      numbers.push(parseInt(suffix, 10));
    }
  }
  numbers.sort(function (a, b) { return a - b; });
  let min_index = 1;
  for (const num of numbers) {
    if (min_index < num) {
      break;
    }
    min_index = num + 1;
  }
  return name + "." + String(min_index).padStart(3, "0");
}

/* The active set, when the armature has one (the *_NeedSelSetMixin poll). */
function __b4_active_selset(arm) {
  const index = arm.active_selection_set;
  const sets = __b4_selsets(arm);
  if (index >= 0 && index < sets.length) {
    return sets[index];
  }
  return null;
}

function __b4_pose_mode(C) {
  return !!(C.object && C.object.type === "ARMATURE" && C.mode === "POSE");
}

function __b4_need_selset(C) {
  if (!__b4_pose_mode(C)) {
    return false;
  }
  const arm = C.object;
  const index = arm.active_selection_set;
  return index >= 0 && index < __b4_selsets(arm).length;
}

__bl_register("pose.selection_set_delete_all", {
  poll: function (C) {
    return __b4_pose_mode(C);
  },
  exec: function (C) {
    __b4_store_selsets(C.object, []);
    return ["FINISHED"];
  },
});

__bl_register("pose.selection_set_remove_bones", {
  poll: function (C) {
    return __b4_pose_mode(C);
  },
  exec: function (C) {
    const arm = C.object;
    const sets = __b4_selsets(arm);
    for (const bone of __b4_selected_pose_bones(C)) {
      for (const set of sets) {
        const index = set.bone_ids.indexOf(bone.name);
        if (index >= 0) {
          set.bone_ids.splice(index, 1);
        }
      }
    }
    __b4_store_selsets(arm, sets);
    return ["FINISHED"];
  },
});

__bl_register("pose.selection_set_move", {
  poll: function (C) {
    if (!__b4_pose_mode(C)) {
      return false;
    }
    return __b4_selsets(C.object).length > 1;
  },
  exec: function (C, D, p) {
    const arm = C.object;
    const sets = __b4_selsets(arm);
    const active = arm.active_selection_set;
    const next = active + (p.direction === "UP" ? -1 : 1);
    if (next < 0 || next >= sets.length) {
      return ["FINISHED"];
    }
    const moved = sets.splice(active, 1)[0];
    sets.splice(next, 0, moved);
    __b4_store_selsets(arm, sets);
    arm.active_selection_set = next;
    return ["FINISHED"];
  },
});

__bl_register("pose.selection_set_add", {
  poll: function (C) {
    return __b4_pose_mode(C);
  },
  exec: function (C) {
    const arm = C.object;
    const sets = __b4_selsets(arm);
    const names = sets.map(function (set) { return set.name; });
    sets.push({ name: __b4_uniqify("SelectionSet", names), bone_ids: [], is_selected: false });
    __b4_store_selsets(arm, sets);
    arm.active_selection_set = sets.length - 1;
    return ["FINISHED"];
  },
});

__bl_register("pose.selection_set_remove", {
  poll: function (C) {
    return __b4_need_selset(C);
  },
  exec: function (C) {
    const arm = C.object;
    const sets = __b4_selsets(arm);
    sets.splice(arm.active_selection_set, 1);
    __b4_store_selsets(arm, sets);
    const count = sets.length;
    if (arm.active_selection_set > count - 1 && count > 0) {
      arm.active_selection_set = count - 1;
    }
    return ["FINISHED"];
  },
});

__bl_register("pose.selection_set_assign", {
  poll: function (C) {
    return __b4_pose_mode(C);
  },
  exec: function (C) {
    const arm = C.object;
    const sets = __b4_selsets(arm);
    const set = sets[arm.active_selection_set];
    if (!set) {
      return ["FINISHED"];
    }
    for (const bone of __b4_selected_pose_bones(C)) {
      if (set.bone_ids.indexOf(bone.name) < 0) {
        set.bone_ids.push(bone.name);
      }
    }
    __b4_store_selsets(arm, sets);
    return ["FINISHED"];
  },
});

__bl_register("pose.selection_set_unassign", {
  poll: function (C) {
    return __b4_need_selset(C);
  },
  exec: function (C) {
    const arm = C.object;
    const sets = __b4_selsets(arm);
    const set = sets[arm.active_selection_set];
    for (const bone of __b4_selected_pose_bones(C)) {
      const index = set.bone_ids.indexOf(bone.name);
      if (index >= 0) {
        set.bone_ids.splice(index, 1);
      }
    }
    __b4_store_selsets(arm, sets);
    return ["FINISHED"];
  },
});

__bl_register("pose.selection_set_select", {
  poll: function (C) {
    return __b4_need_selset(C);
  },
  exec: function (C, D, p) {
    const arm = C.object;
    const sets = __b4_selsets(arm);
    const index = p.selection_set_index === -1 ? arm.active_selection_set : p.selection_set_index;
    const set = sets[index];
    if (!set) {
      return ["FINISHED"];
    }
    for (const bone of __b4_visible_pose_bones(C)) {
      if (set.bone_ids.indexOf(bone.name) >= 0) {
        bone.select = true;
      }
    }
    return ["FINISHED"];
  },
});

__bl_register("pose.selection_set_deselect", {
  poll: function (C) {
    return __b4_need_selset(C);
  },
  exec: function (C) {
    const arm = C.object;
    const set = __b4_active_selset(arm);
    for (const bone of __b4_selected_pose_bones(C)) {
      if (set.bone_ids.indexOf(bone.name) >= 0) {
        bone.select = false;
      }
    }
    return ["FINISHED"];
  },
});

__bl_register("pose.selection_set_add_and_assign", {
  poll: function (C) {
    return __b4_pose_mode(C);
  },
  exec: function (C) {
    /* bpy.ops.pose.selection_set_add('EXEC_DEFAULT') then selection_set_assign(). */
    bpy.ops.pose.selection_set_add({});
    bpy.ops.pose.selection_set_assign({});
    return ["FINISHED"];
  },
});

/* json.dumps of the selected sets, with Python's separators: {"Name": ["Bone", "Bone.001"]}. */
function __b4_selsets_json(pairs) {
  const parts = [];
  for (const pair of pairs) {
    const bones = pair[1].map(function (name) { return JSON.stringify(name); });
    parts.push(JSON.stringify(pair[0]) + ": [" + bones.join(", ") + "]");
  }
  return "{" + parts.join(", ") + "}";
}

__bl_register("pose.selection_set_copy", {
  poll: function (C) {
    return __b4_need_selset(C);
  },
  exec: function (C) {
    const arm = C.object;
    const sets = __b4_selsets(arm);
    const active = arm.active_selection_set;
    const pairs = [];
    for (let index = 0; index < sets.length; index++) {
      if (index === active || sets[index].is_selected) {
        pairs.push([sets[index].name, sets[index].bone_ids]);
      }
    }
    __b4_clipboard_set(C, __b4_selsets_json(pairs));
    return ["FINISHED"];
  },
});

__bl_register("pose.selection_set_paste", {
  poll: function (C) {
    return __b4_pose_mode(C);
  },
  exec: function (C) {
    const arm = C.object;
    let parsed;
    try {
      parsed = JSON.parse(__b4_clipboard_get(C));
    } catch (error) {
      return ["FINISHED"];
    }
    if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
      return ["FINISHED"];
    }
    const sets = __b4_selsets(arm);
    for (const name of Object.keys(parsed)) {
      const bones = parsed[name];
      if (!Array.isArray(bones)) {
        continue;
      }
      const names = sets.map(function (set) { return set.name; });
      sets.push({
        name: __b4_uniqify(String(name), names),
        bone_ids: bones.map(String),
        is_selected: false,
      });
    }
    __b4_store_selsets(arm, sets);
    arm.active_selection_set = sets.length - 1;
    return ["FINISHED"];
  },
});

/* --- object.copy_global_transform & friends (copy_global_transform.py) ---------------- */

/* Python's repr of a float: a float always shows a decimal point, and e-07 keeps two digits. */
function __b4_pyfloat(value) {
  const number = Number(value);
  let text = String(number);
  if (text.indexOf("e") < 0 && text.indexOf("E") < 0) {
    if (text.indexOf(".") < 0) {
      text += ".0";
    }
    return text;
  }
  text = text.replace(/[eE]([+-]?)(\d+)$/, function (all, sign, digits) {
    const fixed = digits.length < 2 ? "0" + digits : digits;
    return "e" + (sign === "-" ? "-" : "+") + fixed;
  });
  if (text.indexOf(".") < 0) {
    text = text.replace("e", ".0e");
  }
  return text;
}

/* _copy_matrix_to_clipboard: Matrix((\n    (a, b, c, d),\n ...\n)). */
function __b4_matrix_to_clipboard_text(matrix) {
  const rows = [];
  for (let row = 0; row < 4; row++) {
    const values = [];
    for (let column = 0; column < 4; column++) {
      values.push(__b4_pyfloat(matrix[row][column]));
    }
    rows.push("    (" + values.join(", ") + "),");
  }
  return "Matrix((\n" + rows.join("\n") + "\n))";
}

/* ast.literal_eval of the numbers in a matrix text, grouped into four rows. */
function __b4_parse_matrix_numbers(text) {
  const numbers = [];
  const re = /[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g;
  let match = re.exec(text);
  while (match !== null) {
    numbers.push(Number(match[0]));
    match = re.exec(text);
  }
  if (numbers.length !== 16) {
    return null;
  }
  const rows = [];
  for (let row = 0; row < 4; row++) {
    rows.push(numbers.slice(row * 4, row * 4 + 4));
  }
  return Matrix(rows);
}

function __b4_parse_print_m4(text) {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length !== 4) {
    return null;
  }
  const rows = [];
  for (const line of lines) {
    const parts = line.trim().split(/\s+/);
    if (parts.length !== 4) {
      return null;
    }
    const values = [];
    for (const part of parts) {
      const value = Number(part);
      if (!isFinite(value)) {
        return null;
      }
      values.push(value);
    }
    rows.push(values);
  }
  return Matrix(rows);
}

function __b4_parse_repr_m4(text) {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length !== 4) {
    return null;
  }
  const rows = [];
  for (const line of lines) {
    const body = line.trim();
    if (body.length < 2) {
      return null;
    }
    const parts = body.slice(1, -1).split(",");
    if (parts.length !== 4) {
      return null;
    }
    const values = [];
    for (const part of parts) {
      const value = Number(part.trim());
      if (!isFinite(value)) {
        return null;
      }
      values.push(value);
    }
    rows.push(values);
  }
  return Matrix(rows);
}

/* OBJECT_OT_paste_transform.string_to_matrix. */
function __b4_string_to_matrix(text) {
  const value = String(text);
  if (value.startsWith("Matrix")) {
    return __b4_parse_matrix_numbers(value.slice(6));
  }
  if (value.startsWith("<Matrix 4x4")) {
    return __b4_parse_repr_m4(value.slice(12, value.length - 1));
  }
  if (value) {
    return __b4_parse_print_m4(value);
  }
  return null;
}

/* get_relative_ob: the configured relative object, else the scene camera. */
function __b4_relative_object(C) {
  const tool_settings = C.scene.tool_settings;
  return tool_settings.anim_relative_object || C.scene.camera;
}

/* get_matrix: the active pose bone in world space, else the active object. */
function __b4_get_matrix(C) {
  const bone = __b4_active_pose_bone(C);
  if (bone) {
    return C.active_object.matrix_world.matmul(bone.matrix);
  }
  return C.active_object.matrix_world.copy();
}

/* set_matrix: world to the active bone's local (through the evaluated armature) or the object. */
function __b4_set_matrix(C, matrix) {
  const bone = __b4_active_pose_bone(C);
  if (bone) {
    const arm_eval = C.active_object.evaluated_get(C.view_layer.depsgraph);
    bone.matrix = arm_eval.matrix_world.inverted().matmul(matrix);
    __b4_autokey(C, bone, "KEYFRAME", false);
  } else {
    C.active_object.matrix_world = matrix;
    __b4_autokey(C, C.active_object, "KEYFRAME", false);
  }
}

function __b4_copy_poll(C) {
  return !!__b4_active_pose_bone(C) || !!C.active_object;
}

__bl_register("object.copy_global_transform", {
  poll: function (C) {
    return __b4_copy_poll(C);
  },
  exec: function (C) {
    __b4_clipboard_set(C, __b4_matrix_to_clipboard_text(__b4_get_matrix(C)));
    return ["FINISHED"];
  },
});

__bl_register("object.copy_relative_transform", {
  poll: function (C) {
    if (!__b4_relative_object(C)) {
      return false;
    }
    return __b4_copy_poll(C);
  },
  exec: function (C) {
    const relative = __b4_relative_object(C);
    if (!relative) {
      return ["CANCELLED"];
    }
    const matrix = __b4_inverted_safe(relative.matrix_world).matmul(__b4_get_matrix(C));
    __b4_clipboard_set(C, __b4_matrix_to_clipboard_text(matrix));
    return ["FINISHED"];
  },
});

/* _mirror_over_matrix: mirror the location and rotation in the mirror matrix's space. */
function __b4_mirror_over_matrix(matrix, mirror_matrix, p) {
  const local = __b4_inverted_safe(mirror_matrix).matmul(matrix);
  const decomposed = local.decompose();
  const translation = decomposed[0];
  const rotation = decomposed[1];
  const scale = decomposed[2];
  const axis = p.mirror_axis_loc.charCodeAt(0) - "x".charCodeAt(0);
  translation[axis] = -translation[axis];
  let euler;
  if (p.mirror_axis_rot === "x") {
    euler = rotation.to_euler("XYZ");
    euler.x = -euler.x;
    euler.y = -euler.y;
  } else if (p.mirror_axis_rot === "y") {
    euler = rotation.to_euler("YZX");
    euler.y = -euler.y;
    euler.z = -euler.z;
  } else {
    euler = rotation.to_euler("ZYX");
    euler.z = -euler.z;
    euler.y = -euler.y;
  }
  const mirrored = Matrix.LocRotScale(translation, euler, scale);
  return mirror_matrix.matmul(mirrored);
}

function __b4_mirror_matrix(C, matrix, p) {
  const tool_settings = C.scene.tool_settings;
  let mirror_ob = tool_settings.anim_mirror_object;
  const mirror_bone = tool_settings.anim_mirror_bone;
  const context_ob = C.object;
  if (!mirror_ob && mirror_bone && context_ob && context_ob.type === "ARMATURE") {
    mirror_ob = context_ob;
  }
  if (!mirror_ob) {
    return null;
  }
  if (mirror_ob.type === "ARMATURE" && mirror_bone) {
    const bone = mirror_ob.pose.bones.get(mirror_bone);
    if (!bone) {
      return null;
    }
    return __b4_mirror_over_matrix(matrix, mirror_ob.matrix_world.matmul(bone.matrix), p);
  }
  return __b4_mirror_over_matrix(matrix, mirror_ob.matrix_world, p);
}

/* _selected_keyframes: the frames with a selected key on the active bone or object. */
function __b4_selected_keyframes(C) {
  const bone = __b4_active_pose_bone(C);
  const object = C.active_object;
  if (!object) {
    return [];
  }
  const prefix = bone ? bone.path_from_id() + "." : "";
  const bag = __b4_channelbag(object);
  if (!bag) {
    return [];
  }
  const frames = new Set();
  for (const fcurve of bag.fcurves) {
    if (!fcurve.data_path.startsWith(prefix)) {
      continue;
    }
    for (const point of fcurve.keyframe_points) {
      if (point.select_control_point) {
        frames.add(point.co[0]);
      }
    }
  }
  const out = Array.from(frames);
  out.sort(function (a, b) { return a - b; });
  return out;
}

function __b4_paste_on_frames(C, frames, matrix) {
  const current = C.scene.frame_current_final;
  try {
    for (const frame of frames) {
      const whole = Math.trunc(frame);
      C.scene.frame_set(whole, frame - whole);
      __b4_set_matrix(C, matrix);
    }
  } finally {
    const whole = Math.trunc(current);
    C.scene.frame_set(whole, current - whole);
  }
}

function __b4_bake_range(C) {
  const frames = __b4_selected_keyframes(C);
  if (frames.length > 0) {
    return [frames[0], frames[frames.length - 1]];
  }
  if (C.scene.use_preview_range) {
    return [C.scene.frame_preview_start, C.scene.frame_preview_end];
  }
  return [C.scene.frame_start, C.scene.frame_end];
}

__bl_register("object.paste_transform", {
  poll: function (C) {
    return !!__b4_active_pose_bone(C) || !!C.active_object;
  },
  exec: function (C, D, p) {
    const clipboard = __b4_clipboard_get(C).trim();
    let matrix = __b4_string_to_matrix(clipboard);
    if (matrix === null) {
      return ["CANCELLED"];
    }
    if (p.use_relative) {
      const relative = __b4_relative_object(C);
      if (relative) {
        const relative_eval = relative.evaluated_get(C.view_layer.depsgraph);
        matrix = relative_eval.matrix_world.matmul(matrix);
      }
    }
    if (p.use_mirror) {
      matrix = __b4_mirror_matrix(C, matrix, p);
      if (matrix === null) {
        return ["CANCELLED"];
      }
    }
    if (p.method === "CURRENT") {
      __b4_set_matrix(C, matrix);
      return ["FINISHED"];
    }
    if (!C.scene.tool_settings.use_keyframe_insert_auto) {
      return ["CANCELLED"];
    }
    if (p.method === "EXISTING_KEYS") {
      const frames = __b4_selected_keyframes(C);
      if (frames.length === 0) {
        return ["CANCELLED"];
      }
      __b4_paste_on_frames(C, frames, matrix);
      return ["FINISHED"];
    }
    const step = Math.max(1, p.bake_step);
    const range = __b4_bake_range(C);
    const frames = [];
    const start = Math.round(range[0]);
    const end = Math.round(range[1]);
    for (let frame = start; frame <= end; frame += step) {
      frames.push(frame);
    }
    __b4_paste_on_frames(C, frames, matrix);
    return ["FINISHED"];
  },
});

/* --- object.fix_to_camera / delete_fix_to_camera_keys (copy_global_transform.py:391) --- */

/* TransformableObject / TransformableBone, as factories (Psychoscript functions have no
   .prototype). kind selects the class in the operator's Object comparisons. */
function __B4TransformableObject(object) {
  const self = {
    kind: "object",
    object: object,
    key_info_cache: null,
    matrix_world: function () {
      return object.matrix_world.copy();
    },
    set_matrix_world: function (C, matrix) {
      object.matrix_world = matrix;
    },
    set_matrix_world_autokey: function (C, matrix, p) {
      object.matrix_world = matrix;
      __b4_key_transformation(object, "GENERATED", p.use_location, p.use_rotation, p.use_scale,
        C.scene.frame_current, __b4_autokeying_options(C, true));
    },
    fcurves: function () {
      const bag = __b4_channelbag(object);
      return bag ? Array.from(bag.fcurves) : [];
    },
  };
  return self;
}

function __B4TransformableBone(pose_bone) {
  const arm_object = pose_bone.id_data;
  const self = {
    kind: "bone",
    arm_object: arm_object,
    pose_bone: pose_bone,
    key_info_cache: null,
    matrix_world: function () {
      return arm_object.matrix_world.matmul(pose_bone.matrix);
    },
    set_matrix_world: function (C, matrix) {
      const arm_eval = arm_object.evaluated_get(C.view_layer.depsgraph);
      pose_bone.matrix = arm_eval.matrix_world.inverted().matmul(matrix);
    },
    set_matrix_world_autokey: function (C, matrix, p) {
      self.set_matrix_world(C, matrix);
      __b4_key_transformation(pose_bone, "GENERATED", p.use_location, p.use_rotation, p.use_scale,
        C.scene.frame_current, __b4_autokeying_options(C, true));
    },
    fcurves: function () {
      const bag = __b4_channelbag(arm_object);
      if (!bag) {
        return [];
      }
      const prefix = pose_bone.path_from_id() + ".";
      const out = [];
      for (const fcurve of bag.fcurves) {
        if (fcurve.data_path.startsWith(prefix)) {
          out.push(fcurve);
        }
      }
      return out;
    },
  };
  return self;
}

/* key_info: frame -> the dominant key type on this transformable's curves. */
function __b4_key_info(transformable) {
  if (transformable.key_info_cache !== null) {
    return transformable.key_info_cache;
  }
  const info = new Map();
  for (const fcurve of transformable.fcurves()) {
    for (const point of fcurve.keyframe_points) {
      const frame = point.co[0];
      if (point.type === "GENERATED" && info.has(frame)) {
        continue;
      }
      info.set(frame, point.type);
    }
  }
  transformable.key_info_cache = info;
  return info;
}

function __b4_fix_transformables(C) {
  if (C.mode === "OBJECT") {
    return __bl_selected_editable(C).map(function (ob) { return __B4TransformableObject(ob); });
  }
  return __b4_selected_pose_bones(C).map(function (bone) { return __B4TransformableBone(bone); });
}

function __b4_camera_matrix(C, camera_object) {
  const camera_eval = camera_object.evaluated_get(C.view_layer.depsgraph);
  return camera_eval.matrix_world.matmul(camera_object.calc_matrix_camera(C.view_layer.depsgraph).inverted());
}

function __b4_fix_poll(C) {
  if (!__b4_active_pose_bone(C) && !C.active_object) {
    return false;
  }
  if (C.mode !== "POSE" && C.mode !== "OBJECT") {
    return false;
  }
  return !!C.scene.camera;
}

__bl_register("object.fix_to_camera", {
  poll: function (C) {
    return __b4_fix_poll(C);
  },
  exec: function (C, D, p) {
    const transformables = __b4_fix_transformables(C);
    const restore_frame = C.scene.frame_current;
    const restore = [];
    for (const transformable of transformables) {
      restore.push([transformable, transformable.matrix_world()]);
    }
    const scene = C.scene;
    try {
      scene.frame_set(scene.frame_start, 0.0);
      let last_camera_name = scene.camera.name;
      let camera_matrix = __b4_camera_matrix(C, scene.camera);
      const matrices = new Map();
      for (const transformable of transformables) {
        matrices.set(transformable, __b4_inverted_safe(camera_matrix).matmul(transformable.matrix_world()));
      }
      let frame_start;
      let frame_end;
      if (scene.use_preview_range) {
        frame_start = scene.frame_preview_start;
        frame_end = scene.frame_preview_end;
      } else {
        frame_start = scene.frame_start;
        frame_end = scene.frame_end;
      }
      const step = scene.frame_step;
      for (let frame = frame_start; frame <= frame_end; frame += step) {
        scene.frame_set(frame, 0.0);
        camera_matrix = __b4_camera_matrix(C, scene.camera);
        const camera_inverse = __b4_inverted_safe(camera_matrix);
        if (scene.camera.name !== last_camera_name) {
          for (const transformable of transformables) {
            matrices.set(transformable, camera_inverse.matmul(transformable.matrix_world()));
          }
          last_camera_name = scene.camera.name;
        }
        for (const transformable of transformables) {
          if (transformable.kind === "object" && transformable.object.name === scene.camera.name) {
            continue;
          }
          const info = __b4_key_info(transformable);
          const key_type = info.has(frame) ? info.get(frame) : "";
          if (key_type !== "GENERATED" && key_type !== "") {
            matrices.set(transformable, camera_inverse.matmul(transformable.matrix_world()));
            continue;
          }
          transformable.set_matrix_world_autokey(C, camera_matrix.matmul(matrices.get(transformable)), p);
        }
      }
    } finally {
      scene.frame_set(Math.trunc(restore_frame), restore_frame - Math.trunc(restore_frame));
      for (const entry of restore) {
        entry[0].set_matrix_world(C, entry[1]);
      }
    }
    return ["FINISHED"];
  },
});

__bl_register("object.delete_fix_to_camera_keys", {
  poll: function (C) {
    return __b4_fix_poll(C);
  },
  exec: function (C) {
    const transformables = __b4_fix_transformables(C);
    const scene = C.scene;
    let frame_start;
    let frame_end;
    if (scene.use_preview_range) {
      frame_start = scene.frame_preview_start;
      frame_end = scene.frame_preview_end;
    } else {
      frame_start = scene.frame_start;
      frame_end = scene.frame_end;
    }
    for (const transformable of transformables) {
      for (const fcurve of transformable.fcurves()) {
        const points = fcurve.keyframe_points;
        const remove = [];
        for (const point of points) {
          if (point.type === "GENERATED" && point.co[0] >= frame_start && point.co[0] <= frame_end) {
            remove.push(point);
          }
        }
        remove.reverse();
        for (const point of remove) {
          points.remove(point, { fast: true });
        }
        points.handles_recalc();
      }
    }
    return ["FINISHED"];
  },
});

