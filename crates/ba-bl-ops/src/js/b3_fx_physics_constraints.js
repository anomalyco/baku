/*
 * Batch 3: the twelve headless-useful operators of startup/bl_operators/
 * {object_quick_effects, rigidbody, constraint, grease_pencil}.py, ported one-to-one onto the
 * RNA runtime. Comments name the stock function each block follows; every native operator the
 * stock body calls (cube_add, material_slot_add, particle_system_add, ...) runs through bpy.ops,
 * so its C code stays the reference and only the Python orchestration is JavaScript.
 */

/* --- shared -------------------------------------------------------------------------- */

function __bl_b3_bpy() {
  return __bl_bpy_();
}

/* The program's bpy carries app (build options, version, program path); the module's own bind
   carries data, context, ops and path, so the global the harness installs is where app is read. */
function __bl_b3_program_bpy() {
  const root = typeof globalThis === "object" && globalThis !== null ? globalThis : null;
  const bpy = root !== null && root.bpy !== undefined ? root.bpy : null;
  return bpy === null ? __bl_bpy_() : bpy;
}

/* bpy.app.build_options[name]: a run without the program's bpy is a ba engine, whose shim is
   built with the fluid and OpenVDB modifier. */
function __bl_b3_build_option(name) {
  const app = __bl_b3_program_bpy().app;
  if (app === undefined || app === null) {
    return true;
  }
  return !!app.build_options[name];
}

/* bpy_extras.object_utils is not needed here; obj == other is identity, which the wrapper cache
   makes true for one data-block, but names are compared so a missing handle never matches. */
function __bl_b3_same(a, b) {
  if (a === null || a === undefined || b === null || b === undefined) {
    return false;
  }
  return a.name === b.name;
}

/* obj_bb_minmax (object_quick_effects.py): the world-space bounds of an object's bound box. */
function __bl_b3_bb_minmax(obj, min_co, max_co) {
  const matrix = obj.matrix_world;
  for (let i = 0; i < 8; i++) {
    const corner = obj.bound_box[i];
    const bb = matrix.matmul(Vector([corner[0], corner[1], corner[2]]));
    for (let axis = 0; axis < 3; axis++) {
      if (bb[axis] < min_co[axis]) {
        min_co[axis] = bb[axis];
      }
      if (bb[axis] > max_co[axis]) {
        max_co[axis] = bb[axis];
      }
    }
  }
}

/* grid_location (object_quick_effects.py): node placement in the material's tree. */
function __bl_b3_grid_location(x, y) {
  return [x * 200.0, y * 150.0];
}

/* object_ensure_material (object_quick_effects.py): the first slot with a material, else a new
   material in that same slot (or appended to the data when there is no slot at all).

   The material this call creates is handed to undo.created_materials as its data-block, not by
   its name: a name Blender already used becomes "Explode Fade.001", so a rollback that looked the
   material up as "Explode Fade" would remove the caller's material (or nothing at all). */
function __bl_b3_object_ensure_material(obj, mat_name, undo) {
  let mat = null;
  let mat_slot = null;
  for (const slot of obj.material_slots) {
    mat_slot = slot;
    mat = slot.material;
    if (mat !== null) {
      break;
    }
  }
  if (mat === null) {
    mat = D.materials.new(mat_name);
    undo.created_materials.push(mat);
    mat.node_tree.nodes.clear();
    if (mat_slot !== null) {
      mat_slot.material = mat;
    } else {
      obj.data.materials.append(mat);
    }
  }
  return mat;
}

/* An operator's report({'ERROR'}, ...) + CANCELLED reaches a script as a RuntimeError whose
   message is "Error: <report>", so a port reports it the same way: by throwing that message. */
function __bl_b3_report_error(message) {
  throw new Error("Error: " + message + "\n");
}

/* bpy_prop_collection[index] raises IndexError past the end; the runtime's collection proxy
   reads past it as an absent item, so an item the stock body indexes is checked here. */
function __bl_b3_collection_item(coll, index) {
  const item = coll[index];
  if (item === null || item === undefined) {
    throw new Error("bpy_prop_collection[index]: index " + index + " out of range, size " + coll.length);
  }
  return item;
}

/* "name in collection", as bpy_prop_collection.__contains__ reads a name. */
function __bl_b3_in_collection(coll, name) {
  for (const item of coll) {
    if (item.name === name) {
      return true;
    }
  }
  return false;
}

/* --- object.quick_smoke (object_quick_effects.py, QuickSmoke) -------------------------- */

__bl_register("object.quick_smoke", {
  /* ObjectModeOperator.poll */
  poll: function (C) {
    return C.mode === "OBJECT";
  },
  exec: function (C, D, p) {
    const bpy = __bl_b3_bpy();
    if (!__bl_b3_build_option("fluid")) {
      __bl_b3_report_error("Built without Fluid modifier");
    }
    const mesh_objects = C.selected_objects.filter(function (obj) {
      return obj.type === "MESH";
    });
    const min_co = [100000.0, 100000.0, 100000.0];
    const max_co = [-100000.0, -100000.0, -100000.0];
    if (mesh_objects.length === 0) {
      __bl_b3_report_error("Select at least one mesh object");
    }
    for (const obj of mesh_objects) {
      const fluid = obj.modifiers.new("Fluid", "FLUID");
      fluid.fluid_type = "FLOW";
      fluid.flow_settings.flow_type = p.style;
      fluid.flow_settings.flow_behavior = "INFLOW";
      /* Use some surface distance for smoke emission. */
      fluid.flow_settings.surface_distance = 1.0;
      if (!p.show_flows) {
        obj.display_type = "WIRE";
      }
      __bl_b3_bb_minmax(obj, min_co, max_co);
    }
    /* Add the smoke domain object. */
    bpy.ops.mesh.primitive_cube_add({});
    const obj = C.active_object;
    obj.name = "Smoke Domain";
    /* Give the smoke some room above the flows. */
    obj.location = [
      0.5 * (max_co[0] + min_co[0]),
      0.5 * (max_co[1] + min_co[1]),
      0.5 * (max_co[2] + min_co[2]) + 1.0,
    ];
    obj.scale = [
      0.5 * (max_co[0] - min_co[0]) + 1.0,
      0.5 * (max_co[1] - min_co[1]) + 1.0,
      0.5 * (max_co[2] - min_co[2]) + 2.0,
    ];
    const fluid = obj.modifiers.new("Fluid", "FLUID");
    fluid.fluid_type = "DOMAIN";
    /* The default value leads to unstable simulations (see #126924). */
    fluid.domain_settings.cfl_condition = 4.0;
    /* Stock compares the style string to a set ({'FIRE', 'BOTH'}), which is never equal, so the
       domain's noise flag stays off even for fire; the membership tests below do fire, and are
       ported as such. */
    if (__bl_b3_build_option("openvdb")) {
      fluid.domain_settings.cache_data_format = "OPENVDB";
    }
    /* Setup material (Cycles and EEVEE). */
    bpy.ops.object.material_slot_add({});
    const mat = D.materials.new("Smoke Domain Material");
    obj.material_slots[0].material = mat;
    const tree = mat.node_tree;
    const nodes = tree.nodes;
    const links = tree.links;
    nodes.clear();
    const node_out = nodes.new({ type: "ShaderNodeOutputMaterial" });
    node_out.location = __bl_b3_grid_location(6, 1);
    const node_principled = nodes.new({ type: "ShaderNodeVolumePrincipled" });
    node_principled.location = __bl_b3_grid_location(4, 1);
    links.new(node_principled.outputs["Volume"], node_out.inputs["Volume"]);
    node_principled.inputs["Density"].default_value = 5.0;
    if (p.style === "FIRE" || p.style === "BOTH") {
      node_principled.inputs["Blackbody Intensity"].default_value = 1.0;
    }
    return ["FINISHED"];
  },
});

/* --- object.quick_liquid (object_quick_effects.py, QuickLiquid) ------------------------ */

__bl_register("object.quick_liquid", {
  /* QuickLiquid is a plain Operator (not ObjectModeOperator), so it polls true in every mode. */
  poll: function (C) {
    return true;
  },
  exec: function (C, D, p) {
    const bpy = __bl_b3_bpy();
    if (!__bl_b3_build_option("fluid")) {
      __bl_b3_report_error("Built without Fluid modifier");
    }
    const mesh_objects = C.selected_objects.filter(function (obj) {
      return obj.type === "MESH";
    });
    const min_co = [100000.0, 100000.0, 100000.0];
    const max_co = [-100000.0, -100000.0, -100000.0];
    if (mesh_objects.length === 0) {
      __bl_b3_report_error("Select at least one mesh object");
    }
    /* Set the shading type to wireframe so that liquid particles are visible. */
    const screen = C.screen;
    for (const area of screen.areas) {
      if (area.type === "VIEW_3D") {
        for (const space of area.spaces) {
          if (space.type === "VIEW_3D") {
            space.shading.type = "WIREFRAME";
          }
        }
      }
    }
    for (const obj of mesh_objects) {
      const fluid = obj.modifiers.new("Fluid", "FLUID");
      fluid.fluid_type = "FLOW";
      fluid.flow_settings.flow_type = "LIQUID";
      fluid.flow_settings.flow_behavior = "GEOMETRY";
      fluid.flow_settings.surface_distance = 0.0;
      if (!p.show_flows) {
        obj.display_type = "WIRE";
      }
      __bl_b3_bb_minmax(obj, min_co, max_co);
    }
    /* Add the liquid domain object. */
    bpy.ops.mesh.primitive_cube_add({ align: "WORLD" });
    const obj = C.active_object;
    obj.name = "Liquid Domain";
    obj.location = [
      0.5 * (max_co[0] + min_co[0]),
      0.5 * (max_co[1] + min_co[1]),
      0.5 * (max_co[2] + min_co[2]) - 1.0,
    ];
    obj.scale = [
      0.5 * (max_co[0] - min_co[0]) + 1.0,
      0.5 * (max_co[1] - min_co[1]) + 1.0,
      0.5 * (max_co[2] - min_co[2]) + 2.0,
    ];
    const fluid = obj.modifiers.new("Fluid", "FLUID");
    fluid.fluid_type = "DOMAIN";
    /* Set all domain borders to obstacle. */
    fluid.domain_settings.use_collision_border_front = true;
    fluid.domain_settings.use_collision_border_back = true;
    fluid.domain_settings.use_collision_border_right = true;
    fluid.domain_settings.use_collision_border_left = true;
    fluid.domain_settings.use_collision_border_top = true;
    fluid.domain_settings.use_collision_border_bottom = true;
    if (__bl_b3_build_option("openvdb")) {
      fluid.domain_settings.cache_data_format = "OPENVDB";
    }
    fluid.domain_settings.cache_mesh_format = "BOBJECT";
    /* Change the domain type; this also allocates and shows the particle system for FLIP. */
    fluid.domain_settings.domain_type = "LIQUID";
    fluid.domain_settings.color_ramp_field = "PHI";
    fluid.domain_settings.use_slice = true;
    fluid.domain_settings.display_thickness = 0.02;
    /* Make the domain smooth so it renders nicely. */
    bpy.ops.object.shade_smooth({});
    bpy.ops.object.material_slot_add({});
    const mat = D.materials.new("Liquid Domain Material");
    obj.material_slots[0].material = mat;
    const tree = mat.node_tree;
    const nodes = tree.nodes;
    const links = tree.links;
    nodes.clear();
    const node_out = nodes.new({ type: "ShaderNodeOutputMaterial" });
    node_out.location = __bl_b3_grid_location(6, 1);
    const node_glass = nodes.new({ type: "ShaderNodeBsdfGlass" });
    node_glass.location = __bl_b3_grid_location(4, 1);
    links.new(node_glass.outputs["BSDF"], node_out.inputs["Surface"]);
    node_glass.inputs["IOR"].default_value = 1.33;
    const node_absorption = nodes.new({ type: "ShaderNodeVolumeAbsorption" });
    node_absorption.location = __bl_b3_grid_location(4, 2);
    links.new(node_absorption.outputs["Volume"], node_out.inputs["Volume"]);
    node_absorption.inputs["Color"].default_value = [0.8, 0.9, 1.0, 1.0];
    return ["FINISHED"];
  },
});

/* --- object.quick_explode (object_quick_effects.py, QuickExplode) ---------------------- */

/* Everything object.quick_explode can change, recorded before the first write so a late failure
   puts the scene back rather than leaving half an effect behind:

     active            the active object (particle_system_remove sets it to each object)
     objects           per mesh object: its material slots, its modifiers, its UV layers
                       and its particle-system count
     materials         per material it edits: the node names, the active node and the surface
                       render method it found (a reused "Explode Fade" material gets nodes, links
                       and a render method, none of which the operator's own data owns)
     created_materials the material data-blocks this call made (never their names: a name already
                       in use is suffixed) */
function __bl_b3_explode_undo_new(C) {
  return {
    active: C.view_layer.objects.active,
    objects: [],
    materials: [],
    created_materials: [],
  };
}

/* The state of one mesh object before quick_explode touches it. */
function __bl_b3_explode_record_object(undo, obj) {
  const record = {
    obj: obj,
    particle_systems: obj.particle_systems.length,
    slots: [],
    modifiers: [],
    uv_layers: [],
  };
  for (const slot of obj.material_slots) {
    record.slots.push(slot.material);
  }
  for (const modifier of obj.modifiers) {
    record.modifiers.push(modifier.name);
  }
  for (const layer of obj.data.uv_layers) {
    record.uv_layers.push(layer.name);
  }
  undo.objects.push(record);
  return record;
}

/* The state of a material before quick_explode edits its node tree. One record per material: a
   shared "Explode Fade" material is edited once per object. */
function __bl_b3_explode_record_material(undo, material) {
  for (const record of undo.materials) {
    if (record.material === material) {
      return record;
    }
  }
  const nodes = material.node_tree.nodes;
  const record = {
    material: material,
    surface_render_method: material.surface_render_method,
    active: nodes.active === null || nodes.active === undefined ? null : nodes.active.name,
    nodes: [],
  };
  for (const node of nodes) {
    record.nodes.push(node.name);
  }
  undo.materials.push(record);
  return record;
}

/* The nodes a material has now that it did not have before. */
function __bl_b3_explode_new_nodes(record) {
  const out = [];
  for (const node of record.material.node_tree.nodes) {
    if (record.nodes.indexOf(node.name) < 0) {
      out.push(node.name);
    }
  }
  return out;
}

/* Undo object.quick_explode: the particle systems it added (Blender exposes no
   ParticleSystems.remove, so the object operator removes the active one, which the operator's own
   pre-check proves is one of ours), the modifiers and UV layers that were not there, the material
   slots it assigned, the materials it created, the nodes it added to a reused material and that
   material's render method, and the active object. Best effort: a warning names anything that
   could not be undone, so a rollback never claims more than it did. */
function __bl_b3_undo_explode(C, D, undo) {
  const bpy = __bl_b3_bpy();
  for (let i = undo.objects.length - 1; i >= 0; i--) {
    const record = undo.objects[i];
    const obj = record.obj;
    /* The particle systems: the object had none before (quick_explode refuses one that has), so
       every system on it now is this call's. */
    try {
      let guard = obj.particle_systems.length + 8;
      while (obj.particle_systems.length > record.particle_systems && guard-- > 0) {
        C.view_layer.objects.active = obj;
        bpy.ops.object.particle_system_remove({}, { object: obj });
      }
      if (obj.particle_systems.length > record.particle_systems) {
        __bl_report_warning(
          "Rollback: " + obj.name + " still has " +
          (obj.particle_systems.length - record.particle_systems) + " particle system(s)"
        );
      }
    } catch (error) {
      __bl_report_warning(
        "Rollback: could not remove the particle system of " + obj.name + ": " + error.message
      );
    }
    /* The modifiers that were not there before: the Explode modifier and the ParticleSystem
       modifier particle_system_add made. */
    try {
      const names = [];
      for (const modifier of obj.modifiers) {
        names.push(modifier.name);
      }
      for (const name of names) {
        if (record.modifiers.indexOf(name) >= 0) {
          continue;
        }
        const modifier = obj.modifiers.get(name);
        if (modifier) {
          obj.modifiers.remove(modifier);
        }
      }
    } catch (error) {
      __bl_report_warning(
        "Rollback: could not remove the modifiers of " + obj.name + ": " + error.message
      );
    }
    /* The UV layers that were not there before: the fade map the Explode modifier reads. */
    try {
      const names = [];
      for (const layer of obj.data.uv_layers) {
        names.push(layer.name);
      }
      for (const name of names) {
        if (record.uv_layers.indexOf(name) >= 0) {
          continue;
        }
        const layer = obj.data.uv_layers.get(name);
        if (layer) {
          obj.data.uv_layers.remove(layer);
        }
      }
    } catch (error) {
      __bl_report_warning(
        "Rollback: could not remove the fade UV map of " + obj.name + ": " + error.message
      );
    }
    /* The material slots, in place: every slot that existed gets its material back, and slots
       object_ensure_material appended to the data are taken off again. */
    try {
      const slots = obj.material_slots;
      const keep = record.slots.length;
      for (let index = 0; index < keep && index < slots.length; index++) {
        slots[index].material = record.slots[index];
      }
      let guard = slots.length + 8;
      while (slots.length > keep && guard-- > 0) {
        obj.data.materials.pop({ index: slots.length - 1 });
      }
      if (slots.length > keep) {
        __bl_report_warning(
          "Rollback: " + obj.name + " still has " + (slots.length - keep) + " material slot(s)"
        );
      }
    } catch (error) {
      __bl_report_warning(
        "Rollback: could not restore the material slots of " + obj.name + ": " + error.message
      );
    }
  }
  /* A reused material's node tree: remove the nodes this call added (their links go with them),
     put the active node and the render method back. */
  for (let i = undo.materials.length - 1; i >= 0; i--) {
    const record = undo.materials[i];
    try {
      const nodes = record.material.node_tree.nodes;
      const added = __bl_b3_explode_new_nodes(record);
      for (const name of added) {
        const node = nodes.get(name);
        if (node) {
          nodes.remove(node);
        }
      }
      record.material.surface_render_method = record.surface_render_method;
      if (record.active !== null) {
        const active = nodes.get(record.active);
        if (active) {
          nodes.active = active;
        }
      }
    } catch (error) {
      __bl_report_warning(
        "Rollback: could not restore the material '" + record.material.name + "': " + error.message
      );
    }
  }
  /* The materials this call made, after their slots and node trees are gone. */
  for (let i = undo.created_materials.length - 1; i >= 0; i--) {
    const material = undo.created_materials[i];
    try {
      if (material.users === 0) {
        D.materials.remove(material);
      } else {
        __bl_report_warning(
          "Rollback: the material '" + material.name + "' still has " + material.users + " user(s)"
        );
      }
    } catch (error) {
      __bl_report_warning(
        "Rollback: could not remove the material '" + material.name + "': " + error.message
      );
    }
  }
  /* The operator's own context side effect: particle_system_remove made each object active. */
  try {
    if (undo.active !== null && undo.active !== undefined) {
      C.view_layer.objects.active = undo.active;
    }
  } catch (error) {
    __bl_report_warning("Rollback: could not restore the active object: " + error.message);
  }
}

__bl_register("object.quick_explode", {
  poll: function (C) {
    return C.mode === "OBJECT";
  },
  exec: function (C, D, p) {
    const bpy = __bl_b3_bpy();
    const obj_act = C.active_object;
    /* Every prerequisite is checked before the first write, so a request Blender cannot satisfy
       changes nothing. */
    if (obj_act === null || obj_act.type !== "MESH") {
      __bl_b3_report_error("Active object is not a mesh");
    }
    const mesh_objects = C.selected_objects.filter(function (obj) {
      return obj.type === "MESH" && !__bl_b3_same(obj, obj_act);
    });
    mesh_objects.unshift(obj_act);
    /* Stock resets its own style property when the two-object blend is asked for with another
       count; the reset is operator state only, so the scene effect is just the cancellation. */
    if (p.style === "BLEND" && mesh_objects.length !== 2) {
      __bl_b3_report_error("Select two mesh objects");
    }
    for (const obj of mesh_objects) {
      if (obj.particle_systems.length > 0) {
        __bl_b3_report_error("Object '" + obj.name + "' already has a particle system");
      }
    }
    let from_obj = null;
    let to_obj = null;
    if (p.style === "BLEND") {
      from_obj = mesh_objects[1];
      to_obj = mesh_objects[0];
    }
    /* Everything a later step can invalidate is recorded before the first write, so a failure
       puts the scene back instead of leaving a particle system, a slot, a node or a material that
       the call did not finish making. */
    const undo = __bl_b3_explode_undo_new(C);
    try {
      for (const obj of mesh_objects) {
        __bl_b3_explode_record_object(undo, obj);
        bpy.ops.object.particle_system_add({}, { object: obj });
        const systems = obj.particle_systems;
        const psys = systems[systems.length - 1];
        const settings = psys.settings;
        settings.count = p.amount;
        /* Set frame end first, to prevent frame start clamping. */
        settings.frame_end = p.frame_end - p.frame_duration;
        settings.frame_start = p.frame_start;
        settings.lifetime = p.frame_duration;
        settings.normal_factor = p.velocity;
        settings.render_type = "NONE";
        const explode = obj.modifiers.new("Explode", "EXPLODE");
        explode.use_edge_cut = true;
        if (p.fade) {
          explode.show_dead = false;
          const uv = obj.data.uv_layers.new({ name: "Explode fade" });
          explode.particle_uv = uv.name;
          const mat = __bl_b3_object_ensure_material(obj, "Explode Fade", undo);
          /* A material the scene already had keeps its nodes: record them before this call adds
             its own, so the rollback removes exactly those and restores what it changed. */
          __bl_b3_explode_record_material(undo, mat);
          mat.surface_render_method = "DITHERED";
          const nodes = mat.node_tree.nodes;
          const links = mat.node_tree.links;
          const node_out_mat = nodes.new({ type: "ShaderNodeOutputMaterial" });
          const node_surface = nodes.new({ type: "ShaderNodeBsdfPrincipled" });
          nodes.active = node_out_mat;
          const node_x = node_surface.location[0];
          const node_y = node_surface.location[1] - 400.0;
          let offset_x = 200.0;
          node_out_mat.location[0] = node_x + node_surface.width + offset_x;
          const node_mix = nodes.new({ type: "ShaderNodeMixShader" });
          node_mix.location = [node_x - offset_x, node_y];
          links.new(node_surface.outputs[0], node_mix.inputs[1]);
          links.new(node_mix.outputs["Shader"], node_out_mat.inputs["Surface"]);
          offset_x += 200.0;
          const node_trans = nodes.new({ type: "ShaderNodeBsdfTransparent" });
          node_trans.location = [node_x - offset_x, node_y];
          links.new(node_trans.outputs["BSDF"], node_mix.inputs[2]);
          offset_x += 200.0;
          const node_ramp = nodes.new({ type: "ShaderNodeValToRGB" });
          node_ramp.location = [node_x - offset_x, node_y];
          offset_x += 200.0;
          links.new(node_ramp.outputs["Alpha"], node_mix.inputs["Fac"]);
          const color_ramp = node_ramp.color_ramp;
          color_ramp.elements[0].color[3] = 0.0;
          color_ramp.elements[1].color[3] = 1.0;
          if (p.style === "BLEND") {
            color_ramp.elements[0].position = 0.333;
            color_ramp.elements[1].position = 0.666;
            if (__bl_b3_same(obj, to_obj)) {
              /* Reverse ramp alpha. */
              color_ramp.elements[0].color[3] = 1.0;
              color_ramp.elements[1].color[3] = 0.0;
            }
          }
          const node_sep = nodes.new({ type: "ShaderNodeSeparateXYZ" });
          node_sep.location = [node_x - offset_x, node_y];
          offset_x += 200.0;
          links.new(node_sep.outputs["X"], node_ramp.inputs["Fac"]);
          const node_uv = nodes.new({ type: "ShaderNodeUVMap" });
          node_uv.location = [node_x - offset_x, node_y];
          node_uv.uv_map = uv.name;
          links.new(node_uv.outputs["UV"], node_sep.inputs["Vector"]);
        }
        if (p.style === "BLEND") {
          settings.physics_type = "KEYED";
          settings.use_emit_random = false;
          settings.rotation_mode = "NOR";
          /* Stock wraps both calls in temp_override(particle_system=psys), because
             particle.new_target acts on the particle system in context; the runtime's override
             carries the same member, so the two targets really are added. */
          bpy.ops.particle.new_target({}, { active_object: obj, particle_system: psys.name });
          bpy.ops.particle.new_target({}, { active_object: obj, particle_system: psys.name });
          const targets = psys.targets;
          if (targets.length < 2) {
            __bl_b3_report_error("Could not add the two blend targets to '" + obj.name + "'");
          }
          if (__bl_b3_same(obj, from_obj)) {
            __bl_b3_collection_item(targets, 1).object = to_obj;
          } else {
            __bl_b3_collection_item(targets, 0).object = from_obj;
            settings.normal_factor = -p.velocity;
            explode.show_unborn = false;
            explode.show_dead = true;
          }
        } else {
          settings.factor_random = p.velocity;
          settings.angular_velocity_factor = p.velocity / 10.0;
        }
      }
    } catch (error) {
      __bl_b3_undo_explode(C, D, undo);
      throw error;
    }
    return ["FINISHED"];
  },
});

/* --- object.quick_fur (object_quick_effects.py, QuickFur) ----------------------------- */

/* The datafiles directory bpy.utils.system_resource('DATAFILES') names: bpy.utils is a Python
   module script.run does not have, so the directory is read first where the environment says an
   install keeps it (BLENDER_SYSTEM_DATAFILES, BLENDER_SYSTEM_RESOURCES: the
   runtime installed those before the first operator ran), then beside the program
   (<bin>/../lib/<major.minor>/datafiles, the baku layout) or as Blender's own release keeps it
   (<bin>/../<major.minor>/datafiles). */
function __bl_b3_datafiles() {
  const roots = __bl_datafile_roots();
  const app = __bl_b3_program_bpy().app;
  if (app === undefined || app === null) {
    if (roots.length === 0) {
      throw new Error("bpy.app is not reachable: the datafiles directory cannot be found");
    }
    return roots;
  }
  const version = String(app.version_string).split(".").slice(0, 2).join(".");
  const program = String(app.binary_path);
  const dir = program.slice(0, program.lastIndexOf("/"));
  return roots.concat([
    dir + "/../lib/" + version + "/datafiles",
    dir + "/../" + version + "/datafiles",
    dir + "/" + version + "/datafiles",
  ]);
}

/* bpy.data.libraries.load(...) as the stock body reads it: the node groups, in the order asked
   for, linked from the first datafiles candidate that has the file. */
function __bl_b3_load_hair_node_groups(names) {
  let last = null;
  for (const base of __bl_b3_datafiles()) {
    try {
      const loaded = D.libraries.load(base + "/assets/nodes/procedural_hair_node_assets.blend", {
        node_groups: names,
        link: true,
      });
      return loaded.node_groups;
    } catch (error) {
      last = error;
    }
  }
  throw last;
}

__bl_register("object.quick_fur", {
  poll: function (C) {
    return C.mode === "OBJECT";
  },
  exec: function (C, D, p) {
    const bpy = __bl_b3_bpy();
    /* poll does not check for selected meshes (that would break redo), so execute does. */
    const mesh_objects = C.selected_objects.filter(function (obj) {
      return obj.type === "MESH";
    });
    if (mesh_objects.length === 0) {
      __bl_b3_report_error("Select at least one mesh object");
    }
    let count;
    if (p.density === "LOW") {
      count = 1000;
    } else if (p.density === "MEDIUM") {
      count = 10000;
    } else {
      count = 100000;
    }
    const pairs = [
      ["generate", "Generate Hair Curves"],
      ["interpolate", "Interpolate Hair Curves"],
      ["radius", "Set Hair Curve Profile"],
    ];
    if (p.use_noise) {
      pairs.push(["noise", "Hair Curves Noise"]);
    }
    if (p.use_frizz) {
      pairs.push(["frizz", "Frizz Hair Curves"]);
    }
    const names = [];
    for (const pair of pairs) {
      names.push(pair[1]);
    }
    const loaded = __bl_b3_load_hair_node_groups(names);
    /* For convenient name lookups, as stock builds its {id.name: id} map. */
    const by_name = new Map();
    for (const group of loaded) {
      by_name.set(group.name, group);
    }
    const node_groups = {};
    for (const name of names) {
      const group = by_name.get(name);
      if (group === undefined) {
        throw new Error("KeyError: '" + name + "'");
      }
      node_groups[name] = group;
    }
    const material = D.materials.new("Fur Material");
    let mesh_with_zero_area = false;
    let mesh_missing_uv_map = false;
    let modifier_apply_error = false;
    let modifier_apply_message = "";
    for (const mesh_object of mesh_objects) {
      const mesh = mesh_object.data;
      if (mesh.uv_layers.length === 0) {
        mesh_missing_uv_map = true;
        continue;
      }
      /* context.temp_override(active_object=mesh_object): the new hair curves are made for the
         active mesh, and the operator leaves the new curves object active. */
      C.view_layer.objects.active = mesh_object;
      bpy.ops.object.curves_empty_hair_add({});
      const curves_object = C.active_object;
      const curves = curves_object.data;
      curves.materials.append(material);
      let area = 0.0;
      for (const poly of mesh.polygons) {
        area += poly.area;
      }
      let density;
      if (area === 0.0) {
        mesh_with_zero_area = true;
        density = 10;
      } else {
        density = count / area;
      }
      const generate_modifier = curves_object.modifiers.new("Generate", "NODES");
      generate_modifier.node_group = node_groups["Generate Hair Curves"];
      generate_modifier.properties.inputs.Input_12.value = true;
      generate_modifier.properties.inputs.Input_20.value = p.length;
      generate_modifier.properties.inputs.Input_22.value = material;
      generate_modifier.properties.inputs.Input_15.value = density * 0.01;
      const radius_modifier = curves_object.modifiers.new("Set Hair Curve Profile", "NODES");
      radius_modifier.node_group = node_groups["Set Hair Curve Profile"];
      radius_modifier.properties.inputs.Input_3.value = p.radius;
      const interpolate_modifier = curves_object.modifiers.new("Interpolate Hair Curves", "NODES");
      interpolate_modifier.node_group = node_groups["Interpolate Hair Curves"];
      interpolate_modifier.properties.inputs.Input_12.value = true;
      interpolate_modifier.properties.inputs.Input_15.value = density;
      interpolate_modifier.properties.inputs.Input_17.value = p.view_percentage;
      interpolate_modifier.properties.inputs.Input_24.value = true;
      if (p.use_noise) {
        const noise_modifier = curves_object.modifiers.new("Hair Curves Noise", "NODES");
        noise_modifier.node_group = node_groups["Hair Curves Noise"];
      }
      if (p.use_frizz) {
        const frizz_modifier = curves_object.modifiers.new("Frizz Hair Curves", "NODES");
        frizz_modifier.node_group = node_groups["Frizz Hair Curves"];
      }
      if (p.apply_hair_guides) {
        try {
          bpy.ops.object.modifier_apply({ modifier: generate_modifier.name }, { object: curves_object });
        } catch (error) {
          /* Stock reports a WARNING and keeps going, leaving the modifier unapplied. It is kept
             for the report below instead of being swallowed here. */
          modifier_apply_error = true;
          modifier_apply_message = error && error.message ? String(error.message) : String(error);
        }
      }
      curves_object.modifiers.move(0, curves_object.modifiers.length - 1);
      for (const modifier of curves_object.modifiers) {
        if (modifier.show_group_selector !== undefined) {
          modifier.show_group_selector = false;
        }
      }
    }
    /* The three warnings stock reports ("Mesh has no face area", "Mesh UV map required",
       "Unable to apply \"Generate\" modifier"). script.run has no report list, so they go to
       the runtime's warning log: the run's result.warnings carries them (bpy.ops forwards the
       call's list), and the program can read the same list with bl_ops.warnings(). A caller sees
       what stock would have told the user instead of a silent FINISHED. */
    if (mesh_missing_uv_map) {
      __bl_report_warning("Mesh UV map required for object.quick_fur");
    }
    if (mesh_with_zero_area) {
      __bl_report_warning("Mesh has no face area; hair density falls back to 10");
    }
    if (modifier_apply_error && !mesh_with_zero_area) {
      __bl_report_warning("Unable to apply \"Generate\" modifier: " + modifier_apply_message);
    }
    return ["FINISHED"];
  },
});

/* --- rigidbody.object_settings_copy (rigidbody.py, CopyRigidbodySettings) -------------- */

/* CopyRigidbodySettings._attrs: every rigid body setting the operator copies. */
const __bl_b3_rigidbody_attrs = [
  "type",
  "kinematic",
  "mass",
  "collision_shape",
  "use_margin",
  "collision_margin",
  "friction",
  "restitution",
  "use_deactivation",
  "use_start_deactivated",
  "deactivate_linear_velocity",
  "deactivate_angular_velocity",
  "linear_damping",
  "angular_damping",
  "collision_collections",
  "mesh_source",
  "use_deform",
  "enabled",
];

__bl_register("rigidbody.object_settings_copy", {
  poll: function (C) {
    const obj = C.object;
    return !!(obj && obj.rigid_body);
  },
  exec: function (C, D) {
    const bpy = __bl_b3_bpy();
    const obj_act = C.object;
    /* Deselect all non-mesh objects and objects that already have a rigid body attached. */
    const rb_objects = [];
    for (const o of C.selected_objects) {
      if (o.type !== "MESH" || o.rigid_body) {
        o.select_set(false);
        if (o.rigid_body) {
          rb_objects.push(o);
        }
      }
    }
    bpy.ops.rigidbody.objects_add({});
    /* Ensure that the rigid body objects we deselected are selected again. */
    for (const o of rb_objects) {
      o.select_set(true);
    }
    const objects = C.selected_objects;
    if (objects.length > 0) {
      const rb_from = obj_act.rigid_body;
      for (const o of objects) {
        const rb_to = o.rigid_body;
        if (__bl_b3_same(o, obj_act)) {
          continue;
        }
        for (const attr of __bl_b3_rigidbody_attrs) {
          rb_to[attr] = rb_from[attr];
        }
      }
    }
    return ["FINISHED"];
  },
});

/* --- rigidbody.bake_to_keyframes (rigidbody.py, BakeToKeyframes) ----------------------- */

/* anim_utils.action_get_channelbag_for_slot: the channelbag of the action a slot drives. */
function __bl_b3_channelbag_for_slot(action, slot) {
  if (action === null || action === undefined || slot === null || slot === undefined) {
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

/* Euler compatibility: the representation nearest the previous frame's angles, as
   mat.to_euler(mode, previous_euler) leaves it (compatible_eul wraps the rotation into 180
   degrees of the previous one). */
function __bl_b3_compatible_euler(e, previous) {
  const out = [e[0], e[1], e[2]];
  const two_pi = 2.0 * Math.PI;
  for (let i = 0; i < 3; i++) {
    let value = out[i];
    while (value - previous[i] > Math.PI) {
      value -= two_pi;
    }
    while (value - previous[i] < -Math.PI) {
      value += two_pi;
    }
    out[i] = value;
  }
  return out;
}

__bl_register("rigidbody.bake_to_keyframes", {
  poll: function (C) {
    const obj = C.object;
    return !!(obj && obj.rigid_body);
  },
  exec: function (C, D, p) {
    const bpy = __bl_b3_bpy();
    const scene = C.scene;
    /* Both halves of the current frame: a bake must leave the scene on exactly the frame it found,
       subframe included. */
    const frame_orig = scene.frame_current;
    const subframe_orig = scene.frame_subframe;
    /* A range that samples nothing is refused before a single rigid body is removed: an empty
       bake would otherwise take the simulation away and key no frame at all. */
    if (p.frame_end < p.frame_start) {
      __bl_b3_report_error(
        "End frame " + p.frame_end + " is before start frame " + p.frame_start + ": no frame to bake"
      );
    }
    const frames_full = [];
    const frames_step = [];
    for (let f = p.frame_start; f <= p.frame_end; f++) {
      frames_full.push(f);
      if ((f - p.frame_start) % p.step === 0) {
        frames_step.push(f);
      }
    }
    if (frames_step.length === 0) {
      __bl_b3_report_error(
        "No frame to bake between " + p.frame_start + " and " + p.frame_end +
        " with step " + p.step
      );
    }
    /* Filter the selection: only active rigid bodies are baked. */
    for (const obj of C.selected_objects) {
      if (!obj.rigid_body || obj.rigid_body.type !== "ACTIVE") {
        obj.select_set(false);
      }
    }
    const objects = C.selected_objects.slice();
    try {
      /* Stock's empty selection bakes nothing and leaves the simulation alone: no rigid body is
         removed, and the finally still puts the frame back. */
      if (objects.length === 0) {
        return ["FINISHED"];
      }
      const bake = [];
      /* Store the transformation data; start at the scene start frame so the simulation runs from
         the beginning. */
      for (const f of frames_full) {
        scene.frame_set(f);
        if (frames_step.indexOf(f) >= 0) {
          const mat = {};
          for (let i = 0; i < objects.length; i++) {
            mat[i] = objects[i].matrix_world.copy();
          }
          bake.push(mat);
        }
      }
      /* Apply the transformations as keyframes. */
      for (let i = 0; i < frames_step.length; i++) {
        scene.frame_set(frames_step[i]);
        for (let j = 0; j < objects.length; j++) {
          const obj = objects[j];
          let mat = bake[i][j];
          /* Convert the world-space transform to parent space, so parented objects do not get
             offset after baking. */
          if (obj.parent) {
            mat = obj.matrix_parent_inverse.inverted().matmul(obj.parent.matrix_world.inverted()).matmul(mat);
          }
          obj.location = mat.to_translation();
          const rot_mode = obj.rotation_mode;
          if (rot_mode === "QUATERNION") {
            const q1 = obj.rotation_quaternion;
            const q2 = mat.to_quaternion();
            /* Make the quaternion compatible with the previous one. */
            if (q1.dot(q2) < 0.0) {
              obj.rotation_quaternion = [-q2[0], -q2[1], -q2[2], -q2[3]];
            } else {
              obj.rotation_quaternion = q2;
            }
          } else if (rot_mode === "AXIS_ANGLE") {
            /* There is no better way: the quaternion's axis and angle, with the angle first. */
            const aa = mat.to_quaternion().to_axis_angle();
            obj.rotation_axis_angle = [aa[1], aa[0][0], aa[0][1], aa[0][2]];
          } else {
            const euler = mat.to_euler(rot_mode);
            obj.rotation_euler = __bl_b3_compatible_euler(euler, obj.rotation_euler.toArray());
          }
        }
        /* Stock's keyframe_insert_by_name(type='BUILTIN_KSI_LocRot') is a UI keying-set
           operator; a native port keys the same channels directly: location and the object's
           rotation channel, all indices, at the baked frame. */
        for (const keyed of objects) {
          keyed.keyframe_insert("location", -1, frames_step[i]);
          const key_rot_mode = keyed.rotation_mode;
          if (key_rot_mode === "QUATERNION") {
            keyed.keyframe_insert("rotation_quaternion", -1, frames_step[i]);
          } else if (key_rot_mode === "AXIS_ANGLE") {
            keyed.keyframe_insert("rotation_axis_angle", -1, frames_step[i]);
          } else {
            keyed.keyframe_insert("rotation_euler", -1, frames_step[i]);
          }
        }
      }
      /* Remove the baked objects from the simulation. */
      bpy.ops.rigidbody.objects_remove({});
      /* Clean up the keyframes. */
      for (const obj of objects) {
        const adt = obj.animation_data;
        if (adt === null || adt === undefined) {
          continue;
        }
        const channelbag = __bl_b3_channelbag_for_slot(adt.action, adt.action_slot);
        if (!channelbag) {
          continue;
        }
        for (const fcu of channelbag.fcurves) {
          const keyframe_points = fcu.keyframe_points;
          let i = 1;
          /* Remove unneeded keyframes. */
          while (i < keyframe_points.length - 1) {
            const val_prev = keyframe_points[i - 1].co[1];
            const val_next = keyframe_points[i + 1].co[1];
            const val = keyframe_points[i].co[1];
            if (Math.abs(val - val_prev) + Math.abs(val - val_next) < 0.0001) {
              keyframe_points.remove(keyframe_points[i]);
            } else {
              i++;
            }
          }
          /* Use linear interpolation for better visual results. */
          for (const keyframe of keyframe_points) {
            keyframe.interpolation = "LINEAR";
          }
        }
      }
    } finally {
      /* Return to the frame we started on, subframe and all, on every path: the sampling and the
         keying move the scene, and a failure in between must not leave it on a bake frame. */
      scene.frame_set(frame_orig, subframe_orig);
    }
    return ["FINISHED"];
  },
});

/* --- rigidbody.connect (rigidbody.py, ConnectRigidBodies) ------------------------------ */

function __bl_b3_add_rb_constraint(C, p, object1, object2) {
  const bpy = __bl_b3_bpy();
  if (__bl_b3_same(object1, object2)) {
    return;
  }
  let loc;
  if (p.pivot_type === "ACTIVE") {
    loc = object1.location.copy();
  } else if (p.pivot_type === "SELECTED") {
    loc = object2.location.copy();
  } else {
    loc = object1.location.add(object2.location).mul(0.5);
  }
  const ob = D.objects.new("Constraint", null);
  ob.location = loc;
  C.scene.collection.objects.link(ob);
  C.view_layer.objects.active = ob;
  ob.select_set(true);
  bpy.ops.rigidbody.constraint_add({});
  const con_obj = C.active_object;
  con_obj.empty_display_type = "ARROWS";
  const con = con_obj.rigid_body_constraint;
  con.type = p.con_type;
  con.object1 = object1;
  con.object2 = object2;
}

__bl_register("rigidbody.connect", {
  poll: function (C) {
    const obj = C.object;
    return !!(obj && obj.rigid_body);
  },
  exec: function (C, D, p) {
    const bpy = __bl_b3_bpy();
    const view_layer = C.view_layer;
    const objects = C.selected_objects.slice();
    const obj_act = C.active_object;
    let change = false;
    if (p.connection_pattern === "CHAIN_DISTANCE") {
      const objs_sorted = [obj_act];
      const objects_tmp = C.selected_objects.slice();
      const at = objects_tmp.findIndex(function (o) {
        return __bl_b3_same(o, obj_act);
      });
      if (at >= 0) {
        objects_tmp.splice(at, 1);
      }
      let last_obj = obj_act;
      while (objects_tmp.length > 0) {
        const last = last_obj.location;
        objects_tmp.sort(function (a, b) {
          return last.sub(a.location).length - last.sub(b.location).length;
        });
        last_obj = objects_tmp.shift();
        objs_sorted.push(last_obj);
      }
      for (let i = 1; i < objs_sorted.length; i++) {
        __bl_b3_add_rb_constraint(C, p, objs_sorted[i - 1], objs_sorted[i]);
        change = true;
      }
    } else {
      /* SELECTED_TO_ACTIVE */
      for (const obj of objects) {
        __bl_b3_add_rb_constraint(C, p, obj_act, obj);
        change = true;
      }
    }
    if (change) {
      /* Restore the selection. */
      bpy.ops.object.select_all({ action: "DESELECT" });
      for (const obj of objects) {
        obj.select_set(true);
      }
      view_layer.objects.active = obj_act;
      return ["FINISHED"];
    }
    return ["CANCELLED"];
  },
});

/* --- constraint.* (constraint.py) ----------------------------------------------------- */

/* getattr(context, "constraint", None): stock asks for the constraint the UI context carries,
   which a background (and script.run's) context does not. */
function __bl_b3_context_constraint(C) {
  const constraint = C.constraint;
  return constraint === undefined ? null : constraint;
}

__bl_register("constraint.add_target", {
  poll: function (C) {
    return !!__bl_b3_context_constraint(C);
  },
  exec: function (C) {
    C.constraint.targets.new();
    return ["FINISHED"];
  },
});

__bl_register("constraint.remove_target", {
  poll: function (C) {
    return !!__bl_b3_context_constraint(C);
  },
  exec: function (C, D, p) {
    const tgts = C.constraint.targets;
    tgts.remove(tgts[p.index]);
    return ["FINISHED"];
  },
});

__bl_register("constraint.normalize_target_weights", {
  poll: function (C) {
    return !!__bl_b3_context_constraint(C);
  },
  exec: function (C) {
    const tgts = C.constraint.targets;
    let total = 0.0;
    for (const target of tgts) {
      total += target.weight;
    }
    if (total > 0.0) {
      for (const target of tgts) {
        target.weight = target.weight / total;
      }
    }
    return ["FINISHED"];
  },
});

__bl_register("constraint.disable_keep_transform", {
  poll: function (C) {
    const constraint = __bl_b3_context_constraint(C);
    return !!constraint && constraint.influence > 0.0;
  },
  exec: function (C) {
    /* Disable the constraint while maintaining the visual transform. This works most of the
       time, but when there are multiple constraints active there could still be one that
       overrides the visual transform; increasing the influence afterwards may move the object
       when the constraint is additive rather than replacing the transform entirely. */
    const is_bone_constraint = C.space_data.context === "BONE_CONSTRAINT";
    const ob = C.object;
    let mat;
    let bone = null;
    if (is_bone_constraint) {
      bone = C.pose_bone;
      mat = ob.matrix_world.matmul(bone.matrix);
    } else {
      mat = ob.matrix_world.copy();
    }
    C.constraint.influence = 0.0;
    if (is_bone_constraint) {
      bone.matrix = ob.matrix_world.inverted().matmul(mat);
    } else {
      ob.matrix_world = mat;
    }
    return ["FINISHED"];
  },
});

/* --- grease_pencil.relative_layer_mask_add (grease_pencil.py) ------------------------- */

__bl_register("grease_pencil.relative_layer_mask_add", {
  poll: function (C) {
    const obj = C.active_object;
    return (
      obj !== null &&
      obj !== undefined &&
      obj.is_editable &&
      obj.type === "GREASEPENCIL" &&
      obj.data.layers.active !== null &&
      obj.data.layers.active !== undefined &&
      obj.data.is_editable
    );
  },
  exec: function (C, D, p) {
    const bpy = __bl_b3_bpy();
    const obj = C.active_object;
    const active_layer = obj.data.layers.active;
    let masking_layer;
    if (p.mode === "ABOVE") {
      masking_layer = active_layer.next_node;
    } else {
      masking_layer = active_layer.prev_node;
    }
    if (masking_layer === null || masking_layer === undefined || masking_layer.__type !== "GreasePencilLayer") {
      __bl_b3_report_error("No layer found");
    }
    if (__bl_b3_in_collection(active_layer.mask_layers, masking_layer.name)) {
      __bl_b3_report_error("Layer is already added as a mask");
    }
    bpy.ops.grease_pencil.layer_mask_add({ name: masking_layer.name });
    active_layer.use_masks = true;
    return ["FINISHED"];
  },
});
