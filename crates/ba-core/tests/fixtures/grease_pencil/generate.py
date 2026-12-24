import bpy
import math
import os
import sys

OUT = os.environ.get("GP_FIXTURE_OUT", os.path.dirname(os.path.abspath(__file__)))
os.makedirs(OUT, exist_ok=True)

def reset_scene(width=512, height=512, bg=(0.05, 0.05, 0.07, 1.0), view_transform="Standard", ortho=False, ortho_scale=6.0):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_EEVEE'
    sc.render.resolution_x = width
    sc.render.resolution_y = height
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGBA'
    sc.view_settings.view_transform = view_transform
    sc.view_settings.look = 'None'
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    sc.frame_start = 1
    sc.frame_end = 20
    sc.frame_set(1)

    world = bpy.data.worlds.new("World")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg_node = nt.nodes.get("Background")
    if bg_node:
        bg_node.inputs["Color"].default_value = bg
        bg_node.inputs["Strength"].default_value = 1.0

    cam_data = bpy.data.cameras.new("Camera")
    if ortho:
        cam_data.type = 'ORTHO'
        cam_data.ortho_scale = ortho_scale
    else:
        cam_data.type = 'PERSP'
        cam_data.lens = 50.0
        cam_data.sensor_width = 36.0
    cam_ob = bpy.data.objects.new("Camera", cam_data)
    sc.collection.objects.link(cam_ob)
    cam_ob.location = (0.0, -8.0, 0.0)
    cam_ob.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    sc.camera = cam_ob
    return sc, cam_ob

def make_gp_mat(name, stroke_rgba=(0, 0, 0, 1), fill_rgba=(0, 0, 0, 0), show_stroke=True, show_fill=False):
    mat = bpy.data.materials.new(name)
    bpy.data.materials.create_gpencil_data(mat)
    gp = mat.grease_pencil
    gp.color = stroke_rgba
    gp.fill_color = fill_rgba
    gp.show_stroke = show_stroke
    gp.show_fill = show_fill
    return mat

def ensure_attr(drawing, name, data_type, domain):
    a = drawing.attributes.get(name)
    if a is None:
        a = drawing.attributes.new(name=name, type=data_type, domain=domain)
    return a

def add_stroke(drawing, pts, radii=0.06, opacities=1.0, vcols=None, cyclic=False,
               mat_idx=0, fill_id=0, hide_stroke=False, fill_color=None,
               start_cap=0, end_cap=0, curve_type='POLY', miter_angle=None):
    c_idx = len(drawing.strokes)
    drawing.add_strokes([len(pts)])
    st = drawing.strokes[c_idx]
    st.cyclic = cyclic
    st.material_index = mat_idx
    st.start_cap = start_cap
    st.end_cap = end_cap
    if curve_type == 'POLY':
        drawing.set_types(type='POLY', indices=[c_idx])
    elif curve_type == 'CATMULL_ROM':
        drawing.set_types(type='CATMULL_ROM', indices=[c_idx])
    for i, p in enumerate(pts):
        pt = st.points[i]
        pt.position = p
        pt.radius = radii[i] if isinstance(radii, (list, tuple)) else radii
        pt.opacity = opacities[i] if isinstance(opacities, (list, tuple)) else opacities
        if vcols is not None:
            pt.vertex_color = vcols[i]
    if fill_color is not None:
        st.fill_color = fill_color
    if fill_id != 0:
        a = ensure_attr(drawing, "fill_id", 'INT', 'CURVE')
        a.data[c_idx].value = fill_id
    if hide_stroke:
        a = ensure_attr(drawing, "hide_stroke", 'BOOLEAN', 'CURVE')
        a.data[c_idx].value = True
    if miter_angle is not None:
        a = ensure_attr(drawing, "miter_angle", 'FLOAT', 'POINT')
        start = drawing.curve_offsets[c_idx].value
        for i in range(len(pts)):
            a.data[start + i].value = miter_angle
    return c_idx

def star_pts(cx, cz, r_out, r_in, n=5, y=0.0):
    pts = []
    for i in range(n * 2):
        a = math.pi / 2.0 + i * math.pi / n
        r = r_out if i % 2 == 0 else r_in
        pts.append((cx + r * math.cos(a), y, cz + r * math.sin(a)))
    return pts

def circle_pts(cx, cz, r, n=24, y=0.0):
    return [(cx + r * math.cos(2 * math.pi * i / n), y, cz + r * math.sin(2 * math.pi * i / n)) for i in range(n)]

def save_and_render(name, frames=(1,)):
    sc = bpy.context.scene
    sc.frame_set(frames[0])
    blend_path = os.path.join(OUT, f"{name}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path, compress=True)
    for f in frames:
        sc.frame_set(f)
        out_png = os.path.join(OUT, f"{name}_f{f:02d}_ref.png")
        sc.render.filepath = out_png
        bpy.ops.render.render(write_still=True)
        print(f"RENDERED {out_png}")

# 1. gp_strokes_fills.blend
def build_strokes_fills():
    sc, _ = reset_scene(512, 512, bg=(0.04, 0.04, 0.06, 1.0), ortho=True, ortho_scale=6.0)
    gp = bpy.data.grease_pencils.new("GP_Main")
    gp.stroke_depth_order = '2D'
    ob = bpy.data.objects.new("GP_Main", gp)
    sc.collection.objects.link(ob)
    ob.use_grease_pencil_lights = False

    m_star = make_gp_mat("Star", (0.95, 0.85, 0.1, 1.0), (0.85, 0.2, 0.15, 1.0), True, True)
    m_donut = make_gp_mat("Donut", (0.1, 0.9, 0.9, 1.0), (0.15, 0.45, 0.85, 1.0), True, True)
    m_green = make_gp_mat("Green", (0.15, 0.85, 0.3, 1.0), (0.1, 0.6, 0.2, 0.6), True, True)
    m_white = make_gp_mat("White", (0.9, 0.9, 0.9, 1.0), (0.9, 0.9, 0.9, 1.0), True, True)
    m_magenta = make_gp_mat("Magenta", (0.9, 0.15, 0.75, 1.0), (0.9, 0.15, 0.75, 1.0), True, True)
    for m in (m_star, m_donut, m_green, m_white, m_magenta):
        gp.materials.append(m)

    # Layer 0: Fills (bottom)
    l_fills = gp.layers.new("Fills")
    l_fills.use_lights = False
    d0 = l_fills.frames.new(1).drawing
    # Concave 5-point star (top-left)
    add_stroke(d0, star_pts(-1.5, 1.2, 1.05, 0.42, 5), radii=0.05, cyclic=True, mat_idx=0, fill_id=1)
    # Donut (outer + hole sharing fill_id=2) (top-right)
    add_stroke(d0, circle_pts(1.5, 1.2, 0.95, 32), radii=0.04, cyclic=True, mat_idx=1, fill_id=2)
    add_stroke(d0, list(reversed(circle_pts(1.5, 1.2, 0.42, 24))), radii=0.04, cyclic=True, mat_idx=1, fill_id=2)
    # Fill-only concave L-shape with fill_color override (bottom-left)
    l_pts = [(-2.4, 0, -0.4), (-1.7, 0, -0.4), (-1.7, 0, -1.6), (-0.8, 0, -1.6), (-0.8, 0, -2.3), (-2.4, 0, -2.3)]
    add_stroke(d0, l_pts, radii=0.04, cyclic=True, mat_idx=2, fill_id=3, hide_stroke=True, fill_color=(0.2, 0.8, 0.5, 0.75))

    # Layer group with visible child + layer transform
    grp = gp.layer_groups.new("StrokeGroup")
    l_strokes = gp.layers.new("Strokes")
    l_strokes.use_lights = False
    gp.layers.move_to_group(l_strokes, grp) if hasattr(gp.layers, "move_to_group") else None
    l_strokes.translation = (0.0, 0.0, 0.0)
    d1 = l_strokes.frames.new(1).drawing
    # Round cap stroke with varying radius (bottom-right, upper)
    add_stroke(d1, [(0.2, 0, -0.6), (1.2, 0, -0.6), (2.2, 0, -0.6)],
               radii=[0.06, 0.22, 0.10], mat_idx=3, start_cap=0, end_cap=0)
    # Flat cap stroke with varying opacity (bottom-right, middle)
    add_stroke(d1, [(0.2, 0, -1.35), (1.2, 0, -1.35), (2.2, 0, -1.35)],
               radii=0.18, opacities=[1.0, 0.5, 0.15], mat_idx=3, start_cap=1, end_cap=1)
    # Vertex-colored polyline with sharp corners (bottom-right, lower)
    add_stroke(d1, [(0.2, 0, -2.2), (0.85, 0, -1.8), (1.55, 0, -2.4), (2.25, 0, -1.9)],
               radii=0.10,
               vcols=[(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.3, 1.0, 1.0), (1.0, 1.0, 0.0, 1.0)],
               mat_idx=3, start_cap=0, end_cap=1)

    # Layer 2: Semi-transparent overlay layer (tests layer opacity + 2D draw order over star)
    l_over = gp.layers.new("Overlay")
    l_over.use_lights = False
    l_over.opacity = 0.55
    l_over.translation = (0.15, 0.0, -0.1)
    d2 = l_over.frames.new(1).drawing
    add_stroke(d2, [(-2.2, 0, 1.2), (-0.8, 0, 1.2)], radii=0.22, mat_idx=4, start_cap=0, end_cap=0)

    # Layer 3: Hidden layer (must NOT render!)
    l_hid = gp.layers.new("Hidden")
    l_hid.hide = True
    dh = l_hid.frames.new(1).drawing
    add_stroke(dh, [(-3.0, 0, 0.0), (3.0, 0, 0.0)], radii=0.5, mat_idx=4)

    save_and_render("gp_strokes_fills", frames=(1,))

# 2. gp_animated.blend (held frames, keyframe switch, blank keyframe, 3D depth order)
def build_animated():
    sc, _ = reset_scene(256, 256, bg=(0.02, 0.02, 0.02, 1.0), ortho=True, ortho_scale=4.0)
    gp = bpy.data.grease_pencils.new("GP_Anim")
    ob = bpy.data.objects.new("GP_Anim", gp)
    sc.collection.objects.link(ob)
    ob.use_grease_pencil_lights = False

    m_r = make_gp_mat("Red", (1.0, 0.1, 0.1, 1.0), (1.0, 0.1, 0.1, 1.0), True, True)
    m_g = make_gp_mat("Green", (0.1, 1.0, 0.1, 1.0), (0.1, 1.0, 0.1, 1.0), True, True)
    m_b = make_gp_mat("Blue", (0.1, 0.3, 1.0, 1.0), (0.1, 0.3, 1.0, 1.0), True, True)
    for m in (m_r, m_g, m_b):
        gp.materials.append(m)

    layer = gp.layers.new("Anim")
    layer.use_lights = False
    # Frame 1..4: red square left
    d1 = layer.frames.new(1).drawing
    add_stroke(d1, [(-1.4, 0, -0.6), (-0.2, 0, -0.6), (-0.2, 0, 0.6), (-1.4, 0, 0.6)],
               radii=0.05, cyclic=True, mat_idx=0, fill_id=1)
    # Frame 5..7: green triangle center
    d5 = layer.frames.new(5).drawing
    add_stroke(d5, [(-0.8, 0, -0.7), (0.8, 0, -0.7), (0.0, 0, 0.9)],
               radii=0.05, cyclic=True, mat_idx=1, fill_id=1)
    # Frame 8..9: blank keyframe
    layer.frames.new(8)
    # Frame 10+: blue circle right
    d10 = layer.frames.new(10).drawing
    add_stroke(d10, circle_pts(0.8, 0.0, 0.7, 20), radii=0.05, cyclic=True, mat_idx=2, fill_id=1)

    save_and_render("gp_animated", frames=(1, 3, 5, 8, 10))

# 3. gp_lights.blend (use_lights off vs on)
def build_lights():
    sc, _ = reset_scene(256, 256, bg=(0.05, 0.05, 0.1, 1.0), ortho=True, ortho_scale=5.0)
    sun_d = bpy.data.lights.new("Sun", type='SUN')
    sun_d.energy = 2.5
    sun_d.color = (1.0, 0.7, 0.4)
    sun_ob = bpy.data.objects.new("Sun", sun_d)
    sc.collection.objects.link(sun_ob)
    # Shine along +Y (from camera side, slightly angled)
    sun_ob.rotation_euler = (math.radians(70.0), 0.0, math.radians(20.0))

    gp = bpy.data.grease_pencils.new("GP_Lights")
    ob = bpy.data.objects.new("GP_Lights", gp)
    sc.collection.objects.link(ob)
    ob.use_grease_pencil_lights = True

    m_w = make_gp_mat("White", (0.8, 0.8, 0.8, 1.0), (0.8, 0.8, 0.8, 1.0), True, True)
    gp.materials.append(m_w)

    l_unlit = gp.layers.new("Unlit")
    l_unlit.use_lights = False
    du = l_unlit.frames.new(1).drawing
    add_stroke(du, [(-2.0, 0, -1.0), (-0.3, 0, -1.0), (-0.3, 0, 1.0), (-2.0, 0, 1.0)],
               radii=0.06, cyclic=True, mat_idx=0, fill_id=1)

    l_lit = gp.layers.new("Lit")
    l_lit.use_lights = True
    dl = l_lit.frames.new(1).drawing
    add_stroke(dl, [(0.3, 0, -1.0), (2.0, 0, -1.0), (2.0, 0, 1.0), (0.3, 0, 1.0)],
               radii=0.06, cyclic=True, mat_idx=0, fill_id=1)

    save_and_render("gp_lights", frames=(1,))

# 4. gp_modifiers.blend (deterministic modifiers: Mirror, Array, Offset, Thickness, Opacity, Tint, Subdiv, Smooth, Time, Lattice, Armature, Noise)
def build_modifiers():
    sc, _ = reset_scene(512, 512, bg=(0.03, 0.03, 0.04, 1.0), ortho=True, ortho_scale=6.0)
    m_base = make_gp_mat("Base", (0.9, 0.9, 0.9, 1.0), (0.2, 0.6, 0.9, 1.0), True, True)

    def new_gp(name):
        gp = bpy.data.grease_pencils.new(name)
        gp.materials.append(m_base)
        ob = bpy.data.objects.new(name, gp)
        sc.collection.objects.link(ob)
        ob.use_grease_pencil_lights = False
        l = gp.layers.new("L")
        l.use_lights = False
        return ob, gp, l

    # Mirror + Thickness + Tint (top row)
    ob1, _, l1 = new_gp("GP_MirrorThickTint")
    d = l1.frames.new(1).drawing
    add_stroke(d, [(-2.2, 0, 1.8), (-1.2, 0, 2.3), (-0.5, 0, 1.8)], radii=0.04)
    mod_m = ob1.modifiers.new("Mirror", 'GREASE_PENCIL_MIRROR')
    mod_m.use_axis_x = True
    mod_t = ob1.modifiers.new("Thick", 'GREASE_PENCIL_THICKNESS')
    mod_t.thickness_factor = 2.5
    mod_ti = ob1.modifiers.new("Tint", 'GREASE_PENCIL_TINT')
    mod_ti.color = (1.0, 0.25, 0.1)
    mod_ti.factor = 0.8

    # Array + Offset + Opacity (middle-top)
    ob2, _, l2 = new_gp("GP_ArrayOffsetOpac")
    d = l2.frames.new(1).drawing
    add_stroke(d, [(-2.2, 0, 0.6), (-1.7, 0, 0.6), (-1.7, 0, 1.1), (-2.2, 0, 1.1)],
               radii=0.03, cyclic=True, fill_id=1)
    mod_a = ob2.modifiers.new("Array", 'GREASE_PENCIL_ARRAY')
    mod_a.count = 4
    mod_a.use_relative_offset = False
    mod_a.use_constant_offset = True
    mod_a.constant_offset = (1.1, 0.0, 0.0)
    mod_o = ob2.modifiers.new("Offset", 'GREASE_PENCIL_OFFSET')
    mod_o.location = (0.2, 0.0, 0.1)
    mod_op = ob2.modifiers.new("Opacity", 'GREASE_PENCIL_OPACITY')
    mod_op.color_factor = 0.6

    # Subdiv + Smooth (middle-bottom)
    ob3, _, l3 = new_gp("GP_SubdivSmooth")
    d = l3.frames.new(1).drawing
    add_stroke(d, [(-2.2, 0, -0.4), (-1.4, 0, 0.2), (-0.6, 0, -0.4), (0.2, 0, 0.2)], radii=0.07)
    mod_s = ob3.modifiers.new("Subdiv", 'GREASE_PENCIL_SUBDIV')
    mod_s.level = 2
    mod_sm = ob3.modifiers.new("Smooth", 'GREASE_PENCIL_SMOOTH')
    mod_sm.factor = 0.8
    mod_sm.step = 2

    # Time (FIX to frame 5) (middle-bottom right)
    ob4, _, l4 = new_gp("GP_Time")
    d1 = l4.frames.new(1).drawing
    add_stroke(d1, [(1.0, 0, -0.4), (2.2, 0, -0.4)], radii=0.08)
    d5 = l4.frames.new(5).drawing
    add_stroke(d5, [(1.0, 0, -0.5), (1.6, 0, 0.2), (2.2, 0, -0.5)], radii=0.08, cyclic=True, fill_id=1)
    mod_tm = ob4.modifiers.new("Time", 'GREASE_PENCIL_TIME')
    mod_tm.mode = 'FIX'
    mod_tm.offset = 5

    # Lattice (bottom-left)
    lat_d = bpy.data.lattices.new("Lat")
    lat_d.points_u = 2
    lat_d.points_v = 2
    lat_d.points_w = 2
    lat_ob = bpy.data.objects.new("Lat", lat_d)
    sc.collection.objects.link(lat_ob)
    lat_ob.location = (-1.3, 0.0, -1.5)
    lat_ob.scale = (1.6, 1.0, 1.0)
    # Shift top-right lattice points upward
    for p in lat_d.points:
        if p.co[0] > 0:
            p.co_deform = (p.co[0], p.co[1], p.co[2] + 0.5)
    ob5, _, l5 = new_gp("GP_Lattice")
    d = l5.frames.new(1).drawing
    add_stroke(d, [(-2.0, 0, -1.5), (-1.3, 0, -1.5), (-0.6, 0, -1.5)], radii=0.08)
    mod_l = ob5.modifiers.new("Lattice", 'GREASE_PENCIL_LATTICE')
    mod_l.object = lat_ob
    mod_l.strength = 1.0

    # Armature (bottom-right)
    arm_d = bpy.data.armatures.new("Arm")
    arm_ob = bpy.data.objects.new("Arm", arm_d)
    sc.collection.objects.link(arm_ob)
    arm_ob.location = (1.0, 0.0, -1.8)
    bpy.context.view_layer.objects.active = arm_ob
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm_d.edit_bones.new("Bone")
    eb.head = (0.0, 0.0, 0.0)
    eb.tail = (1.0, 0.0, 0.0)
    bpy.ops.object.mode_set(mode='OBJECT')
    pb = arm_ob.pose.bones["Bone"]
    pb.rotation_mode = 'XYZ'
    pb.rotation_euler = (math.radians(35.0), 0.0, 0.0)
    bpy.context.view_layer.update()

    ob6, gp6, l6 = new_gp("GP_Armature")
    d = l6.frames.new(1).drawing
    add_stroke(d, [(1.0, 0, -1.8), (1.5, 0, -1.8), (2.0, 0, -1.8)], radii=0.08)
    ob6.vertex_groups.new(name="Bone")
    d.set_vertex_weights(vertex_group_name="Bone", indices=[0, 1, 2], weights=[1.0, 1.0, 1.0])
    mod_ar = ob6.modifiers.new("Armature", 'GREASE_PENCIL_ARMATURE')
    mod_ar.object = arm_ob

    save_and_render("gp_modifiers", frames=(1,))

# 5. gp_3d_order.blend (perspective camera + 3D stroke depth order + noise modifier fixture)
def build_3d_order():
    sc, _ = reset_scene(256, 256, bg=(0.03, 0.03, 0.03, 1.0), ortho=False)
    gp = bpy.data.grease_pencils.new("GP_3D")
    gp.stroke_depth_order = '3D'
    ob = bpy.data.objects.new("GP_3D", gp)
    sc.collection.objects.link(ob)
    ob.use_grease_pencil_lights = False
    m_r = make_gp_mat("Red", (1.0, 0.1, 0.1, 1.0), (0, 0, 0, 0), True, False)
    m_b = make_gp_mat("Blue", (0.1, 0.4, 1.0, 1.0), (0, 0, 0, 0), True, False)
    gp.materials.append(m_r)
    gp.materials.append(m_b)
    l = gp.layers.new("L3D")
    l.use_lights = False
    d = l.frames.new(1).drawing
    # Stroke 0 (Red) is CLOSER to camera (y = -1.0) than Stroke 1 (Blue, y = +1.0).
    # In 3D depth order, Red MUST appear in front of Blue even though Blue is drawn later!
    add_stroke(d, [(-1.5, -1.0, 0.0), (1.5, -1.0, 0.0)], radii=0.22, mat_idx=0)
    add_stroke(d, [(0.0, 1.0, -1.5), (0.0, 1.0, 1.5)], radii=0.22, mat_idx=1)
    save_and_render("gp_3d_order", frames=(1,))

# 6. gp_noise.blend (for parser/eval test of Noise modifier)
def build_noise():
    sc, _ = reset_scene(128, 128, bg=(0.0, 0.0, 0.0, 1.0), ortho=True, ortho_scale=4.0)
    gp = bpy.data.grease_pencils.new("GP_Noise")
    gp.materials.append(make_gp_mat("W", (1, 1, 1, 1)))
    ob = bpy.data.objects.new("GP_Noise", gp)
    sc.collection.objects.link(ob)
    ob.use_grease_pencil_lights = False
    l = gp.layers.new("L")
    l.use_lights = False
    d = l.frames.new(1).drawing
    add_stroke(d, [(-1.5 + 0.3 * i, 0.0, 0.0) for i in range(11)], radii=0.06)
    mn = ob.modifiers.new("Noise", 'GREASE_PENCIL_NOISE')
    mn.factor = 1.0
    mn.factor_thickness = 0.5
    mn.factor_strength = 0.3
    mn.noise_scale = 0.5
    mn.use_random = True
    mn.step = 2
    mn.seed = 42
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "gp_noise.blend"), compress=True)
    print("SAVED gp_noise.blend")

build_strokes_fills()
build_animated()
build_lights()
build_modifiers()
build_3d_order()
build_noise()
print("ALL DONE")
