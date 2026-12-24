"""Generate Blender 5.3 modifier edge-case parity fixtures and ground-truth JSON."""
import json
import math
import os
import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.path.join(OUT_DIR, "modifier_parity_lib.blend")
MAIN_PATH = os.path.join(OUT_DIR, "modifier_parity.blend")
JSON_PATH = os.path.join(OUT_DIR, "modifier_parity_expected.json")


def make_box(name, size=2.0, loc=(0, 0, 0), smooth=True, stretch=None):
    bpy.ops.mesh.primitive_cube_add(size=size, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    ob.data.name = name + "Mesh"
    if stretch is not None:
        sx, sy, sz = stretch
        for v in ob.data.vertices:
            if v.co.x > 0:
                v.co.x *= sx
            if v.co.y > 0:
                v.co.y *= sy
            if v.co.z > 0:
                v.co.z *= sz
    ob.data.polygons.foreach_set("use_smooth", [smooth] * len(ob.data.polygons))
    ob.data.update()
    return ob


def make_l_prism(name, loc=(0, 0, 0)):
    # Simple closed L-shaped prism with a 270-deg reflex edge and 90-deg convex edges.
    pts = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    verts = [(x, y, 0.0) for x, y in pts] + [(x, y, 1.5) for x, y in pts]
    n = len(pts)
    faces = [list(reversed(range(n))), list(range(n, 2 * n))]
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j, n + i])
    me = bpy.data.meshes.new(name + "Mesh")
    me.from_pydata(verts, [], faces)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    bpy.context.scene.collection.objects.link(ob)
    return ob


def make_rigged_limb(name, arm_ob, loc=(0, 0, 0)):
    bm = bmesh.new()
    rings = 13
    segs = 12
    radius = 0.35
    height = 2.0
    ring_verts = []
    for r in range(rings):
        z = height * r / (rings - 1)
        row = []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            row.append(bm.verts.new((radius * math.cos(a), radius * math.sin(a), z)))
        ring_verts.append(row)
    for r in range(rings - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((
                ring_verts[r][s],
                ring_verts[r][sn],
                ring_verts[r + 1][sn],
                ring_verts[r + 1][s],
            ))
    me = bpy.data.meshes.new(name + "Mesh")
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    bpy.context.scene.collection.objects.link(ob)
    vg_lo = ob.vertex_groups.new(name="Lower")
    vg_hi = ob.vertex_groups.new(name="Upper")
    vg_mask = ob.vertex_groups.new(name="Mask")
    for v in me.vertices:
        t = max(0.0, min(1.0, (v.co.z - 0.6) / 0.8))
        if t < 1.0:
            vg_lo.add([v.index], 1.0 - t, "REPLACE")
        if t > 0.0:
            vg_hi.add([v.index], t, "REPLACE")
        # Mask strongest near the elbow, partial on one side.
        mw = max(0.0, 1.0 - abs(v.co.z - 1.0) / 0.7)
        if v.co.x >= -0.05:
            vg_mask.add([v.index], mw, "REPLACE")
    am = ob.modifiers.new("Arm", "ARMATURE")
    am.object = arm_ob
    return ob


def mesh_volume(me):
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    vol = bm.calc_volume(signed=True)
    bm.free()
    return float(vol)


def build_library():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat_cut = bpy.data.materials.new("MatCutter")
    lcol = bpy.data.collections.new("LibCutters")
    bpy.context.scene.collection.children.link(lcol)
    lsub = bpy.data.collections.new("LibSub")
    lcol.children.link(lsub)

    c1 = make_box("LibBox1", size=0.8, loc=(1.0, 0.0, 0.0), smooth=False)
    c1.data.materials.append(mat_cut)
    for c in list(c1.users_collection):
        c.objects.unlink(c1)
    lcol.objects.link(c1)

    c2 = make_box("LibBox2", size=0.6, loc=(-1.0, 0.0, 0.0), smooth=False)
    c2.data.materials.append(mat_cut)
    arr = c2.modifiers.new("Arr", "ARRAY")
    arr.count = 2
    arr.use_relative_offset = False
    arr.use_constant_offset = True
    arr.constant_offset_displace = (0.0, 0.0, 0.5)
    c2.location = (-1.0, 0.0, -0.3)
    # Keep the two array copies disjoint so the cutter is strictly manifold.
    arr.constant_offset_displace = (0.0, 0.0, 0.8)
    for c in list(c2.users_collection):
        c.objects.unlink(c2)
    lsub.objects.link(c2)

    solo = make_box("LibSoloCutter", size=0.8, loc=(0.0, 1.0, 0.0), smooth=False)
    solo.data.materials.append(mat_cut)

    bpy.ops.wm.save_as_mainfile(filepath=LIB_PATH, compress=True)


def build_main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    targets = []

    mat_base = bpy.data.materials.new("MatBase")
    mat_cut = bpy.data.materials.new("MatCutter")

    # ---- 1. WeightedNormal ----
    def add_wn_box(name, smooth=True, with_fi=True, with_vg=False, sharp_edge=False):
        ob = make_box(name, size=2.0, smooth=smooth, stretch=(3.0, 2.0, 1.0))
        if with_fi:
            attr = ob.data.attributes.new("__mod_weightednormals_faceweight", "INT", "FACE")
            attr.data.foreach_set("value", [-16384, 16384, 16384, 0, 0, 0])
        if with_vg:
            vg = ob.vertex_groups.new(name="G")
            vg.add([0], 0.0, "REPLACE")
            vg.add([1], 0.25, "REPLACE")
            vg.add([2], 0.5, "REPLACE")
            vg.add([3], 1.0, "REPLACE")
        if sharp_edge:
            ob.data.edges[0].use_edge_sharp = True
            ob.data.edges[3].use_edge_sharp = True
        ob.data.update()
        return ob

    ob = add_wn_box("WN_FaceArea_FI")
    m = ob.modifiers.new("WN", "WEIGHTED_NORMAL")
    m.mode = "FACE_AREA"; m.weight = 50; m.use_face_influence = True
    targets.append((ob.name, "exact_normals"))

    ob = add_wn_box("WN_CornerAngle_FI")
    m = ob.modifiers.new("WN", "WEIGHTED_NORMAL")
    m.mode = "CORNER_ANGLE"; m.weight = 75; m.thresh = 0.05; m.use_face_influence = True
    targets.append((ob.name, "exact_normals"))

    ob = add_wn_box("WN_FaceAngle_FI")
    m = ob.modifiers.new("WN", "WEIGHTED_NORMAL")
    m.mode = "FACE_AREA_WITH_ANGLE"; m.weight = 25; m.use_face_influence = True
    targets.append((ob.name, "exact_normals"))

    ob = add_wn_box("WN_VGroup", smooth=False, with_fi=False, with_vg=True)
    m = ob.modifiers.new("WN", "WEIGHTED_NORMAL")
    m.mode = "FACE_AREA"; m.weight = 50; m.vertex_group = "G"
    targets.append((ob.name, "exact_normals"))

    ob = add_wn_box("WN_VGroup_Inv", smooth=True, with_fi=False, with_vg=True)
    m = ob.modifiers.new("WN", "WEIGHTED_NORMAL")
    m.mode = "FACE_AREA"; m.weight = 60; m.vertex_group = "G"; m.invert_vertex_group = True
    targets.append((ob.name, "exact_normals"))

    ob = add_wn_box("WN_KeepSharp_FI_VG", smooth=True, with_fi=True, with_vg=True, sharp_edge=True)
    m = ob.modifiers.new("WN", "WEIGHTED_NORMAL")
    m.mode = "FACE_AREA_WITH_ANGLE"; m.weight = 50; m.keep_sharp = True
    m.use_face_influence = True; m.vertex_group = "G"
    targets.append((ob.name, "exact_normals"))

    ob = add_wn_box("WN_MissingVG", smooth=True, with_fi=False, with_vg=True)
    m = ob.modifiers.new("WN", "WEIGHTED_NORMAL")
    m.mode = "FACE_AREA"; m.vertex_group = "DoesNotExist"
    targets.append((ob.name, "exact_normals"))

    ob = make_box("WN_AfterBevel_FSTR", size=2.0, smooth=True, stretch=(2.0, 1.5, 1.0))
    bm = ob.modifiers.new("Bev", "BEVEL")
    bm.width = 0.15; bm.segments = 2; bm.limit_method = "NONE"; bm.face_strength_mode = "FSTR_AFFECTED"
    wn = ob.modifiers.new("WN", "WEIGHTED_NORMAL")
    wn.use_face_influence = True; wn.keep_sharp = True
    targets.append((ob.name, "exact_normals"))

    # ---- 2. Boolean ----
    col_cut = bpy.data.collections.new("Cutters")
    col_sub = bpy.data.collections.new("CuttersSub")
    col_deep = bpy.data.collections.new("CuttersDeep")
    scene.collection.children.link(col_cut)
    col_cut.children.link(col_sub)
    col_sub.children.link(col_deep)

    def put_in(ob, col):
        for c in list(ob.users_collection):
            c.objects.unlink(ob)
        col.objects.link(ob)
        ob.hide_render = True

    c_a = make_box("CutA", size=0.8, loc=(1.0, 0.0, 0.0), smooth=False)
    c_a.data.materials.append(mat_cut)
    put_in(c_a, col_cut)
    c_b = make_box("CutB", size=0.8, loc=(-1.0, 0.0, 0.0), smooth=False)
    c_b.data.materials.append(mat_cut)
    put_in(c_b, col_sub)
    c_c = make_box("CutC", size=0.6, loc=(0.0, 1.0, 0.0), smooth=False)
    c_c.data.materials.append(mat_cut)
    put_in(c_c, col_deep)

    for name, op, solver in [
        ("Bool_Nested_Diff", "DIFFERENCE", "EXACT"),
        ("Bool_Nested_Union", "UNION", "MANIFOLD"),
    ]:
        ob = make_box(name, size=2.0, smooth=False)
        ob.data.materials.append(mat_base)
        ob.data.materials.append(mat_cut)
        m = ob.modifiers.new("Bool", "BOOLEAN")
        m.operand_type = "COLLECTION"; m.collection = col_cut
        m.operation = op; m.solver = solver
        targets.append((ob.name, "boolean"))

    col_isect = bpy.data.collections.new("IsectCutters")
    col_isect_sub = bpy.data.collections.new("IsectSub")
    scene.collection.children.link(col_isect)
    col_isect.children.link(col_isect_sub)
    ci1 = make_box("Isect1", size=2.0, loc=(0.5, 0.0, 0.0), smooth=False)
    put_in(ci1, col_isect)
    ci2 = make_box("Isect2", size=2.0, loc=(0.0, 0.5, 0.0), smooth=False)
    put_in(ci2, col_isect_sub)
    ob = make_box("Bool_Nested_Isect", size=2.0, smooth=False)
    m = ob.modifiers.new("Bool", "BOOLEAN")
    m.operand_type = "COLLECTION"; m.collection = col_isect
    m.operation = "INTERSECT"; m.solver = "EXACT"
    targets.append((ob.name, "boolean"))

    col_mod = bpy.data.collections.new("ModCutters")
    scene.collection.children.link(col_mod)
    cm1 = make_box("ModCutArr", size=0.6, loc=(1.0, 0.0, 0.0), smooth=False)
    arr = cm1.modifiers.new("Arr", "ARRAY")
    arr.count = 2; arr.use_relative_offset = False; arr.use_constant_offset = True
    arr.constant_offset_displace = (-2.0, 0.0, 0.0)
    put_in(cm1, col_mod)
    cm2 = make_box("ModCutBev", size=0.6, loc=(0.0, 0.0, 1.0), smooth=False)
    bv = cm2.modifiers.new("Bev", "BEVEL")
    bv.width = 0.08; bv.segments = 1; bv.limit_method = "NONE"
    put_in(cm2, col_mod)
    ob = make_box("Bool_ModCutter", size=2.0, smooth=False)
    m = ob.modifiers.new("Bool", "BOOLEAN")
    m.operand_type = "COLLECTION"; m.collection = col_mod
    m.operation = "DIFFERENCE"; m.solver = "EXACT"
    targets.append((ob.name, "boolean"))

    ob = make_box("Bool_FloatSolver", size=2.0, smooth=False)
    m = ob.modifiers.new("Bool", "BOOLEAN")
    m.operand_type = "OBJECT"; m.object = c_a
    m.operation = "DIFFERENCE"; m.solver = "FLOAT"
    targets.append((ob.name, "boolean"))

    # Linked collection & linked object (relative path so fixture is portable)
    with bpy.data.libraries.load(LIB_PATH, link=True, relative=False) as (df, dt):
        dt.collections = ["LibCutters"]
        dt.objects = ["LibSoloCutter"]
    for lib in bpy.data.libraries:
        lib.filepath = "//modifier_parity_lib.blend"
    scene.collection.objects.link(dt.objects[0])
    dt.objects[0].hide_render = True

    ob = make_box("Bool_LinkedCol", size=2.0, smooth=False)
    ob.data.materials.append(mat_base)
    ob.data.materials.append(mat_cut)
    m = ob.modifiers.new("Bool", "BOOLEAN")
    m.operand_type = "COLLECTION"; m.collection = dt.collections[0]
    m.operation = "DIFFERENCE"; m.solver = "EXACT"
    targets.append((ob.name, "boolean"))

    ob = make_box("Bool_LinkedObj", size=2.0, smooth=False)
    ob.data.materials.append(mat_base)
    ob.data.materials.append(mat_cut)
    m = ob.modifiers.new("Bool", "BOOLEAN")
    m.operand_type = "OBJECT"; m.object = dt.objects[0]
    m.operation = "DIFFERENCE"; m.solver = "EXACT"
    targets.append((ob.name, "boolean"))

    # ---- 3. CorrectiveSmooth on bent rigged 2-bone limb ----
    arm_data = bpy.data.armatures.new("LimbArm")
    arm_ob = bpy.data.objects.new("LimbArm", arm_data)
    scene.collection.objects.link(arm_ob)
    bpy.context.view_layer.objects.active = arm_ob
    bpy.ops.object.mode_set(mode="EDIT")
    b_lo = arm_data.edit_bones.new("Lower")
    b_lo.head = (0, 0, 0); b_lo.tail = (0, 0, 1.0)
    b_hi = arm_data.edit_bones.new("Upper")
    b_hi.head = (0, 0, 1.0); b_hi.tail = (0, 0, 2.0)
    b_hi.parent = b_lo; b_hi.use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")

    cs_specs = [
        ("CS_Orco_Simple", dict(rest_source="ORCO", smooth_type="SIMPLE", factor=0.5, iterations=10, scale=1.0)),
        ("CS_Orco_LenWeight", dict(rest_source="ORCO", smooth_type="LENGTH_WEIGHTED", factor=0.4, iterations=8, scale=0.85)),
        ("CS_Bind_Simple", dict(rest_source="BIND", smooth_type="SIMPLE", factor=0.5, iterations=10, scale=1.0)),
        ("CS_Bind_LenWeight_Pin_VG", dict(rest_source="BIND", smooth_type="LENGTH_WEIGHTED", factor=0.5, iterations=6, scale=1.2, use_pin_boundary=True, vertex_group="Mask")),
        ("CS_Bind_VG_Inv", dict(rest_source="BIND", smooth_type="SIMPLE", factor=0.6, iterations=5, scale=1.0, vertex_group="Mask", invert_vertex_group=True)),
        ("CS_OnlySmooth_Pin", dict(rest_source="ORCO", smooth_type="SIMPLE", factor=0.5, iterations=5, use_only_smooth=True, use_pin_boundary=True)),
    ]
    for name, kw in cs_specs:
        ob = make_rigged_limb(name, arm_ob)
        cs = ob.modifiers.new("CS", "CORRECTIVE_SMOOTH")
        for k, v in kw.items():
            setattr(cs, k, v)
        if kw.get("rest_source") == "BIND":
            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.correctivesmooth_bind(modifier="CS")
        targets.append((name, "positions"))

    # Now bend the upper bone by 75 degrees!
    pb = arm_ob.pose.bones["Upper"]
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = Euler((math.radians(75.0), 0.0, 0.0), "XYZ")
    bpy.context.view_layer.update()

    # ---- 4. Bevel ----
    ob = make_box("Bev_Harden_Cube_S2", size=2.0, smooth=True)
    m = ob.modifiers.new("B", "BEVEL")
    m.width = 0.2; m.segments = 2; m.limit_method = "NONE"; m.harden_normals = True
    targets.append((ob.name, "exact_normals"))

    ob = make_box("Bev_Harden_Cube_S3_P7", size=2.0, smooth=True)
    m = ob.modifiers.new("B", "BEVEL")
    m.width = 0.2; m.segments = 3; m.profile = 0.7; m.use_clamp_overlap = False
    m.limit_method = "NONE"; m.harden_normals = True
    targets.append((ob.name, "exact_normals"))

    bpy.ops.mesh.primitive_cone_add(vertices=6, radius1=1.0, radius2=0.0, depth=2.0)
    ob = bpy.context.active_object; ob.name = "Bev_Harden_Pole_Cone"
    ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
    m = ob.modifiers.new("B", "BEVEL")
    m.width = 0.1; m.segments = 2; m.limit_method = "ANGLE"; m.angle_limit = math.radians(30.0)
    m.harden_normals = True
    targets.append((ob.name, "exact_normals"))

    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=1.0, depth=2.0)
    ob = bpy.context.active_object; ob.name = "Bev_Harden_Cyl_Partial"
    ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
    m = ob.modifiers.new("B", "BEVEL")
    m.width = 0.12; m.segments = 2; m.limit_method = "ANGLE"; m.angle_limit = math.radians(40.0)
    m.harden_normals = True
    targets.append((ob.name, "exact_normals"))

    ob = make_box("Bev_Weight_Harden", size=2.0, smooth=True)
    bw = ob.data.attributes.new("bevel_weight_edge", "FLOAT", "EDGE")
    vals = [0.0] * len(ob.data.edges)
    for i in [0, 1, 2, 3]:
        vals[i] = 1.0
    for i in [4, 5]:
        vals[i] = 0.5
    bw.data.foreach_set("value", vals)
    m = ob.modifiers.new("B", "BEVEL")
    m.width = 0.2; m.segments = 2; m.limit_method = "WEIGHT"; m.harden_normals = True
    targets.append((ob.name, "exact_normals"))

    ob = make_box("Bev_VGroup", size=2.0, smooth=True)
    vg = ob.vertex_groups.new(name="G")
    vg.add([0, 1, 2, 3], 0.8, "REPLACE")
    vg.add([4], 0.3, "REPLACE")
    m = ob.modifiers.new("B", "BEVEL")
    m.width = 0.2; m.segments = 2; m.limit_method = "VGROUP"; m.vertex_group = "G"
    targets.append((ob.name, "positions_set"))

    ob = make_box("Bev_VGroup_Inv", size=2.0, smooth=True)
    vg = ob.vertex_groups.new(name="G")
    vg.add([0, 1], 0.8, "REPLACE")
    m = ob.modifiers.new("B", "BEVEL")
    m.width = 0.2; m.segments = 1; m.limit_method = "VGROUP"; m.vertex_group = "G"
    m.invert_vertex_group = True
    targets.append((ob.name, "positions_set"))

    ob = make_l_prism("Bev_Miter_Patch")
    m = ob.modifiers.new("B", "BEVEL")
    m.width = 0.12; m.segments = 2; m.limit_method = "ANGLE"; m.angle_limit = math.radians(30.0)
    m.miter_outer = "MITER_PATCH"; m.miter_inner = "MITER_SHARP"
    targets.append((ob.name, "positions_set"))

    ob = make_l_prism("Bev_Miter_Arc")
    m = ob.modifiers.new("B", "BEVEL")
    m.width = 0.12; m.segments = 2; m.limit_method = "ANGLE"; m.angle_limit = math.radians(30.0)
    m.miter_outer = "MITER_ARC"; m.miter_inner = "MITER_ARC"; m.spread = 0.08
    targets.append((ob.name, "positions_set"))

    ob = make_box("Bev_Vert_S1", size=2.0, smooth=True)
    m = ob.modifiers.new("B", "BEVEL")
    m.affect = "VERTICES"; m.width = 0.25; m.segments = 1; m.limit_method = "NONE"
    targets.append((ob.name, "positions_set"))

    ob = make_box("Bev_Vert_S2", size=2.0, smooth=True)
    m = ob.modifiers.new("B", "BEVEL")
    m.affect = "VERTICES"; m.width = 0.25; m.segments = 2; m.limit_method = "NONE"
    targets.append((ob.name, "positions_set"))

    ob = make_box("Bev_Vert_VG", size=2.0, smooth=True)
    vg = ob.vertex_groups.new(name="G")
    vg.add([0], 0.5, "REPLACE")
    vg.add([1], 1.0, "REPLACE")
    vg.add([2], 0.3, "REPLACE")
    m = ob.modifiers.new("B", "BEVEL")
    m.affect = "VERTICES"; m.width = 0.4; m.segments = 1; m.limit_method = "VGROUP"; m.vertex_group = "G"
    targets.append((ob.name, "positions_set"))

    ob = make_box("Bev_Vert_Weight", size=2.0, smooth=True)
    vw = ob.data.attributes.new("bevel_weight_vert", "FLOAT", "POINT")
    vw.data.foreach_set("value", [0.5, 1.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0])
    m = ob.modifiers.new("B", "BEVEL")
    m.affect = "VERTICES"; m.width = 0.4; m.segments = 1; m.limit_method = "WEIGHT"
    targets.append((ob.name, "positions_set"))

    ob = make_box("Bev_Clamp", size=2.0, smooth=True)
    m = ob.modifiers.new("B", "BEVEL")
    m.width = 5.0; m.segments = 1; m.use_clamp_overlap = True; m.limit_method = "NONE"
    targets.append((ob.name, "positions_set"))

    ob = make_box("Bev_AfterMirror_Harden", size=2.0, smooth=True)
    for v in ob.data.vertices:
        v.co.x = v.co.x * 0.5 + 1.5
    ob.data.update()
    mm = ob.modifiers.new("Mir", "MIRROR")
    mm.use_axis[0] = True
    bm = ob.modifiers.new("B", "BEVEL")
    bm.width = 0.15; bm.segments = 2; bm.limit_method = "NONE"; bm.harden_normals = True
    targets.append((ob.name, "positions_set"))

    # ---- 5. Lattice, Shrinkwrap, Multires ----
    lat_d = bpy.data.lattices.new("Lat")
    lat_d.points_u = 3; lat_d.points_v = 3; lat_d.points_w = 3
    lat_o = bpy.data.objects.new("Lat", lat_d)
    lat_o.scale = (3.0, 3.0, 3.0)
    scene.collection.objects.link(lat_o)
    for i, p in enumerate(lat_d.points):
        p.co_deform.x += 0.3 * (1 if p.co.z > 0 else -0.5)
        p.co_deform.y += 0.2 * p.co.x

    lat_d2 = bpy.data.lattices.new("LatOwn")
    lat_o2 = bpy.data.objects.new("LatOwn", lat_d2)
    lat_o2.scale = (3.0, 3.0, 3.0)
    scene.collection.objects.link(lat_o2)
    for p in lat_d2.points:
        p.co_deform.x += 0.5
    lvg = lat_o2.vertex_groups.new(name="LG")
    lvg.add([0, 1, 2, 3], 0.5, "REPLACE")
    lat_d2.vertex_group = "LG"

    for name, lo, vg_name, inv in [
        ("Lat_VG", lat_o, "G", False),
        ("Lat_VG_Inv", lat_o, "G", True),
        ("Lat_OwnVG", lat_o2, "", False),
        ("Lat_MissingVG", lat_o, "Missing", False),
    ]:
        ob = make_box(name, size=2.0, smooth=True)
        vg = ob.vertex_groups.new(name="G")
        vg.add([0, 2], 0.25, "REPLACE")
        vg.add([1, 3], 0.75, "REPLACE")
        vg.add([5], 1.0, "REPLACE")
        lm = ob.modifiers.new("L", "LATTICE")
        lm.object = lo; lm.vertex_group = vg_name; lm.invert_vertex_group = inv; lm.strength = 0.8
        targets.append((name, "positions"))

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=1.5)
    ico = bpy.context.active_object; ico.name = "SW_Target"; ico.hide_render = True
    ob = make_box("SW_NearestVert", size=2.0, smooth=True)
    vg = ob.vertex_groups.new(name="G")
    vg.add([0, 1, 2, 3], 0.6, "REPLACE")
    sw = ob.modifiers.new("SW", "SHRINKWRAP")
    sw.target = ico; sw.wrap_method = "NEAREST_VERTEX"; sw.offset = 0.1; sw.vertex_group = "G"
    targets.append((ob.name, "positions"))

    ob = make_box("MR_SculptBase", size=2.0, smooth=True)
    mr = ob.modifiers.new("MR", "MULTIRES")
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.multires_subdivide(modifier="MR", mode="CATMULL_CLARK")
    mr.levels = 1; mr.render_levels = 1; mr.use_sculpt_base_mesh = True
    targets.append((ob.name, "positions_set"))

    # Save first so relative library paths are valid, then dump evaluated ground truth.
    bpy.ops.wm.save_as_mainfile(filepath=MAIN_PATH, compress=True)

    deps = bpy.context.evaluated_depsgraph_get()
    expected = {}
    for name, kind in targets:
        ob = bpy.data.objects[name]
        ev = ob.evaluated_get(deps)
        me = ev.to_mesh()
        entry = {
            "kind": kind,
            "vert_count": len(me.vertices),
            "face_count": len(me.polygons),
            "corner_count": len(me.loops),
            "positions": [[round(float(c), 7) for c in v.co] for v in me.vertices],
        }
        if kind == "exact_normals":
            entry["corner_verts"] = [int(l.vertex_index) for l in me.loops]
            entry["corner_normals"] = [
                [round(float(c), 7) for c in cn.vector] for cn in me.corner_normals
            ]
        elif kind == "boolean":
            entry["volume"] = round(mesh_volume(me), 7)
            entry["materials"] = sorted(set(int(p.material_index) for p in me.polygons))
            entry["has_uvs"] = len(me.uv_layers) > 0
        expected[name] = entry
        ev.to_mesh_clear()

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(expected, f, separators=(",", ":"))
    print(f"GENERATED {len(expected)} targets -> {MAIN_PATH} ({os.path.getsize(MAIN_PATH)} bytes)")


if __name__ == "__main__":
    build_library()
    build_main()