import bpy
import json
import math
import os
from mathutils import Vector, Euler

OUT = "/tmp/ba-parity5-fixtures"
os.makedirs(OUT, exist_ok=True)
meta = {}

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 32
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    sc.render.resolution_x = 256
    sc.render.resolution_y = 256
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'PNG'
    sc.view_settings.view_transform = 'Standard'
    world = bpy.data.worlds.new("World")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.15, 0.17, 0.22, 1.0)
        bg.inputs[1].default_value = 1.0
    # Camera
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 35.0
    cam = bpy.data.objects.new("Cam", cam_data)
    sc.collection.objects.link(cam)
    cam.location = (0.0, -6.5, 2.2)
    direction = Vector((0.0, 0.0, 0.5)) - cam.location
    cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    sc.camera = cam
    # Sun light
    sun_data = bpy.data.lights.new("Sun", type='SUN')
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("Sun", sun_data)
    sc.collection.objects.link(sun)
    sun.rotation_euler = Euler((math.radians(45), math.radians(20), math.radians(30)), 'XYZ')
    return sc

def make_mat(name, color, roughness=0.4):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
    return m

def hair_stats(sc, ob_name, psys_index=0):
    dg = bpy.context.evaluated_depsgraph_get()
    ob = bpy.data.objects[ob_name].evaluated_get(dg)
    psys = ob.particle_systems[psys_index]
    part = psys.settings
    tot_p = len(psys.particles)
    tot_c = len(psys.child_particles)
    steps = (1 << part.render_step) + 1
    # Note: in viewport depsgraph child_particles uses child_nbr; we set child_nbr == rendered_child_count for stats
    start = tot_p if (part.child_type != 'NONE' and tot_c > 0) else 0
    end = tot_p + tot_c
    mn = [1e30, 1e30, 1e30]
    mx = [-1e30, -1e30, -1e30]
    valid = 0
    for pa_no in range(start, end):
        any_pt = False
        for s in range(steps):
            co = psys.co_hair(ob, particle_no=pa_no, step=s)
            if co.length_squared == 0.0 and s == 0:
                # check next
                pass
            if any(math.isnan(v) or math.isinf(v) for v in co):
                continue
            any_pt = True
            for a in range(3):
                if co[a] < mn[a]: mn[a] = co[a]
                if co[a] > mx[a]: mx[a] = co[a]
        if any_pt:
            valid += 1
    return {
        "parents": tot_p,
        "children": tot_c,
        "valid_strands": valid,
        "steps": steps,
        "bbox_min": mn if valid else None,
        "bbox_max": mx if valid else None,
    }

def emitter_stats(ob_name, psys_index=0):
    dg = bpy.context.evaluated_depsgraph_get()
    ob = bpy.data.objects[ob_name].evaluated_get(dg)
    psys = ob.particle_systems[psys_index]
    alive = []
    for i, pa in enumerate(psys.particles):
        if pa.alive_state == 'ALIVE':
            alive.append({
                "i": i,
                "co": [round(pa.location.x, 6), round(pa.location.y, 6), round(pa.location.z, 6)],
                "size": round(pa.size, 6),
                "rot": [round(pa.rotation.w, 6), round(pa.rotation.x, 6), round(pa.rotation.y, 6), round(pa.rotation.z, 6)],
            })
    mn = [min(p["co"][a] for p in alive) for a in range(3)] if alive else None
    mx = [max(p["co"][a] for p in alive) for a in range(3)] if alive else None
    return {"total": len(psys.particles), "alive_count": len(alive), "bbox_min": mn, "bbox_max": mx, "alive": alive}

# 1. hair_interp_armature.blend
sc = reset()
sc.cycles_curves.shape = 'THICK'
sc.frame_start = 1
sc.frame_end = 15
bpy.ops.object.armature_add(location=(0, 0, 0))
arm = bpy.context.active_object
arm.name = "Rig"
bone_name = arm.data.bones[0].name

bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=0.9, location=(0, 0, 0))
sph = bpy.context.active_object
sph.name = "Scalp"
sph.data.materials.append(make_mat("ScalpMat", (0.6, 0.45, 0.35)))
sph.data.materials.append(make_mat("HairMat", (0.75, 0.28, 0.12), roughness=0.35))

vg_bone = sph.vertex_groups.new(name=bone_name)
vg_dens = sph.vertex_groups.new(name="Density")
vg_len = sph.vertex_groups.new(name="Length")
vg_clump = sph.vertex_groups.new(name="Clump")
vg_kink = sph.vertex_groups.new(name="Kink")
vg_r1 = sph.vertex_groups.new(name="Rough1")
for v in sph.data.vertices:
    vg_bone.add([v.index], 1.0, 'REPLACE')
    vg_dens.add([v.index], 1.0 if v.co.z >= -0.05 else 0.0, 'REPLACE')
    vg_len.add([v.index], max(0.3, min(1.0, 0.65 + 0.35 * (v.co.x / 0.9))), 'REPLACE')
    vg_clump.add([v.index], max(0.2, min(1.0, 0.6 + 0.4 * (v.co.y / 0.9))), 'REPLACE')
    vg_kink.add([v.index], max(0.4, min(1.0, 0.7 + 0.3 * (v.co.z / 0.9))), 'REPLACE')
    vg_r1.add([v.index], 0.5, 'REPLACE')

arm_mod = sph.modifiers.new("Armature", 'ARMATURE')
arm_mod.object = arm

# Animate bone
pb = arm.pose.bones[bone_name]
pb.rotation_mode = 'XYZ'
sc.frame_set(1)
pb.location = (0, 0, 0)
pb.rotation_euler = (0, 0, 0)
pb.keyframe_insert(data_path="location", frame=1)
pb.keyframe_insert(data_path="rotation_euler", frame=1)
sc.frame_set(10)
pb.location = (1.1, 0.0, 0.4)
pb.rotation_euler = (0.0, math.radians(35.0), 0.0)
pb.keyframe_insert(data_path="location", frame=10)
pb.keyframe_insert(data_path="rotation_euler", frame=10)
sc.frame_set(1)

ps_mod = sph.modifiers.new("Hair", 'PARTICLE_SYSTEM')
psys = sph.particle_systems[0]
psys.seed = 7
psys.vertex_group_density = "Density"
psys.vertex_group_length = "Length"
psys.vertex_group_clump = "Clump"
psys.vertex_group_kink = "Kink"
psys.vertex_group_roughness_1 = "Rough1"
p = psys.settings
p.type = 'HAIR'
p.count = 60
p.hair_length = 0.85
p.hair_step = 5
p.display_step = 3
p.render_step = 3
p.material = 2
p.child_type = 'INTERPOLATED'
p.child_percent = 20
p.rendered_child_count = 20
p.clump_factor = 0.6
p.clump_shape = 0.3
p.use_clump_noise = True
p.clump_noise_size = 0.5
p.kink = 'CURL'
p.kink_amplitude = 0.08
p.kink_frequency = 3.0
p.kink_shape = 0.2
p.kink_flat = 0.2
p.roughness_1 = 0.04
p.roughness_1_size = 1.0
p.roughness_2 = 0.02
p.roughness_2_size = 1.0
p.roughness_endpoint = 0.04
p.roughness_end_shape = 1.2
p.child_parting_factor = 0.5
p.child_parting_min = 10.0
p.child_parting_max = 60.0
p.child_length = 0.85
p.child_length_threshold = 0.2
p.root_radius = 1.5
p.tip_radius = 0.1
p.radius_scale = 0.025
p.shape = 0.2
p.use_close_tip = True

sc.frame_set(1)
bpy.context.view_layer.update()
s_f1 = hair_stats(sc, "Scalp")
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "hair_interp_armature.blend"))
sc.render.filepath = os.path.join(OUT, "ref_hair_f1.png")
bpy.ops.render.render(write_still=True)

sc.frame_set(10)
bpy.context.view_layer.update()
s_f10 = hair_stats(sc, "Scalp")
sc.render.filepath = os.path.join(OUT, "ref_hair_f10.png")
bpy.ops.render.render(write_still=True)
meta["hair_interp_armature"] = {"f1": s_f1, "f10": s_f10}

# 2. hair_kink_modes.blend (flat planes + BRAID/WAVE/RADIAL/SPIRAL + ngon)
sc = reset()
sc.cycles_curves.shape = 'THICK'
kink_meta = {}
configs = [
    ("PlaneBraid", (-2.0, 0, 0), 'SIMPLE', 'BRAID', False),
    ("PlaneWave", (-0.7, 0, 0), 'INTERPOLATED', 'WAVE', False),
    ("PlaneRadial", (0.7, 0, 0), 'INTERPOLATED', 'RADIAL', False),
    ("PlaneSpiral", (2.0, 0, 0), 'INTERPOLATED', 'SPIRAL', False),
    ("HexNgon", (0.0, 1.5, 0), 'INTERPOLATED', 'CURL', True),
]
for name, loc, ctype, kink, is_ngon in configs:
    if is_ngon:
        bpy.ops.mesh.primitive_circle_add(vertices=6, radius=0.6, fill_type='NGON', location=loc)
    else:
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    ob.data.materials.append(make_mat(name + "Mat", (0.3, 0.7, 0.5)))
    ob.modifiers.new("Hair", 'PARTICLE_SYSTEM')
    ps = ob.particle_systems[0]
    ps.seed = 3
    st = ps.settings
    st.type = 'HAIR'
    st.count = 10
    st.hair_length = 1.0
    st.display_step = 3
    st.render_step = 3
    st.child_type = ctype
    st.child_percent = 8
    st.rendered_child_count = 8
    st.kink = kink
    st.kink_amplitude = 0.12
    st.kink_frequency = 2.5
    st.kink_shape = 0.15
    if ctype == 'SIMPLE':
        st.twist = 1.0
        st.child_radius = 0.15
    st.root_radius = 1.0
    st.tip_radius = 0.2
    st.radius_scale = 0.02
sc.frame_set(1)
bpy.context.view_layer.update()
for name, *_ in configs:
    kink_meta[name] = hair_stats(sc, name)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "hair_kink_modes.blend"))
meta["hair_kink_modes"] = kink_meta

# 3. hair_100k_bench.blend (1000 parents * 100 rendered children = 100,000 strands)
sc = reset()
bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.0, location=(0, 0, 0))
ob = bpy.context.active_object
ob.name = "BenchScalp"
ob.data.materials.append(make_mat("BenchHair", (0.5, 0.3, 0.2)))
ob.modifiers.new("Hair", 'PARTICLE_SYSTEM')
ps = ob.particle_systems[0]
ps.seed = 42
st = ps.settings
st.type = 'HAIR'
st.count = 1000
st.hair_length = 0.6
st.hair_step = 5
st.display_step = 2
st.render_step = 3
st.child_type = 'INTERPOLATED'
st.child_percent = 1
st.rendered_child_count = 100
st.clump_factor = 0.5
st.clump_shape = 0.2
st.kink = 'CURL'
st.kink_amplitude = 0.05
st.kink_frequency = 2.0
st.roughness_1 = 0.02
st.roughness_endpoint = 0.03
st.root_radius = 1.0
st.tip_radius = 0.0
st.radius_scale = 0.01
sc.frame_set(1)
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "hair_100k_bench.blend"))

# 4. emitter_obj_coll_anim.blend (unbaked, saved at frame 1)
sc = reset()
sc.frame_start = 1
sc.frame_end = 35
sc.camera.location = (0.0, -9.0, 2.5)
sc.camera.rotation_euler = (Vector((0.0, 0.0, 0.5)) - sc.camera.location).to_track_quat('-Z', 'Y').to_euler()

# Prototype cube (placed out of camera view)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(100, 0, 0))
proto_cube = bpy.context.active_object
proto_cube.name = "ProtoCube"
proto_cube.data.materials.append(make_mat("Red", (0.85, 0.2, 0.15)))

# Prototype collection
pcoll = bpy.data.collections.new("ProtoColl")
sc.collection.children.link(pcoll)
bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=0.6, depth=1.2, location=(100, 5, 0))
proto_cone = bpy.context.active_object
proto_cone.name = "ProtoCone"
proto_cone.data.materials.append(make_mat("Green", (0.2, 0.8, 0.3)))
for c in list(proto_cone.users_collection):
    c.objects.unlink(proto_cone)
pcoll.objects.link(proto_cone)

bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.6, location=(100, 10, 0))
proto_ico = bpy.context.active_object
proto_ico.name = "ProtoIco"
proto_ico.data.materials.append(make_mat("Blue", (0.2, 0.4, 0.9)))
for c in list(proto_ico.users_collection):
    c.objects.unlink(proto_ico)
pcoll.objects.link(proto_ico)

# Animated Object emitter
bpy.ops.mesh.primitive_plane_add(size=1.2, location=(-1.5, 0, 0))
em1 = bpy.context.active_object
em1.name = "EmitterObj"
em1.data.materials.append(make_mat("Gray", (0.5, 0.5, 0.5)))
sc.frame_set(1)
em1.location = (-1.5, 0.0, 0.0)
em1.keyframe_insert(data_path="location", frame=1)
sc.frame_set(20)
em1.location = (1.5, 0.0, 0.0)
em1.keyframe_insert(data_path="location", frame=20)
# Linear interpolation for clean comparison
if em1.animation_data and em1.animation_data.action:
    act = em1.animation_data.action
    for layer in getattr(act, "layers", []):
        for strip in layer.strips:
            for bag in strip.channelbags:
                for fc in bag.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = 'LINEAR'
sc.frame_set(1)
em1.modifiers.new("PS", 'PARTICLE_SYSTEM')
ps1 = em1.particle_systems[0]
ps1.seed = 11
s1 = ps1.settings
s1.type = 'EMITTER'
s1.count = 40
s1.frame_start = 1.0
s1.frame_end = 15.0
s1.lifetime = 12.0
s1.lifetime_random = 0.25
s1.emit_from = 'FACE'
s1.distribution = 'RAND'
s1.normal_factor = 4.0
s1.factor_random = 0.6
s1.object_align_factor = (0.0, 0.0, 1.0)
s1.object_factor = 0.0
s1.drag_factor = 0.1
s1.damping = 0.01
s1.particle_size = 0.22
s1.size_random = 0.35
s1.use_rotations = True
s1.rotation_mode = 'VEL'
s1.rotation_factor_random = 0.3
s1.use_dynamic_rotation = True
s1.angular_velocity_mode = 'RAND'
s1.angular_velocity_factor = 2.0
s1.render_type = 'OBJECT'
s1.instance_object = proto_cube

# Collection emitter (hidden emitter, weighted counts, pick random)
bpy.ops.mesh.primitive_plane_add(size=1.2, location=(0.0, 0.0, 2.0))
em2 = bpy.context.active_object
em2.name = "EmitterColl"
em2.show_instancer_for_render = False
em2.modifiers.new("PS", 'PARTICLE_SYSTEM')
ps2 = em2.particle_systems[0]
ps2.seed = 23
s2 = ps2.settings
s2.type = 'EMITTER'
s2.count = 24
s2.frame_start = 1.0
s2.frame_end = 12.0
s2.lifetime = 20.0
s2.normal_factor = 1.5
s2.particle_size = 0.22
s2.render_type = 'COLLECTION'
s2.instance_collection = pcoll
s2.use_collection_pick_random = True
s2.use_collection_count = True
bpy.context.view_layer.update()
for w in s2.instance_weights:
    if w.name.startswith("ProtoCone"):
        w.count = 3
    else:
        w.count = 1

sc.frame_set(1)
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "emitter_obj_coll_anim.blend"))

em_meta = {}
for f in range(1, 31):
    sc.frame_set(f)
    bpy.context.view_layer.update()
    if f in (1, 10, 12, 20, 30):
        em_meta[f"f{f}"] = {
            "obj": emitter_stats("EmitterObj"),
            "coll": emitter_stats("EmitterColl"),
        }
    if f == 12:
        sc.render.filepath = os.path.join(OUT, "ref_emitter_f12.png")
        bpy.ops.render.render(write_still=True)
meta["emitter_obj_coll_anim"] = em_meta

# 5. emitter_ptcache_baked.blend (embedded PTCacheMem + Turbulence, step=2)
#    and emitter_ptcache_disk.blend (disk .bphys cache, step=2)
for mode in ("mem", "disk"):
    sc = reset()
    sc.frame_start = 1
    sc.frame_end = 25
    sc.camera.location = (0.0, -9.0, 2.0)
    sc.camera.rotation_euler = (Vector((0.0, 0.0, 0.0)) - sc.camera.location).to_track_quat('-Z', 'Y').to_euler()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(100, 0, 0))
    pc = bpy.context.active_object
    pc.name = "Proto"
    pc.data.materials.append(make_mat("Gold", (0.9, 0.65, 0.15)))

    bpy.ops.object.effector_add(type='TURBULENCE', location=(0, 0, 1.0))
    turb = bpy.context.active_object
    turb.field.strength = 8.0
    turb.field.size = 1.5

    bpy.ops.mesh.primitive_plane_add(size=1.5, location=(0, 0, 0))
    em = bpy.context.active_object
    em.name = "BakedEmitter"
    em.modifiers.new("PS", 'PARTICLE_SYSTEM')
    ps = em.particle_systems[0]
    ps.seed = 5
    st = ps.settings
    st.type = 'EMITTER'
    st.count = 50
    st.frame_start = 1.0
    st.frame_end = 10.0
    st.lifetime = 18.0
    st.normal_factor = 4.0
    st.particle_size = 0.2
    st.use_rotations = True
    st.rotation_mode = 'VEL'
    st.render_type = 'OBJECT'
    st.instance_object = pc
    ps.point_cache.frame_step = 2
    ps.point_cache.use_disk_cache = (mode == "disk")
    blend_path = os.path.join(OUT, f"emitter_ptcache_{mode}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    bpy.ops.ptcache.bake_all(bake=True)
    sc.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    pm = {}
    for f in (10, 11, 22):
        sc.frame_set(f)
        bpy.context.view_layer.update()
        pm[f"f{f}"] = emitter_stats("BakedEmitter")
        if mode == "mem" and f == 10:
            sc.render.filepath = os.path.join(OUT, "ref_ptcache_f10.png")
            bpy.ops.render.render(write_still=True)
    meta[f"emitter_ptcache_{mode}"] = pm

# 6. emitter_modes.blend (HALO, PATH, LINE, NONE, VERT, VOLUME+GRID)
sc = reset()
sc.frame_start = 1
sc.frame_end = 20
for name, loc, rtype, efrom, distr, show_em in [
    ("EmHalo", (-2.0, 0, 0), 'HALO', 'FACE', 'JIT', True),
    ("EmPath", (0.0, 0, 0), 'PATH', 'VERT', 'RAND', True),
    ("EmLine", (2.0, 0, 0), 'LINE', 'FACE', 'RAND', False),
    ("EmNoneHidden", (0.0, 2.0, 0), 'NONE', 'FACE', 'RAND', False),
    ("EmNoneShown", (0.0, -2.0, 0), 'NONE', 'FACE', 'RAND', True),
]:
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    ob.show_instancer_for_render = show_em
    ob.data.materials.append(make_mat(name + "Mat", (0.2, 0.85, 0.9)))
    ob.modifiers.new("PS", 'PARTICLE_SYSTEM')
    st = ob.particle_systems[0].settings
    st.type = 'EMITTER'
    st.count = 16
    st.frame_start = 1.0
    st.frame_end = 8.0
    st.lifetime = 20.0
    st.normal_factor = 3.0
    st.particle_size = 0.12
    st.emit_from = efrom
    st.distribution = distr
    st.render_type = rtype
    st.render_step = 3
    st.radius_scale = 0.03

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(4.0, 0, 0))
em_grid = bpy.context.active_object
em_grid.name = "EmVolGrid"
em_grid.show_instancer_for_render = False
em_grid.data.materials.append(make_mat("GridMat", (0.9, 0.3, 0.8)))
em_grid.modifiers.new("PS", 'PARTICLE_SYSTEM')
sg = em_grid.particle_systems[0].settings
sg.type = 'EMITTER'
sg.emit_from = 'VOLUME'
sg.distribution = 'GRID'
sg.grid_resolution = 4
sg.frame_start = 1.0
sg.frame_end = 1.0
sg.lifetime = 20.0
sg.physics_type = 'NO'
sg.particle_size = 0.08
sg.render_type = 'HALO'

sc.frame_set(1)
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "emitter_modes.blend"))

with open(os.path.join(OUT, "meta.json"), "w") as fp:
    json.dump(meta, fp, indent=2)
print("FIXTURES_DONE")