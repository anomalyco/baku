"""Run in Blender 5.3.1 with --background --factory-startup --python."""
from pathlib import Path
import bpy

here = Path(__file__).resolve().parent
bpy.ops.wm.open_mainfile(filepath=str(here / "eval.blend"), load_ui=False)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(here / "track4.blend"), compress=True)
skin = bpy.data.objects["Skin"]
# Keep the animated local armature and its constraint, but bind a library
# mesh (including the relative shape key) through an ID placeholder.
with bpy.data.libraries.load(str(here / "eval.blend"), link=True, relative=True) as (src, dst):
    dst.meshes = ["Skin"]
skin.data = dst.meshes[0]
assert skin.data.library and skin.vertex_groups["Bone"]
bpy.ops.mesh.primitive_cube_add(size=2)
target = bpy.context.object
target.name = "Hollow"
bpy.ops.mesh.primitive_cube_add(size=0.5)
cutter = bpy.context.object
cutter.name = "Cutter"
boolean = target.modifiers.new("Cavity", "BOOLEAN")
boolean.operation = "DIFFERENCE"
boolean.solver = "EXACT"
boolean.object = cutter
copies = target.modifiers.new("Repeat", "ARRAY")
copies.use_relative_offset = False
copies.use_constant_offset = True
copies.constant_offset_displace = (3, 0, 0)
copies.count = 2
bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=1, depth=2)
rim = bpy.context.object
rim.name = "Rim"
bevel = rim.modifiers.new("Bevel caps only", "BEVEL")
bevel.limit_method = "ANGLE"
bevel.angle_limit = 0.52
bevel.width = 0.04
bevel.segments = 1
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
assert len(rim.evaluated_get(dg).data.vertices) == 128
assert len(target.evaluated_get(dg).data.vertices) == 32
assert tuple(skin.evaluated_get(dg).data.vertices[0].co) == (1., 0., .5)
bpy.ops.wm.save_as_mainfile(filepath=str(here / "track4.blend"), compress=True)
