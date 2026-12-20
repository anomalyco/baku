import bpy
import os


def triangle_mesh(name):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [], [(0, 1, 2)])
    mesh.update(calc_edges=True)
    for poly in mesh.polygons:
        poly.use_smooth = False
    return mesh


def add_identity_object(name, data):
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    return obj


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 3

    # Shared triangle mesh and linked users: Copies (modifiers) and Original (none).
    copies_mesh = triangle_mesh("Copies")
    copies = add_identity_object("Copies", copies_mesh)
    original = add_identity_object("Original", copies_mesh)

    array = copies.modifiers.new(name="Array", type="ARRAY")
    array.fit_type = "FIXED_COUNT"
    array.count = 3
    array.use_relative_offset = False
    array.use_constant_offset = True
    array.constant_offset_displace = (2.0, 0.0, 0.0)
    array.use_object_offset = False
    array.show_viewport = True
    array.show_render = True

    mirror = copies.modifiers.new(name="Mirror", type="MIRROR")
    mirror.use_mirror_merge = False
    mirror.show_viewport = False
    other = copies.modifiers.new(name="Other", type="ARRAY")
    other.count = 11
    other.show_viewport = True
    other.show_render = False

    # Material: Noise.Fac -> Bump1.Height, Bump1.Normal -> Bump2.Normal,
    # Bump2.Normal -> Principled.Normal -> Output.
    mat = bpy.data.materials.new("BumpMat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    output = nodes.new("ShaderNodeOutputMaterial")
    output.name = "Output"
    principled = nodes.new("ShaderNodeBsdfPrincipled")
    principled.name = "Principled"
    bump2 = nodes.new("ShaderNodeBump")
    bump2.name = "Bump2"
    bump1 = nodes.new("ShaderNodeBump")
    bump1.name = "Bump1"
    noise = nodes.new("ShaderNodeTexNoise")
    noise.name = "Noise"

    links.new(noise.outputs["Fac"], bump1.inputs["Height"])
    links.new(noise.outputs["Color"], bump2.inputs["Height"])
    links.new(bump1.outputs["Normal"], bump2.inputs["Normal"])
    links.new(bump2.outputs["Normal"], principled.inputs["Normal"])
    links.new(principled.outputs["BSDF"], output.inputs["Surface"])
    value = nodes.new("ShaderNodeValue")
    value.outputs[0].default_value = 0.25
    links.new(value.outputs[0], principled.inputs["Roughness"])
    copies_mesh.materials.append(mat)

    # Group default through a reroute. The unconnected outer BSDF must
    # never be patched by an edit to the inlined inner node.
    mat = bpy.data.materials.new("Grouped")
    mat.use_nodes = True
    mat.use_fake_user = True
    tree = mat.node_tree
    tree.nodes.new("ShaderNodeGroup")  # unused, no datablock
    group = bpy.data.node_groups.new("Surface", "ShaderNodeTree")
    group.interface.new_socket(name="Gloss", in_out="INPUT", socket_type="NodeSocketFloat")
    group.interface.new_socket(name="Tint", in_out="INPUT", socket_type="NodeSocketInt")
    group.interface.new_socket(name="Surface", in_out="OUTPUT", socket_type="NodeSocketShader")
    inputs = group.nodes.new("NodeGroupInput")
    outputs = group.nodes.new("NodeGroupOutput")
    reroute = group.nodes.new("NodeReroute")
    inner = group.nodes.new("ShaderNodeBsdfPrincipled")
    group.links.new(inputs.outputs["Gloss"], reroute.inputs[0])
    group.links.new(reroute.outputs[0], inner.inputs["Roughness"])
    group.links.new(inputs.outputs["Tint"], inner.inputs["Base Color"])
    group.links.new(inner.outputs[0], outputs.inputs["Surface"])
    instance = tree.nodes.new("ShaderNodeGroup")
    instance.node_tree = group
    instance.inputs["Gloss"].default_value = 0.375
    instance.inputs["Tint"].default_value = 1
    tree.links.new(instance.outputs[0], tree.nodes["Material Output"].inputs["Surface"])

    mat = bpy.data.materials.new("ImplicitEmission")
    mat.use_nodes = True
    mat.use_fake_user = True
    tree = mat.node_tree
    rgb = tree.nodes.new("ShaderNodeRGB")
    tree.links.new(rgb.outputs[0], tree.nodes["Material Output"].inputs["Surface"])

    # Skin mesh with relative shape key Lift: local Z +1, value 0.5.
    skin_mesh = triangle_mesh("Skin")
    skin = add_identity_object("Skin", skin_mesh)
    skin.shape_key_add(name="Basis", from_mix=False)
    lift = skin.shape_key_add(name="Lift", from_mix=False)
    for point in lift.data:
        point.co.z += 1.0
    lift.value = 0.5

    # Rig: one rest +Y bone named Bone at the origin.
    armature = bpy.data.armatures.new("Rig")
    rig = add_identity_object("Rig", armature)
    rig.show_in_front = True
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bone = armature.edit_bones.new("Bone")
    bone.head = (0.0, 0.0, 0.0)
    bone.tail = (0.0, 1.0, 0.0)
    bone.roll = 0.0
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.select_set(False)
    tip = add_identity_object("Tip", copies_mesh)
    tip.parent = rig
    tip.parent_type = "BONE"
    tip.parent_bone = "Bone"

    # Skin is fully weighted to Bone and deformed by an Armature modifier.
    group = skin.vertex_groups.new(name="Bone")
    group.add([0, 1, 2], 1.0, "REPLACE")
    arm_mod = skin.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = rig
    arm_mod.use_vertex_groups = True
    arm_mod.use_bone_envelopes = False

    # Pose bone local X location: 0 at frame 1, 2 at frame 3, linear.
    bpy.context.view_layer.objects.active = rig
    pose_bone = rig.pose.bones["Bone"]
    limit = pose_bone.constraints.new("LIMIT_LOCATION")
    limit.use_max_x = True
    limit.max_x = 1.25
    pose_bone.location = (0.0, 0.0, 0.0)
    pose_bone.keyframe_insert(data_path="location", index=0, frame=1)
    pose_bone.location = (2.0, 0.0, 0.0)
    pose_bone.keyframe_insert(data_path="location", index=0, frame=3)
    action = rig.animation_data.action
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for fcurve in bag.fcurves:
                    for kp in fcurve.keyframe_points:
                        kp.interpolation = "LINEAR"
                    fcurve.update()
    scene.frame_set(2)

    # Active camera with depth of field.
    camera_data = bpy.data.cameras.new("Camera")
    camera_data.lens = 50.0
    camera_data.dof.use_dof = True
    camera_data.dof.focus_distance = 5.0
    camera_data.dof.aperture_fstop = 2.0
    camera_data.dof.aperture_ratio = 1.0
    camera_data.dof.aperture_blades = 6
    camera = add_identity_object("Camera", camera_data)
    scene.camera = camera
    scene.frame_set(2)

    return scene


def main():
    scene = build()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval.blend")
    if "--" in __import__("sys").argv:
        args = __import__("sys").argv[__import__("sys").argv.index("--") + 1 :]
        if args:
            out = os.path.abspath(args[0])
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    for frame in (1, 2, 3):
        scene.frame_set(frame)
        obj = bpy.data.objects["Skin"].evaluated_get(bpy.context.evaluated_depsgraph_get())
        expected = (min(frame - 1, 1.25), 0.0, 0.5)
        assert tuple(obj.data.vertices[0].co) == expected
        assert tuple(bpy.data.objects["Tip"].matrix_world.translation) == (expected[0], 1.0, 0.0)
    print("SAVED", out, "frame", scene.frame_current, "bytes", os.path.getsize(out))


if __name__ == "__main__":
    main()
