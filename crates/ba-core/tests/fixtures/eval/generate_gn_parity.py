import bpy, json, math, os

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.frame_start = 1
sc.frame_end = 10
sc.render.fps = 24
sc.render.fps_base = 1.0
sc.frame_set(1)

def make_obj(name, verts=None, edges=None, faces=None):
    m = bpy.data.meshes.new(name + "_M")
    if verts is None:
        verts = [(0.0, 0.0, 0.0)]
    m.from_pydata(verts, edges or [], faces or [])
    m.update()
    o = bpy.data.objects.new(name, m)
    sc.collection.objects.link(o)
    mod = o.modifiers.new("GN", 'NODES')
    ng = bpy.data.node_groups.new(name + "_NG", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    mod.node_group = ng
    gi = ng.nodes.new("NodeGroupInput")
    go = ng.nodes.new("NodeGroupOutput")
    return o, ng, gi, go

def L(ng, a, b):
    return ng.links.new(a, b)

# 1. repeat_all_types
o, ng, gi, go = make_obj("repeat_all_types", [(0,0,0), (1,0,0), (0,1,0)], [], [(0,1,2)])
ri = ng.nodes.new("GeometryNodeRepeatInput")
ro = ng.nodes.new("GeometryNodeRepeatOutput")
ri.pair_with_output(ro)
ro.repeat_items.new('FLOAT', 'F')
ro.repeat_items.new('INT', 'I')
ro.repeat_items.new('VECTOR', 'V')
ro.repeat_items.new('BOOLEAN', 'B')
ro.repeat_items.new('RGBA', 'C')
ro.repeat_items.new('ROTATION', 'R')
ro.repeat_items.new('MATRIX', 'M')
ri.inputs["Iterations"].default_value = 5
ri.inputs["F"].default_value = 1.0
ri.inputs["I"].default_value = 2
ri.inputs["V"].default_value = (0.5, 0.0, 0.0)
ri.inputs["B"].default_value = False
ri.inputs["C"].default_value = (0.1, 0.2, 0.3, 1.0)
L(ng, gi.outputs[0], ri.inputs["Geometry"])
sp = ng.nodes.new("GeometryNodeSetPosition")
L(ng, ri.outputs["Geometry"], sp.inputs["Geometry"])
L(ng, ri.outputs["V"], sp.inputs["Offset"])
L(ng, sp.outputs["Geometry"], ro.inputs["Geometry"])
add_f = ng.nodes.new("ShaderNodeMath"); add_f.operation = 'ADD'
add_f.inputs[1].default_value = 0.5
L(ng, ri.outputs["F"], add_f.inputs[0]); L(ng, add_f.outputs[0], ro.inputs["F"])
add_i = ng.nodes.new("ShaderNodeMath"); add_i.operation = 'ADD'
L(ng, ri.outputs["I"], add_i.inputs[0]); L(ng, ri.outputs["Iteration"], add_i.inputs[1])
L(ng, add_i.outputs[0], ro.inputs["I"])
add_v = ng.nodes.new("ShaderNodeVectorMath"); add_v.operation = 'ADD'
add_v.inputs[1].default_value = (0.0, 0.25, 0.0)
L(ng, ri.outputs["V"], add_v.inputs[0]); L(ng, add_v.outputs[0], ro.inputs["V"])
not_b = ng.nodes.new("FunctionNodeBooleanMath"); not_b.operation = 'NOT'
L(ng, ri.outputs["B"], not_b.inputs[0]); L(ng, not_b.outputs[0], ro.inputs["B"])
mix_c = ng.nodes.new("ShaderNodeMix"); mix_c.data_type = 'RGBA'; mix_c.blend_type = 'ADD'
mix_c.inputs["Factor"].default_value = 1.0
mix_c.inputs[7].default_value = (0.1, 0.0, 0.0, 0.0)
L(ng, ri.outputs["C"], mix_c.inputs[6]); L(ng, mix_c.outputs[2], ro.inputs["C"])
rr = ng.nodes.new("FunctionNodeRotateRotation")
rr.inputs["Rotate By"].default_value = (0.0, 0.0, math.pi / 10.0)
L(ng, ri.outputs["R"], rr.inputs["Rotation"]); L(ng, rr.outputs[0], ro.inputs["R"])
ct = ng.nodes.new("FunctionNodeCombineTransform")
ct.inputs["Translation"].default_value = (0.0, 0.0, 1.0)
mm = ng.nodes.new("FunctionNodeMatrixMultiply")
L(ng, ri.outputs["M"], mm.inputs[0]); L(ng, ct.outputs[0], mm.inputs[1]); L(ng, mm.outputs[0], ro.inputs["M"])
# Store F, I, B, C and apply final M translation via Transform
tr = ng.nodes.new("GeometryNodeTransform")
tr.inputs["Mode"].default_value = 'Matrix'
L(ng, ro.outputs["Geometry"], tr.inputs["Geometry"])
L(ng, ro.outputs["M"], tr.inputs["Transform"])
sf = ng.nodes.new("GeometryNodeStoreNamedAttribute"); sf.data_type = 'FLOAT'; sf.inputs["Name"].default_value = "out_f"
L(ng, tr.outputs[0], sf.inputs["Geometry"]); L(ng, ro.outputs["F"], sf.inputs["Value"])
si_n = ng.nodes.new("GeometryNodeStoreNamedAttribute"); si_n.data_type = 'INT'; si_n.inputs["Name"].default_value = "out_i"
L(ng, sf.outputs[0], si_n.inputs["Geometry"]); L(ng, ro.outputs["I"], si_n.inputs["Value"])
sb = ng.nodes.new("GeometryNodeStoreNamedAttribute"); sb.data_type = 'BOOLEAN'; sb.inputs["Name"].default_value = "out_b"
L(ng, si_n.outputs[0], sb.inputs["Geometry"]); L(ng, ro.outputs["B"], sb.inputs["Value"])
sc_n = ng.nodes.new("GeometryNodeStoreNamedAttribute"); sc_n.data_type = 'FLOAT_COLOR'; sc_n.inputs["Name"].default_value = "out_c"
L(ng, sb.outputs[0], sc_n.inputs["Geometry"]); L(ng, ro.outputs["C"], sc_n.inputs["Value"])
L(ng, sc_n.outputs[0], go.inputs[0])

# 2. repeat_nested (3 x 4 = 12)
o, ng, gi, go = make_obj("repeat_nested", [(0,0,0)])
ri1 = ng.nodes.new("GeometryNodeRepeatInput"); ro1 = ng.nodes.new("GeometryNodeRepeatOutput"); ri1.pair_with_output(ro1)
ri2 = ng.nodes.new("GeometryNodeRepeatInput"); ro2 = ng.nodes.new("GeometryNodeRepeatOutput"); ri2.pair_with_output(ro2)
ri1.inputs["Iterations"].default_value = 3
ri2.inputs["Iterations"].default_value = 4
sp = ng.nodes.new("GeometryNodeSetPosition"); sp.inputs["Offset"].default_value = (1.0, 0.0, 0.0)
L(ng, gi.outputs[0], ri1.inputs["Geometry"])
L(ng, ri1.outputs["Geometry"], ri2.inputs["Geometry"])
L(ng, ri2.outputs["Geometry"], sp.inputs["Geometry"])
L(ng, sp.outputs["Geometry"], ro2.inputs["Geometry"])
L(ng, ro2.outputs["Geometry"], ro1.inputs["Geometry"])
L(ng, ro1.outputs["Geometry"], go.inputs[0])

# 3. repeat_zero
o, ng, gi, go = make_obj("repeat_zero", [(2,3,4)])
ri = ng.nodes.new("GeometryNodeRepeatInput"); ro = ng.nodes.new("GeometryNodeRepeatOutput"); ri.pair_with_output(ro)
ri.inputs["Iterations"].default_value = 0
sp = ng.nodes.new("GeometryNodeSetPosition"); sp.inputs["Offset"].default_value = (99.0, 0.0, 0.0)
L(ng, gi.outputs[0], ri.inputs["Geometry"]); L(ng, ri.outputs["Geometry"], sp.inputs["Geometry"])
L(ng, sp.outputs["Geometry"], ro.inputs["Geometry"]); L(ng, ro.outputs["Geometry"], go.inputs[0])

# 4. foreach_point
o, ng, gi, go = make_obj("foreach_point", [(0,0,0), (3,0,0), (6,0,0)])
fi = ng.nodes.new("GeometryNodeForeachGeometryElementInput")
fo = ng.nodes.new("GeometryNodeForeachGeometryElementOutput")
fi.pair_with_output(fo); fo.domain = 'POINT'
fo.input_items.new('VECTOR', 'Pos')
pos = ng.nodes.new("GeometryNodeInputPosition")
L(ng, gi.outputs[0], fi.inputs["Geometry"]); L(ng, pos.outputs[0], fi.inputs["Pos"])
cb = ng.nodes.new("GeometryNodeMeshCube"); cb.inputs["Size"].default_value = (1,1,1)
tr = ng.nodes.new("GeometryNodeTransform")
L(ng, cb.outputs["Mesh"], tr.inputs["Geometry"]); L(ng, fi.outputs["Pos"], tr.inputs["Translation"])
L(ng, tr.outputs[0], fo.inputs["Geometry"])
gen_out = [s for s in fo.outputs if s.identifier.startswith("Generation_")][0]
L(ng, gen_out, go.inputs[0])

# 5. foreach_edge
o, ng, gi, go = make_obj("foreach_edge")
cb = ng.nodes.new("GeometryNodeMeshCube"); cb.inputs["Size"].default_value = (2,2,2)
fi = ng.nodes.new("GeometryNodeForeachGeometryElementInput")
fo = ng.nodes.new("GeometryNodeForeachGeometryElementOutput")
fi.pair_with_output(fo); fo.domain = 'EDGE'
L(ng, cb.outputs["Mesh"], fi.inputs["Geometry"])
sp = ng.nodes.new("GeometryNodeSetPosition")
comb = ng.nodes.new("ShaderNodeCombineXYZ")
L(ng, fi.outputs["Index"], comb.inputs["Z"])
L(ng, fi.outputs["Element"], sp.inputs["Geometry"]); L(ng, comb.outputs[0], sp.inputs["Offset"])
L(ng, sp.outputs[0], fo.inputs["Geometry"])
L(ng, [s for s in fo.outputs if s.identifier.startswith("Generation_")][0], go.inputs[0])

# 6. foreach_face
o, ng, gi, go = make_obj("foreach_face")
cb = ng.nodes.new("GeometryNodeMeshCube"); cb.inputs["Size"].default_value = (2,2,2)
fi = ng.nodes.new("GeometryNodeForeachGeometryElementInput")
fo = ng.nodes.new("GeometryNodeForeachGeometryElementOutput")
fi.pair_with_output(fo); fo.domain = 'FACE'
L(ng, cb.outputs["Mesh"], fi.inputs["Geometry"])
sp = ng.nodes.new("GeometryNodeSetPosition")
comb = ng.nodes.new("ShaderNodeCombineXYZ")
L(ng, fi.outputs["Index"], comb.inputs["X"])
L(ng, fi.outputs["Element"], sp.inputs["Geometry"]); L(ng, comb.outputs[0], sp.inputs["Offset"])
L(ng, sp.outputs[0], fo.inputs["Geometry"])
L(ng, [s for s in fo.outputs if s.identifier.startswith("Generation_")][0], go.inputs[0])

# 7. foreach_spline
o, ng, gi, go = make_obj("foreach_spline")
l1 = ng.nodes.new("GeometryNodeCurvePrimitiveLine"); l1.inputs["End"].default_value = (0,0,1)
l2 = ng.nodes.new("GeometryNodeCurvePrimitiveLine"); l2.inputs["Start"].default_value = (2,0,0); l2.inputs["End"].default_value = (2,0,1)
jg = ng.nodes.new("GeometryNodeJoinGeometry"); L(ng, l1.outputs[0], jg.inputs[0]); L(ng, l2.outputs[0], jg.inputs[0])
fi = ng.nodes.new("GeometryNodeForeachGeometryElementInput")
fo = ng.nodes.new("GeometryNodeForeachGeometryElementOutput")
fi.pair_with_output(fo); fo.domain = 'CURVE'
L(ng, jg.outputs[0], fi.inputs["Geometry"])
sp = ng.nodes.new("GeometryNodeSetPosition")
comb = ng.nodes.new("ShaderNodeCombineXYZ"); L(ng, fi.outputs["Index"], comb.inputs["Y"])
L(ng, fi.outputs["Element"], sp.inputs["Geometry"]); L(ng, comb.outputs[0], sp.inputs["Offset"])
L(ng, sp.outputs[0], fo.inputs["Geometry"])
c2m = ng.nodes.new("GeometryNodeCurveToMesh")
L(ng, [s for s in fo.outputs if s.identifier.startswith("Generation_")][0], c2m.inputs["Curve"])
L(ng, c2m.outputs[0], go.inputs[0])

# 8. foreach_instance
o, ng, gi, go = make_obj("foreach_instance")
ml = ng.nodes.new("GeometryNodeMeshLine"); ml.inputs["Count"].default_value = 3; ml.inputs["Offset"].default_value = (2,0,0)
cb = ng.nodes.new("GeometryNodeMeshCube"); cb.inputs["Size"].default_value = (1,1,1)
iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
L(ng, ml.outputs[0], iop.inputs["Points"]); L(ng, cb.outputs["Mesh"], iop.inputs["Instance"])
fi = ng.nodes.new("GeometryNodeForeachGeometryElementInput")
fo = ng.nodes.new("GeometryNodeForeachGeometryElementOutput")
fi.pair_with_output(fo); fo.domain = 'INSTANCE'
L(ng, iop.outputs[0], fi.inputs["Geometry"])
ti = ng.nodes.new("GeometryNodeTranslateInstances")
comb = ng.nodes.new("ShaderNodeCombineXYZ"); L(ng, fi.outputs["Index"], comb.inputs["Z"])
L(ng, fi.outputs["Element"], ti.inputs["Instances"]); L(ng, comb.outputs[0], ti.inputs["Translation"])
L(ng, ti.outputs[0], fo.inputs["Geometry"])
ri_n = ng.nodes.new("GeometryNodeRealizeInstances")
L(ng, [s for s in fo.outputs if s.identifier.startswith("Generation_")][0], ri_n.inputs["Geometry"])
L(ng, ri_n.outputs[0], go.inputs[0])

# 9. sim_step
o, ng, gi, go = make_obj("sim_step", [(0,0,0)])
si = ng.nodes.new("GeometryNodeSimulationInput"); so = ng.nodes.new("GeometryNodeSimulationOutput"); si.pair_with_output(so)
so.state_items.new('FLOAT', 'Vel')
si.inputs["Vel"].default_value = 1.0
L(ng, gi.outputs[0], si.inputs["Geometry"])
sp = ng.nodes.new("GeometryNodeSetPosition")
comb = ng.nodes.new("ShaderNodeCombineXYZ")
L(ng, si.outputs["Delta Time"], comb.inputs["X"])
L(ng, si.outputs["Vel"], comb.inputs["Y"])
L(ng, si.outputs["Geometry"], sp.inputs["Geometry"]); L(ng, comb.outputs[0], sp.inputs["Offset"])
add = ng.nodes.new("ShaderNodeMath"); add.operation = 'ADD'; add.inputs[1].default_value = 2.0
L(ng, si.outputs["Vel"], add.inputs[0]); L(ng, add.outputs[0], so.inputs["Vel"])
L(ng, sp.outputs[0], so.inputs["Geometry"]); L(ng, so.outputs["Geometry"], go.inputs[0])

# 10. curve_line_to_mesh_caps
o, ng, gi, go = make_obj("curve_line_to_mesh_caps")
cl = ng.nodes.new("GeometryNodeCurvePrimitiveLine"); cl.inputs["Start"].default_value = (0,0,0); cl.inputs["End"].default_value = (0,0,2)
rc = ng.nodes.new("GeometryNodeResampleCurve"); rc.inputs["Mode"].default_value = 'Count'; rc.inputs["Count"].default_value = 5
sr = ng.nodes.new("GeometryNodeSetCurveRadius"); sr.inputs["Radius"].default_value = 0.5
ir = ng.nodes.new("GeometryNodeInputRadius")
cc = ng.nodes.new("GeometryNodeCurvePrimitiveCircle"); cc.inputs["Resolution"].default_value = 8; cc.inputs["Radius"].default_value = 1.0
c2m = ng.nodes.new("GeometryNodeCurveToMesh"); c2m.inputs["Fill Caps"].default_value = True
L(ng, cl.outputs[0], rc.inputs["Curve"]); L(ng, rc.outputs[0], sr.inputs["Curve"])
L(ng, sr.outputs[0], c2m.inputs["Curve"]); L(ng, cc.outputs["Curve"], c2m.inputs["Profile Curve"])
L(ng, ir.outputs[0], c2m.inputs["Scale"]); L(ng, c2m.outputs[0], go.inputs[0])

# 11. curve_resample_length
o, ng, gi, go = make_obj("curve_resample_length")
cl = ng.nodes.new("GeometryNodeCurvePrimitiveLine"); cl.inputs["End"].default_value = (4,0,0)
rc = ng.nodes.new("GeometryNodeResampleCurve"); rc.inputs["Mode"].default_value = 'Length'; rc.inputs["Length"].default_value = 1.0
c2m = ng.nodes.new("GeometryNodeCurveToMesh")
L(ng, cl.outputs[0], rc.inputs["Curve"]); L(ng, rc.outputs[0], c2m.inputs["Curve"]); L(ng, c2m.outputs[0], go.inputs[0])

# 12. curve_bezier_eval
o, ng, gi, go = make_obj("curve_bezier_eval")
bz = ng.nodes.new("GeometryNodeCurvePrimitiveBezierSegment"); bz.inputs["Resolution"].default_value = 8
bz.inputs["Start"].default_value = (-1,0,0); bz.inputs["Start Handle"].default_value = (-0.5,1,0)
bz.inputs["End Handle"].default_value = (0.5,1,0); bz.inputs["End"].default_value = (1,0,0)
rc = ng.nodes.new("GeometryNodeResampleCurve"); rc.inputs["Mode"].default_value = 'Evaluated'
c2m = ng.nodes.new("GeometryNodeCurveToMesh")
L(ng, bz.outputs[0], rc.inputs["Curve"]); L(ng, rc.outputs[0], c2m.inputs["Curve"]); L(ng, c2m.outputs[0], go.inputs[0])

# 13. curve_quad_bezier_trim
o, ng, gi, go = make_obj("curve_quad_bezier_trim")
qb = ng.nodes.new("GeometryNodeCurveQuadraticBezier"); qb.inputs["Resolution"].default_value = 8
qb.inputs["Start"].default_value = (0,0,0); qb.inputs["Middle"].default_value = (1,2,0); qb.inputs["End"].default_value = (2,0,0)
tm = ng.nodes.new("GeometryNodeTrimCurve"); tm.mode = 'FACTOR'
tm.inputs["Start"].default_value = 0.25; tm.inputs["End"].default_value = 0.75
c2m = ng.nodes.new("GeometryNodeCurveToMesh")
L(ng, qb.outputs[0], tm.inputs["Curve"]); L(ng, tm.outputs[0], c2m.inputs["Curve"]); L(ng, c2m.outputs[0], go.inputs[0])

# 14. curve_params_endpoint
o, ng, gi, go = make_obj("curve_params_endpoint")
cl = ng.nodes.new("GeometryNodeCurvePrimitiveLine"); cl.inputs["End"].default_value = (0,0,4)
rc = ng.nodes.new("GeometryNodeResampleCurve"); rc.inputs["Count"].default_value = 5
ep = ng.nodes.new("GeometryNodeCurveEndpointSelection"); ep.inputs["Start Size"].default_value = 1; ep.inputs["End Size"].default_value = 1
sp_p = ng.nodes.new("GeometryNodeSplineParameter")
comb = ng.nodes.new("ShaderNodeCombineXYZ"); L(ng, sp_p.outputs["Factor"], comb.inputs["X"])
sp = ng.nodes.new("GeometryNodeSetPosition")
L(ng, cl.outputs[0], rc.inputs["Curve"]); L(ng, rc.outputs[0], sp.inputs["Geometry"])
L(ng, ep.outputs[0], sp.inputs["Selection"]); L(ng, comb.outputs[0], sp.inputs["Offset"])
c2m = ng.nodes.new("GeometryNodeCurveToMesh")
L(ng, sp.outputs[0], c2m.inputs["Curve"]); L(ng, c2m.outputs[0], go.inputs[0])

# 15. mesh_to_curve_roundtrip
o, ng, gi, go = make_obj("mesh_to_curve_roundtrip")
mc = ng.nodes.new("GeometryNodeMeshCircle"); mc.inputs["Vertices"].default_value = 6; mc.inputs["Radius"].default_value = 1.0
m2c = ng.nodes.new("GeometryNodeMeshToCurve")
cc = ng.nodes.new("GeometryNodeCurvePrimitiveCircle"); cc.inputs["Resolution"].default_value = 4; cc.inputs["Radius"].default_value = 0.1
c2m = ng.nodes.new("GeometryNodeCurveToMesh")
L(ng, mc.outputs[0], m2c.inputs["Mesh"]); L(ng, m2c.outputs[0], c2m.inputs["Curve"])
L(ng, cc.outputs["Curve"], c2m.inputs["Profile Curve"]); L(ng, c2m.outputs[0], go.inputs[0])

# 16. curve_interpolate_hair
o, ng, gi, go = make_obj("curve_interpolate_hair")
g1 = ng.nodes.new("GeometryNodeCurvePrimitiveLine"); g1.inputs["Start"].default_value = (0,0,0); g1.inputs["End"].default_value = (0,0,2)
g2 = ng.nodes.new("GeometryNodeCurvePrimitiveLine"); g2.inputs["Start"].default_value = (2,0,0); g2.inputs["End"].default_value = (2,1,2)
jg = ng.nodes.new("GeometryNodeJoinGeometry"); L(ng, g1.outputs[0], jg.inputs[0]); L(ng, g2.outputs[0], jg.inputs[0])
pts = ng.nodes.new("GeometryNodePoints"); pts.inputs["Count"].default_value = 3
idx = ng.nodes.new("GeometryNodeInputIndex")
comb = ng.nodes.new("ShaderNodeCombineXYZ"); L(ng, idx.outputs[0], comb.inputs["X"]); L(ng, comb.outputs[0], pts.inputs["Position"])
ic = ng.nodes.new("GeometryNodeInterpolateCurves"); ic.inputs["Max Neighbors"].default_value = 2
L(ng, jg.outputs[0], ic.inputs["Guide Curves"]); L(ng, pts.outputs[0], ic.inputs["Points"])
c2m = ng.nodes.new("GeometryNodeCurveToMesh"); L(ng, ic.outputs["Curves"], c2m.inputs["Curve"]); L(ng, c2m.outputs[0], go.inputs[0])

# 17. vol_mesh_to_vol_to_mesh
o, ng, gi, go = make_obj("vol_mesh_to_vol_to_mesh")
cb = ng.nodes.new("GeometryNodeMeshCube"); cb.inputs["Size"].default_value = (2,2,2)
m2v = ng.nodes.new("GeometryNodeMeshToVolume"); m2v.inputs["Resolution Mode"].default_value = 'Size'
m2v.inputs["Voxel Size"].default_value = 0.25; m2v.inputs["Density"].default_value = 1.0; m2v.inputs["Interior Band Width"].default_value = 0.5
v2m = ng.nodes.new("GeometryNodeVolumeToMesh"); v2m.inputs["Threshold"].default_value = 0.5
L(ng, cb.outputs["Mesh"], m2v.inputs["Mesh"]); L(ng, m2v.outputs[0], v2m.inputs["Volume"]); L(ng, v2m.outputs[0], go.inputs[0])

# 18. vol_points_to_vol_to_mesh
o, ng, gi, go = make_obj("vol_points_to_vol_to_mesh")
pts = ng.nodes.new("GeometryNodePoints"); pts.inputs["Count"].default_value = 1
p2v = ng.nodes.new("GeometryNodePointsToVolume"); p2v.inputs["Resolution Mode"].default_value = 'Size'
p2v.inputs["Voxel Size"].default_value = 0.2; p2v.inputs["Radius"].default_value = 1.0; p2v.inputs["Density"].default_value = 1.0
v2m = ng.nodes.new("GeometryNodeVolumeToMesh"); v2m.inputs["Threshold"].default_value = 0.5
L(ng, pts.outputs[0], p2v.inputs["Points"]); L(ng, p2v.outputs[0], v2m.inputs["Volume"]); L(ng, v2m.outputs[0], go.inputs[0])

# 19. vol_cube_to_mesh
o, ng, gi, go = make_obj("vol_cube_to_mesh")
vc = ng.nodes.new("GeometryNodeVolumeCube")
vc.inputs["Min"].default_value = (-1,-1,-1); vc.inputs["Max"].default_value = (1,1,1)
vc.inputs["Resolution X"].default_value = 12; vc.inputs["Resolution Y"].default_value = 12; vc.inputs["Resolution Z"].default_value = 12
pos = ng.nodes.new("GeometryNodeInputPosition")
ln = ng.nodes.new("ShaderNodeVectorMath"); ln.operation = 'LENGTH'; L(ng, pos.outputs[0], ln.inputs[0])
sub = ng.nodes.new("ShaderNodeMath"); sub.operation = 'SUBTRACT'; sub.inputs[0].default_value = 1.0; L(ng, ln.outputs["Value"], sub.inputs[1])
L(ng, sub.outputs[0], vc.inputs["Density"])
v2m = ng.nodes.new("GeometryNodeVolumeToMesh"); v2m.inputs["Threshold"].default_value = 0.2
L(ng, vc.outputs[0], v2m.inputs["Volume"]); L(ng, v2m.outputs[0], go.inputs[0])

# 20. sdf_offset_union
o, ng, gi, go = make_obj("sdf_offset_union")
c1 = ng.nodes.new("GeometryNodeMeshCube"); c1.inputs["Size"].default_value = (2,2,2)
c2 = ng.nodes.new("GeometryNodeMeshCube"); c2.inputs["Size"].default_value = (2,2,2)
tr = ng.nodes.new("GeometryNodeTransform"); tr.inputs["Translation"].default_value = (1.5,0,0); L(ng, c2.outputs["Mesh"], tr.inputs["Geometry"])
s1 = ng.nodes.new("GeometryNodeMeshToSDFGrid"); s1.inputs["Voxel Size"].default_value = 0.2; s1.inputs["Band Width"].default_value = 5
s2 = ng.nodes.new("GeometryNodeMeshToSDFGrid"); s2.inputs["Voxel Size"].default_value = 0.2; s2.inputs["Band Width"].default_value = 5
L(ng, c1.outputs["Mesh"], s1.inputs["Mesh"]); L(ng, tr.outputs[0], s2.inputs["Mesh"])
off = ng.nodes.new("GeometryNodeSDFGridOffset"); off.inputs["Distance"].default_value = 0.4; L(ng, s1.outputs[0], off.inputs["Grid"])
sb = ng.nodes.new("GeometryNodeSDFGridBoolean"); sb.operation = 'UNION'
L(ng, off.outputs[0], sb.inputs["Grid 2"]); L(ng, s2.outputs[0], sb.inputs["Grid 2"])
sbg = ng.nodes.new("GeometryNodeSetGridBackground"); sbg.inputs["Background"].default_value = 1.0; L(ng, sb.outputs[0], sbg.inputs["Grid"])
g2m = ng.nodes.new("GeometryNodeGridToMesh"); g2m.inputs["Threshold"].default_value = 0.0
L(ng, sbg.outputs[0], g2m.inputs["Grid"]); L(ng, g2m.outputs[0], go.inputs[0])

# 21. mesh_split_edges
o, ng, gi, go = make_obj("mesh_split_edges")
cb = ng.nodes.new("GeometryNodeMeshCube"); cb.inputs["Size"].default_value = (2,2,2)
se = ng.nodes.new("GeometryNodeSplitEdges")
L(ng, cb.outputs["Mesh"], se.inputs["Mesh"]); L(ng, se.outputs[0], go.inputs[0])

# 22. mesh_dual
o, ng, gi, go = make_obj("mesh_dual")
cb = ng.nodes.new("GeometryNodeMeshCube"); cb.inputs["Size"].default_value = (2,2,2)
dm = ng.nodes.new("GeometryNodeDualMesh")
L(ng, cb.outputs["Mesh"], dm.inputs["Mesh"]); L(ng, dm.outputs[0], go.inputs[0])

# 23. mesh_scale_elements
o, ng, gi, go = make_obj("mesh_scale_elements")
cb = ng.nodes.new("GeometryNodeMeshCube"); cb.inputs["Size"].default_value = (2,2,2)
se = ng.nodes.new("GeometryNodeSplitEdges")
sce = ng.nodes.new("GeometryNodeScaleElements"); sce.domain = 'FACE'; sce.inputs["Scale"].default_value = 0.5
L(ng, cb.outputs["Mesh"], se.inputs["Mesh"]); L(ng, se.outputs[0], sce.inputs["Geometry"]); L(ng, sce.outputs[0], go.inputs[0])

# 24. mesh_boolean_diff
o, ng, gi, go = make_obj("mesh_boolean_diff")
c1 = ng.nodes.new("GeometryNodeMeshCube"); c1.inputs["Size"].default_value = (2,2,2)
c2 = ng.nodes.new("GeometryNodeMeshCube"); c2.inputs["Size"].default_value = (2,2,2)
tr = ng.nodes.new("GeometryNodeTransform"); tr.inputs["Translation"].default_value = (1,0,0); L(ng, c2.outputs["Mesh"], tr.inputs["Geometry"])
mb = ng.nodes.new("GeometryNodeMeshBoolean"); mb.operation = 'DIFFERENCE'; mb.solver = 'MANIFOLD'
L(ng, c1.outputs["Mesh"], mb.inputs["Mesh 1"]); L(ng, tr.outputs[0], mb.inputs["Mesh 2"]); L(ng, mb.outputs["Mesh"], go.inputs[0])

# 25. instances_trs
o, ng, gi, go = make_obj("instances_trs")
ml = ng.nodes.new("GeometryNodeMeshLine"); ml.inputs["Count"].default_value = 3; ml.inputs["Offset"].default_value = (2,0,0)
cb = ng.nodes.new("GeometryNodeMeshCube"); cb.inputs["Size"].default_value = (1,1,1)
iop = ng.nodes.new("GeometryNodeInstanceOnPoints"); L(ng, ml.outputs[0], iop.inputs["Points"]); L(ng, cb.outputs["Mesh"], iop.inputs["Instance"])
ti = ng.nodes.new("GeometryNodeTranslateInstances"); ti.inputs["Translation"].default_value = (0,1,0)
ri_t = ng.nodes.new("GeometryNodeRotateInstances"); ri_t.inputs["Rotation"].default_value = (0,0,math.pi/2)
si_t = ng.nodes.new("GeometryNodeScaleInstances"); si_t.inputs["Scale"].default_value = (1,2,1)
rl = ng.nodes.new("GeometryNodeRealizeInstances")
L(ng, iop.outputs[0], ti.inputs["Instances"]); L(ng, ti.outputs[0], ri_t.inputs["Instances"])
L(ng, ri_t.outputs[0], si_t.inputs["Instances"]); L(ng, si_t.outputs[0], rl.inputs["Geometry"]); L(ng, rl.outputs[0], go.inputs[0])

# 26. fields_raycast_accum_menu
o, ng, gi, go = make_obj("fields_raycast_accum_menu")
gr = ng.nodes.new("GeometryNodeMeshGrid"); gr.inputs["Size X"].default_value = 2.0; gr.inputs["Size Y"].default_value = 2.0
gr.inputs["Vertices X"].default_value = 3; gr.inputs["Vertices Y"].default_value = 3
tgt = ng.nodes.new("GeometryNodeMeshGrid"); tgt.inputs["Size X"].default_value = 10.0; tgt.inputs["Size Y"].default_value = 10.0
tr = ng.nodes.new("GeometryNodeTransform"); tr.inputs["Translation"].default_value = (0,0,5); L(ng, tgt.outputs["Mesh"], tr.inputs["Geometry"])
rc = ng.nodes.new("GeometryNodeRaycast"); rc.inputs["Ray Direction"].default_value = (0,0,1); rc.inputs["Ray Length"].default_value = 10.0
L(ng, tr.outputs[0], rc.inputs["Target Geometry"])
acc = ng.nodes.new("GeometryNodeAccumulateField"); acc.data_type = 'FLOAT'; acc.domain = 'POINT'; acc.inputs["Value"].default_value = 1.0
ca = ng.nodes.new("GeometryNodeCaptureAttribute"); ca.domain = 'POINT'; ca.capture_items.new('FLOAT', 'Dist')
L(ng, gr.outputs["Mesh"], ca.inputs["Geometry"]); L(ng, rc.outputs["Hit Distance"], ca.inputs["Dist"])
ms = ng.nodes.new("GeometryNodeMenuSwitch"); ms.data_type = 'FLOAT'
ms.inputs["Menu"].default_value = 'B'
ms.inputs[1].default_value = 0.0; ms.inputs[2].default_value = 2.0
sp = ng.nodes.new("GeometryNodeSetPosition")
comb = ng.nodes.new("ShaderNodeCombineXYZ")
L(ng, ca.outputs["Dist"], comb.inputs["Z"])
L(ng, ca.outputs["Geometry"], sp.inputs["Geometry"]); L(ng, comb.outputs[0], sp.inputs["Offset"])
s1 = ng.nodes.new("GeometryNodeStoreNamedAttribute"); s1.data_type = 'FLOAT'; s1.inputs["Name"].default_value = "acc_lead"
L(ng, sp.outputs[0], s1.inputs["Geometry"]); L(ng, acc.outputs["Leading"], s1.inputs["Value"])
s2 = ng.nodes.new("GeometryNodeStoreNamedAttribute"); s2.data_type = 'FLOAT'; s2.inputs["Name"].default_value = "menu_v"
L(ng, s1.outputs[0], s2.inputs["Geometry"]); L(ng, ms.outputs["Output"], s2.inputs["Value"])
L(ng, s2.outputs[0], go.inputs[0])

# 27. custom_normals_merge
o, ng, gi, go = make_obj("custom_normals_merge",
    [(0,0,0),(1,0,0),(1,1,0),(0,1,0), (1,0,0),(2,0,0),(2,1,0),(1,1,0)],
    [],
    [(0,1,2,3),(4,5,6,7)])
# Set custom split normals pointing (0, 0, 1) tilted to (0.6, 0, 0.8)
o.data.normals_split_custom_set([(0.6, 0.0, 0.8)] * 8)
o.data.update()
mbd = ng.nodes.new("GeometryNodeMergeByDistance"); mbd.inputs["Distance"].default_value = 0.001
nrm = ng.nodes.new("GeometryNodeInputNormal")
sp = ng.nodes.new("GeometryNodeSetPosition")
L(ng, gi.outputs[0], mbd.inputs["Geometry"]); L(ng, mbd.outputs[0], sp.inputs["Geometry"])
L(ng, nrm.outputs["Normal"], sp.inputs["Offset"]); L(ng, sp.outputs[0], go.inputs[0])

# 28. textures_ramp_curve
o, ng, gi, go = make_obj("textures_ramp_curve")
gr = ng.nodes.new("GeometryNodeMeshGrid"); gr.inputs["Vertices X"].default_value = 3; gr.inputs["Vertices Y"].default_value = 3
wv = ng.nodes.new("ShaderNodeTexWave"); wv.inputs["Scale"].default_value = 1.0
vr = ng.nodes.new("ShaderNodeTexVoronoi"); vr.inputs["Scale"].default_value = 2.0
cr = ng.nodes.new("ShaderNodeValToRGB")
cr.color_ramp.elements[0].color = (1,0,0,1); cr.color_ramp.elements[1].color = (0,0,1,1)
L(ng, wv.outputs["Fac"], cr.inputs["Fac"])
fc = ng.nodes.new("ShaderNodeFloatCurve")
fc.mapping.curves[0].points[0].location = (0.0, 0.2)
fc.mapping.curves[0].points[1].location = (1.0, 0.8)
fc.mapping.update()
L(ng, wv.outputs["Fac"], fc.inputs["Value"])
s1 = ng.nodes.new("GeometryNodeStoreNamedAttribute"); s1.data_type = 'FLOAT'; s1.inputs["Name"].default_value = "wave"
L(ng, gr.outputs["Mesh"], s1.inputs["Geometry"]); L(ng, wv.outputs["Fac"], s1.inputs["Value"])
s2 = ng.nodes.new("GeometryNodeStoreNamedAttribute"); s2.data_type = 'FLOAT'; s2.inputs["Name"].default_value = "fcurve"
L(ng, s1.outputs[0], s2.inputs["Geometry"]); L(ng, fc.outputs["Value"], s2.inputs["Value"])
s3 = ng.nodes.new("GeometryNodeStoreNamedAttribute"); s3.data_type = 'FLOAT_COLOR'; s3.inputs["Name"].default_value = "ramp"
L(ng, s2.outputs[0], s3.inputs["Geometry"]); L(ng, cr.outputs["Color"], s3.inputs["Value"])
s4 = ng.nodes.new("GeometryNodeStoreNamedAttribute"); s4.data_type = 'FLOAT'; s4.inputs["Name"].default_value = "vor"
L(ng, s3.outputs[0], s4.inputs["Geometry"]); L(ng, vr.outputs["Distance"], s4.inputs["Value"])
L(ng, s4.outputs[0], go.inputs[0])

# Save at frame 1
out_blend = os.path.abspath("crates/ba-core/tests/fixtures/eval/gn_parity.blend")
bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=True)

# Record Blender 5.3.1 oracle
oracle = {}
dg = bpy.context.evaluated_depsgraph_get()
for obj in sorted(sc.objects, key=lambda x: x.name):
    eo = obj.evaluated_get(dg)
    em = eo.to_mesh()
    vs = [tuple(round(c, 5) for c in v.co) for v in em.vertices]
    if vs:
        mn = [min(v[k] for v in vs) for k in range(3)]
        mx = [max(v[k] for v in vs) for k in range(3)]
    else:
        mn = mx = [0,0,0]
    info = {"verts": len(vs), "edges": len(em.edges), "faces": len(em.polygons), "min": mn, "max": mx}
    if len(vs) <= 10:
        info["positions"] = vs
    for an in ("out_f","out_i","out_b","out_c","acc_lead","menu_v","wave","fcurve","ramp"):
        if an in em.attributes:
            a = em.attributes[an]
            if a.data_type == 'FLOAT':
                info[an] = [round(d.value, 5) for d in a.data]
            elif a.data_type == 'INT':
                info[an] = [int(d.value) for d in a.data]
            elif a.data_type == 'BOOLEAN':
                info[an] = [bool(d.value) for d in a.data]
            elif a.data_type == 'FLOAT_COLOR':
                info[an] = [[round(c, 5) for c in d.color] for d in a.data]
    oracle[obj.name] = info
    eo.to_mesh_clear()

# Multi-frame sim oracle
sim_frames = {}
sim_obj = bpy.data.objects["sim_step"]
for f in [1, 2, 3, 4, 5]:
    sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    eo = sim_obj.evaluated_get(dg)
    em = eo.to_mesh()
    sim_frames[str(f)] = [round(c, 6) for c in em.vertices[0].co]
    eo.to_mesh_clear()
oracle["__sim_frames__"] = sim_frames

with open("/tmp/gn_parity_oracle.json", "w") as fp:
    json.dump(oracle, fp, indent=2)
print("ORACLE_OK", len(oracle), "size=", os.path.getsize(out_blend))
for k, v in oracle.items():
    print(f"  {k}: {json.dumps(v)[:180]}")