const tri = D.objects.get('Tri');
// Modifier 1: Subdivision Surface, SIMPLE, level 1.
const sub = tri.modifiers.new('Subdiv', 'SUBSURF');
sub.subdivision_type = 'SIMPLE';
sub.levels = 1;
sub.render_levels = 1;

// Modifier 2: Geometry Nodes: Set Position Z+0.1 -> Distribute Points on Faces
// -> Instance on Points with a small cube -> Realize Instances.
const ng = D.node_groups.new('ScatterTriangle', 'GeometryNodeTree');
ng.interface.new_socket({name: 'Geometry', in_out: 'INPUT', socket_type: 'NodeSocketGeometry'});
ng.interface.new_socket({name: 'Geometry', in_out: 'OUTPUT', socket_type: 'NodeSocketGeometry'});
const gin = ng.nodes.new('NodeGroupInput');
const gout = ng.nodes.new('NodeGroupOutput');
const setpos = ng.nodes.new('GeometryNodeSetPosition');
setpos.inputs.get('Offset').default_value = [0.0, 0.0, 0.1];
const dist = ng.nodes.new('GeometryNodeDistributePointsOnFaces');
dist.distribute_method = 'RANDOM';
dist.inputs.get('Density').default_value = 24.0;
dist.inputs.get('Seed').default_value = 7;
const cube = ng.nodes.new('GeometryNodeMeshCube');
cube.inputs.get('Size').default_value = [0.08, 0.08, 0.08];
const inst = ng.nodes.new('GeometryNodeInstanceOnPoints');
const realize = ng.nodes.new('GeometryNodeRealizeInstances');
ng.links.new(gin.outputs.get('Geometry'), setpos.inputs.get('Geometry'));
ng.links.new(setpos.outputs.get('Geometry'), dist.inputs.get('Mesh'));
ng.links.new(dist.outputs.get('Points'), inst.inputs.get('Points'));
ng.links.new(cube.outputs.get('Mesh'), inst.inputs.get('Instance'));
ng.links.new(inst.outputs.get('Instances'), realize.inputs.get('Geometry'));
ng.links.new(realize.outputs.get('Geometry'), gout.inputs.get('Geometry'));
const gn = tri.modifiers.new('Scatter', 'NODES');
gn.node_group = ng;


const ev = await bulk.mesh_read({object: 'Tri', evaluated: true});
tri.modifiers.clear();
await bulk.mesh_upload({
  object: 'Tri', positions: ev.positions, face_sizes: ev.face_sizes,
  face_vertices: ev.face_vertices, smooth: false,
});
tri.location = [0.125, 0, 0];
tri.data.materials[0].node_tree.nodes.get("Principled BSDF").inputs.get("Base Color").default_value = [0.5, 0.25, 0.125, 1];
return {vertices: ev.positions.length / 3, faces: ev.face_sizes.length};
