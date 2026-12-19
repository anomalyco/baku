const mesh = await bulk.mesh_read({object: 'Tri', evaluated: false});
const tri = D.objects.get('Tri');
const bsdf = tri.data.materials[0].node_tree.nodes.get('Principled BSDF');
return {
  positions: Array.from(mesh.positions),
  triangles: Array.from(mesh.face_vertices),
  translation: Array.from(tri.location),
  material: Array.from(bsdf.inputs.get('Base Color').default_value),
};
