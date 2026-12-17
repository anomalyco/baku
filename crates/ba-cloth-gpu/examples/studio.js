// ba script crates/ba-cloth-gpu/examples/studio.js --atomic false
const s=C.scene;
for (const o of Array.from(s.objects)) D.objects.remove(o,{do_unlink:true});
s.frame_start=1;s.frame_end=190;s.render.fps=24;s.frame_set(1);
function mesh(name,pts,faces){
  const d=D.meshes.new(name);
  d.from_pydata(pts,[],faces);d.update();
  const o=D.objects.new(name,d);s.collection.objects.link(o);return o;
}
const n=128,h=48;
const pts=[],faces=[];
for(let j=0;j<=h;j++){
  for(let i=0;i<n;i++){
    const t=j/h,a=2*Math.PI*i/n,r=.185+.105*t+.011*t*Math.cos(12*a);
    pts.push([r*Math.cos(a),r*Math.sin(a),1-.46*t]);
    const k=j*n+i,l=j*n+(i+1)%n;
    if(j<h)faces.push([k,k+n,l+n,l]);
  }
}
const o=mesh("Flare",pts,faces);
const g=o.vertex_groups.new({name:"Pin"});
g.add(Array.from({length:n},(_,i)=>i),1,"REPLACE");
bpy.ops.mesh.primitive_uv_sphere_add({segments:32,ring_count:20,radius:.172,location:[0,0,.776]});
const ball=C.active_object;
ball.name="Form";ball.modifiers.new("Contact","COLLISION");
C.view_layer.update();ball.collision.thickness_outer=.002;
for(const [frame,x] of [[1,0],[48,.045],[96,-.045],[144,.045],[190,0]]){
  ball.location=[x,0,.776];ball.keyframe_insert("location",{frame});
}
s.frame_set(1);
const m=o.modifiers.new("Studio","CLOTH"),c=m.collision_settings;
m.settings.quality=8;m.settings.vertex_group_mass="Pin";
c.use_collision=true;c.use_self_collision=true;c.distance_min=.0015;c.self_distance_min=.003;c.collision_quality=4;
s.frame_set(1);
return {verts:pts.length,triangles:faces.length*2};
