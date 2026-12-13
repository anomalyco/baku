"""Deterministic Blender fixtures. JS here and in the graders runs inside Baku."""

from engine import checked, payload

STUDIO = """
const s=C.scene;
s.render.engine='CYCLES'; s.cycles.samples=1; s.cycles.use_denoising=false;
s.render.film_transparent=true; s.cycles.seed=params.seed; s.frame_start=1; s.frame_end=3;
s.render.fps=24;
function color(name,rgb){
 const mat=D.materials.new(name); mat.use_nodes=true; mat.use_fake_user=true;
 const bs=mat.node_tree.nodes.get('Principled BSDF');
 bs.inputs.get('Base Color').default_value=[...rgb,1];
 bs.inputs.get('Emission Color').default_value=[...rgb,1];
 bs.inputs.get('Emission Strength').default_value=1; return mat;
}
function cube(name,loc,size,mat){
 bpy.ops.mesh.primitive_cube_add({size:size,location:loc});
 const o=C.object; o.name=name; o.data.name=name+'Mesh'; o.data.materials.append(mat); return o;
}
function camera(){
 const cam=D.objects.new('Lens', D.cameras.new('Lens')); s.collection.objects.link(cam);
 cam.location=[0,0,8]; cam.data.type='ORTHO'; cam.data.ortho_scale=4; s.camera=cam; return cam;
}
"""
PALETTE = """
const amber=color('Amber',[1,.08,.005]), mint=color('Mint',[.005,.9,.25]);
"""
HERO = (
    STUDIO
    + PALETTE
    + """
const cam=camera(), hero=cube('Hero',[0,0,0],1,amber);
const mk=s.timeline_markers.new('Cut',{frame:1}); mk.camera=cam;
C.view_layer.update(); return s.objects.length;
"""
)
# One shared mesh for the panel; the animated foreground has its own geometry.
RICH = (
    STUDIO
    + PALETTE
    + """
const cam=camera(), badge=cube('Badge',[params.x-.5,-.25,0],1,amber);
badge['batch']=params.seed; badge.keyframe_insert('location',{frame:1});
badge.location.x=params.x+.5; badge.keyframe_insert('location',{frame:3});
const slate=color('Slate',[.025,.035,.08]);
const ref=cube('Stud0',[-4.875,-3,-1],.17,slate);
const mesh=ref.data;
for(let i=1;i<1000;i++){
 const ob=D.objects.new('Stud'+i,mesh);
 ob.location=[(i%40-19.5)/4,(Math.floor(i/40)-12)/4,-1]; s.collection.objects.link(ob);
}
cam.location.x=-1; s.frame_set(2); C.view_layer.update();
return [s.objects.length,badge.matrix_world[0][3]];
"""
)
REVISION = """
const cam=D.objects.get('Lens');
cam.location.x=-1+params.i/128;
C.view_layer.update();
return cam.matrix_world[0][3];
"""
REPAIR = (
    STUDIO
    + PALETTE
    + """
camera();
const o=cube('Crown',[params.x,.25,0],1,amber);o['batch']=params.seed;
cube('Pin',[1,-.5,0],.25,mint); C.view_layer.update();return true;
"""
)
FAULT = """const part = D.objects.get('Crown');
part.location.x += 0.5;
part.scale = 0.5;
return part.location.x;
"""
MOVE = (
    STUDIO
    + PALETTE
    + """
camera();const mover=cube('Courier',[0,0,0],1,amber);mover['batch']=params.seed;
C.view_layer.update();return true;
"""
)
DOCK = (
    STUDIO
    + """
camera();cube('Dock',[0,0,0],.65,color('Slate',[.04,.06,.2]));C.view_layer.update();
return true;
"""
)
PARTS = [("port", "Port", -1, "Amber"), ("starboard", "Starboard", 1, "Mint")]
PART = (
    STUDIO
    + """
const tint=params.name==='Port'?color('Amber',[1,.08,.005]):color('Mint',[.005,.9,.25]);
const ob=cube(params.name,[params.x,0,0],.65,tint);
ob['batch']=params.serial;C.view_layer.update();
"""
)
MERGE = """
for(const name of ['Port','Starboard']){
 const lib=D.libraries.load('/work/'+name.toLowerCase()+'.blend',{objects:[name]});
 C.scene.collection.objects.link(lib.objects[0]);
}
C.view_layer.update();
"""


def paired(b, method, requests):
    replies = b.batch([("tools/call", {"name": method, "arguments": args}) for args in requests])
    return [payload(method, reply) for reply in replies]


def start_parts(b):
    return paired(
        b,
        "session_reset",
        [{"session": session, "width": 96, "height": 96} for session, *_ in PARTS],
    )


def make_parts(b, seed, publish=False):
    args = []
    for session, name, x, _ in PARTS:
        tail = (
            "await ba.session.save({path:'/work/'+params.name.toLowerCase()+'.blend'});"
            if publish
            else ""
        )
        args.append(
            {
                "session": session,
                "code": PART + tail + "return ob.name;",
                "params": {
                    "name": name,
                    "x": x if publish else 0,
                    "serial": seed + x,
                    "seed": seed,
                },
            }
        )
    result = paired(b, "script_run", args)
    checked([r["result"] for r in result] == [p[1] for p in PARTS], "misrouted worker responses")
    return result


def prepare(b, task, seed):
    b.reset()
    cfg = {"seed": seed}
    if task == "build":
        b.js(STUDIO + PALETTE + "return s.objects.length;", params=cfg)
    elif task == "iteration":
        cfg["x"] = (2 + seed % 3) / 4
        checked(b.js(RICH, params=cfg) == [1002, cfg["x"]], "rich scene fixture mismatch")
        for i in range(1, 101):
            changed = b.script(REVISION, params={"i": i})
            checked(
                changed["result"] == -1 + i / 128
                and changed["changed"]["objects"]["changed_names"] == ["Lens"],
                "missed camera revision",
            )
        b.call("snapshot_save", name="r100")
        cfg["atomic_revisions"] = 100
    elif task == "repair":
        cfg["x"] = -(3 + seed % 3) / 4
        b.js(REPAIR, params=cfg)
        (b.work / "revision.js").write_text(FAULT)
        b.call("snapshot_save", name="before")
    elif task == "assembly":
        start_parts(b)
        make_parts(b, seed)
        b.js(DOCK, params=cfg)
    elif task == "sequence":
        b.js(MOVE, params=cfg)
    else:
        raise ValueError(task)
    return cfg
