"""CPU-only positive and negative controls for each scorer, using real Baku artifacts."""

import shutil
import tempfile
from pathlib import Path

from engine import Bench, ToolFailure, checked
from fixtures import MERGE, PARTS, prepare
from PIL import Image
from tasks import PROMPTS, grade

SAVE = """await ba.session.save({path:'/work/final.blend'});"""
PREVIEW = (
    """await ba.render.frame({path:'/work/preview.png',preset:'scene',device:'CPU',samples:1});"""
)


def reference(b, task):
    def script(code, session="main"):
        b.script(code, session)
        calls.append({"name": "script_run", "args": {"code": code, "session": session}})

    calls = []
    if task == "build":
        script(
            """
            const s=C.scene;
            const cam=D.objects.new('Lens',D.cameras.new('Lens'));s.collection.objects.link(cam);
            s.camera=cam;cam.location.z=8;cam.data.type='ORTHO';cam.data.ortho_scale=4;
            for (const x of [-.75,.75]) {
             bpy.ops.mesh.primitive_cube_add({size:1,location:[x,0,0]});
             C.object.name=x<0?'Left':'Right';
             C.object.data.materials.append(D.materials.get(x<0?'Amber':'Mint'));
            }
            C.view_layer.update();"""
            + SAVE
            + PREVIEW
        )
    elif task == "iteration":
        script(
            """
            const badge=D.objects.get('Badge');badge.active_material=D.materials.get('Mint');
            C.scene.camera.location=[badge.location.x,badge.location.y,8];C.view_layer.update();"""
            + SAVE
            + PREVIEW
        )
    elif task == "repair":
        try:
            b.call("script_run", path="/work/revision.js")
        except ToolFailure as e:
            calls.append(
                {
                    "name": "script_run",
                    "args": {"path": "/work/revision.js"},
                    "failure": e.data["structuredContent"],
                    "error": True,
                }
            )
        script("const o=D.objects.get('Crown');o.location.x+=.5;o.scale=[.5,.5,.5];" + SAVE)
    elif task == "assembly":
        for session, name, x, _ in PARTS:
            script(
                f"D.objects.get('{name}').location.x={x};"
                f"await ba.session.save({{path:'/work/{session}.blend'}});",
                session,
            )
        script(MERGE + SAVE)
    elif task == "sequence":
        script(
            """
            const o=D.objects.get('Courier');
            for(const f of [1,3]){o.location.x=f-2;o.keyframe_insert('location',{frame:f});}
            C.scene.frame_set(1);"""
            + SAVE
            + """
            await ba.render.sequence({out_dir:'/work/frames',frame_start:1,frame_end:3,device:'CPU'});
            await ba.asset.export({path:'/work/travel.glb',objects:['Courier'],export_animations:true});
            """
        )
    return calls


def run(build):
    with tempfile.TemporaryDirectory(prefix="fast-bench-check-") as tmp:
        for i, task in enumerate(PROMPTS):
            with Bench(build, Path(tmp) / task) as b:
                cfg = prepare(b, task, 10100 + i)
                calls = reference(b, task)
                good = grade(b, task, cfg, calls)
                checked(good["passed"], (task, good))
                if task == "build":
                    Image.new("RGBA", (96, 96), "red").save(b.work / "preview.png")
                    key = "preview_matches_reopen"
                elif task == "iteration":
                    b.script("D.objects.get('Stud17').location.x+=.5;" + SAVE)
                    key = "untouched_studs"
                elif task == "repair":
                    b.script("D.objects.get('Crown').location.x+=.5;" + SAVE)
                    key = "single_displacement"
                elif task == "assembly":
                    b.script("D.objects.get('Port')['batch']=7;" + SAVE)
                    key = "append_identity"
                else:
                    shutil.copyfile(
                        b.work / "frames/frame_0001.png", b.work / "frames/frame_0003.png"
                    )
                    (b.work / "travel.glb").write_bytes(b"glTF")
                    key = "visible_motion"
                bad = grade(b, task, cfg, calls)
                checked(not bad["passed"] and not bad["checks"][key], (task, bad))
                if task == "sequence":
                    checked(not bad["checks"]["animated_glb"], "truncated GLB accepted")
                print(f"{task}: good {good['quality']:.0%}; rejected {key}")
