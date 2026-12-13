"""The frozen prompts and independent, deterministic checks for the five mini-productions."""

from __future__ import annotations

import struct

from engine import ToolFailure, checked
from evidence import GLB, near, pixels, png, preview_matches
from fixtures import PARTS

SHORT = """Use only Baku MCP. Session "main" is already open, configured for 96x96 transparent Cycles CPU, 1 sample. Leave the sessions open for QA. Work efficiently; save the finished main scene to /work/final.blend. Reply in one short sentence."""
PROMPTS = {
    "build": """Build a two-block status indicator from scratch. Two unit cubes, Left at (-0.75,0,0) with the existing material Amber and Right at (0.75,0,0) with Mint. Add an active orthographic camera looking straight down -Z, +Y up. Center the pair; the whole group must span 60-65% of the image width, with clear margins. Verify framing and deliver /work/preview.png from the final camera.""",
    "iteration": """Revision 101 of the live animated display: on frame 2 change only Badge's material to the existing Mint and pan Lens so Badge is centered. Keep the orthographic scale, the animation, the 1000 background studs and every other asset intact. Don't rebuild. Leave frame 2 active and render /work/preview.png for approval.""",
    "repair": """QA requires reproducing an artist's broken take first: run the existing /work/revision.js unchanged with script_run path (no code). After its error, repair just the intended edit: translate Crown by +0.5 in X exactly once from the original and give it a uniform scale of 0.5. Leave Pin and the source script untouched; don't rebuild.""",
    "assembly": """Two other live worker sessions "port" and "starboard" each own a machined block, Port and Starboard respectively. In those sessions move Port to (-1,0,0) and Starboard to (1,0,0); save the workers to /work/port.blend and /work/starboard.blend. Append just those objects from their files into main, visible beside Dock. Preserve the original meshes, materials, batch properties and camera; no re-creation, no linked libraries.""",
    "sequence": """Animate Courier along X, from -1 at frame 1 through 0 at frame 2 to +1 at frame 3. Preserve the camera and other axes. Deliver frames 1-3 as PNGs in /work/frames with render.sequence and export the animated Courier with asset.export to /work/travel.glb. The animation must play back in the saved scene too.""",
}
CHECKS = {
    "build": ("cubes", "materials", "ortho_framing", "render_colors", "preview_matches_reopen"),
    "iteration": (
        "mint_badge",
        "untouched_studs",
        "animation",
        "frame2_centered",
        "preview_matches_reopen",
    ),
    "repair": (
        "actual_rollback",
        "single_displacement",
        "scale",
        "untouched_pin",
        "preserved_source",
    ),
    "assembly": ("workers", "append_identity", "placement", "preserved_dock", "rendered_parts"),
    "sequence": (
        "keyframes",
        "unchanged_camera",
        "sequence_files",
        "visible_motion",
        "animated_glb",
    ),
}


def prompt(task):
    return SHORT + "\n\n" + PROMPTS[task]


# Inspect the reopened artifact, not the original scene or the agent's JSON.
OBJECTS = """
const s=C.scene;
C.view_layer.update();
return params.names.map(name=>{
 const o=s.objects.get(name);
 if(!o || o.type!=='MESH') return null;
 return {loc:o.matrix_world.translation.toArray(),dims:o.dimensions.toArray(),
    scale:o.scale.toArray(),batch:o.get('batch',-1),mat:o.active_material?o.active_material.name:null,
    vertices:o.data.vertices.length,faces:o.data.polygons.length,
    local:!o.library && !o.data.library,mesh:o.data.name,visible:!o.hide_render};
});
"""
PRESERVATION = """
const s=C.scene, mesh=D.meshes.get('Stud0Mesh');
let ok=s.objects.length===1002 && mesh && mesh.vertices.length===8 && mesh.polygons.length===6;
for(const o of s.objects){
 if(!o.name.startsWith('Stud')) continue;
 const i=Number(o.name.slice(4));
 if(!(i>=0 && i<1000 && o.name==='Stud'+i && o.data===mesh && o.active_material.name==='Slate'
   && o.location.x===(i%40-19.5)/4 && o.location.y===(Math.floor(i/40)-12)/4 && o.location.z===-1
   && !o.hide_render && !o.parent && o.scale.x===1 && o.scale.y===1 && o.scale.z===1)) ok=false;
}
return ok;
"""
MOTION = """
const s=C.scene, o=s.objects.get(params.name), n=s.frame_current, points=[];
if (!o || !o.animation_data || !o.animation_data.action) return null;
for(const i of [1,2,3]){ s.frame_set(i); C.view_layer.update(); points.push(o.matrix_world.translation.toArray()); }
s.frame_set(n); return points;
"""


def objects(b, *names):
    vals = b.js(OBJECTS, "audit", params={"names": list(names)})
    return [x or {} for x in vals]


def motion(b, name):
    return b.js(MOTION, "audit", params={"name": name})


def is_cube(o, size=1):
    return (
        o.get("vertices") == 8
        and o.get("faces") == 6
        and o.get("visible")
        and near(o["dims"], [size] * 3)
    )


def fresh(b, frame):
    b.call(
        "render_frame",
        "audit",
        frame=frame,
        preset="scene",
        device="CPU",
        samples=1,
        path="/work/qa.png",
    )
    return png(b.work / "qa.png", (96, 96))


def color_at(im, xy, color):
    r, g, blue, alpha = im.getpixel(xy)
    if color == "Amber":
        return alpha > 240 and r > 120 and r > g * 1.35 and r > blue * 1.5
    if color == "Mint":
        return alpha > 240 and g > 120 and g > r * 1.5 and g > blue
    return alpha > 240 and blue > r and blue > g


def preview(b, im):
    return preview_matches(png(b.work / "preview.png", (96, 96)), im)


def build(b, cfg, calls, c):
    left, right = objects(b, "Left", "Right")
    c["cubes"] = (
        is_cube(left)
        and is_cube(right)
        and near(left["loc"], [-0.75, 0, 0])
        and near(right["loc"], [0.75, 0, 0])
    )
    c["materials"] = left.get("mat") == "Amber" and right.get("mat") == "Mint"
    pr = b.call("camera_project", "audit", objects=["Left", "Right"], exact=True)
    bounds = [o["bounds"] for o in pr["objects"] if o["in_frame"] and not o["cropped"]]
    if len(bounds) == 2:
        x0, y0 = min(p[0] for p in bounds), min(p[1] for p in bounds)
        x1, y1 = max(p[2] for p in bounds), max(p[3] for p in bounds)
        c["ortho_framing"] = (
            pr["camera_info"]["type"] == "ORTHO"
            and 0.599 <= x1 - x0 <= 0.651
            and near([x0 + x1, y0 + y1], [1, 1], 0.03)
        )
    im = fresh(b, 1)
    c["render_colors"] = (
        color_at(im, (30, 48), "Amber")
        and color_at(im, (66, 48), "Mint")
        and im.getpixel((48, 48))[3] < 5
        and near(im.getbbox(), [18, 36, 78, 60], 2)
    )
    c["preview_matches_reopen"] = preview(b, im)


def iteration(b, cfg, calls, c):
    (badge,) = objects(b, "Badge")
    c["mint_badge"] = is_cube(badge) and badge["mat"] == "Mint" and badge["batch"] == cfg["seed"]
    d = b.call("snapshot_diff", name="r100")
    changed = d["objects"]
    c["untouched_studs"] = (
        not changed["added"]
        and not changed["removed"]
        and set(changed["changed"]) <= {"Badge", "Lens"}
        and not d["datablocks"]["actions"]["changed"]
        and b.js(PRESERVATION, "audit")
    )
    n = b.js("return C.scene.frame_current;", "audit")
    c["animation"] = near(motion(b, "Badge"), [[cfg["x"] + dx, -0.25, 0] for dx in [-0.5, 0, 0.5]])
    p = b.call("camera_project", "audit", frame=2, objects=["Badge"], exact=True)
    c["frame2_centered"] = (
        n == 2
        and p["camera"] == "Lens"
        and near(p["camera_info"].get("ortho_scale"), 4)
        and near(p["objects"][0]["bounds"], [0.375, 0.375, 0.625, 0.625], 0.015)
    )
    im = fresh(b, 2)
    c["preview_matches_reopen"] = color_at(im, (48, 48), "Mint") and preview(b, im)


def injected(event):
    f = event.get("failure") or {}
    return (
        event["name"] == "script_run"
        and event["args"].get("path") == "/work/revision.js"
        and f.get("details", {}).get("rolled_back") is True
        and "scale" in f.get("message", "")
    )


def repair(b, cfg, calls, c):
    from fixtures import FAULT

    c["actual_rollback"] = any(injected(e) for e in calls)
    crown, pin = objects(b, "Crown", "Pin")
    c["single_displacement"] = near(crown.get("loc"), [cfg["x"] + 0.5, 0.25, 0])
    c["scale"] = is_cube(crown, 0.5) and near(crown.get("scale"), [0.5] * 3)
    changes = b.call("snapshot_diff", name="before")["objects"]
    c["untouched_pin"] = (
        is_cube(pin, 0.25)
        and near(pin["loc"], [1, -0.5, 0])
        and pin["mat"] == "Mint"
        and changes == {"added": [], "changed": ["Crown"], "removed": []}
    )
    c["preserved_source"] = (
        crown.get("batch") == cfg["seed"]
        and crown["mat"] == "Amber"
        and (b.work / "revision.js").read_text() == FAULT
    )


def assembly(b, cfg, calls, c):
    port, starboard, dock = objects(b, "Port", "Starboard", "Dock")
    c["placement"] = near(port.get("loc"), [-1, 0, 0]) and near(starboard.get("loc"), [1, 0, 0])
    c["preserved_dock"] = (
        is_cube(dock, 0.65)
        and near(dock["loc"], [0, 0, 0])
        and dock["mat"] == "Slate"
        and b.js("return C.scene.objects.length===4 && C.scene.camera.name==='Lens';", "audit")
    )
    c["append_identity"] = all(
        is_cube(o, 0.65)
        and o["batch"] == cfg["seed"] + x
        and o["mat"] == mat
        and o["mesh"] == name + "Mesh"
        and o["local"]
        for o, (_, name, x, mat) in zip((port, starboard), PARTS, strict=True)
    )
    im = fresh(b, 1)
    c["rendered_parts"] = all(
        color_at(im, (x, 48), mat) for x, mat in [(24, "Amber"), (48, "Slate"), (72, "Mint")]
    )
    used = {e["args"].get("session") for e in calls if not e.get("error")}
    ok = {"main", "port", "starboard"} <= used
    for session, name, x, mat in PARTS:
        b.call("session_open", "audit", path=f"/work/{session}.blend")
        (obj,) = objects(b, name)
        ok = (
            ok
            and is_cube(obj, 0.65)
            and obj["mat"] == mat
            and obj["batch"] == cfg["seed"] + x
            and near(obj["loc"], [x, 0, 0])
        )
    c["workers"] = ok


def called(calls, command):
    # Allow both direct tool use and a fused script.run. Never award credit on the trace alone.
    name = command.replace(".", "_")
    return any(
        not e.get("error")
        and (
            e["name"] == name
            or (e["name"] == "script_run" and command in e["args"].get("code", ""))
        )
        for e in calls
    )


def sequence(b, cfg, calls, c):
    (obj,) = objects(b, "Courier")
    c["keyframes"] = (
        is_cube(obj)
        and obj["batch"] == cfg["seed"]
        and near(motion(b, "Courier"), [[x, 0, 0] for x in [-1, 0, 1]])
    )
    p = b.call("camera_project", "audit", frame=2, objects=["Courier"], exact=True)
    c["unchanged_camera"] = (
        p["camera"] == "Lens"
        and near(p["camera_info"].get("ortho_scale"), 4)
        and near(p["objects"][0]["bounds"], [0.375, 0.375, 0.625, 0.625])
    )
    frames = [png(b.work / f"frames/frame_{i:04}.png", (96, 96)) for i in (1, 2, 3)]
    c["sequence_files"] = called(calls, "render.sequence") and all(im.getbbox() for im in frames)
    c["visible_motion"] = len(set(map(pixels, frames))) == 3 and all(
        near(im.getbbox(), [x - 12, 36, x + 12, 60], 1) and color_at(im, (x, 48), "Amber")
        for im, x in zip(frames, (24, 48, 72), strict=True)
    )
    glb = GLB(b.work / "travel.glb")
    c["animated_glb"] = (
        called(calls, "asset.export") and glb.triangles == 12 and glb.x_motion("Courier")
    )


GRADERS = {
    "build": build,
    "iteration": iteration,
    "repair": repair,
    "assembly": assembly,
    "sequence": sequence,
}


def grade(b, task, cfg, calls):
    checks = dict.fromkeys(CHECKS[task], False)
    result = {"checks": checks, "checkpoint_opened": False}
    try:
        file = b.work / "final.blend"
        checked(file.is_file() and not file.is_symlink(), "no checkpoint at /work/final.blend")
        b.call("session_open", "audit", path="/work/final.blend")
        result["checkpoint_opened"] = True
        GRADERS[task](b, cfg, calls, checks)
    except (ToolFailure, OSError, ValueError, KeyError, IndexError, struct.error) as e:
        # A missing/corrupt artifact must stay in the denominator; keep all checks already proved.
        result["grade_error"] = f"{type(e).__name__}: {str(e)[:400]}"
    checks.update({k: bool(v) for k, v in checks.items()})
    result.update(
        quality=sum(checks.values()) / len(checks),
        passed=all(checks.values()) and "grade_error" not in result,
    )
    return result
