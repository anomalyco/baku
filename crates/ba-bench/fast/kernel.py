"""Tier A: interleaved, checked MCP operations. All times in ms unless explicitly labelled."""

from __future__ import annotations

import json
import math
import shutil
import struct
import sys
import zlib
from collections import defaultdict
from contextlib import ExitStack
from statistics import median

from engine import CLOCK, Bench, ToolFailure, checked, dump, sha
from evidence import GLB, fbx_triangles, near, pixels, png
from fixtures import DOCK, HERO, MERGE, PARTS, make_parts, start_parts

GRID = """
const list=C.scene.collection.objects;
for(let i=0;i<params.n;i++){
 const o=D.objects.new('Tile'+i,null);o.location=[i%100,Math.floor(i/100),0];list.link(o);
}
C.view_layer.update();return C.scene.objects.length;
"""
CHANGE = """
const o=D.objects.get(params.name);
o.location.x=params.x;C.view_layer.update();
if(o.matrix_world[0][3]!==params.x) throw Error('stale matrix');
"""
STEP = CHANGE + "return o.matrix_world[0][3];"
# Date.now() is the VM's ms timer. Batch real evaluations; never report this as bare C++ time.
BATCH = """
const o=D.objects.get(params.name);o.location.x=0;C.view_layer.update();
const ms=[];
for(let k=0;k<5;k++){
 const start=Date.now();
 for(let i=1;i<=40;i++){
   const x=(40*k+i)/8;o.location.x=x;C.view_layer.update();
   if(o.matrix_world[0][3]!==x) throw Error('stale matrix');
 }
 ms.push((Date.now()-start)/40);
}
return ms;
"""
FUSED = """
const o=D.objects.get('Hero');o.location.x=params.x;C.view_layer.update();
const p=await ba.camera.project({objects:['Hero'],exact:true});
if(!p.objects[0].in_frame || p.objects[0].cropped.length) throw Error('cropped');
const saved=await ba.session.save({path:'/work/take.blend',copy:true,compress:false});
const preview=await ba.render.frame({path:'/work/take.png',preset:'scene',device:'CPU',samples:1});
return [o.matrix_world[0][3],p.objects[0].pixels,saved.bytes,preview.bytes];
"""
GLOBE = """
bpy.ops.mesh.primitive_ico_sphere_add({subdivisions:params.sub,radius:1});
C.object.name='Globe'; return C.object.data.polygons.length;
"""


def stats(values):
    return {
        "n": len(values),
        "p50_ms": round(median(values), 4),
        "p95_ms": round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 4),
        "ms": values,
    }


class Recorder:
    def __init__(self):
        self.samples = defaultdict(list)
        self.proof = {}
        self.active = 0

    def timed(self, label, action, *args, **kwargs):
        t = CLOCK()
        v = action(*args, **kwargs)
        self.samples[label].append(round((CLOCK() - t) * 1000, 4))
        return v

    def json(self):
        return {
            "active_s": round(self.active, 4),
            "metrics": {k: stats(v) for k, v in self.samples.items()},
            "proof": self.proof,
        }


def boot(b, rec, gpu=False):
    mode = "gpu" if gpu else "cpu"
    first = rec.timed(f"{mode}.cold_reset", b.reset)
    info = b.call("session_info")
    checked(first["object_count"] == 0 and info["gpu"]["enabled"] == gpu, f"unexpected {mode} mode")
    rec.proof[mode] = {k: info[k] for k in ("build", "blender_version", "gpu")}
    for _ in range(3):
        rec.timed(f"{mode}.warm_reset", b.reset)
        pong = rec.timed(f"{mode}.warm_ping", b.call, "session_ping")
        checked(pong["pong"] and pong["session_id"] == "main", "lost warm worker")
    checked(b.call("session_info")["pid"] == info["pid"], "warm worker restarted")


def exact_diff(b, n, name, changed=False):
    d = b.call("snapshot_diff", name="baseline")
    want = {"added": 0, "removed": 0, "changed": int(changed), "unchanged": n + 1 - int(changed)}
    checked(
        d["summary"] == want and d["objects"]["changed"] == ([name] if changed else []),
        f"{n} wrong snapshot digest: {d['summary']}",
    )
    return d["summary"]


def fail_atomic(b, obj):
    try:
        b.script(
            CHANGE + "throw Error('forced after evaluation');", params={"name": obj, "x": 51.5}
        )
    except ToolFailure as exc:
        e = exc.data["structuredContent"]
        checked(
            "forced after evaluation" in e["message"]
            and e["details"]["rolled_back"]
            and not e["details"].get("pixels_not_restored"),
            "expected exact rollback",
        )
        return
    raise ValueError("bad edit committed")


def sparse(b, rec, n):
    key = f"{n // 1000}k"
    target = "Tile" + str(n - 1)
    b.reset()
    checked(b.js(GRID, params={"n": n}) == n, "bad sparse scene size")
    yield
    # These really are 105 independent commits with Baku's default atomic fence, not a JS loop.
    for i in range(1, 106):
        phase = "01_10" if i <= 10 else ("11_100" if i <= 100 else "101_105")
        r = rec.timed(f"{key}.atomic_{phase}", b.script, STEP, params={"name": target, "x": i / 8})
        checked(
            r["result"] == i / 8
            and r["changed"]["objects"]
            == {"added": 0, "changed": 1, "changed_names": [target], "removed": 0},
            f"{key} revision {i} wrong changed set",
        )
        yield
    ms = b.js(BATCH, params={"name": target})
    checked(len(ms) == 5 and min(ms) >= 0, "bad JS timing")
    rec.samples[f"{key}.evaluated"].extend(ms)
    snap = rec.timed(f"{key}.snapshot", b.call, "snapshot_save", name="baseline")
    yield
    start = CLOCK()
    rec.timed(f"{key}.rollback", fail_atomic, b, target)
    after = rec.timed(f"{key}.digest", exact_diff, b, n, target)
    rec.samples[f"{key}.verified_rollback"].append(round((CLOCK() - start) * 1000, 4))
    checked(
        b.js("return D.objects.get(params.name).matrix_world[0][3];", params={"name": target})
        == 25,
        "rollback changed matrix",
    )
    yield
    b.js(STEP, params={"name": target, "x": 14.75})
    dirty = exact_diff(b, n, target, True)
    rec.timed(f"{key}.restore", b.call, "snapshot_restore", name="baseline")
    restored = rec.timed(f"{key}.digest", exact_diff, b, n, target)
    checked(
        b.js("return D.objects.get(params.name).matrix_world[0][3];", params={"name": target})
        == 25,
        "restore changed matrix",
    )
    rec.proof[key] = {
        "objects": n,
        "target": target,
        "atomic_commits": 105,
        "batch_evaluations": 200,
        "snapshot_bytes": snap["bytes"],
        "after_failure": after,
        "positive_control": dirty,
        "after_restore": restored,
    }
    yield


def visual(b, rec, seed):
    # Keep the 1k scene alive at revision 105+. Add a camera, shot marker and an emissive hero.
    checked(b.js(HERO, params={"seed": seed}) == 1002, "bad visual fixture")
    hashes = []
    for i, x in enumerate((-0.25, -0.125, 0, 0.125, 0.25)):
        r = rec.timed("fused.warm" if i else "fused.cold", b.script, FUSED, params={"x": x})
        mx, bbox, blend_bytes, frame_bytes = r["result"]
        im = png(b.work / "take.png", (96, 96))
        checked(
            mx == x
            and near(im.getbbox(), bbox, 1)
            and (b.work / "take.blend").stat().st_size == blend_bytes
            and (b.work / "take.png").stat().st_size == frame_bytes
            and r.get("previews"),
            f"bad fused receipt: {r['result']}",
        )
        hashes.append(pixels(im))
        yield
    checked(len(set(hashes)) == len(hashes), "stale fused preview")
    rec.proof["fused"] = {"pixels": hashes, "checkpoint_bytes": blend_bytes}
    cache = {}
    for label, x, reuse in (
        ("cold", None, 0),
        ("hit", None, 1),
        ("leaf", 0.875, 0),
        ("revert", 0.25, 1),
        ("forced", None, 0),
    ):
        if x is not None:
            b.js(STEP, params={"name": "Hero", "x": x})
        out = rec.timed(
            "cache." + label,
            b.call,
            "render_contact_sheet",
            shots=True,
            preset="scene",
            tile_width=96,
            tile_height=96,
            samples=1,
            path="/work/sheet.png",
            label_position="none",
            device="CPU",
            cache=label != "forced",
        )
        c = out["cache"]
        checked(
            c["tiles_reused"] == reuse and c["tiles_rendered"] == 1 - reuse,
            f"unexpected {label} tile reuse: {c}",
        )
        cache[label] = {"pixels": pixels(png(b.work / "sheet.png")), **c}
        yield
    a = cache["cold"]["pixels"]
    checked(
        all(cache[k]["pixels"] == a for k in ("hit", "revert", "forced"))
        and cache["leaf"]["pixels"] != a,
        "shot cache does not match fresh pixels",
    )
    rec.proof["cache"] = cache
    b.call("session_open", path="/work/take.blend")
    checked(
        b.js("return [C.scene.objects.length,D.objects.get('Hero').matrix_world[0][3]];")
        == [1002, 0.25],
        "fused checkpoint failed reopen",
    )
    yield


def exports(b, rec):
    for sub, tris in ((7, 81920), (8, 327680)):
        key = "82k" if sub == 7 else "328k"
        b.reset()
        checked(b.js(GLOBE, params={"sub": sub}) == tris, "bad sphere")
        yield
        rows = {}
        for suffix in ("glb", "fbx"):
            # Preserve first-use cost (including the stock exporter load) separately.
            labels = ["first", "warm"] if sub == 7 else ["warm"]
            for label in labels:
                dest = "sphere." + suffix
                f = b.work / dest
                f.unlink(missing_ok=True)
                metric = f"{key}.{suffix}_{label}"
                out = rec.timed(
                    metric,
                    b.call,
                    "asset_export",
                    path="/work/" + dest,
                    objects=["Globe"],
                    export_animations=False,
                )
                actual = GLB(f).triangles if suffix == "glb" else fbx_triangles(f)
                checked(actual == tris and f.stat().st_size == out["bytes"], f"{metric} bad file")
                rows[metric] = {"bytes": out["bytes"], "triangles": actual, "sha256": sha(f)}
                f.unlink()
                yield
        save = rec.timed(
            f"{key}.blend", b.call, "session_save", path="/work/sphere.blend", compress=False
        )
        b.call("session_open", path="/work/sphere.blend")
        checked(
            b.js("return C.scene.objects.get('Globe').data.polygons.length;") == tris, "bad .blend"
        )
        rows["blend"] = {"bytes": save["bytes"], "reopened_triangles": tris}
        rec.proof[key] = rows
        yield


def parts(b, rec, seed):
    b.reset()
    rec.timed("parts.parallel_boot", start_parts, b)
    rec.timed("parts.parallel_publish", make_parts, b, seed, True)
    yield
    for _ in range(3):
        b.reset()
        b.js(DOCK, params={"seed": seed})
        v = rec.timed(
            "parts.merge",
            b.js,
            MERGE
            + """
            return ['Port','Starboard'].map(n=>{
             const o=C.scene.objects.get(n);return [o.matrix_world[0][3],o['batch'],o.active_material.name];
            });""",
        )
        checked(v == [[x, seed + x, mat] for _, _, x, mat in PARTS], "misrouted or unlinked part")
        yield
    b.call("session_save", path="/work/merged.blend")
    b.call("session_open", path="/work/merged.blend")
    checked(b.js("return C.scene.objects.length;") == 4, "bad assembly on reopen")
    rec.proof["parts"] = {"reopened_objects": 4, "parts": v}


def sequence(b, rec, seed):
    rec.proof["catalog"] = {
        "tools": len(b.catalog["tools"]),
        "guide_bytes": len(b.init["instructions"].encode()),
        "list_bytes": len(json.dumps(b.catalog["tools"], separators=(",", ":")).encode()),
    }
    boot(b, rec)
    yield
    yield from sparse(b, rec, 1000)
    yield from visual(b, rec, seed)
    yield from sparse(b, rec, 5000)
    yield from exports(b, rec)
    yield from parts(b, rec, seed)


def run(builds, directory, seed, gpu=False, reverse=False, keep=False):
    start = CLOCK()
    recs = {name: Recorder() for name in builds}
    phase = "startup"
    stopped = None
    try:
        with ExitStack() as stack:
            progs = {}
            for name, build in builds.items():
                b = stack.enter_context(Bench(build, directory / name, start + 29))
                progs[name] = sequence(b, recs[name], seed)
            # One operation at a time. Both arms use fresh sessions; reverse first mover each step.
            step = 0
            while progs:
                order = list(progs)
                if (step + reverse) % 2:
                    order.reverse()
                for name in order:
                    phase = f"{name} step {step}"
                    t = CLOCK()
                    if next(progs[name], False) is False:
                        del progs[name]
                    recs[name].active += CLOCK() - t
                step += 1
        if gpu:
            for name, build in builds.items():
                phase = f"{name} gpu boot"
                with Bench(build, directory / name / "gpu", start + 29, gpu=True) as b:
                    boot(b, recs[name], True)
                    checked(b.call("session_shutdown")["exited"], "GPU worker still live")
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, struct.error, zlib.error) as e:
        stopped = f"{phase}: {type(e).__name__}: {str(e)[:700]}"
    arms = {name: rec.json() for name, rec in recs.items()}
    for name, data in arms.items():
        d = directory / name
        d.mkdir(exist_ok=True, parents=True)
        dump(d / "result.json", data)
        if not keep and not stopped:
            shutil.rmtree(d / "work")
    elapsed = round(CLOCK() - start, 4)
    print(f"A {elapsed:.2f}s: {stopped or 'all invariants passed'}", file=sys.stderr, flush=True)
    return {
        "wall_s": elapsed,
        "usd": 0,
        "complete": stopped is None,
        "stopped": stopped,
        "order": "BA/AB" if reverse else "AB/BA",
        "arms": arms,
    }
