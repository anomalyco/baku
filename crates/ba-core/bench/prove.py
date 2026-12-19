#!/usr/bin/env python3
"""Run the isolated native test, then dev-76 validation. No Blender in the native process tree."""
import json
import os
from pathlib import Path
import struct
import statistics
import subprocess
import sys
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
SESSION = f"native-proof-{os.getpid()}"
ROOT = Path(tempfile.mkdtemp(prefix="native-proof-"))
os.environ.update(BAKU_STATE_DIR=str(ROOT / "state"), BAKU_RUNTIME_DIR=str(ROOT / "run"),
                  BA_NATIVE_INPUT=str(ROOT / "input.blend"), BA_NATIVE_OUTPUT=str(ROOT / "native.blend"))
print(ROOT, flush=True)


def ba(*args):
    output = subprocess.check_output(["ba", "--session", SESSION, *args], text=True)
    data = json.loads(output)
    if data.get("warnings") or data.get("ok") is False:
        raise RuntimeError(data)
    return data


def render(path):
    return ba("render.frame", "--engine", "CYCLES", "--device", "CPU", "--width", "256",
              "--height", "256", "--samples", "4", "--attach", "none", "--path", path)


def sample(stop, peaks):
    # ps reports Mach resident_size in KiB on Darwin. Sum concurrent RSS,
    # including the separate daemon (reparented to PID 1) or Cycles child.
    while not stop.is_set():
        rows = []
        for line in subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss=,command="],
                                            text=True, errors="replace").splitlines():
            fields = line.split(None, 3)
            if len(fields) == 4:
                pid, parent, rss, command = fields
                rows.append((int(pid), int(parent), int(rss), command))
        tracked = {os.getpid()}
        tracked.update(pid for pid, _, _, cmd in rows if f"--session {SESSION} " in cmd)
        for _ in range(3):
            tracked.update(pid for pid, parent, _, cmd in rows if parent in tracked and
                           os.path.basename(cmd.split()[0]) != "ps")
        peaks.append(sum(rss for pid, _, rss, _ in rows if pid in tracked and pid != os.getpid()))


def measure(label, operation):
    stop, peaks = threading.Event(), []
    probe = threading.Thread(target=sample, args=(stop, peaks))
    probe.start()
    start = time.perf_counter()
    try:
        operation()
    finally:
        elapsed = time.perf_counter() - start
        stop.set()
        probe.join()
    assert peaks and max(peaks) > 0
    print(f"{label}: {elapsed * 1000:.1f} ms, sampled peak {max(peaks) / 1024:.1f} MiB "
          f"({len(peaks)} samples)", flush=True)
    return elapsed * 1000, max(peaks) / 1024


def baseline(run):
    ba("session.open", "--path", ROOT / "input.blend")
    counts = ba("script", HERE / "baseline.js")["result"]
    assert counts["vertices"] == 240, counts
    render(ROOT / f"baseline-{run}.png")
    ba("session.save", "--path", ROOT / f"baseline-{run}.blend")


def readback(path):
    ba("session.open", "--path", path)
    actual = ba("script", HERE / "readback.js")["result"]
    expected = json.loads((ROOT / "native.json").read_text())
    assert actual["triangles"] == expected["triangles"]
    for key in ["positions", "translation", "material"]:
        def f32(data):
            return struct.pack(f"<{len(data)}f", *data)
        assert f32(actual[key]) == f32(expected[key]), key
    print(f"{path.name}: exact vertex/index, translation and material readback", flush=True)


def native(name):
    subprocess.run([sys.argv[1], "--ignored", "--exact", "native::" + name, "--nocapture"], check=True)


if "dev-76" not in subprocess.check_output(["ba", "--version"], text=True):
    raise SystemExit("requires ba dev-76")
try:
    ba("session.reset", "--width", "256", "--height", "256")
    ba("script", HERE / "fixture.js")
    ba("session.save", "--path", ROOT / "input.blend")
finally:
    ba("session.shutdown")
native("recover_after_kill")
runs = {"native": [], "dev-76": []}
for run in range(3):
    runs["native"].append(measure("native", lambda: native("metal_or_vulkan_live")))
    try:
        runs["dev-76"].append(measure("dev-76", lambda: baseline(run)))
    finally:
        ba("session.shutdown")
for label, results in runs.items():
    walls, peaks = zip(*results)
    print(f"{label}: median {statistics.median(walls):.1f} ms; "
          f"maximum sampled RSS {max(peaks):.1f} MiB", flush=True)

try:
    readback(ROOT / "native.fresh.blend")
    readback(ROOT / "native.blend")
    oracle = ROOT / "oracle.png"
    render(oracle)
finally:
    ba("session.shutdown")
for reference in [oracle, ROOT / "baseline-2.png"]:
    print(f"Reference: {reference.name}", flush=True)
    os.environ["BA_NATIVE_ORACLE"] = str(reference)
    native("oracle_psnr")
