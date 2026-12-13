"""Artifact checks use the bytes on disk, never the agent's description of the result."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import zlib
from itertools import pairwise
from pathlib import Path

from engine import checked
from PIL import Image, ImageChops, ImageStat


def near(a, b, tol=1e-4):
    if isinstance(b, (tuple, list)):
        return (
            isinstance(a, (tuple, list))
            and len(a) == len(b)
            and all(near(x, y, tol) for x, y in zip(a, b, strict=True))
        )
    return a is not None and math.isclose(a, b, abs_tol=tol)


def png(path, size=None):
    checked(not path.is_symlink(), "expected an ordinary PNG")
    with Image.open(path) as im:
        checked(im.format == "PNG" and (not size or im.size == size), f"unexpected PNG: {im.size}")
        im.verify()
    with Image.open(path) as im:
        im.load()
        return im.convert("RGBA")


def pixels(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def preview_matches(submitted, fresh):
    # Compare decoded pixels of the independently reopened scene; metadata can differ.
    if submitted.size != fresh.size or not submitted.getbbox():
        return False
    diff = ImageChops.difference(submitted, fresh)
    return max(ImageStat.Stat(diff).mean) < 1.5


class GLB:
    """Check glTF 2 binary framing and accessor bounds, and read the actual animation channel."""

    def __init__(self, path: Path):
        raw = path.read_bytes()
        magic, version, size, n, tag = struct.unpack_from("<4sIII4s", raw)
        checked(
            (magic, version, size, tag) == (b"glTF", 2, len(raw), b"JSON"), "invalid GLB header"
        )
        self.j = j = json.loads(raw[20 : 20 + n])
        m, tag = struct.unpack_from("<I4s", raw, 20 + n)
        self.buf = memoryview(raw)[28 + n :]
        checked(
            tag == b"BIN\0" and len(self.buf) == m and m - 3 <= j["buffers"][0]["byteLength"] <= m,
            "truncated GLB",
        )
        for view in j["bufferViews"]:
            checked(
                view["buffer"] == 0 and view.get("byteOffset", 0) + view["byteLength"] <= m,
                "GLB buffer overrun",
            )
        for i in range(len(j["accessors"])):
            self.layout(i)
        self.triangles = 0
        for mesh in j["meshes"]:
            for p in mesh["primitives"]:
                checked(p.get("mode", 4) == 4, "expected triangles")
                attr = p["attributes"]["POSITION"]
                n = j["accessors"][p.get("indices", attr)]["count"]
                checked(n > 0 and n % 3 == 0, "bad GLB triangle count")
                self.triangles += n // 3

    def layout(self, idx):
        a = self.j["accessors"][idx]
        v = self.j["bufferViews"][a["bufferView"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
        size = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}[a["componentType"]]
        stride = v.get("byteStride", width * size)
        start = a.get("byteOffset", 0)
        checked(
            0 < a["count"]
            and stride >= width * size
            and start + stride * (a["count"] - 1) + width * size <= v["byteLength"],
            "bad GLB accessor",
        )
        return v.get("byteOffset", 0) + start, stride, width, a["count"], a["componentType"]

    def floats(self, idx):
        pos, stride, width, count, kind = self.layout(idx)
        checked(kind == 5126 and count <= 1024, "unexpected GLB animation data")
        return [struct.unpack_from(f"<{width}f", self.buf, pos + k * stride) for k in range(count)]

    def x_motion(self, name):
        for anim in self.j.get("animations", []):
            for channel in anim["channels"]:
                t = channel["target"]
                node = self.j["nodes"][t["node"]]
                if t["path"] == "translation" and node.get("name") == name and "mesh" in node:
                    s = anim["samplers"][channel["sampler"]]
                    times = [v[0] for v in self.floats(s["input"])]
                    values = self.floats(s["output"])
                    if s.get("interpolation") == "CUBICSPLINE":
                        values = values[1::3]
                    return (
                        len(times) == len(values) >= 2
                        and all(a < b for a, b in pairwise(times))
                        and near(times[-1] - times[0], 2 / 24, 0.001)
                        and near([values[0][0], values[-1][0]], [-1, 1])
                    )
        return False


def fbx_triangles(path: Path):
    raw = path.read_bytes()
    checked(raw.startswith(b"Kaydara FBX Binary  \x00\x1a\x00"), "invalid FBX header")
    key = b"PolygonVertexIndex"
    offset = raw.index(key) + len(key)
    kind, n, packed, size = struct.unpack_from("<cIII", raw, offset)
    width = {b"i": 4, b"l": 8}[kind]
    checked(packed in (0, 1) and n % 3 == 0, "bad FBX indices")
    idx = raw[offset + 13 : offset + 13 + size]
    if packed:
        idx = zlib.decompress(idx)
    checked(len(idx) == width * n, "truncated FBX indices")
    # FBX uses a negative last vertex to terminate each polygon, not just 3*n integers.
    last = idx[width - 1 :: width]
    checked(
        all(b >= 128 for b in last[2::3])
        and all(b < 128 for b in last[::3])
        and all(b < 128 for b in last[1::3]),
        "FBX polygon boundaries are not triangles",
    )
    return n // 3
