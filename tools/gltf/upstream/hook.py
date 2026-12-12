"""Test adapter, loaded before the unmodified Blender and Khronos drivers."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import bpy


def export(**kwargs):
    # For roundtrips, include any changes made by the driver after import.
    with tempfile.TemporaryDirectory() as scratch:
        source = bpy.data.filepath
        if not source or not Path(source).is_file() or Path(source).name == 'empty.blend':
            source = str(Path(scratch) / 'imported.blend')
            bpy.ops.wm.save_as_mainfile(filepath=source, copy=True, relative_remap=True)
        request = json.dumps(dict(scene=source, options=kwargs))
        result = subprocess.run([os.environ['BA_GLTF_WRITER']], input=request, text=True)
        if result.returncode:
            raise RuntimeError(f"Native glTF export failed ({result.returncode})")
    return {'FINISHED'}


# bpy.ops synthesizes its submodule on demand, so keep the override on bpy.ops.
bpy.ops.export_scene = SimpleNamespace(gltf=export)


def import_scene(filepath, **kwargs):
    # Keep Blender's own import and roundtrip checks, replacing only the
    # importer. The script receives the result as an ordinary Blender scene.
    with tempfile.TemporaryDirectory() as scratch:
        scene = str(Path(scratch) / 'before.blend')
        output = str(Path(scratch) / 'after.blend')
        bpy.ops.wm.save_as_mainfile(filepath=scene, copy=True, relative_remap=True)
        request = json.dumps({'scene': scene, 'import': str(Path(filepath).resolve()),
                              'options': kwargs, 'output': output})
        result = subprocess.run([os.environ['BA_GLTF_WRITER']], input=request, text=True)
        if result.returncode:
            raise RuntimeError(f"Native glTF import failed ({result.returncode})")
        bpy.ops.wm.open_mainfile(filepath=output, use_scripts=False)
    return {'FINISHED'}


bpy.ops.import_scene = SimpleNamespace(gltf=import_scene)
