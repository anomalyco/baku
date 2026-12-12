//! script.run: a confined JavaScript program (psychoscript) that calls ba commands in-process.
//!
//! Handler contract: the program runs in a bytecode VM inside the daemon with no file,
//! network, process or timer access. Its only reach is the `ba` namespace (one function
//! per command, the same validation and errors as the socket), `params` and `console`.

use crate::schema::{CommandExample, CommandPlane, CommandSpec};
use serde_json::json;

/// 24 hours: a protocol-level guard against accidental infinite budgets, not a policy cap.
const MAX_TIMEOUT_MS: u64 = 86_400_000;

pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        name: "script.run".into(),
        category: "script".into(),
        summary: "Runs a JavaScript program in-process that edits Blender data via bpy (D, C), calls ba commands as awaitable functions and uses files through fs (read, write, list, exists, stat), returning one result. The program comes as code, a file (path) or a .blend's Text datablock (text).".into(),
        description: "Globals: ba, bulk, bpy, D, C, globalThis, fs, params and console.\nD and C are bpy.data and bpy.context, with RNA properties, collections, ops and ID properties as in bpy.\nCollection members win over item names: use .get(name) for clashing or computed names. RNA functions take positional args or one trailing {name: value}.\nbulk (also ba.bulk) takes typed arrays without JSON: bulk.mesh_upload, bulk.vertex_groups and bulk.vertex_group_weights, each described by ba describe bulk.<name>.\nfs works under root (read and write) and the module paths (read only), by a relative path or an absolute one inside the base: read and write are UTF-8 text, the others work for any file, a .blend included.\nBaku runs no Python: the lib has no interpreter, and the operators Blender writes in Python are native here (the bl_ops operators: mesh.primitive_torus_add, object.align and the rest), so bpy.ops reaches them as usual; the native operators whose work is running Python (a .py file or a text block as a script) are refused.\nThe program comes one way: code with the source, path with its file, which the daemon reads (path is how MCP or the socket runs a file, and it needs no shell, so a program with quotes or $' stays intact), or text with the name of a Text datablock in the open .blend (bpy.data.texts), the form a .blend carries its own scripts in; errors name the text block. session.open with run_scripts: true runs the ones Blender would register (use_module).\nConfined VM (psychoscript) in the daemon; ba calls make no socket round trip. INVALID_STATE on a ba-daemon built with --no-default-features.".into(),
        side_effects: "Whatever the called commands and direct bpy writes change.".into(),
        cost_hint: "The called commands' own time plus small per-call VM overhead.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "code": {
                    "title": "JavaScript body of an async function: await, return",
                    "type": "string",
                    "minLength": 1,
                    "description": "JavaScript source, run as the body of an async function: use await and return. Exactly one of code, path or text."
                },
                "params": {
                    "title": "JSON the program reads as the global params",
                    "type": "object",
                    "additionalProperties": true,
                    "description": "Data exposed to the program as the global params."
                },
                "timeout_ms": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_TIMEOUT_MS,
                    "description": "Budget of the run's own work: its wall time, commands included, less what they wait for GPU admission. A run past it stops with TIMEOUT (which splits the elapsed time) and is rolled back. Defaults to config.default_timeout_ms. The only limit on a run's length: the client waits as long as it works. On the CLI it follows the command: ba script --timeout_ms N."
                },
                "max_heap_mb": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 65536,
                    "default": 1024,
                    "description": "Cap on the program's reachable memory in MiB; the program stops when it is exceeded."
                },
                "max_result_mb": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 65536,
                    "default": 64,
                    "description": "Cap on the JSON of the program's result in MiB; a result over it fails the run. A result past 32 KiB comes back whole in result_file."
                },
                "max_objects": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4294967295u64,
                    "default": 2000000,
                    "description": "Cap on the objects (arrays, plain objects, functions) the program holds live at once; the program stops when it is reached. Independent of max_heap_mb."
                },
                "max_strings": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4294967295u64,
                    "default": 4000000,
                    "description": "Cap on the strings the program holds live at once; the program stops when it is reached. Independent of max_heap_mb."
                },
                "max_array_length": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4294967295u64,
                    "default": 10000000,
                    "description": "Longest array (and typed array) the program may make; an ArrayBuffer holds at most 8 times as many bytes. Longer throws a RangeError."
                },
                "max_output_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 4194304,
                    "description": "Cap on the bytes of logs kept; the rest is cut and truncated is set."
                },
                "module_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Read-only directories module files are imported from, statically (import { f } from './mod.js') and dynamically (const { f } = await import('./mod.js')). Defaults to config.script_module_paths. \"bpy\", \"mathutils\" and \"bpy_extras.object_utils\" are builtin modules, imported from anywhere."
                },
                "path": {
                    "title": "Program file, run instead of code or text",
                    "type": "string",
                    "description": "The program's file, run instead of code or text (exactly one of the three): the daemon reads it, errors name it instead of <program>, and its directory is a module path, so its relative imports ('./lib/x.js') resolve next to it. With root it resolves under it as fs.read does, relative or absolute, and a path outside the root is refused; without one it must be an absolute path to a readable file. ba script FILE sends it."
                },
                "text": {
                    "title": "Name of a Text datablock holding the program",
                    "type": "string",
                    "minLength": 1,
                    "description": "Name of a Text datablock in the open .blend (bpy.data.texts), whose body is the program: run instead of code or path (exactly one of the three). This is how a .blend runs its own Psychoscript; errors and diagnostics name the text block. session.open with run_scripts: true runs the ones marked Register (use_module)."
                },
                "root": {
                    "title": "Directory fs reads and writes text files in",
                    "type": "string",
                    "description": "Absolute path of an existing directory fs reads and writes text files under; module paths are readable too."
                },
                "atomic": {
                    "type": "boolean",
                    "default": true,
                    "description": "Roll the scene back to before the run when the run fails; false keeps the changes made up to the failure. Files the run saved with session.save keep its state; the error's details.saved lists them. When the run opened, reset or restored the file, or started from an empty scene, details.scene is what the session holds after the rollback (filepath, objects, camera) and details.undone the call it undid."
                },
                "detail": {
                    "type": "boolean",
                    "default": false,
                    "description": "Include logs, per-command call counts and times, and modules."
                }
            },
            "required": [],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "summary": {
                    "type": "object",
                    "properties": {
                        "calls": {"type": "integer", "minimum": 0, "description": "ba calls made."},
                        "errors": {"type": "integer", "minimum": 0, "description": "ba calls that failed, caught or not."},
                        "logs": {"type": "integer", "minimum": 0, "description": "console lines, in detail.logs."},
                        "elapsed_ms": {"type": "number", "description": "Wall time of the whole program."},
                        "gpu_wait_ms": {"type": "number", "minimum": 0, "description": "Of elapsed_ms, the time its commands waited for GPU admission (slot and VRAM); not counted against timeout_ms."}
                    },
                    "required": ["calls", "errors", "logs", "elapsed_ms", "gpu_wait_ms"]
                },
                "result": {"description": "The program's return value or last expression as JSON; null when it returns nothing; null past 32 KiB, when result_file holds it."},
                "result_file": {"type": "string", "description": "The JSON file in the session's scratch dir holding a result past 32 KiB."},
                "result_bytes": {"type": "integer", "description": "result_file's size."},
                "truncated": {"type": "boolean", "description": "Whether max_output_bytes cut the logs."},
                "warnings": {"type": "array", "items": {"type": "string"}, "description": "Distinct command warnings, prefixed with the command; at most 20."},
                "files": {"type": "array", "items": {"type": "string"}, "description": "Image, video and .blend paths the commands wrote or returned plus files fs.write wrote; at most 20 from commands."},
                "previews": {"type": "array", "items": {"type": "string"}, "description": "The preview.path of each image the commands rendered (render.frame, render.contact_sheet), in call order: sized and encoded for a model. MCP attaches each as an image; on the CLI read these to look at the renders."},
                "changed": {
                    "type": "object",
                    "description": "Present when the run wrote to the scene: an RNA write, or a call whose spec's scene_write says it changes the scene with its parameters (camera.fit only with apply; config.set never), before which the run keeps its pre-run state for rollback. Objects and materials with added/removed/changed counts and up to 10 names; every other datablock kind under datablocks.",
                    "properties": {"objects": {"type": "object"}, "materials": {"type": "object"}, "datablocks": {"type": "object"}}
                },
                "problems": {
                    "type": "object",
                    "description": "Present when a run that changed the scene left problems, or its last session.save warned what the file loses on reopen: counts by severity and up to 3 of the most severe (severity, code, object, message, fix_hint, fix {command, params, cli} when known).",
                    "properties": {
                        "errors": {"type": "integer", "minimum": 0},
                        "warnings": {"type": "integer", "minimum": 0},
                        "info": {"type": "integer", "minimum": 0},
                        "top": {"type": "array", "items": {"type": "object"}},
                        "more": {"type": "string"}
                    },
                    "required": ["errors", "warnings", "info", "top"]
                },
                "first_error": {
                    "type": "object",
                    "description": "The first ba call that failed, even when the program caught it.",
                    "properties": {
                        "command": {"type": "string"},
                        "code": {"type": "string"},
                        "message": {"type": "string"},
                        "fix_hint": {"type": "string"},
                        "line": {"type": "integer"},
                        "column": {"type": "integer"}
                    },
                    "required": ["command", "code", "message"]
                },
                "detail": {
                    "type": "object",
                    "description": "With detail: true.",
                    "properties": {
                        "logs": {"type": "array", "items": {"type": "string"}, "description": "console lines in order; console.error/warn lines are prefixed [error]/[warn]."},
                        "calls": {
                            "type": "object",
                            "properties": {
                                "count": {"type": "integer", "minimum": 0},
                                "elapsed_ms": {"type": "number", "description": "Time spent in commands."},
                                "commands": {
                                    "type": "object",
                                    "description": "Per command name: count, errors and elapsed_ms.",
                                    "additionalProperties": {
                                        "type": "object",
                                        "properties": {
                                            "count": {"type": "integer", "minimum": 0},
                                            "errors": {"type": "integer", "minimum": 0},
                                            "elapsed_ms": {"type": "number"}
                                        },
                                        "required": ["count", "errors", "elapsed_ms"]
                                    }
                                }
                            },
                            "required": ["count", "elapsed_ms", "commands"]
                        },
                        "modules": {
                            "type": "object",
                            "description": "Present when the program imported module files.",
                            "properties": {
                                "loaded": {"type": "integer", "minimum": 0, "description": "Module files run."},
                                "cache_hits": {"type": "integer", "minimum": 0, "description": "Of the loaded modules, those compiled earlier and unchanged since."},
                                "compile_ms": {"type": "number", "description": "Time spent reading and compiling the others."}
                            },
                            "required": ["loaded", "cache_hits", "compile_ms"]
                        }
                    },
                    "required": ["logs", "calls"]
                }
            },
            "required": ["summary", "result", "truncated"],
            "additionalProperties": false
        }),
        examples: vec![
            CommandExample {
                params: json!({"code": "const s = await ba.scene.inspect({type_filter: ['MESH']});\nreturn s.objects.map(o => o.name);"}),
                note: "Read the scene and return the mesh names".into(),
            },
            CommandExample {
                params: json!({"code": "for (const [i, name] of params.names.entries()) {\n  const ob = D.objects[name];\n  ob.location[0] = i * 2;\n}\nreturn (await ba.scene.inspect({})).objects.length;", "params": {"names": ["A", "B", "C"]}}),
                note: "Edit objects in a loop from caller data through D".into(),
            },
            CommandExample {
                params: json!({"code": "try {\n  await ba.scene.object_inspect({name: 'Missing'});\n} catch (e) {\n  return {code: e.code, hint: e.fix_hint};\n}"}),
                note: "Branch on a command's error code".into(),
            },
            CommandExample {
                params: json!({"code": "await ba.snapshot.save({name: 'before'});\nD.objects['Cube'].location[2] = 1;\nawait ba.session.save({path: '/tmp/out.blend'});\nreturn 'ok';"}),
                note: "Checkpoint, edit data in place, then save".into(),
            },
            CommandExample {
                params: json!({"text": "Build", "params": {"count": 3}}),
                note: "Run the Build text block the open .blend carries, with caller data".into(),
            },
        ],
        mutating: true,
        scene_write: crate::schema::SceneWrite::Always,
        returns_image: true,
        plane: CommandPlane::Scene,
    }]
}
