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
        summary: "Run JavaScript with bpy (D, C), await ba commands, and use fs.read, fs.write, fs.list, fs.exists and fs.stat. Program comes as code, path or text; edit, save and preview in one call.".into(),
        description: "Globals: ba, bulk, bpy, D, C, globalThis, fs, params and console.\nIn GPU-enabled sessions use await ba.render.frame or ba.render.sequence. Raw render.render and render.opengl are refused (INVALID_STATE). Isolated bakes require internal, non-tiled image textures.\nD and C are bpy.data and bpy.context, with RNA properties, collections, ops and ID properties as in bpy.\nCollection members win over item names: use .get(name) for clashing or computed names. RNA functions take positional args or one trailing {name: value}.\nbulk (also ba.bulk) takes typed arrays without JSON: bulk.mesh_upload, bulk.mesh_read, bulk.mesh_distance, bulk.vertex_groups and bulk.vertex_group_weights, each described by ba describe bulk.<name>.\nfs works under root (read and write) and the module paths (read only), by a relative path or an absolute one inside the base: read and write are UTF-8 text. fs.read_bytes(path, {offset, length}) returns a Uint8Array; offset defaults to 0 and length to the remaining bytes. fs.write_bytes(path, data) writes exactly an ArrayBuffer or view and returns the absolute path. Each transfer is capped by config.script_max_source_bytes; binary reads also respect max_array_length and max_heap_mb.\nBaku runs no Python: the lib has no interpreter. Headless-useful Blender operators are native here (bl_ops), so bpy.ops runs those; Python-running operators are refused.\nThe program comes one way: code, path, or text (name of a Text datablock in bpy.data.texts, compiled as Psychoscript JavaScript; Python syntax fails to compile).\nWhere the program comes from decides its authority. code and path are the caller's own program: it reaches the session's commands and the fs roots the request names. text, and session.open's run_scripts, are a program the file carries, under a closed in-memory scene-editing profile: its ba namespace holds exactly the scene-editing command roots (animation, bulk, camera, collection, inspect, light, material, mesh, modifier, node, object, rig, scene, schema), D and C edit the open scene, and bpy.ops runs the native scene operators; a text run has no fs root, so it touches no file. Every other command is refused by name with PERMISSION_DENIED (configuration and preferences, session lifecycle, assets and libraries, render and bake, snapshots, script, jobs), and a .blend's Freestyle style modules run only under the same opt-in.\npost is validated before execution and runs after a successful caller commit.\nThe run's time is reported whole: summary.elapsed_ms covers reading, lowering and compiling the entry and its imports as well as the program, and summary.prep_ms says how much of it that preparation was.\nConfined VM (psychoscript) in the daemon; ba calls make no socket round trip. INVALID_STATE on a ba-daemon built with --no-default-features.".into(),
        side_effects: "Whatever the called commands, the post steps and direct bpy writes change.".into(),
        cost_hint: "The called commands and post steps plus small per-call VM overhead.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "code": {
                    "title": "JavaScript body of an async function: await, return",
                    "type": "string",
                    "minLength": 1,
                    "description": "JavaScript source, run as the body of an async function: use await and return. Exactly one of code, path or text."
                },
                "typescript": {
                    "type": "boolean",
                    "description": "Strip erasable TypeScript in the entry program. Defaults to true for .ts and .mts paths; imports use their own extensions."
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
                    "description": "Budget of the run's own work: its wall time, commands included, less render.frame, render.contact_sheet, render.sequence, GPU admission and initial Cycles kernel compilation waits. A program past it stops with TIMEOUT (which splits the elapsed time) and is rolled back; post steps do not start after that budget, and a running step finishes. Defaults to config.default_timeout_ms. The only limit on a run's length: the client waits as long as it works. On the CLI it follows the command: ba script --timeout_ms N."
                },
                "max_heap_mb": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 65536,
                    "default": 4096,
                    "description": "Cap on the program's reachable memory in MiB; the program stops when it is exceeded."
                },
                "max_result_mb": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 65536,
                    "default": 64,
                    "description": "Shared JSON limit for the return value and post receipt. An oversized return fails the program; a post overflow stops the steps with post.error after commit. Over 32 KiB, read result_file or post.result_file."
                },
                "max_objects": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4294967295u64,
                    "default": 20000000,
                    "description": "Cap on the objects (arrays, plain objects, functions) the program holds live at once; the program stops when it is reached. Independent of max_heap_mb."
                },
                "max_strings": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4294967295u64,
                    "default": 24000000,
                    "description": "Cap on the strings the program holds live at once; the program stops when it is reached. Independent of max_heap_mb."
                },
                "max_array_length": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4294967295u64,
                    "default": 67108864,
                    "description": "Longest array (and typed array) the program may make; the default fits a 4K RGBA image's pixels. An ArrayBuffer holds at most 8 times as many bytes. Longer throws a RangeError."
                },
                "max_output_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 4194304,
                    "description": "Cap on the bytes of logs kept; the rest is cut and truncated is set."
                },
                "offline_assets":{"type":"boolean","description":"Only resolve extension assets from the local project or user cache."},
                "no_default_extensions":{"type":"boolean","description":"Exclude all bundled extensions for this run."},
                "disable_extension":{"type":"array","items":{"type":"string"},"description":"Extension IDs excluded for this run."},
                "module_paths": {
                    "title": "Dirs import './h.js' resolves in; [root] reuses helpers fs.write saved",
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Read-only directories module files are imported from, statically (import { f } from './mod.js') and dynamically (const { f } = await import('./mod.js')). Defaults to config.script_module_paths. \"bpy\", \"mathutils\" and \"bpy_extras.object_utils\" are builtin modules, imported from anywhere."
                },
                "path": {
                    "title": "Program file, run instead of code or text",
                    "type": "string",
                    "description": "The program's file, run instead of code or text (exactly one of the three): the daemon reads it, errors name it instead of <program>, and its directory is a module path, so its relative imports ('./lib/x.js') resolve next to it. An absolute entry may be outside root; a relative entry resolves under root. Its directory permits imports, not extra fs access. ba script FILE sends it."
                },
                "text": {
                    "title": "Name of a Text datablock holding the program",
                    "type": "string",
                    "minLength": 1,
                    "description": "Name of a Text datablock in the open .blend (bpy.data.texts), whose body is the program: run instead of code or path (exactly one of the three). The body is compiled as Psychoscript JavaScript (Python syntax fails to compile; there is no CPython), and it runs under the closed in-memory scene-editing profile of a program a file carries: no configuration, session, asset, render, snapshot or filesystem authority. Errors and diagnostics name the text block. session.open with run_scripts: true runs the ones marked Register (use_module) in the same profile."
                },
                "root": {
                    "title": "Directory fs reads and writes text files in",
                    "type": "string",
                    "description": "Absolute path of an existing directory fs reads and writes text and binary files under (a hard-linked file in place, not atomically); module paths are readable too."
                },
                "atomic": {
                    "type": "boolean",
                    "default": true,
                    "description": "Roll the scene back to before the run when the run fails, bpy.app writes and the files image.save, export.glb, asset.export, asset.catalog, GPU fluid caches, texture.*, fs.write and fs.write_bytes wrote included (details.files); false keeps the changes made up to the failure. Files the run saved with session.save and renders keep its state; details.saved lists the saves; config.set changes stay. When the run opened, reset or restored the file, or started from an empty scene, details.scene is what the session holds after the rollback (filepath, objects, camera) and details.undone the call it undid."
                },
                "rollback": {
                    "type": "boolean",
                    "default": false,
                    "description": concat!(
                        "Build temporary geometry or text, measure it or await ba.camera.project, then return JSON normally (ok:true; result_file in scratch over 32 KiB). ",
                        "Requires atomic:true (default) and no post. Before replying, undo successful runs too: restore the scene, filepath, dirty flag and bpy.app values without a named snapshot. ",
                        "fs.write, fs.write_bytes, ba.image.save, ba.export.glb and ba.texture.* are visible during the run; overwritten files are restored byte for byte and new files removed. No changed, problems or files receipt. ",
                        "Program errors still fail and roll back. An incomplete restore fails the request (details.files reports failures or outside edits, which are left alone). ",
                        "Allowed commands: camera.fit/project, mesh.bmesh_ops, mesh.sculpt_strokes, scene.inspect/object_inspect/overlaps/validate, schema.describe/search, config.get, session.info, image.save/stats/diff, export.glb and texture.project/delight/extract. ",
                        "Use D, C and bulk for scene edits. Raw Blender operators are limited to non-file mesh, curve, transform and object.{add,text_add,camera_add,light_add,empty_add,convert,join,delete,duplicate,select_all,mode_set,origin_set,transform_apply,modifier_add,modifier_apply}. ",
                        "Session changes, snapshots, asset/library commands, config changes, renders, bakes, fluid solves and untracked output are refused. A text program retains its closed profile."
                    )
                },
                "post": {
                    "title": "After commit: inspect, save a new .blend copy, preview, checkpoint, append log",
                    "type": "object",
                    "minProperties": 1,
                    "description": "After commit, run the requested steps in order: inspect, save, preview, checkpoint, log. No job options. The first failure stops the rest and returns post.error; the edit and completed steps stand.",
                    "properties": {
                        "inspect": {
                            "type": "object",
                            "additionalProperties": true,
                            "description": "scene.inspect's params, for post.inspect."
                        },
                        "save": {
                            "type": "string",
                            "minLength": 1,
                            "description": "New .blend path for session.save with copy:true. // is beside the open file. New outputs require hard links; parent folders may be symlinked; no linked files or overwrite."
                        },
                        "preview": {
                            "type": "object",
                            "additionalProperties": true,
                            "description": "render.frame params. With save, defaults to a sibling PNG at scene settings and attach:small (current view ≤512px); attach:full shows the comparison. With save or log, use a new output file matching its suffix. A logged preview requires a PNG path or save."
                        },
                        "checkpoint": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 128,
                            "description": "Snapshot name. Each named checkpoint saves a full .blend in scratch and protects the parked session from eviction."
                        },
                        "log": {
                            "type": "object",
                            "description": "Append one persistent JSONL object under root only after all steps succeed; this file is outside script rollback. Existing records must be complete, newline-terminated objects. The whole log must fit config.script_max_source_bytes.",
                            "properties": {
                                "path": {"type": "string", "minLength": 1, "description": "Literal fs path under root (required); no symlinks."},
                                "entry": {"type": "object", "additionalProperties": true, "description": "Caller data. Absolute output paths are added as blend and png when requested; omit those keys."}
                            },
                            "required": ["path", "entry"],
                            "additionalProperties": false
                        }
                    },
                    "additionalProperties": false
                },
                "detail": {
                    "type": "boolean",
                    "default": false,
                    "description": "Include logs, per-command call counts and times, modules and the full post.preview reference measurements."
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
                        "elapsed_ms": {"type": "number", "description": "Wall time of the whole run: reading, lowering and compiling the entry and its imports, then the program."},
                        "prep_ms": {"type": "number", "minimum": 0, "description": "Of elapsed_ms, the preparation before the program ran: reading the source, lowering it and compiling it and the modules it imported (detail.modules.compile_ms overlaps this)."},
                        "render_ms": {"type":"number","description":"Render wall time excluding admission and kernel waits; excluded from timeout_ms."},
                        "kernel_compile_ms": {"type": "number", "description": "Time waiting for initial Cycles kernel compilation, when nonzero; excluded from timeout_ms."},
                        "gpu_wait_ms": {"type": "number", "minimum": 0, "description": "Of elapsed_ms, the time its commands waited for GPU admission (slot and VRAM); not counted against timeout_ms."}
                    },
                    "required": ["calls", "errors", "logs", "elapsed_ms", "prep_ms", "gpu_wait_ms"]
                },
                "result": {"description": "The program's return value or last expression as JSON; null when it returns nothing; null past 32 KiB, when result_file holds it."},
                "result_file": {"type": "string", "description": "The JSON file in the session's scratch dir holding a result past 32 KiB."},
                "result_bytes": {"type": "integer", "description": "result_file's size."},
                "truncated": {"type": "boolean", "description": "Whether max_output_bytes cut the logs."},
                "warnings": {"type": "array", "items": {"type": "string"}, "description": "Up to 20 distinct command/host-operator warnings (plus bl_ops.warnings() and any omitted trial paths)."},
                "files": {"type": "array", "items": {"type": "string"}, "description": "Image, video and .blend paths (at most 20 from the program's commands), plus fs.write and fs.write_bytes files and posted saves and renders."},
                "previews": {"type": "array", "items": {"type": "string"}, "description": "All preview paths in call order. On post.save + preview, MCP attaches only the final view unless detail:true; trials_omitted counts earlier paths. Read trials before rendering to the same path again. The next posted view replaces the previous scratch preview; saved images persist. attach:none makes no preview."},
                "post": {
                    "type": "object",
                    "description": "Completed steps under their keys. On error, failed names the step that stopped the rest. The result, scene and completed files stand. Posted copies, rendered images and log entries persist across snapshot restores.",
                    "properties": {
                        "result_file": {"type":"string","description":"Post command receipts when they and the inline return exceed 32 KiB. Log confirmation stays inline. A return in result_file uses no inline space."},
                        "result_bytes":{"type":"integer"},
                        "inspect": {"type": "object", "description": "scene.inspect's result."},
                        "save": {"type": "object", "description": "Copy path, bytes and any problems on reopen."},
                        "preview": {"type": "object", "description": "Frame, camera, samples, bytes, stats, reference, warnings and render timings when reported. With save, reference is reduced to guide unless detail:true. The image path is in previews; the output path is in files."},
                        "checkpoint": {"type": "object", "description": "Snapshot name, parent and bytes."},
                        "log": {"type": "object", "description": "Absolute log path and bytes appended, including the newline."},
                        "error": {
                            "type": "object",
                            "properties": {
                                "details": {},
                                "elapsed_ms":{"type":"number"},
                                "gpu_wait_ms":{"type":"number"},
                                "kernel_compile_ms":{"type":"number"},
                                "failed": {"type": "string", "enum": ["inspect", "save", "preview", "checkpoint", "log"]},
                                "code": {"type": "string"},
                                "message": {"type": "string"},
                                "fix_hint": {"type": "string"}
                            },
                            "required": ["failed", "code", "message"],
                            "additionalProperties": false
                        }
                    },
                    "additionalProperties": false
                },
                "changed": {
                    "type": "object",
                    "description": "Present when the run committed writes to the scene: an RNA write, or a call whose spec's scene_write says it changes the scene with its parameters (camera.fit only with apply; config.set never), for which the run can discard a staged position or restore its pre-run copy. Objects and materials with added/removed/changed counts and up to 10 names; every other datablock kind under datablocks. With post.save, zero counters and empty groups are omitted unless detail:true.",
                    "properties": {"objects": {"type": "object"}, "materials": {"type": "object"}, "datablocks": {"type": "object"}}
                },
                "problems": {
                    "type": "object",
                    "description": "Present when a run that changed the scene left problems, or its last session.save warned what the file loses on reopen: counts by severity and up to 3 of the most severe (severity, code, object, message, fix_hint, fix {command, params, cli} when known). With post.save, advisory text without a fix is omitted unless detail:true.",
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
                params: json!({"code": "D.objects['Cube'].location[2] = 1;\nreturn 'raised';", "post": {"inspect": {"type_filter": ["MESH"], "limit": 20}, "preview": {"path": "/tmp/cube.png"}, "checkpoint": "raised"}}),
                note: "Edit, then read back, preview and checkpoint in the same call (result.post)".into(),
            },
            CommandExample {
                params: json!({"code":"D.objects.get('Hero').location=[1,0,0];", "root":"//", "post":{"save":"//take01.blend","preview":{"reference":"//target.png"},"log":{"path":"takes.jsonl","entry":{"round":1,"rationale":"Shift right"}}}}),
                note: "With a file open, save a new copy, render take01.png and append one record on success.".into(),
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
    },
    CommandSpec {
        name: "script.run_blood".into(),
        category: "script".into(),
        summary: "Hot-load and run a Blood 0.0.20 script in-place on the warm session's NativeEngine, compiling source or a .blood file through the trusted blood cache and attaching rendered previews.".into(),
        description: "Blood 0.0.20 source defines pub fn run(s: baku.Scene). Supply code (source via stdin) or path (a .blood file); MCP compiles the source into the trusted <runtime>/blood-cache/<blake3>.<dll> plugin and runs ba run --blood against the warm session. Raw callers may pass plugin directly with a pre-compiled trusted cache path. The script executes in-place on the session's NativeEngine with full rollback on failure, then optional post_render still, contact-sheet views or sequence frames run on the warm live renderer. Rendered PNG paths are returned in artifacts and previews and attached by MCP as image blocks.".into(),
        side_effects: "Changes the open scene in place; writes compiled plugins to the runtime blood cache and any requested render, sheet or sequence images.".into(),
        cost_hint: "Grows with script work and requested renders; the compiled plugin is cached by source hash.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "minLength": 1,
                    "title": "Blood 0.0.20 source with pub fn run(s: baku.Scene)",
                    "description": "Blood 0.0.20 source containing pub fn run(s: baku.Scene). Supply exactly one of code, path or plugin."
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "title": "Path to a .blood script file",
                    "description": "Path to a .blood script file. Supply exactly one of code, path or plugin."
                },
                "plugin": {
                    "type": "string",
                    "minLength": 1,
                    "title": "Pre-compiled trusted <runtime>/blood-cache/<blake3>.<dll> plugin",
                    "description": "Pre-compiled trusted plugin path inside <runtime>/blood-cache/<blake3>.<dll>, used by CLI/daemon direct RPC. Supply exactly one of code, path or plugin."
                },
                "cwd": {
                    "type": "string",
                    "title": "Working directory for relative asset paths",
                    "description": "Working directory used for relative asset and output paths."
                },
                "root": {
                    "type": "string",
                    "title": "Workspace directory forwarded as --root",
                    "description": "Workspace directory for relative asset and output paths; forwarded to ba run --blood --root."
                },
                "inputs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "title": "Input .blend/.glb/.gltf files imported before execution",
                    "description": "Optional .blend, .glb or .gltf inputs imported before the script executes."
                },
                "denoise": {
                    "type": "boolean",
                    "default": true,
                    "title": "Denoise rendered previews (default true)",
                    "description": "Denoise rendered previews. Defaults to true."
                },
                "include_qa": {
                    "type": "boolean",
                    "default": true,
                    "title": "Include the scene QA summary (default true)",
                    "description": "Include the scene QA summary in qa. Defaults to true."
                },
                "render": {
                    "type": "string",
                    "title": "Output PNG path for a post-render still or sheet",
                    "description": "Optional output PNG path for a post-render still, or the sheet path when views is set."
                },
                "views": {
                    "type": "string",
                    "enum": ["four_angles", "six_angles", "turntable", "orbit", "ortho3"],
                    "title": "Optional contact-sheet preset",
                    "description": "Optional contact-sheet preset for post-render previews."
                },
                "size": {
                    "type": "string",
                    "title": "Render resolution as WxH (e.g. 1280x720)",
                    "description": "Optional render resolution as WxH, for example 1280x720."
                },
                "spp": {
                    "type": "integer",
                    "minimum": 1,
                    "title": "Render sample count",
                    "description": "Optional render sample count."
                },
                "device": {
                    "type": "string",
                    "enum": ["GPU", "CPU", "OPTIX", "METAL", "AUTO"],
                    "title": "Render device",
                    "description": "Optional render device."
                },
                "post_render": {
                    "type": "object",
                    "additionalProperties": true,
                    "title": "Structured post-render specification",
                    "description": "Structured post-render specification with device, views, still and/or sequence options."
                }
            },
            "required": [],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "backend": {"type": "string"},
                "dlopen_exec_ms": {"type": "number", "minimum": 0},
                "sync_ms": {"type": "number", "minimum": 0},
                "flush_ms": {"type": "number", "minimum": 0},
                "render_ms": {"type": "number", "minimum": 0},
                "worker_render_ms": {"type": "number", "minimum": 0},
                "worker_pid": {"type": ["integer", "null"]},
                "compile_ms": {"type": "number", "minimum": 0},
                "cache_hit": {"type": "boolean"},
                "artifacts": {"type": "object", "additionalProperties": true},
                "previews": {"type": "array", "items": {"type": "string"}},
                "qa": {}
            },
            "required": ["ok"],
            "additionalProperties": true
        }),
        examples: vec![
            CommandExample {
                params: json!({"code": "use baku\npub fn run(s: baku.Scene) {\n    let _ = s\n}", "render": "/tmp/blood.png"}),
                note: "Run Blood source in-place and render a still PNG".into(),
            },
            CommandExample {
                params: json!({"path": "scene.blood", "views": "four_angles"}),
                note: "Run a .blood file and render a four-angle contact sheet".into(),
            },
        ],
        mutating: true,
        scene_write: crate::schema::SceneWrite::Always,
        returns_image: true,
        plane: CommandPlane::Scene,
    }]
}
