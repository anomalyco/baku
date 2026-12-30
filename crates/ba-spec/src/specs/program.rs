//! program.run: hot-load and run a Blood 0.0.26 program in-place on the warm session's NativeEngine.

use crate::schema::{CommandExample, CommandPlane, CommandSpec};
use serde_json::json;

pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        name: "program.run".into(),
        category: "program".into(),
        summary: "Hot-load and run a Blood 0.0.26 program in-place on the warm session's NativeEngine, compiling source or a .blood file through the trusted blood cache and attaching rendered previews.".into(),
        description: "Blood 0.0.26 source defines pub fn run(s: baku.Scene). Supply code (source via stdin) or path (a .blood file); CLI/MCP compiles the source into the trusted <runtime>/blood-cache/<blake3>.<dll> plugin and runs it against the warm session. Raw callers may pass plugin directly with a pre-compiled trusted cache path. The program executes in-place on the session's NativeEngine with full rollback on failure, then optional post_render still, contact-sheet views or sequence frames run on the warm live renderer. Rendered PNG paths are returned in artifacts and previews and attached by MCP as image blocks.".into(),
        side_effects: "Changes the open scene in place; writes compiled plugins to the runtime blood cache and any requested render, sheet or sequence images.".into(),
        cost_hint: "Grows with program work and requested renders; the compiled plugin is cached by source hash.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "minLength": 1,
                    "title": "Blood 0.0.26 source with pub fn run(s: baku.Scene)",
                    "description": "Blood 0.0.26 source containing pub fn run(s: baku.Scene). Supply exactly one of code, path or plugin."
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "title": "Path to a .blood program file",
                    "description": "Path to a .blood program file. Supply exactly one of code, path or plugin."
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
                    "description": "Workspace directory for relative asset and output paths; forwarded to ba run --root."
                },
                "inputs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "title": "Input .blend/.glb/.gltf files imported before execution",
                    "description": "Optional .blend, .glb or .gltf inputs imported before the program executes."
                },
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "title": "Runtime key=value arguments passed to the Blood script",
                    "description": "Optional key=value arguments exposed via baku.arg / baku.arg_str / baku.arg_u32 / baku.arg_i32 / baku.arg_f32 / baku.arg_bool without invalidating the compiled plugin cache."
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
                "stdout": {"type": "string", "description": "Captured stdout written by the Blood program during execution (omitted when empty)."},
                "warnings": {"type": "array", "items": {"type": "string"}, "description": "Materials the program's Cycles renders found over an upstream shader limit, with the fix (omitted when empty)."},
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