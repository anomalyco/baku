use crate::schema::{CommandExample, CommandPlane, CommandSpec};
use serde_json::json;

const GPU_INFO: &str = r#"{
    "type": "object",
    "description": "Whether this session holds the GPU, and GPU module status.",
    "properties": {
        "enabled": {"type": "boolean", "description": "Daemon uses the GPU (--gpu, BAKU_GPU or config.gpu, auto by default). false: GPU-free, so EEVEE/Workbench renders and GPU Cycles are refused."},
        "backend": {"type": "string", "description": "NONE when GPU-free; 'lazy' until the GPU module initialises (init_gpu or the first GPU render); 'failed' when init_gpu could not initialise it; then VULKAN, OPENGL or METAL."},
        "cycles_device": {"type": "string", "description": "Cycles compute device type: OPTIX, CUDA, HIP, ONEAPI, METAL or CPU. Resolved at session start from config.cycles_device (AUTO takes the first usable of OPTIX, CUDA, HIP, ONEAPI, METAL). Which device a render uses is scene.cycles.device: GPU means this one, CPU means the CPU and takes no GPU slot. A fresh scene says CPU, as in Blender, and a .blend carries its own scene.cycles.device, so a scene with CPU renders on the CPU even in a GPU session; set the property from script.run (D and C) or pass render.frame's device. Which devices of the type are used is Blender's own list, preferences.addons[\"cycles\"].preferences.devices, filled at session start with use set: switch one off there to leave that device out, and Cycles renders on the CPU when none is left on. CPU in a GPU-free session, and when the machine has no usable compute device, which reason then says."},
        "reason": {"type": "string", "description": "Why the session has the GPU or not, e.g. 'config gpu=false', 'env BAKU_GPU=0', 'config gpu=auto: no usable GPU device', 'init failed: ...'. Present whenever the daemon recorded it (always for ba-daemon)."},
        "cycles_kernels": {"type": "string", "enum": ["compiling", "ready", "failed"], "description": "Metal only: the Cycles kernels GPU renders load, compiled in the background from session start into Cycles' own cache. A cold cache (a new machine, macOS update or Blender version) takes minutes, once; a GPU render started while compiling waits for the same compile. Absent when there is nothing to compile."},
        "vendor": {"type": "string", "description": "Present once the GPU module is initialised."},
        "renderer": {"type": "string", "description": "Present once the GPU module is initialised."},
        "vram_mib": {"type": "integer", "description": "VRAM this daemon's process holds now, read from the NVIDIA driver (NVML). Present once the GPU module is initialised, where it can be read (an NVIDIA driver)."},
        "released": {"type": "object", "description": "The last time this daemon gave back the GPU render data its renders keep (render engine, its scene data on the GPU, image textures; the scene stays): only while idle, never inside a command, and only when a render elsewhere waited for VRAM it would free, the longest-idle daemon first. The next render here rebuilds it. Absent until it happens.", "properties": {"at_ms": {"type": "integer", "description": "When, in ms since the Unix epoch."}, "freed_mib": {"type": ["integer", "null"], "description": "VRAM given back; null where it cannot be measured."}, "elapsed_ms": {"type": "number", "description": "How long the release took."}, "missing_mib": {"type": "integer", "description": "The VRAM the waiting render still missed (by the admission test)."}}}
    },
    "required": ["enabled", "backend", "cycles_device"]
}"#;

pub fn specs() -> Vec<CommandSpec> {
    let gpu_info: serde_json::Value = serde_json::from_str(GPU_INFO).expect("valid GPU schema");
    vec![
        CommandSpec {
            name: "session.ping".into(),
            category: "session".into(),
            summary: "Checks the daemon is alive: Blender version, uptime, GPU status. → session.info: file and snapshots.".into(),
            description: "Never reads scene data.\nWith init_gpu=false, answered immediately even while a job runs or others are queued; init_gpu=true runs after the jobs queued before it.\nUse scene.inspect or scene.validate for questions about scene content.".into(),
            side_effects: "init_gpu=true initializes the daemon's GPU/offscreen render context; VRAM stays allocated until shutdown.".into(),
            cost_hint: "Cheap; init_gpu pays GPU setup on the first call.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "init_gpu": {
                        "type": "boolean",
                        "default": false,
                        "description": "Initialize Blender's GPU module before reporting status; no-op if already initialized, queues behind pending jobs, and answers INVALID_STATE when gpu.enabled is false."
                    }
                },
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "pong": {"type": "boolean", "description": "Always true when the daemon answers."},
                    "session_id": {"type": "string"},
                    "blender_version": {"type": "string", "description": "For example '5.3.0'."},
                    "uptime_s": {"type": "number", "description": "Since daemon start."},
                    "idle_seconds": {"type": "number", "minimum": 0, "description": "Since this session last finished a command or job; 0 while one is running, so a session in the middle of a long render is never reported as idle. Liveness and monitoring calls (session.ping, config.get, job.*) do not count, so polling does not reset it; the idle shutdown measures the same clock."},
                    "gpu": gpu_info,
                    "stopping": {"type": "boolean", "description": "True once session.shutdown was answered: the daemon refuses new work with SESSION_STOPPING until it has exited."},
                    "running": {"type": ["object", "null"], "description": "What the daemon works on: {command, ms} for a request, {command, job_id, stage} for a job; null when idle. Shutdown and daemon stop wait while it winds this down."},
                    "protocol": {"type": "integer", "minimum": 1, "description": "The daemon's wire protocol version; ba and MCP refuse other commands to a daemon on another one."}
                },
                "required": ["pong", "session_id", "blender_version", "uptime_s", "idle_seconds", "gpu", "stopping", "protocol"]
            }),
            examples: vec![
                CommandExample { params: json!({}), note: "Liveness check without touching the GPU.".into() },
                CommandExample { params: json!({"init_gpu": true}), note: "Confirm the GPU backend is ready before a render batch.".into() },
            ],
            mutating: false,
            scene_write: crate::schema::SceneWrite::Never,
            returns_image: false,
            plane: CommandPlane::Control,
        },
        CommandSpec {
            name: "session.info".into(),
            category: "session".into(),
            summary: "Returns this session's metadata: pid, uptime, open file (size, mtime), dirty flag, snapshots, build, GPU state, commands. → session.ping: a minimal check.".into(),
            description: "file reports the saved .blend's size and modification time: compare them with an earlier call's to tell whether another session or tool saved over it, without reading the scene.\nCompare two digests to detect whether anything that reaches a render changed.\nThe digest is the contact sheet's tile cache key.\nsnapshots lists the checkpoints in creation order; use scene.inspect for scene contents.".into(),
            side_effects: "".into(),
            cost_hint: "Cheap; digest=true costs a scene save.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "digest": {"type": "boolean", "default": false, "description": "Also return the scene's content digest; saves a copy of the scene to hash it."}
                },
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "pid": {"type": "integer", "description": "Daemon OS process id."},
                    "blender_version": {"type": "string"},
                    "uptime_s": {"type": "number", "description": "Since daemon start."},
                    "idle_seconds": {"type": "number", "minimum": 0, "description": "As session.ping reports it; this call is itself a command, so it reports the gap before it."},
                    "gpu": gpu_info.clone(),
                    "command_count": {"type": "integer", "description": "Commands successfully executed in this session; session.ping, job.* and config.* are not counted."},
                    "registered_commands": {"type": "integer"},
                    "commands": {"type": "array", "items": {"type": "string"}, "description": "Registered command names."},
                    "dirty": {"type": "boolean", "description": "Scene has unsaved edits."},
                    "filepath": {"type": "string", "description": "Active .blend path; empty string when the scene was never opened or saved."},
                    "file": {
                        "type": "object",
                        "description": "Size in bytes and modification time (Unix seconds) of the file in filepath; present while it exists on disk.",
                        "properties": {
                            "size": {"type": "integer"},
                            "mtime": {"type": "number"}
                        },
                        "required": ["size", "mtime"]
                    },
                    "current_snapshot": {"type": ["string", "null"]},
                    "snapshots_count": {"type": "integer"},
                    "snapshots": {
                        "type": "array",
                        "description": "Every snapshot in creation order.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "note": {"type": ["string", "null"]},
                                "created_at": {"type": "string", "description": "Creation time as an ISO-8601 UTC string."},
                                "bytes": {"type": "integer", "minimum": 0},
                                "object_count": {"type": "integer", "minimum": 0},
                                "current": {"type": "boolean", "description": "The snapshot the session is on."}
                            },
                            "required": ["name", "note", "created_at", "bytes", "object_count", "current"],
                            "additionalProperties": false
                        }
                    },
                    "build": {
                        "type": "object",
                        "description": "Which daemon build and shim are running.",
                        "properties": {
                            "version": {"type": "string", "description": "The daemon build's version: BAKU_VERSION at build time when set (a CI build), else the release's."},
                            "commit": {"type": "string", "description": "Git commit of the daemon build, with a '-dirty' suffix when it was built from uncommitted changes."},
                            "date": {"type": "string"},
                            "lib": {"type": "string", "description": "Path of the loaded libbaku."},
                            "lib_patch": {"type": ["string", "null"], "description": "First 12 hex digits of the sha256 of the shim patch the lib was built from; null when the lib was built without one."}
                        },
                        "required": ["version", "commit", "date", "lib", "lib_patch"]
                    },
                    "digest": {
                        "type": "object",
                        "description": "Present with digest=true: hashes of every datablock of the saved scene byte for byte (animation, drivers, materials, node values, world, render and colour settings, modifiers, packed data); excludes UI datablocks (window manager, screens, workspaces), the active camera, timeline markers, the current frame, the output path, evaluation caches and the contents of external files (images, caches, libraries are referenced by path only).",
                        "properties": {
                            "scene": {"type": "string"},
                            "cameras": {"type": "object", "additionalProperties": {"type": "string"}, "description": "The cameras nothing else references, each hashed on its own; their edits change only their own hash. Other cameras are part of digest.scene."}
                        },
                        "required": ["scene", "cameras"],
                        "additionalProperties": false
                    },
                },
                "required": [
                    "session_id", "pid", "blender_version", "uptime_s", "idle_seconds", "command_count",
                    "registered_commands", "commands", "dirty", "filepath",
                    "current_snapshot", "snapshots_count", "snapshots", "build", "gpu"
                ]
            }),
            examples: vec![
                CommandExample { params: json!({}), note: "Inspect the warm daemon before starting work.".into() },
                CommandExample { params: json!({"digest": true}), note: "The scene's content digest, to compare with a later one.".into() },
            ],
            mutating: false,
            scene_write: crate::schema::SceneWrite::Never,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
        CommandSpec {
            name: "session.reset".into(),
            category: "session".into(),
            summary: "Resets to an empty factory scene with the given resolution, EEVEE samples and FPS. → snapshot.restore: back to a checkpoint.".into(),
            description: "Discards every object and datablock in memory, including unsaved edits, scene settings, compositor, markers and view layers.\nClears the active filepath.\nOn-disk snapshots survive unless clear_snapshots=true.\nsession.open loads an existing .blend; script.run sets the scene's render settings without discarding it.".into(),
            side_effects: "Destroys all in-memory objects/datablocks and undo history, and resets the active filepath and dirty flag.".into(),
            cost_hint: "Independent of scene size: a factory-settings reload.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "width": {"type": "integer", "minimum": 4, "maximum": 65536, "default": 1920, "description": "Render width in pixels."},
                    "height": {"type": "integer", "minimum": 4, "maximum": 65536, "default": 1080, "description": "Render height in pixels."},
                    "samples": {"title": "EEVEE taa_render_samples", "type": "integer", "minimum": 1, "maximum": 16777216, "default": 16},
                    "fps": {"type": "integer", "minimum": 1, "maximum": 32767, "default": 24, "description": "Scene frame rate in frames per second."},
                    "clear_snapshots": {"type": "boolean", "default": false, "description": "Also delete this session's snapshots."}
                },
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "object_count": {"type": "integer", "description": "Always 0."},
                    "engine": {"type": "string", "description": "Active render engine id, e.g. BLENDER_EEVEE."},
                    "resolution": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3, "description": "[width, height, percentage]."},
                    "fps": {"type": "integer"}
                },
                "required": ["object_count", "engine", "resolution", "fps"]
            }),
            examples: vec![
                CommandExample { params: json!({}), note: "Clean 1920x1080, 16-sample EEVEE scene.".into() },
                CommandExample { params: json!({"width": 640, "height": 360, "samples": 4, "fps": 24}), note: "Fast 360p preview scene.".into() },
            ],
            mutating: true,
            scene_write: crate::schema::SceneWrite::Always,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
        CommandSpec {
            name: "session.open".into(),
            category: "session".into(),
            summary: "Opens a .blend file, replacing the current scene data. → asset.load: add another .blend's data-blocks.".into(),
            description: "In-memory changes that were not saved or snapshotted are lost.\nUpdates the active filepath and dirty flag.\nOpening never runs what Blender itself would: a file's scripts are Text datablocks, and with run_scripts: true (default off) every one marked Register (use_module) runs after the open in Baku's confined Psychoscript VM, in datablock order, each atomic and with the default runtime caps; the result lists them in scripts_ran. Python text blocks do not run: a registered one fails with its name.\nUse snapshot.restore for undo within this session; session.reset for an empty scene.".into(),
            side_effects: "Replaces all scene data and the active filepath; with run_scripts, also runs the file's registered Psychoscript, which changes whatever it changes.".into(),
            cost_hint: "Grows with file size and datablock count.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1, "description": "Absolute path to a .blend file; relative paths resolve against the daemon's working directory."},
                    "run_scripts": {"type": "boolean", "default": false, "description": "After opening, run the file's registered Psychoscript text blocks (Text datablocks with use_module, Blender's Register flag) in the confined VM, in datablock order. Off by default: opening never executes anything. A registered text block that is Python fails with a clear error naming it, and nothing runs it."}
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "object_count": {"type": "integer", "description": "Objects in the opened scene."},
                    "scripts_ran": {"type": "array", "items": {"type": "string"}, "description": "Present with run_scripts: the text blocks run, in order."}
                },
                "required": ["path", "object_count"]
            }),
            examples: vec![
                CommandExample { params: json!({"path": "/data/scene.blend"}), note: "Load a scene; its text blocks stay text, nothing runs.".into() },
                CommandExample { params: json!({"path": "/tmp/trusted.blend", "run_scripts": true}), note: "Load a file and run its registered Psychoscript text blocks.".into() },
            ],
            mutating: true,
            scene_write: crate::schema::SceneWrite::Always,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
        CommandSpec {
            name: "session.save".into(),
            category: "session".into(),
            summary: "Write the current scene to a .blend file. → snapshot.save: RAM checkpoints.".into(),
            description: "As Blender's save: data-blocks nothing uses (zero users, no fake user) are not written; snapshot.save keeps them.\nUse asset.export for glTF/USD/FBX exchange formats.".into(),
            side_effects: "Writes or overwrites the target file; with copy=false also changes the session filepath and clears dirty.".into(),
            cost_hint: "Grows with scene size and compression.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1, "description": "Destination .blend file path; parent directories are created when missing."},
                    "copy": {"title": "Write a copy, leaving the active filepath and dirty flag untouched", "type": "boolean", "default": false},
                    "compress": {"type": "boolean", "default": false, "description": "Compress the .blend with zstd."}
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "bytes": {"type": "integer", "description": "Size of the written file."},
                    "problems": {
                        "type": "object",
                        "description": "Present only when the saved file holds data a reopen loses, as script.run's problems: one warning per kind with its count, a few names and \"N more\" (override_copy_dropped, override_property_dropped, override_stale_rule, missing_library).",
                        "properties": {
                            "errors": {"type": "integer", "minimum": 0},
                            "warnings": {"type": "integer", "minimum": 0},
                            "info": {"type": "integer", "minimum": 0},
                            "top": {"type": "array", "items": {"type": "object"}}
                        },
                        "required": ["errors", "warnings", "info", "top"]
                    }
                },
                "required": ["path", "bytes"]
            }),
            examples: vec![
                CommandExample { params: json!({"path": "/tmp/out.blend"}), note: "Save and make /tmp/out.blend the active file.".into() },
                CommandExample { params: json!({"path": "/tmp/backup.blend", "copy": true, "compress": true}), note: "Write a compressed backup without changing the active file.".into() },
            ],
            mutating: true,
            scene_write: crate::schema::SceneWrite::Always,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
        CommandSpec {
            name: "session.shutdown".into(),
            category: "session".into(),
            summary: "Stops this session's daemon and deletes its snapshots. → session.reset: clear and keep running.".into(),
            description: "Answers before stopping the socket server, removing its snapshot files and socket, and shutting Blender down; the connection closes immediately after.\nDoes not wait for work: the running command or job is cancelled at its next safe point (a script is rolled back), queued jobs are cancelled, and new requests are refused with SESSION_STOPPING (ba and MCP send them to a fresh daemon).\nUnsaved changes are lost; call session.save or snapshot.save first.".into(),
            side_effects: "Terminates the daemon process and deletes its snapshots; irreversible for unsaved scene changes.".into(),
            cost_hint: "Cheap; through ba or MCP, blocks until the process exits.".into(),
            params_schema: json!({"type": "object", "properties": {}, "additionalProperties": false}),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "bye": {"type": "boolean"},
                    "session_id": {"type": "string"},
                    "pid": {"type": "integer", "description": "Process id of the daemon shutting down."},
                    "exited": {"type": "boolean", "description": "Whether the daemon exited before the ba CLI's or MCP server's wait ran out. Raw socket clients wait on pid instead."}
                },
                "required": ["bye", "session_id"]
            }),
            examples: vec![CommandExample { params: json!({}), note: "Stop the daemon after saving work.".into() }],
            mutating: true,
            scene_write: crate::schema::SceneWrite::Never,
            returns_image: false,
            plane: CommandPlane::Control,
        },
    ]
}
