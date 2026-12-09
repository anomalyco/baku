//! Render command specs: configure, fast preview modes, stills, contact sheets and
//! frame sequences.
//!
//! Handler contract (RS-11): previews use `ba_render_frame`; contact sheets and
//! sequences use ONE `ba_render_anim` call per chunk (never one render per frame) and
//! tile/label pixels with pure-Rust `ba-imaging`. Temporary render overrides are always
//! restored. `eevee_fast` must only toggle `use_simplify`/`simplify_subdiv` and must
//! never touch `use_shadows` or `use_raytracing` (that forces a shader recompile).

use crate::schema::{CommandExample, CommandPlane, CommandSpec};
use serde_json::{Value, json};

/// A timeline-marker shot (the frames a marker's camera renders).
fn shot() -> Value {
    json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Name of the marker that starts the shot."},
            "index": {"type": "integer", "description": "Marker's index in scene.timeline_markers."},
            "marker_frame": {"type": "integer", "description": "Marker's frame; may lie before frame_start."},
            "frame_start": {"type": "integer", "description": "First frame of the shot inside the range."},
            "frame_end": {"type": "integer", "description": "Last frame of the shot inside the range."},
            "frame_count": {"type": "integer"},
            "camera": {"type": "string", "description": "Camera object these frames render from."}
        },
        "required": ["name", "index", "marker_frame", "frame_start", "frame_end", "frame_count", "camera"],
        "additionalProperties": false
    })
}

fn shot_schema() -> Value {
    shot()
}

/// Pixel luminance statistics computed by `ba-imaging`.
fn stats_schema() -> Value {
    json!({
        "type": "object",
        "description": "Pixel luminance statistics computed from the written image.",
        "properties": {
            "width": {"type": "integer"},
            "height": {"type": "integer"},
            "mean_luma": {"type": "number", "description": "Mean luminance, 0..1."},
            "min_luma": {"type": "number", "description": "Minimum luminance, 0..1."},
            "max_luma": {"type": "number", "description": "Maximum luminance, 0..1."},
            "std_luma": {"type": "number", "description": "Luminance standard deviation."},
            "clipped_pct": {"type": "number", "description": "Percentage of pixels at or above full white."},
            "is_blank": {
                "type": "boolean",
                "description": "True when the frame is essentially black or uniform."
            }
        },
        "required": ["width", "height", "mean_luma", "min_luma", "max_luma", "std_luma", "clipped_pct", "is_blank"],
        "additionalProperties": false
    })
}

/// Result schema of render.frame, plus the command's own `extra`
/// properties.
fn still_result_schema(thumbnail: bool, extra: Value) -> Value {
    let mut props = serde_json::Map::new();
    props.insert(
        "path".into(),
        json!({"type": "string", "description": "Absolute path of the written image file."}),
    );
    props.insert("frame".into(), json!({"type": "integer"}));
    props.insert("width".into(), json!({"type": "integer", "description": "Actual pixel width after resolution percentage."}));
    props.insert("height".into(), json!({"type": "integer", "description": "Actual pixel height after resolution percentage."}));
    props.insert("bytes".into(), json!({"type": "integer"}));
    props.insert(
        "render_ms".into(),
        json!({"type": "number", "description": "Render plus encode time."}),
    );
    props.insert("first_render_in_session".into(), first_render_schema());
    props.insert(
        "elapsed_ms".into(),
        json!({"type": "number", "description": "Wall time of the whole call."}),
    );
    props.insert("stats".into(), stats_schema());
    props.insert("warnings".into(), render_warnings_schema());
    if thumbnail {
        props.insert("inline_thumbnail".into(), inline_thumbnail_result());
    }
    if let Value::Object(extra) = extra {
        props.extend(extra);
    }
    json!({
        "type": "object",
        "properties": Value::Object(props),
        "required": ["path", "frame", "width", "height", "bytes", "render_ms", "stats"],
        "additionalProperties": false
    })
}

/// A shot (a timeline marker bound to a camera) plus which of its tile frames were reused or rendered.
fn shot_tile_schema() -> Value {
    let mut shot = shot_schema();
    shot["properties"]["reused_frames"] = json!({"type": "array", "items": {"type": "integer"}, "description": "Tile frames taken from the session cache."});
    shot["properties"]["rendered_frames"] = json!({"type": "array", "items": {"type": "integer"}, "description": "Tile frames rendered by this call."});
    shot["required"] = json!([
        "name",
        "index",
        "marker_frame",
        "frame_start",
        "frame_end",
        "frame_count",
        "camera",
        "reused_frames",
        "rendered_frames"
    ]);
    shot
}

fn shot_cache_schema() -> Value {
    json!({
        "type": "object",
        "description": "With shots: what the tile cache did.",
        "properties": {
            "enabled": {"type": "boolean", "description": "False when this call neither read nor stored tiles."},
            "reason": {"type": ["string", "null"], "description": "Why the cache was off: cache=false, a scene with point caches, simulations, bakes or sequencer strips, or a digest error."},
            "tiles_reused": {"type": "integer"},
            "tiles_rendered": {"type": "integer"},
            "digest_ms": {"type": "number", "description": "Time spent saving and digesting the scene for the cache keys."},
            "isolated_cameras": {"type": "array", "items": {"type": "string"}, "description": "Shot cameras digested on their own: editing one re-renders only its shots."},
            "entries": {"type": "integer", "description": "Tiles held by the session cache after this call."},
            "bytes": {"type": "integer", "description": "Bytes held by the session cache after this call; capped at 256 MiB."}
        },
        "required": ["tiles_reused", "tiles_rendered"],
        "additionalProperties": false
    })
}

fn render_warnings_schema() -> Value {
    json!({"type": "array", "items": {"type": "string"}, "description": "Warnings and errors Blender printed during the render (e.g. EEVEE 'Shadow buffer full', 'Too many lights'), plus notes about the request itself (e.g. stats not decoded for a file format). No judgement of image content: read stats for that. GPU allocation failures (e.g. 'Could not allocate shadow atlas. Most likely out of GPU memory.') instead fail the call with BLENDER_ERROR, details.gpu_out_of_memory=true, details.gpu_messages and the would-be result in details.result."})
}

fn first_render_schema() -> Value {
    json!({"type": "boolean", "description": "True when this was the first render with this engine in this daemon process, so its time includes EEVEE shader compilation / Cycles kernel loading; later renders reuse compiled shaders except for new or changed materials."})
}

/// Param choosing render.frame's settings: the scene's, or a fast preview strategy.
fn preset_schema() -> Value {
    json!({
        "title": "scene: the scene's settings; the others: small fast previews",
        "type": "string",
        "enum": ["scene", "workbench", "eevee_fast", "eevee_full"],
        "default": "scene",
        "description": "scene: the scene's own engine, samples, Simplify and size with any per-call overrides. Preview presets render 320x180 at 4 samples unless width/height/samples override, always PNG, and need a GPU session (without a GPU use preset scene with engine CYCLES): workbench (solid shading, no materials, lights or shadows, samples ignored), eevee_fast (simplify on, simplify_subdiv=0, materials and lighting intact, no shader recompile), eevee_full (production fidelity, simplify off)."
    })
}

/// Per-call Cycles device of render.frame, render.contact_sheet and render.sequence.
fn device_schema() -> Value {
    json!({
        "title": "Cycles only",
        "type": "string",
        "enum": ["AUTO", "GPU", "CPU"],
        "default": "AUTO",
        "description": "Processor this Cycles render runs on, whatever the session's device (config cycles_device, session.info gpu.cycles_device) and the scene's cycles.device are. AUTO: that device. CPU: render on the CPU, taking no GPU slot and not waiting for GPU admission, so it goes ahead while other sessions hold the slots. GPU: a Cycles GPU backend (OPTIX, CUDA, HIP, METAL, ONEAPI), INVALID_STATE when none is usable. Cycles only: with EEVEE or Workbench (GPU engines) anything but AUTO fails. The scene's own device and the session's are restored after the call; switching device drops Blender's persistent render data, so the next render in the session prepares the scene again."
    })
}

fn inline_thumbnail_schema() -> Value {
    json!({
        "title": "Add a small PNG thumbnail; over MCP it is the image",
        "type": "boolean",
        "default": false,
        "description": "Adds a PNG thumbnail of the image (longest side config.inline_thumbnail_max_dim) as the result's inline_thumbnail, base64 on the CLI; over MCP it is the image block instead of the file."
    })
}

/// The result's inline_thumbnail (render.frame, render.contact_sheet).
fn inline_thumbnail_result() -> Value {
    json!({
        "type": ["object", "null"],
        "description": "The thumbnail when inline_thumbnail=true, else null.",
        "properties": {
            "mime": {"type": "string", "enum": ["image/png"]},
            "encoding": {"type": "string", "enum": ["base64"]},
            "max_dim": {"type": "integer", "description": "Longest-side cap applied."},
            "width": {"type": "integer"},
            "height": {"type": "integer"},
            "bytes": {"type": "integer", "description": "Size of the PNG before base64 encoding."},
            "base64": {"type": "string", "description": "CLI only; over MCP the image block carries the thumbnail."}
        },
        "required": ["mime", "encoding", "max_dim", "width", "height", "bytes"],
        "additionalProperties": false
    })
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            name: "render.frame".into(),
            category: "render".into(),
            summary: "Renders one frame to an image: the scene's settings plus overrides, or a fast preview. → render.contact_sheet: several frames; render.sequence: animation.".into(),
            description: "Overrides (width, height, percentage, samples, engine, camera, file_format, film_transparent) and the rendered frame are restored after the call; persistent scene settings are unchanged.\nIn a GPU session the call takes a machine-wide GPU slot itself; call it directly, not inside a GPU lock script.\nGPU allocation failure fails the call with BLENDER_ERROR, details.gpu_out_of_memory=true, details.gpu_messages and the would-be result in details.result.".into(),
            side_effects: "Writes one image file to disk.".into(),
            cost_hint: "Grows with resolution, samples and scene complexity; preview presets are cheap.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "frame": {"type": "integer", "description": "Frame to render. Defaults to scene.frame_current."},
                    "preset": preset_schema(),
                    "path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Output image file or directory. Defaults to an auto-named file in the session's RAM-backed scratch directory (/dev/shm on Linux, the temp dir elsewhere)."
                    },
                    "width": {"type": "integer", "minimum": 4, "maximum": 65536, "description": "Width override in pixels."},
                    "height": {"type": "integer", "minimum": 4, "maximum": 65536, "description": "Height override in pixels."},
                    "percentage": {"type": "integer", "minimum": 1, "maximum": 32767, "description": "Resolution percentage override."},
                    "samples": {"type": "integer", "minimum": 1, "maximum": 16777216, "description": "Render-samples override."},
                    "engine": {"type": "string", "enum": ["BLENDER_EEVEE", "BLENDER_WORKBENCH", "CYCLES"], "description": "Engine override; preset scene only."},
                    "camera": {"type": "string", "minLength": 1, "description": "Camera object to render through; scene.camera and camera-bound markers are restored afterwards."},
                    "file_format": {"type": "string", "enum": ["PNG", "JPEG", "OPEN_EXR"], "description": "Output format override (default: the scene's, which must be one of these); preset scene only, as the preview presets always write PNG."},
                    "film_transparent": {"type": "boolean", "description": "Transparent-film override."},
                    "device": device_schema(),
                    "inline_thumbnail": inline_thumbnail_schema()
                },
                "additionalProperties": false
            }),
            result_schema: still_result_schema(
                true,
                json!({
                    "preset": {"type": "string", "enum": ["scene", "workbench", "eevee_fast", "eevee_full"]},
                    "engine": {"type": "string"},
                    "device": {"type": "string", "description": "Processor the frame rendered on: CPU, or the Cycles GPU backend (OPTIX, CUDA, HIP, METAL, ONEAPI); GPU for the GPU engines."},
                    "samples": {"type": "integer", "description": "Samples rendered with (override, preset's, else the scene's); absent for Workbench in preset scene."},
                    "simplify_subdiv": {"type": ["integer", "null"], "description": "Preview presets: Simplify subdivision level forced for this call; null when the preset turned Simplify off."},
                    "file_format": {"type": "string", "description": "Format written: the file_format param, else the scene's."},
                    "camera": {"type": ["string", "null"], "description": "Camera rendered through; null only when the scene has none."},
                    "camera_source": {"type": ["string", "null"], "enum": ["override", "marker", "scene", null], "description": "Where camera came from: the camera param, the camera-bound timeline marker active at the frame, or scene.camera."},
                }),
            ),
            examples: vec![
                CommandExample {
                    params: json!({"preset": "workbench", "frame": 1}),
                    note: "Small workbench check of framing and layout at frame 1".into()
                },
                CommandExample {
                    params: json!({"preset": "eevee_fast", "width": 160, "height": 90, "inline_thumbnail": true}),
                    note: "Tiny EEVEE look check of the current frame with an inline thumbnail".into()
                },
                CommandExample {
                    params: json!({"frame": 1}),
                    note: "Render frame 1 with the scene's configured resolution and samples".into()
                },
                CommandExample {
                    params: json!({
                        "frame": 24,
                        "path": "/tmp/shots/hero_0024.png",
                        "width": 1920,
                        "height": 1080,
                        "samples": 64
                    }),
                    note: "Full-resolution still with a temporary quality override".into()
                }
            ],
            mutating: false,
            returns_image: true,
            plane: CommandPlane::Scene,
        },
        CommandSpec {
            name: "render.contact_sheet".into(),
            category: "render".into(),
            summary: "Renders one labelled grid of the scene's shots, cameras or sampled frames, of given frames, or of existing images. → render.sequence: every frame.".into(),
            description: "Source order without shots/frames/count/labels_from_markers: shots when timeline markers have cameras bound; else, when the scene has several cameras, one tile per camera at the current frame, labelled with the camera; else 8 frames sampled across the frame range when an action exists; else the current frame.\nVariant grids: one variant per frame, camera switched by camera-bound timeline markers, properties keyed CONSTANT.\nTiles are rendered with as few render calls as possible; tiling and labels are composed in Rust.\nUnset tile_width and tile_height make the sheet 1024 pixels wide with tiles of the scene's aspect, and the tiles shrink so the composed sheet fits 1536x1300 however many rows the grid has (past that an image is downscaled before it is read, so the pixels cost tokens and show nothing); a tile_width or tile_height you pass is used exactly.\nUse render.frame for a single still.".into(),
            side_effects: "Writes the sheet PNG, its cells.json sidecar and temporary per-tile files; overrides resolution (and samples, engine, simplify in the preview presets) and the current frame during the call, then restores them.".into(),
            cost_hint: "One render per tile; grows with tile count, tile size and preset.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "detail": crate::detail_param("render timings, the tile layout, sheet statistics, the shot report and the rest of the cache report; the path, the cells.json sidecar, source, size, grid, frames, cache counts and warnings stay."),
                    "images": {
                        "title": "Existing PNG/JPEG files to tile instead of rendering",
                        "anyOf": [
                            {"type": "string", "minLength": 1},
                            {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": 512,
                                "items": {"anyOf": [
                                    {"type": "string", "minLength": 1},
                                    {"type": "object", "properties": {"path": {"type": "string", "minLength": 1}, "frame": {"type": "integer"}}, "required": ["path"], "additionalProperties": {}}
                                ]}
                            }
                        ],
                        "description": "Tile existing PNG/JPEG files instead of rendering (no GPU): a directory or pattern (dir/frame_*.png) ordered by the frame number in each file name, or a list of paths or {path, frame} rows (render.sequence frames rows as-is). Not combinable with preset, samples, warmup or cache."
                    },
                    "frames": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 1,
                        "maxItems": 256,
                        "description": "Explicit frame numbers to render, in grid order; takes precedence over count."
                    },
                    "count": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 256,
                        "description": "Number of frames sampled evenly across frame_start..frame_end."
                    },
                    "frame_start": {"type": "integer", "description": "Start of the sampling range, or of the range shots are resolved over. Defaults to scene.frame_start."},
                    "frame_end": {"type": "integer", "description": "End of the sampling range, or of the range shots are resolved over. Defaults to scene.frame_end."},
                    "shots": {"type": "boolean", "default": false, "description": "One tile per timeline-marker shot (or per_shot tiles), labelled \"shot / camera\", reusing cached tiles whose inputs did not change. Not combinable with frames, count or labels_from_markers."},
                    "per_shot": {"type": "integer", "minimum": 1, "maximum": 64, "default": 1, "description": "With shots: frames per shot, taken at the centres of equal parts of the shot (1 = the middle frame); one row per shot when above 1."},
                    "cache": {"type": "boolean", "default": true, "description": "Shot sheets only (shots, or markers bound to cameras): reuse and store tiles in the session tile cache; false renders every tile and stores none. Frame sheets always render every tile."},
                    "cols": {"type": "integer", "minimum": 1, "maximum": 32, "description": "Grid columns. Defaults to ceil(sqrt(frame_count)), or to per_shot with shots and per_shot > 1."},
                    "tile_width": {"type": "integer", "minimum": 16, "maximum": 2048, "description": "Per-frame tile width in pixels. Defaults to what fills a 1024-pixel-wide sheet, or to 320 with images."},
                    "tile_height": {"type": "integer", "minimum": 16, "maximum": 2048, "description": "Per-frame tile height in pixels. Defaults to the tile width at the scene's aspect, or to 180 with images, where a missing side follows the first image's aspect."},
                    "samples": {"type": "integer", "minimum": 1, "maximum": 256, "description": "Render samples per tile; ignored by workbench. Defaults to the scene's own samples with preset scene, 4 in the preview presets."},
                    "preset": {
                        "type": "string",
                        "enum": ["scene", "workbench", "eevee_fast", "eevee_full"],
                        "default": "scene",
                        "description": "How tiles render: scene = the scene's engine, samples, Simplify, colour management and compositor, matching render.frame of that frame at the tile size; workbench, eevee_fast and eevee_full are render.frame's preview presets. Defaults to eevee_fast when shots is true."
                    },
                    "gutter": {"type": "integer", "minimum": 0, "maximum": 32, "default": 2, "description": "Gutter between the tiles, in pixels (nothing to do with a render border, which ba never sets)."},
                    "label_scale": {"type": "integer", "minimum": 0, "maximum": 16, "description": "Pixel-font scale; 0 auto-sizes from the tile dimensions. Custom labels shrink to half, then clip with '..' to fit the tile width."},
                    "labels": {
                        "type": "array",
                        "items": {"type": "string", "maxLength": 200},
                        "minItems": 1,
                        "maxItems": 512,
                        "description": "One label per rendered frame, in the order of frames (or of the frames sampled by count), drawn instead of the frame number; an empty string keeps the number. Length mismatch raises VALIDATION_ERROR. The pixel font covers A-Z, a-z, 0-9 and common punctuation."
                    },
                    "label_position": {"type": "string", "enum": ["over", "above", "none"], "default": "over", "description": "Label placement: over = dark strip over the top of each tile; above = band above each tile, leaving the render visible; none = not drawn, 'labels' still reported."},
                    "labels_from_markers": {"type": "boolean", "default": false, "description": "Label each tile with the name of the timeline marker at or before its frame, falling back to the frame number before the first marker and for unnamed markers; ignored when labels is given. Not combinable with shots."},
                    "title": {"type": "string", "maxLength": 200, "description": "Title drawn centred in a dark header strip across the top of the sheet; adds 11 x label_scale pixels of height."},
                    "warmup": {"type": "boolean", "default": false, "description": "Render the first frame once as a throwaway before the tiles, reporting its cost in warmup_render_ms instead of in frame_times_ms / frame_ms."},
                    "device": device_schema(),
                    "path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Output PNG path. Defaults to a temp path in the session shm dir."
                    },
                    "inline_thumbnail": inline_thumbnail_schema()
                },
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "width": {"type": "integer"},
                    "height": {"type": "integer"},
                    "cols": {"type": "integer"},
                    "rows": {"type": "integer"},
                    "frames": {"type": "array", "items": {"type": "integer"}},
                    "images": {"type": "array", "items": {"type": "string"}, "description": "With images: the file of each tile, in grid order."},
                    "labels": {"type": "array", "items": {"type": "string"}, "description": "Label drawn on each tile, in grid order: custom text or the F001-style frame label."},
                    "title": {"type": ["string", "null"]},
                    "label_position": {"type": "string", "enum": ["over", "above", "none"], "description": "Resolved label placement."},
                    "preset": {"type": "string", "enum": ["scene", "workbench", "eevee_fast", "eevee_full"]},
                    "engine": {"type": "string", "description": "Render engine the tiles used."},
                    "source": {"type": "string", "enum": ["shots", "cameras", "frames", "still"], "description": "What the tiles show; absent with images."},
                    "tile_width": {"type": "integer", "description": "Resolved tile width in pixels."},
                    "tile_height": {"type": "integer", "description": "Resolved tile height in pixels."},
                    "label_scale": {"type": "integer", "description": "Pixel-font scale used, auto-sized when label_scale was 0."},
                    "render_mode": {"type": "string", "enum": ["anim", "anim_per_frame"], "description": "Shape of the frame list: anim when it fits one stepped range (gcd of the gaps, at most 4x the requested frames), anim_per_frame otherwise; either way one call renders exactly the requested frames."},
                    "anim_frames_rendered": {"type": "integer", "description": "Frames Blender reported rendering for the tiles, excluding the warm-up frame; with shots only the tiles not taken from the cache."},
                    "planned_frames": {"type": "integer", "description": "Frames in the stepped range (anim) or in the requested list (anim_per_frame)."},
                    "requested_frames": {"type": "number"},
                    "compose_ms": {"type": "number", "description": "Time spent tiling, labelling and encoding the sheet."},
                    "stats": stats_schema(),
                    "frame_ms": {"type": "number", "description": "Average per-frame render time."},
                    "frame_times_ms": {"type": "array", "items": {"type": "number"}, "description": "Per-frame wall times in grid order, from each tile's file write; falls back to the average when Blender reports a different frame count. With shots: only the tiles rendered by this call."},
                    "first_frame_ms": {"type": ["number", "null"], "description": "Wall time of the first tile, from the render call start to its file write, including depsgraph sync and any shader compilation."},
                    "steady_frame_ms": {"type": ["number", "null"], "description": "Mean wall time of the tiles after the first; null with a single tile."},
                    "warmup_ms": {"type": ["number", "null"], "description": "first_frame_ms - steady_frame_ms, never below zero: the one-off warm-up the first tile paid, mostly shader compilation; an estimate."},
                    "warmup_render_ms": {"type": ["number", "null"], "description": "Wall time of the throwaway warm-up frame; null unless warmup was set."},
                    "first_render_in_session": {"type": "boolean", "description": "True when this was the first render with this engine in the daemon process and warmup was off."},
                    "elapsed_ms": {"type": "number", "description": "Wall time of the whole call."},
                    "bytes": {"type": "integer"},
                    "inline_thumbnail": inline_thumbnail_result(),
                    "shots": {
                        "type": "array",
                        "description": "With shots: each timeline-marker shot, plus the tile frames reused and rendered.",
                        "items": shot_tile_schema()
                    },
                    "cache": shot_cache_schema(),
                    "warnings": render_warnings_schema(),
                    "cells": {"type": "string", "description": "Path of the cells.json sidecar next to the sheet: per cell its index, row, col, pixel rect [x, y, w, h], frame, time in seconds from the scene start, label, shot and camera when it has them, mean_luma (0..1), clipped (share of pixels with luma >= 250/255), near_black (share <= 5/255) and blank."},
                    "more": crate::more_schema()
                },
                "required": ["path", "cells", "width", "height", "cols", "rows", "frames", "elapsed_ms"],
                "additionalProperties": false
            }),
            examples: vec![
                CommandExample {
                    params: json!({"path": "/tmp/sheet.png", "frames": [1, 24]}),
                    note: "Two frames tiled into one review sheet".into()
                },
                CommandExample {
                    params: json!({
                        "frames": [1, 12, 24, 36],
                        "tile_width": 320,
                        "tile_height": 180,
                        "samples": 4,
                        "preset": "workbench"
                    }),
                    note: "Fast 2x2 Workbench review sheet of four key frames".into()
                },
                CommandExample {
                    params: json!({"count": 9, "frame_start": 1, "frame_end": 48, "cols": 3}),
                    note: "Nine frames sampled evenly across the scene range, rendered with the scene's own engine and settings".into()
                },
                CommandExample {
                    params: json!({"shots": true, "tile_width": 320, "tile_height": 180}),
                    note: "One eevee_fast tile per camera-marker shot; repeat calls re-render only the shots that changed".into()
                },
                CommandExample {
                    params: json!({
                        "frames": [1, 2, 3, 4],
                        "labels": ["18mm wide", "35mm f/2.8", "50mm h=0.9m", "85mm portrait"],
                        "title": "Lens sweep",
                        "tile_width": 480,
                        "tile_height": 270,
                        "preset": "eevee_fast"
                    }),
                    note: "Labelled variant grid: one variant per frame (cameras switched by timeline markers) with a title header".into()
                },
                CommandExample {
                    params: json!({"frames": [1, 2, 3, 4], "labels_from_markers": true, "cols": 4}),
                    note: "Name each tile after the timeline marker at or before its frame".into()
                },
                CommandExample {
                    params: json!({"images": "/tmp/renders/frame_*.png", "count": 12, "labels_from_markers": true}),
                    note: "Twelve frames sampled from a rendered sequence on disk, without rendering".into()
                }
            ],
            mutating: false,
            returns_image: true,
            plane: CommandPlane::Scene,
        },
        CommandSpec {
            name: "render.sequence".into(),
            category: "render".into(),
            summary: "Renders a frame range to numbered PNGs in out_dir, optionally encoded to MP4. → render.contact_sheet: motion review; render.frame: a still.".into(),
            description: "Chunks are contiguous; one ba_render_anim call per chunk reuses the render depsgraph and compiled shaders. Every expected frame file is verified to exist.\nRenders in this session, one contiguous slice at a time; output is identical whatever the chunk size, and job.cancel cancels the remaining frames.\nOccupies this session even as a background job; use another session for other scene work meanwhile and job.wait for the result.\nQueues for its own GPU slot (gpu_wait_ms); do not wrap it in a GPU lock script.\nThe compact result leaves the per-frame rows and per-chunk timings out, since they grow with the range, and keeps the frames ba found blank.".into(),
            side_effects: "Writes one PNG per rendered frame into out_dir (overwriting existing frame_####.png) plus the optional MP4, and temporarily overrides resolution/samples/engine before restoring them.".into(),
            cost_hint: "One full render per frame; grows with frames and samples. Use background:true with job.wait.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "frame_start": {"type": "integer", "description": "First frame. Defaults to scene.frame_start."},
                    "frame_end": {"type": "integer", "description": "Last frame. Defaults to scene.frame_end."},
                    "frame_step": {"type": "integer", "minimum": 1, "maximum": 1048574, "default": 1, "description": "Stride between rendered frames."},
                    "out_dir": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Directory that receives the frame_####.png files; created when missing."
                    },
                    "chunk_size": {"type": "integer", "minimum": 1, "maximum": 10000, "default": 10, "description": "Frames per chunk."},
                    "width": {"type": "integer", "minimum": 4, "maximum": 65536, "description": "Render width override in pixels."},
                    "height": {"type": "integer", "minimum": 4, "maximum": 65536, "description": "Render height override in pixels."},
                    "percentage": {"type": "integer", "minimum": 1, "maximum": 32767, "description": "Resolution percentage override."},
                    "samples": {"type": "integer", "minimum": 1, "maximum": 16777216, "description": "Render-samples override."},
                    "fps": {"type": "integer", "minimum": 1, "maximum": 32767, "description": "Frame rate used when encoding the MP4. Defaults to the scene's frame rate (fps / fps_base)."},
                    "audio": {"type": "string", "minLength": 1, "description": "Audio file (any format ffmpeg reads) muxed into the video as AAC, padded with silence or cut to the exact frame duration; no limiter or loudness normalisation. Needs encode_mp4."},
                    "device": device_schema(),
                    "encode_mp4": {
                        "title": "MP4 file path (not a bool)",
                        "type": "string",
                        "minLength": 1,
                        "description": "MP4 output path (H.264, yuv420p); relative paths resolve inside out_dir, and ffmpeg must be on PATH."
                    },
                    "detail": crate::detail_param("the result is the output directory, the frame and chunk counts, the timings, the engine, samples, resolution and device, the video path, the frames ba found blank and warnings; the per-frame rows (frame, path, luminance) and the per-chunk timings are left out (more names the call that returns them)."),
                },
                "required": ["out_dir"],
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "out_dir": {"type": "string"},
                    "frames_rendered": {"type": "integer"},
                    "frame_count": {"type": "integer", "minimum": 1, "description": "Frames the range selects."},
                    "chunk_size": {"type": "integer", "minimum": 1, "description": "Frames per ba_render_anim call."},
                    "frames": {
                        "type": "array",
                        "description": "Every written frame in frame order, each with its file and image stats (as render.frame); stats absent when the file could not be read.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "frame": {"type": "integer"},
                                "path": {"type": "string"},
                                "mean_luma": {"type": "number"},
                                "clipped_pct": {"type": "number"},
                                "is_blank": {"type": "boolean"}
                            },
                            "required": ["frame", "path"],
                            "additionalProperties": false
                        }
                    },
                    "chunks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "frame_start": {"type": "integer"},
                                "frame_end": {"type": "integer"},
                                "elapsed_ms": {"type": "number"},
                                "frame_count": {"type": "integer"},
                                "first_frame_ms": {"type": ["number", "null"], "description": "First frame of the chunk, including its render setup and shader compilation."}
                            },
                            "required": ["frame_start", "frame_end", "elapsed_ms"],
                            "additionalProperties": false
                        }
                    },
                    "first_frame_ms": {"type": ["number", "null"], "description": "First frame, from render call start to its file write; includes depsgraph sync and shader compilation."},
                    "steady_frame_ms": {"type": ["number", "null"], "description": "Mean wall time of the frames that were not first in their chunk; null when every chunk has one frame."},
                    "warmup_ms": {"type": ["number", "null"], "description": "first_frame_ms - steady_frame_ms (>= 0): estimated one-off warm-up the first frame paid, mostly shader compilation on a cold daemon."},
                    "first_render_in_session": {"type": "boolean", "description": "True when this was the first render with this engine in this daemon process."},
                    "elapsed_ms": {"type": "number", "description": "Wall time of the whole call."},
                    "video_path": {"type": ["string", "null"]},
                    "engine": {"type": "string"},
                    "samples": {"type": ["integer", "null"], "description": "Samples per frame (override, else the scene's); null for Workbench."},
                    "resolution": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3, "description": "[width, height, percentage] the frames rendered at (overrides, else the scene's)."},
                    "device": {"type": "string", "description": "Cycles compute backend (CPU, CUDA, OPTIX, ...), or GPU for EEVEE and Workbench."},
                    "warnings": render_warnings_schema(),
                    "blank_frames": {"type": "array", "items": {"type": "integer"}, "description": "Frames whose image has no variance (nothing rendered, or a flat frame): the ones worth looking at. Absent when none are."},
                    "more": {"type": "object", "description": "What the compact result left out and the call that returns it."}
                },
                "required": ["out_dir", "frames_rendered", "elapsed_ms", "engine", "samples", "resolution", "device"],
                "additionalProperties": false
            }),
            examples: vec![
                CommandExample {
                    params: json!({"frame_start": 1, "frame_end": 48, "out_dir": "/tmp/shot", "chunk_size": 8}),
                    note: "Warm-daemon chunked sequence render".into()
                },
                CommandExample {
                    params: json!({
                        "frame_start": 1,
                        "frame_end": 96,
                        "out_dir": "/tmp/shot",
                        "chunk_size": 12,
                        "encode_mp4": "/tmp/shot/sequence.mp4"
                    }),
                    note: "Chunked sequence plus MP4 encode".into()
                }
            ],
            mutating: false,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
    ]
}
