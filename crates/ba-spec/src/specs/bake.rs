//! Physics and simulation bake specs.
//!
//! Handler contract: bake each distinct point cache the request selects once, scoped to the
//! requested frame range, and report its owners and timings. Orchestration and validation
//! stay in Rust; the bake itself runs through the shim's `ba_bake_op_json`.

use crate::schema::{CommandExample, CommandPlane, CommandSpec};
use serde_json::{Value, json};

/// Simulation families that own a bakeable cache.
const BAKE_KINDS: &[&str] = &[
    "AUTO",
    "POINT_CACHE",
    "RIGIDBODY",
    "RIGID_BODY",
    "CLOTH",
    "SOFT_BODY",
    "FLUID",
    "SNOW",
    "snow",
    "PARTICLE",
    "GEONODES",
];

/// Backends accepted by bake.physics: fluid backends plus rigid-body backends.
const BAKE_SOLVERS: &[&str] = &["AUTO", "MANTAFLOW", "BULLET", "GPU", "BLENDER"];
/// Backends accepted by rigid.solve.
const RIGID_SOLVERS: &[&str] = &["AUTO", "BULLET", "GPU"];
/// Rigid-body solver quality presets.
const RIGID_PRESETS: &[&str] = &["preview", "balanced", "quality"];

fn kind_schema() -> Value {
    json!({
        "type": "string",
        "enum": BAKE_KINDS,
        "default": "AUTO",
        "description": "Simulation family. AUTO: every simulation the objects own. POINT_CACHE: any bakeable point cache. RIGIDBODY: the scene rigid-body world (RIGID_BODY is accepted as an alias). CLOTH, SOFT_BODY, PARTICLE: per-object simulations. FLUID: fluid domains; flow and effector objects resolve through their domain, INVALID_STATE without one. SNOW (or snow): GPU material-point snow cover and loose snow; supply gpu_snow. GEONODES: geometry-nodes simulation zones."
    })
}

pub(crate) fn rigid_preset_schema() -> Value {
    json!({
        "type": "string",
        "enum": RIGID_PRESETS,
        "default": "balanced",
        "description": "Rigid-body solver quality preset: preview (fast), balanced (default) or quality (most accurate). Used by RIGIDBODY/RIGID_BODY bakes and rigid.solve."
    })
}

pub(crate) fn rigid_solver_schema() -> Value {
    json!({
        "type": "string",
        "enum": RIGID_SOLVERS,
        "default": "AUTO",
        "description": "Rigid-body backend. AUTO (default): GPU for supported keyframe bakes on GPU daemons; BULLET for native caches and unsupported scenes. BULLET: Blender's rigid-body engine. GPU: Baku WGSL rigid-body solver; requires to_keyframes:true."
    })
}

/// The result schema shared by bake.physics and rigid.solve.
pub(crate) fn result_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "count": {"type": "integer", "minimum": 0},
            "baked": {"type": "array", "items": baked_item_schema(), "description": "One row per baked point cache, fluid domain or geometry-nodes simulation."},
            "skipped": {
                "type": "array",
                "description": "Matched caches left as they were.",
                "items": {
                    "type": "object",
                    "properties": {
                        "object": {"type": "string"},
                        "kind": {"type": "string", "enum": BAKE_KINDS},
                        "reason": {"type": "string", "enum": ["already_baked"]}
                    },
                    "required": ["object", "kind", "reason"],
                    "additionalProperties": false
                }
            },
            "errors": {"type": "array", "items": {"type": "string"}, "description": "Caches that matched but did not bake; when nothing baked or was skipped and this is non-empty the call fails with BLENDER_ERROR instead."},
            "frame_start": {"type": "integer"},
            "frame_end": {"type": "integer", "description": "Last frame of the requested range, inclusive."},
            "frame_step": {"type": "integer", "minimum": 1},
            "total_frames": {"type": "integer", "minimum": 0, "description": "Sum of frame_count over baked rows."},
            "elapsed_ms": {"type": "number", "minimum": 0},
            "types": {"type": "array", "items": {"type": "string"}, "description": "Simulation families kind selected, as lowercase internal names."},
            "requested_objects": {"type": "array", "items": {"type": "string"}, "description": "Object filter from the request; empty means every object."},
            "solver": {"type": "string", "enum": BAKE_SOLVERS},
            "rigid_preset": {"type": "string", "enum": RIGID_PRESETS, "description": "Rigid-body solver preset applied; present when a rigid solve or bake used one (or the GPU solver)."},
            "gpu_cloth": {"type":"object"},
            "gpu_softbody": {"type":"object"},
            "solver_used":{"type":"string","enum":["GPU","BLENDER"]},
            "fallback_reason":{"type":"string"},
            "gpu_fluid": {"type": "object"},
            "gpu_snow": {"type": "object", "description": "GPU snow solve options; see snow.solve."},
            "keys_inserted": {"type": "integer", "minimum": 0, "description": "Keys written by to_keyframes."},
            "keyed_frames": {"type": "integer", "minimum": 0, "description": "Frames sampled by to_keyframes."},
            "keyed": {
                "type": "array",
                "description": "One row per object keyed by to_keyframes.",
                "items": {
                    "type": "object",
                    "properties": {
                        "object": {"type": "string"},
                        "rotation_mode": {"type": "string"},
                        "channels": {"type": "integer", "minimum": 0, "description": "F-curves written: 3 location + 3 or 4 rotation components."},
                        "keys": {"type": "integer", "minimum": 0}
                    },
                    "required": ["object", "rotation_mode", "channels", "keys"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["count", "baked", "skipped", "errors", "frame_start", "frame_end", "frame_step", "total_frames", "elapsed_ms", "types", "requested_objects"],
        "additionalProperties": false
    })
}

fn baked_item_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "object": {"type": "string", "description": "First owner of the cache."},
            "objects": {"type": "array", "items": {"type": "string"}, "description": "Every object this cache belongs to: the rigid-body world is one scene-level cache shared by all its bodies."},
            "kind": {"type": "string", "enum": BAKE_KINDS},
            "frame_start": {"type": "integer"},
            "frame_end": {"type": "integer"},
            "frame_count": {"type": "integer", "description": "Cached frames: (frame_end - frame_start) / frame_step + 1 for point caches; FLUID and GEONODES cache every frame of the range."},
            "elapsed_ms": {"type": "number"}
        },
        "required": ["object", "objects", "kind", "frame_start", "frame_end", "frame_count", "elapsed_ms"],
        "additionalProperties": false
    })
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            name: "bake.physics".into(),
            category: "bake".into(),
            summary: "Bakes rigid-body, cloth, fluid, particle, point-cache and geometry-nodes simulations over a frame range. → bake.clear: free them.".into(),
            description: "The rigid-body world is one scene-level cache shared by every body in it: baked once, with its owners listed in the row's objects. RIGID_BODY is accepted as an alias of RIGIDBODY; rigid solvers are AUTO (default for rigid kinds), BULLET or GPU, with rigid_preset preview|balanced|quality; rigid.solve is the same bake with to_keyframes defaulting to true.\nInspect baked results with scene.object_inspect (objects/frames).\nFor kind=FLUID with solver=\"GPU\", prefer a high-level gpu_fluid.scenario (\"wall_splat_rivulets\", \"lake_splash\", \"swamp_plunge\", \"blood_spray\", \"fireball\", \"smoke_plume\") which automatically couples 3D MAC liquid + 2D thin-film rivulets / 2D shallow-water waves / sparse gas. For mixing, use disjoint emitters with phase:{preset:\"honey\",viscosity:1.2,color:[1,0.5,0.05]}; mixing_rate (s⁻¹) controls blending. Tune foam:{edge_affinity:2,trapped_air_rate:18,dissolve_rate_s:0.8} or disable with foam:false. For single-liquid custom setups use 1 clean emitter strictly OUTSIDE all solid colliders (never stack overlapping spheres; overlap fails closed with a fix_hint).\nGPU liquid V5 (default): preset fills raw physics, meshing and optics. Choose water, blood (arterial_blood), thick_blood, slime, goo (ooze), honey, oil, milk, mercury or custom. Set v6:true in gpu_fluid to opt into V6. Try {preset:'blood',viscosity:0.012,surface_tension:0.045,optics:{roughness:0.031}}. Only supplied fields change, including inside adhesion, whitewater, meshing and optics. Omit preset and scenario or choose custom for raw controls: rest_density, viscosity, shear_thinning_index, yield_stress, surface_tension, flip_ratio. optics supports absorption:[r,g,b] in m⁻¹, ior, specular, subsurface, flow-advected micro_ripple_scale (m), micro_ripple_strength and foam_strength. Caches carry resolved optics. Narrow-Band FLIP keeps a 3–4-voxel collar at ≥1M slots (max_particles default 4M; 10M for large shots). Set narrow_band:true|false or surface_particles_per_cell:12. Half-pitch meshing defaults to three curvature/bilateral passes and two Taubin pairs; check surface_scale and surface_mm for VRAM fallback.\nFor independent waves use shallow_water:{resolution:[512,512],origin_xy:[-.256,-.256],size_xy:[.512,.512],surface_z:.003,base_depth_m:.003,capillary:{pool:{center:[0,0],radii:[.12,.09]},grout:{spacing:[.12,.09],width_m:.007,depth_m:.002},yield_pa:3,driver:'blade',drops:[{frame:6,center:[0,0],radius_m:.004,impulse_m_s:-.06,volume_ml:.05}]}}. driver is an optional keyed upright Box collider. bed holds signed row-major height offsets in metres; drops use increasing one-based solver steps including preroll. thin_film supports the same sheet in local UV metres. Up to 1024², no FLIP emitter needed.\nUse ≤25 mm voxels (tighten bounds or increase resolution; allow_coarse:true for diagnostic previews). Supply visible solids explicitly, including lintel, jambs and both leaves. A rigid analytic collider accepts keyframes:[{frame:12,translation:[0,0,0]},{frame:35,translation:[1,0,0]}] in source frames and metres from rest; optional rotation:[x,y,z,w] about pivot. Use the same world-space keys in Blender. Set sticky:true on each collider that should catch wet blood or water trails, including inner walls. receivers:\"auto\" (liquid default) binds all six Box faces, planes, outward mesh faces and curved surfaces. Trails follow keyed solids. An explicit box-face list replaces auto selection; receivers:[] disables it. No thin_film configuration needed. meshing:{surface_scale:2} doubles sampling in sparse surface tiles. New spray_####.bfluid tracks play as instanced drops. Cycles Beer–Lambert optics bind on solve/import unless materials override the layer or auto_material:false. Set dry_witness:{min:[-2,-3,0],max:[2,0,3],through:12} for a downstream hold. Check scene.overlaps exact:true against the evaluated set every opening frame.".into(),
            side_effects: "Writes point-cache files next to the .blend or under the Blender cache directory, may clear prior caches, evaluates the dependency graph and marks the scene dirty.".into(),
            cost_hint: "Expensive; grows with frame count, substeps and simulation complexity, and blocks the session until the bake finishes.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "objects": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "description": "Object names to bake; omit or pass an empty array to bake every simulation-bearing object in the scene."
                    },
                    "kind": kind_schema(),
                    "frame_start": {"type": "integer", "description": "First baked frame. Defaults to scene.frame_start."},
                    "frame_end": {"type": "integer", "description": "Last baked frame. Defaults to scene.frame_end."},
                    "frame_step": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 1, "description": "Cache sampling step in frames; ignored by FLUID and GEONODES."},
                    "overwrite": {
                        "type": "boolean",
                        "default": true,
                        "description": "Clear an existing cache for the same object and kind before baking."
                    },
                    "to_keyframes": {
                        "type": "boolean",
                        "default": false,
                        "description": "kind=RIGIDBODY or RIGID_BODY only: after baking, write the ACTIVE bodies' motion as LINEAR location/rotation keys, one per sampled frame in each object's rotation mode and parent space, and remove those rigid bodies. PASSIVE bodies keep their own animation. VALIDATION_ERROR with another kind, INVALID_STATE without an ACTIVE body."
                    },
                    "solver": {
                        "type": "string",
                        "enum": BAKE_SOLVERS,
                        "default": "MANTAFLOW",
                        "description": "Backend. kind=CLOTH: AUTO (default) uses GPU when supported, otherwise BLENDER. GPU replaces CLOTH with absolute keys in layer order. kind=SOFT_BODY: AUTO (default) uses GPU when supported, otherwise BLENDER; GPU or BLENDER forces that backend. kind=FLUID: MANTAFLOW (default) or GPU (Baku pure-Rust + standalone WGSL 3D GPU liquid/smoke/fire solver with real wall adhesion, surface tension, viscosity, anisotropic Marching Cubes, OpenVDB .vdb). kind=RIGIDBODY or RIGID_BODY: AUTO (default), BULLET or GPU. GPU requires to_keyframes:true. AUTO uses Bullet for native caches and unsupported scenes."
                    },
                    "gpu_cloth": cloth_options(),
                    "gpu_softbody": softbody_options(),
                    "rigid_preset": rigid_preset_schema(),
                    "gpu_snow": {
                        "type": "object",
                        "description": "GPU snow: receivers, solids, volumes (scene object names), material, material_overrides, cell, bounds, depth_m, cover, wind, fall, powder and output_dir. The request supplies the frame range, overwrite and object filter (used as receivers when gpu_snow.receivers is omitted)."
                    },
                    "gpu_fluid": {
                        "type": "object",
                        "description": "GPU: scenario, mode, preset, resolution:[x,y,z], domain_min/max, fps, gravity, max_particles, emitters, gas_emitters, colliders. Mark wettable colliders sticky:true; receivers:\"auto\" (default) covers every face. thin_film and shallow_water accept true, false or a partial grid config (e.g. {resolution:[128,128]}). sequence_dir writes sequence.json + every enabled layer. Optional layers:[\"liquid\",\"thin_film\"] selects a subset. liquid = .bfluid (custom_normal, velocity), spray = point-only .bfluid (radius, velocity, kind, slot, lifetime, age), wetting = receiver-local .ba_mseq, thin_film = closed rivulets (thickness in m, wet_mask), shallow_water = displaced waves (height in m, foam crest mask); both 2D tracks are lossless .ba_mseq grids. format:obj|ply adds mesh sidecars. vdb = gas/fire .vdb with include_velocity (default true); vdb_dir and bfluid_dir still work. preroll: warm-up steps; stride: sample every N, hold between samples. playback:keyed (default for multi-frame layered, animated or sequence_dir) creates a self-contained collection output_object (default FluidGPU) with <name>.<layer>.<frame:04> meshes, visibility keys and optional materials:{liquid:'Water',shallow_water:'Foam'} by existing material name. playback:last uploads the last nonempty mesh per layer; none writes only the cache. Use ba fluid solve --scene lake_splash --frames 24 --out-dir lake or bindings/blood/fluid.blood via program.run; render.sequence can render the range directly."
                    }
                },
                "additionalProperties": false
            }),
            result_schema: result_schema(),
            examples: vec![
                CommandExample {
                    params: json!({"kind":"FLUID","solver":"GPU","frame_end":24,"gpu_fluid":{"scenario":"lake_splash","sequence_dir":"lake"}}),
                    note: "Key liquid + waves".into()
                },
                CommandExample {
                    params: json!({"objects": ["HeroCloth"], "kind": "CLOTH", "frame_start": 1, "frame_end": 48}),
                    note: "Cloth: GPU keys if supported; BLENDER otherwise".into()
                },
                CommandExample {
                    params: json!({"kind": "RIGIDBODY"}),
                    note: "Bake the whole rigid-body world across the scene range".into()
                },
                CommandExample {
                    params: json!({"objects": ["Debris"], "kind": "GEONODES", "frame_start": 1, "frame_end": 96, "frame_step": 2}),
                    note: "Bake a geometry-nodes simulation every other frame".into()
                },
                CommandExample {
                    params: json!({"kind": "RIGIDBODY", "frame_start": 1, "frame_end": 48, "to_keyframes": true}),
                    note: "Bake the rigid-body world to location/rotation keys and remove the bodies".into()
                },
                CommandExample {
                    params: json!({"kind": "RIGIDBODY", "rigid_preset": "balanced", "frame_start": 1, "frame_end": 48}),
                    note: "Bake a rigid-body world with an explicit solver preset".into()
                }
            ],
            mutating: true,
            scene_write: crate::schema::SceneWrite::Always,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
        CommandSpec {
            name: "bake.clear".into(),
            category: "bake".into(),
            summary: "Frees baked simulation caches of objects or the whole scene. → bake.physics: bake.".into(),
            description: "Idempotent: objects without a cache are reported as skipped, not an error.\nAffected simulations re-evaluate live until baked again.\nsnapshot.save preserves the baked state before clearing.".into(),
            side_effects: "Deletes point-cache files/state, sets affected simulations to unbaked, marks the scene dirty.".into(),
            cost_hint: "Cheap, plus deleting cache files.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "objects": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "description": "Object names whose caches are freed. Omit to match every object."
                    },
                    "kind": kind_schema(),
                    "all": {
                        "type": "boolean",
                        "default": false,
                        "description": "Free every bakeable cache in the scene, ignoring objects and kind."
                    }
                },
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "caches": {
                        "type": "array",
                        "description": "One row per cleared point cache.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "object": {"type": "string", "description": "First owner of the cache."},
                                "objects": {"type": "array", "items": {"type": "string"}, "description": "Every object this cache belongs to."},
                                "type": {"type": "integer", "description": "Blender PTCacheID type id."},
                                "cleared": {"type": "boolean"}
                            },
                            "required": ["object", "type", "cleared"],
                            "additionalProperties": false
                        }
                    },
                    "cleared_count": {"type": "integer", "minimum": 0, "description": "Includes fluid domain and geometry-nodes simulation caches."},
                    "remaining_baked_point_caches": {"type": "integer", "minimum": 0, "description": "Baked point caches left after the call."},
                    "error_count": {"type": "integer", "minimum": 0},
                    "errors": {"type": "array", "items": {"type": "string"}},
                    "types": {"type": "array", "items": {"type": "string"}, "description": "Simulation families that were cleared."},
                    "requested_objects": {"type": "array", "items": {"type": "string"}, "description": "Object filter from the request; empty means every object."},
                    "elapsed_ms": {"type": "number", "minimum": 0}
                },
                "required": ["caches", "cleared_count", "remaining_baked_point_caches", "error_count", "errors", "types", "requested_objects", "elapsed_ms"],
                "additionalProperties": false
            }),
            examples: vec![
                CommandExample {
                    params: json!({"objects": ["HeroCloth"], "kind": "CLOTH"}),
                    note: "Free one cloth cache before rebaking".into()
                },
                CommandExample {
                    params: json!({"all": true}),
                    note: "Free every simulation cache in the scene".into()
                }
            ],
            mutating: true,
            scene_write: crate::schema::SceneWrite::Always,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
        maps_spec(),
        cycles_spec(),
        snow_bake_spec(),
        snow_spec(),
    ]
}

fn cycles_spec() -> CommandSpec {
    let passes = [
        "COMBINED",
        "DIFFUSE",
        "GLOSSY",
        "TRANSMISSION",
        "EMIT",
        "NORMAL",
        "AO",
        "ROUGHNESS",
        "SHADOW",
        "UV",
        "ENVIRONMENT",
        "POSITION",
    ];
    let pass_filters = [
        "DIRECT",
        "INDIRECT",
        "COLOR",
        "DIFFUSE",
        "GLOSSY",
        "TRANSMISSION",
        "SUBSURFACE",
        "AO",
        "EMIT",
        "NONE",
    ];
    let margin_types = ["EXTEND", "ADJACENT_FACES"];
    let normal_spaces = ["TANGENT", "OBJECT", "WORLD"];
    let normal_swizzles = ["POS_X", "POS_Y", "POS_Z", "NEG_X", "NEG_Y", "NEG_Z"];
    let devices = [
        "AUTO", "GPU", "CPU", "METAL", "OPTIX", "CUDA", "HIP", "ONEAPI",
    ];
    let formats = ["auto", "exr32", "png16", "png8"];
    CommandSpec {
        name: "bake.cycles".into(),
        category: "bake".into(),
        summary: "Bakes one Cycles material map of a mesh object into a .png/.exr file and/or a named scene Image datablock.".into(),
        description: "The target object is evaluated and exported to the standalone ba-cycles-worker, which bakes the requested pass in the object's UV space. Give path, image_name, or both; path alone writes a file, image_name alone packs the result into a named scene Image, and both write the file and update the Image to match it. format auto uses exr32 for .exr paths and png16 for .png paths; png8 converts the worker's RGBA16 result to RGBA8. frame evaluates the scene at that frame for the bake and leaves the session frame unchanged.".into(),
        side_effects: "Writes or overwrites the output image file, creates or updates the named scene Image datablock when image_name is given, and marks the scene dirty when the image datablock changes.".into(),
        cost_hint: "Cycles ray tracing grows with resolution, samples, pass complexity and scene size; GPU devices wait for a GPU slot.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "object": {"type": "string", "minLength": 1, "description": "Mesh object to bake."},
                "path": {"type": "string", "minLength": 1, "description": "Output image path (.png or .exr); optional when image_name is given."},
                "image_name": {"type": "string", "minLength": 1, "description": "Create or update this scene Image datablock with the baked pixels."},
                "type": {"type": "string", "enum": passes, "default": "COMBINED", "description": "Bake pass."},
                "resolution": {"type": "integer", "minimum": 1, "maximum": 16384, "default": 1024, "description": "Square image size in pixels when width/height are omitted."},
                "width": {"type": "integer", "minimum": 1, "maximum": 16384, "description": "Image width in pixels; defaults to resolution."},
                "height": {"type": "integer", "minimum": 1, "maximum": 16384, "description": "Image height in pixels; defaults to resolution."},
                "samples": {"type": "integer", "minimum": 1, "maximum": 65536, "default": 16, "description": "Samples per texel."},
                "margin": {"type": "integer", "minimum": 0, "maximum": 16384, "default": 16, "description": "Margin in pixels around UV islands."},
                "margin_type": {"type": "string", "enum": margin_types, "default": "ADJACENT_FACES", "description": "How the margin is filled."},
                "device": {"type": "string", "enum": devices, "default": "AUTO", "description": "Cycles device for the worker."},
                "pass_filter": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string", "enum": pass_filters}}
                    ],
                    "description": "Comma-separated string or array of pass filters."
                },
                "pass_direct": {"type": "boolean", "description": "Include direct lighting in the pass filter."},
                "pass_indirect": {"type": "boolean", "description": "Include indirect lighting in the pass filter."},
                "pass_color": {"type": "boolean", "description": "Include surface color in the pass filter."},
                "material_slots": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Material slot indices to bake."},
                "normal_space": {"type": "string", "enum": normal_spaces, "default": "TANGENT", "description": "Normal map space for NORMAL bakes."},
                "normal_r": {"type": "string", "enum": normal_swizzles, "default": "POS_X", "description": "Swizzle axis for red."},
                "normal_g": {"type": "string", "enum": normal_swizzles, "default": "POS_Y", "description": "Swizzle axis for green."},
                "normal_b": {"type": "string", "enum": normal_swizzles, "default": "POS_Z", "description": "Swizzle axis for blue."},
                "normal_swizzle": {
                    "anyOf": [
                        {"type": "string"},
                        {
                            "type": "array",
                            "minItems": 3,
                            "maxItems": 3,
                            "items": {"type": "string", "enum": normal_swizzles}
                        }
                    ],
                    "description": "Three-axis normal swizzle, e.g. POS_X,NEG_Y,POS_Z or a three-item array."
                },
                "use_selected_to_active": {"type": "boolean", "description": "Bake from source_objects onto the target."},
                "source_objects": {"type": "array", "items": {"type": "string", "minLength": 1}, "description": "Source objects for selected-to-active baking."},
                "use_cage": {"type": "boolean", "description": "Cast rays through a cage mesh."},
                "cage_object": {"type": "string", "minLength": 1, "description": "Cage mesh object."},
                "cage_extrusion": {"type": "number", "minimum": 0.0, "description": "Cage extrusion distance."},
                "max_ray_distance": {"type": "number", "minimum": 0.0, "description": "Maximum ray distance for selected-to-active and cage rays."},
                "uv_map": {"type": "string", "minLength": 1, "description": "Target UV layer to bake into."},
                "uv_layer": {"type": "string", "minLength": 1, "description": "Alias of uv_map."},
                "uv": {
                    "type": "array",
                    "items": {
                        "type": "array", "minItems": 2, "maxItems": 2,
                        "items": {"type": "number", "minimum": -1e10, "maximum": 1e10}
                    },
                    "description": "One [u, v] pair per triangle corner for a mesh without UVs."
                },
                "unwrap": {"type": "boolean", "description": "Unwrap the mesh before baking when it has no UV map."},
                "format": {"type": "string", "enum": formats, "default": "auto", "description": "Output encoding: auto, exr32, png16 or png8."},
                "frame": {"type": "integer", "minimum": 0, "description": "Frame to evaluate for the bake; omitted uses the current frame."}
            },
            "required": ["object"],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Published image path when path was requested."},
                "image_name": {"type": "string", "minLength": 1, "description": "Scene Image datablock created or updated when image_name was requested."},
                "object": {"type": "string"},
                "type": {"type": "string", "enum": passes},
                "texels": {"type": "integer", "minimum": 1},
                "bytes": {"type": "integer", "minimum": 1},
                "width": {"type": "integer", "minimum": 1},
                "height": {"type": "integer", "minimum": 1},
                "resolution": {"type": "integer", "minimum": 1},
                "device": {"type": "string", "enum": devices},
                "samples": {"type": "integer", "minimum": 1},
                "margin": {"type": "integer", "minimum": 0},
                "uv": {"type": "string", "enum": ["mesh", "generated"]}
            },
            "required": [
                "object", "type", "texels", "bytes", "width", "height", "resolution",
                "device", "samples", "margin", "uv"
            ],
            "additionalProperties": false
        }),
        examples: vec![
            CommandExample {
                params: json!({"object": "Cube", "path": "cube_ao.png", "type": "AO"}),
                note: "Bake an ambient occlusion map to a PNG".into()
            },
            CommandExample {
                params: json!({"object": "Cube", "image_name": "Lightmap", "type": "COMBINED", "format": "exr32"}),
                note: "Bake into a named packed scene Image".into()
            },
            CommandExample {
                params: json!({"object": "Cube", "path": "cube_normal.png", "type": "NORMAL", "format": "png8", "normal_swizzle": "POS_X,NEG_Y,POS_Z"}),
                note: "Bake an 8-bit normal map with a channel swizzle".into()
            }
        ],
        mutating: true,
        scene_write: crate::schema::SceneWrite::When("image_name".into()),
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn snow_bake_spec() -> CommandSpec {
    let snow_maps = ["height", "normal", "delta", "stain", "soak"];
    let formats = ["exr32", "png16", "png8"];
    let normal_spaces = ["tangent", "world"];
    let vec3 = json!({
        "type": "array",
        "items": {"type": "number"},
        "minItems": 3,
        "maxItems": 3
    });
    CommandSpec {
        name: "bake.snow".into(),
        category: "bake".into(),
        summary: "Bakes porous-snow height, normal, delta, stain and soak maps from the session's solved snow overlay or cached snow frames.".into(),
        description: "With snow_index and no cache_dir, the session's Blood snow overlay is sampled at frame, optionally relative to initial_frame, and baked through the target object's UV layout when target is named. With cache_dir, frames saved under that directory are read instead. Width/height default from resolution (512), format defaults to exr32, normal_space to tangent and margin_px to 4. region_min and region_max bound a world-space projection when no target object is named.".into(),
        side_effects: "Writes one image file per requested map under output_dir/{map}.{ext}; does not modify the scene document.".into(),
        cost_hint: "CPU rasterization grows with map resolution, map count and the number of snow particles; cached solves are not re-run.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "output_dir": {"type": "string", "minLength": 1, "description": "Directory receiving the baked map files."},
                "cache_dir": {"type": "string", "minLength": 1, "description": "Directory of cached snow frames; omit to bake from the session's snow overlay."},
                "snow_index": {"type": "integer", "minimum": 0, "description": "Index of the session's snow source to bake."},
                "frame": {"type": "integer", "minimum": 0, "description": "Snow frame to bake."},
                "initial_frame": {"type": "integer", "minimum": 0, "default": 0, "description": "Reference frame for delta melt and movement maps."},
                "maps": {
                    "type": "array",
                    "items": {"type": "string", "enum": snow_maps},
                    "default": snow_maps,
                    "description": "Maps to bake; omitted bakes all five."
                },
                "format": {"type": "string", "enum": formats, "default": "exr32", "description": "Output encoding: exr32, png16 or png8. PNG height maps are normalized to the returned height_min..height_max; decode with height_min + sample / max_sample * (height_max - height_min), with texels outside coverage and margin written as 0. EXR height maps store metres directly."},
                "resolution": {"type": "integer", "minimum": 1, "default": 512, "description": "Square map size in pixels when width/height are omitted."},
                "width": {"type": "integer", "minimum": 1, "description": "Map width in pixels; defaults to resolution."},
                "height": {"type": "integer", "minimum": 1, "description": "Map height in pixels; defaults to resolution."},
                "normal_space": {"type": "string", "enum": normal_spaces, "default": "tangent", "description": "Normal map space."},
                "region_min": vec3.clone(),
                "region_max": vec3,
                "target": {"type": "string", "minLength": 1, "description": "Mesh object whose UV layout receives the maps."},
                "uv_map": {"type": "string", "minLength": 1, "description": "UV layer on target to project into."},
                "margin_px": {"type": "integer", "minimum": 0, "default": 4, "description": "Margin around covered UV islands in pixels."}
            },
            "required": ["output_dir", "frame"],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "paths": {"type": "array", "items": {"type": "string"}, "description": "Written map paths in request order."},
                "width": {"type": "integer", "minimum": 1},
                "height": {"type": "integer", "minimum": 1},
                "covered": {"type": "integer", "minimum": 0},
                "height_min": {"type": "number", "description": "Minimum covered snow height in metres. PNG height maps are normalized to the height_min..height_max range."},
                "height_max": {"type": "number", "description": "Maximum covered snow height in metres."},
                "delta_max_abs": {"type": "number"},
                "melt_max": {"type": "number"}
            },
            "required": ["paths", "width", "height", "covered", "height_min", "height_max", "delta_max_abs", "melt_max"],
            "additionalProperties": false
        }),
        examples: vec![
            CommandExample {
                params: json!({"output_dir": "snow_maps", "frame": 1, "snow_index": 0}),
                note: "Bake all snow maps from the session's solved snow overlay".into()
            },
            CommandExample {
                params: json!({"output_dir": "snow_maps", "cache_dir": "snow_frames", "frame": 1, "maps": ["height", "normal"], "format": "png16"}),
                note: "Bake height and normal maps from cached snow frames".into()
            }
        ],
        mutating: true,
        scene_write: crate::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn maps_spec() -> CommandSpec {
    CommandSpec {
        name: "bake.maps".into(),
        category: "bake".into(),
        summary: "Bakes UV-space game-asset maps from a low mesh, optional high mesh and optional cage on the GPU.".into(),
        description: "Low coordinates are in low object space; the high mesh and cage are transformed into it, with normals by inverse transpose. Low UVs use Blender V-up and high UVs are not needed. A cage must match the low corners. Writes one file per map in request order as directory/{map}.{ext}: normal and bent_normal are tangent-space XYZ remapped 0.5+0.5*value (directx flips green); object_normal is low-local; ao is scalar replicated; height is signed along the cage axis (EXR signed, PNG 0.5+0.5*h/max(cage_extrusion,max_ray_distance)); thickness is distance/ao_distance; curvature is 0.5 flat; material_id is little-endian RGB24; vertex_color is linear. Row 0 is top and margins are included. Returns the written paths and bake metrics.".into(),
        side_effects: "Writes or overwrites directory/{map}.{ext} for each requested map; pack:true adds packed Non-Color images to the scene. Partial writes are rolled back on failure.".into(),
        cost_hint: "GPU work grows with resolution, map count, AA, AO samples and triangle count.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "low": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Low-poly mesh object name in the current scene; its object space is the bake space."
                },
                "high": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional high-poly mesh object name, transformed into low object space (normals by inverse transpose). Omit to bake the low mesh against itself."
                },
                "cage": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Optional cage mesh object name; its corners must match the low mesh corners."
                },
                "directory": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Output directory; each map is written to directory/{map}.{ext}. In scripts, under root."
                },
                "pack": {
                    "type": "boolean",
                    "default": false,
                    "description": "Also load and pack each map as a Non-Color Blender image."
                },
                "resolution": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4096,
                    "default": 1024,
                    "description": "Square output resolution in pixels (1..4096)."
                },
                "maps": {
                    "type": "array",
                    "minItems": 1,
                    "uniqueItems": true,
                    "items": {"type": "string", "enum": ["normal", "object_normal", "ao", "bent_normal", "curvature", "thickness", "height", "material_id", "vertex_color"]},
                    "default": ["normal"],
                    "description": "One or more distinct maps in output order: normal, object_normal, ao, bent_normal, curvature, thickness, height, material_id, vertex_color."
                },
                "format": {
                    "type": "string",
                    "enum": ["png8", "png16", "exr32"],
                    "default": "png8",
                    "description": "Output format: png8 or png16 (.png) or exr32 (.exr)."
                },
                "directx": {
                    "type": "boolean",
                    "default": false,
                    "description": "Flip green for DirectX tangent-space normals; false uses OpenGL (+Y)."
                },
                "aa": {
                    "type": "integer",
                    "enum": [1, 2, 4],
                    "default": 1,
                    "description": "Rotated-grid samples per pixel: 1, 2 or 4."
                },
                "ao_samples": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 64,
                    "default": 16,
                    "description": "AO ray samples per texel (1..64)."
                },
                "ao_distance": {
                    "type": "number",
                    "exclusiveMinimum": 0.0,
                    "default": 1.0,
                    "description": "AO ray distance (> 0); thickness is normalized by it."
                },
                "cage_extrusion": {
                    "type": "number",
                    "minimum": 0.0,
                    "default": 0.1,
                    "description": "Cage extrusion distance in low object units (>= 0)."
                },
                "max_ray_distance": {
                    "type": "number",
                    "exclusiveMinimum": 0.0,
                    "default": 0.1,
                    "description": "Maximum ray distance behind the low surface (> 0); also a height PNG scale term."
                },
                "margin_px": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 64,
                    "default": 16,
                    "description": "Padding/dilation margin around covered UV islands in pixels (0..64)."
                }
            },
            "required": ["low", "directory"],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Written map file paths, one per map in request order."
                },
                "metrics": {
                    "type": "object",
                    "properties": {
                        "adapter": {"type": "string", "description": "GPU adapter used for the bake."},
                        "covered": {"type": "integer", "minimum": 0, "description": "Covered texels before padding."},
                        "build_ms": {"type": "number", "minimum": 0, "description": "CPU mesh preparation and BVH time in milliseconds."},
                        "gpu_ms": {"type": ["number", "null"], "minimum": 0, "description": "GPU bake time in milliseconds, when measured."},
                        "padding_ms": {"type": ["number", "null"], "minimum": 0, "description": "Margin padding time in milliseconds, when run."},
                        "readback_ms": {"type": "number", "minimum": 0, "description": "GPU readback time in milliseconds."}
                    },
                    "required": ["adapter", "covered", "build_ms", "gpu_ms", "padding_ms", "readback_ms"],
                    "additionalProperties": false
                }
            },
            "required": ["paths", "metrics"],
            "additionalProperties": false
        }),
        examples: vec![
            CommandExample {
                params: json!({"low": "HeroLow", "high": "HeroHigh", "directory": "maps", "maps": ["normal", "ao"]}),
                note: "Bake tangent normal and AO maps from a low/high pair".into()
            },
            CommandExample {
                params: json!({"low": "HeroLow", "directory": "maps"}),
                note: "Bake the default normal map on the low mesh alone".into()
            }
        ],
        mutating: true,
        scene_write: crate::schema::SceneWrite::When("pack".into()),
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

pub(crate) fn snow_spec() -> CommandSpec {
    let vec3 = json!({"type":"array","items":{"type":"number"},"minItems":3,"maxItems":3});
    let mut overrides = serde_json::Map::new();
    for key in [
        "density",
        "youngs",
        "poisson",
        "stiffening",
        "crush",
        "crush_hardening",
        "tensile",
        "cohesion",
        "strength_hardening",
        "friction_deg",
        "crack_opening",
        "crack_slip",
        "healing",
        "sinter_time",
        "residual",
        "displacement",
        "damping",
        "variation",
        "wetness",
    ] {
        let ty = if key == "sinter_time" {
            json!(["number", "null"])
        } else {
            json!("number")
        };
        overrides.insert(key.into(), json!({"type": ty}));
    }
    let solved = json!({
        "type": "object",
        "properties": {
            "count": {"type": "integer", "minimum": 0},
            "baked": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "object": {"type": "string"},
                    "objects": {"type": "array", "items": {"type": "string"}},
                    "kind": {"type": "string", "enum": ["SNOW"]},
                    "frame_start": {"type": "integer"},
                    "frame_end": {"type": "integer"},
                    "frame_count": {"type": "integer", "minimum": 0},
                    "elapsed_ms": {"type": "number", "minimum": 0}
                },
                "required": ["object", "objects", "kind", "frame_start", "frame_end", "frame_count", "elapsed_ms"],
                "additionalProperties": false
            }},
            "skipped": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "object": {"type": "string"},
                    "kind": {"type": "string", "enum": ["SNOW"]},
                    "reason": {"type": "string", "enum": ["already_baked"]}
                },
                "required": ["object", "kind", "reason"],
                "additionalProperties": false
            }},
            "errors": {"type": "array", "items": {"type": "string"}},
            "frame_start": {"type": "integer"},
            "frame_end": {"type": "integer"},
            "frame_step": {"type": "integer", "minimum": 1},
            "total_frames": {"type": "integer", "minimum": 0},
            "types": {"type": "array", "items": {"type": "string"}},
            "requested_objects": {"type": "array", "items": {"type": "string"}},
            "solver": {"type": "string", "enum": ["GPU"]},
            "output_dir": {"type": "string"},
            "particles": {"type": "integer", "minimum": 0},
            "active": {"type": "integer", "minimum": 0},
            "ms_per_frame": {"type": "number", "minimum": 0},
            "gpu_snow": {
                "type": "object",
                "properties": {
                    "output_dir": {"type": "string"},
                    "frame_count": {"type": "integer", "minimum": 0},
                    "particles": {"type": "integer", "minimum": 0},
                    "active": {"type": "integer", "minimum": 0},
                    "ms_per_frame": {"type": "number", "minimum": 0},
                    "max_substeps": {"type": "integer", "minimum": 0},
                    "escaped": {"type": "integer", "minimum": 0},
                    "max_speed": {"type": "number", "minimum": 0}
                },
                "required": ["output_dir", "frame_count", "particles", "active", "ms_per_frame", "max_substeps", "escaped", "max_speed"],
                "additionalProperties": false
            },
            "elapsed_ms": {"type": "number", "minimum": 0}
        },
        "required": ["count", "baked", "skipped", "errors", "frame_start", "frame_end", "frame_step", "total_frames", "types", "requested_objects", "solver", "output_dir", "particles", "active", "ms_per_frame", "gpu_snow", "elapsed_ms"],
        "additionalProperties": false
    });
    let loaded = json!({
        "type": "object",
        "properties": {
            "object": {"type": "string"},
            "frame": {"type": "integer", "minimum": 0},
            "vertices": {"type": "integer", "minimum": 0},
            "triangles": {"type": "integer", "minimum": 0},
            "attributes": {"type": "array", "items": {"type": "string"}},
            "bounds": {"type": ["array", "null"]},
            "material": {"type": "string"},
            "uploads": {"type": "integer", "minimum": 0},
            "decode_ms": {"type": "number", "minimum": 0},
            "upload_ms": {"type": "number", "minimum": 0},
            "elapsed_ms": {"type": "number", "minimum": 0}
        },
        "required": ["object", "frame", "vertices", "triangles", "attributes", "bounds", "material", "uploads", "decode_ms", "upload_ms", "elapsed_ms"],
        "additionalProperties": false
    });
    let imported = json!({
        "type": "object",
        "properties": {
            "collection": {"type": "string"},
            "uploads": {"type": "integer", "minimum": 0},
            "frame_start": {"type": "integer", "minimum": 0},
            "frame_end": {"type": "integer", "minimum": 0},
            "frames": {"type": "integer", "minimum": 0},
            "objects": {"type": "array", "items": {"type": "string"}},
            "material": {"type": "string"},
            "elapsed_ms": {"type": "number", "minimum": 0}
        },
        "required": ["collection", "uploads", "frame_start", "frame_end", "frames", "objects", "material", "elapsed_ms"],
        "additionalProperties": false
    });
    CommandSpec {
        name: "snow.solve".into(),
        category: "snow".into(),
        summary: "Solves GPU material-point snow cover and loose snow to .bsnow frames, and imports or loads those frames as snow meshes with a managed Cycles snow material.".into(),
        description: "receivers receive resting cover (depth_m plus cover options); solids are rigid keyed scene meshes; volumes are loose-snow scene meshes. material chooses powder, packed, slush or crust with optional material_overrides. cell and bounds default from the sampled objects. wind, fall and powder configure the air field. Frames are written as snow_<frame:06>.bsnow through ba_snow_gpu::cache::Writer and the result reports particles, active and ms_per_frame. action=import_sequence publishes base.<frame:04> meshes in collection base with visibility keys; action=load_sequence_frame puts one cached frame into object. Both carry the snow_state colour attribute (compaction, damage, wetness, exposure) and a managed random-walk subsurface snow material driven by its red channel.".into(),
        side_effects: "Writes .bsnow frames under output_dir, or creates/replaces snow mesh objects and their managed material in the scene.".into(),
        cost_hint: "GPU work grows with frame count, cell resolution, receiver area, cover depth and volume size.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["solve", "import_sequence", "load_sequence_frame"],
                    "default": "solve",
                    "description": "solve bakes frames; import_sequence creates keyed frame objects; load_sequence_frame fills one object."
                },
                "output_dir": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Directory holding the .bsnow frames. Required for every action."
                },
                "output_object": {
                    "type": "string",
                    "minLength": 1,
                    "default": "SnowGPU",
                    "description": "Action import_sequence: collection and object-name prefix."
                },
                "frame": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Action load_sequence_frame: cached frame number to load."
                },
                "object": {
                    "type": "string",
                    "minLength": 1,
                    "default": "SnowGPU",
                    "description": "Action load_sequence_frame: target mesh object name."
                },
                "receivers": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                    "default": [],
                    "description": "Scene mesh objects receiving resting snow cover."
                },
                "solids": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                    "default": [],
                    "description": "Rigid keyed scene mesh objects the snow collides with."
                },
                "volumes": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                    "default": [],
                    "description": "Scene mesh objects seeded as loose snow volumes."
                },
                "material": {
                    "type": "string",
                    "enum": ["powder", "packed", "slush", "crust"],
                    "default": "packed",
                    "description": "Snow material preset."
                },
                "material_overrides": {
                    "type": "object",
                    "properties": overrides,
                    "additionalProperties": false,
                    "description": "Partial SnowMaterial overrides applied after the preset; sinter_time null means never sinter."
                },
                "cell": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "default": 0.02,
                    "description": "Grid cell size in metres; particles sit at half this pitch."
                },
                "bounds": {
                    "type": "object",
                    "properties": {
                        "min": vec3,
                        "max": vec3
                    },
                    "required": ["min", "max"],
                    "additionalProperties": false,
                    "description": "World-space solver bounds; derived from the sampled objects when omitted."
                },
                "depth_m": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "default": 0.05,
                    "description": "Resting cover depth in metres."
                },
                "cover": {
                    "type": "object",
                    "properties": {
                        "max_slope_deg": {"type": "number"},
                        "edge_rounding_m": {"type": "number"},
                        "overhang_m": {"type": "number"},
                        "undulation": {"type": "number"},
                        "undulation_scale_m": {"type": "number"},
                        "grain": {"type": "number"},
                        "clearance_m": {"type": "number"},
                        "sky_exposure": {"type": "number"},
                        "wind": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "seed": {"type": "integer", "minimum": 0, "maximum": 4294967295u64}
                    },
                    "additionalProperties": false,
                    "description": "Cover sampler options; depth_m comes from the top-level parameter."
                },
                "wind": {
                    "type": ["object", "null"],
                    "properties": {
                        "velocity": vec3,
                        "gust": {"type": "number"},
                        "turbulence": {"type": "number"},
                        "eddy": {"type": "number"},
                        "cell": {"type": "number"},
                        "seed": {"type": "integer", "minimum": 0, "maximum": 4294967295u64}
                    },
                    "additionalProperties": false,
                    "description": "Wind config; null or omitted disables it."
                },
                "fall": {
                    "type": ["object", "null"],
                    "properties": {
                        "flakes": {"type": "integer", "minimum": 0, "maximum": 4294967295u64},
                        "size": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "mix": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "accumulation": {"type": "number", "minimum": 0},
                        "material": {"type": "integer", "minimum": 0, "maximum": 255},
                        "seed": {"type": "integer", "minimum": 0, "maximum": 4294967295u64}
                    },
                    "additionalProperties": false,
                    "description": "Snowfall config; null or omitted disables it."
                },
                "powder": {
                    "type": ["object", "null"],
                    "properties": {
                        "capacity": {"type": "integer", "minimum": 0, "maximum": 4294967295u64},
                        "threshold": {"type": "number", "minimum": 0},
                        "rate": {"type": "number", "minimum": 0},
                        "radius": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "seed": {"type": "integer", "minimum": 0, "maximum": 4294967295u64}
                    },
                    "additionalProperties": false,
                    "description": "Airborne powder config; null or omitted disables it."
                },
                "frame_start": {"type": "integer", "minimum": 0, "description": "First baked frame; defaults to scene.frame_start."},
                "frame_end": {"type": "integer", "minimum": 0, "description": "Last baked frame, inclusive; defaults to scene.frame_end."},
                "frames": {"type": "integer", "minimum": 1, "description": "Number of frames from frame_start; used when frame_end is absent."},
                "overwrite": {"type": "boolean", "default": true, "description": "Replace existing .bsnow frames; false skips a complete cache or refuses a partial one."}
            },
            "required": ["output_dir"],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "oneOf": [solved, loaded, imported]
        }),
        examples: vec![
            CommandExample {
                params: json!({
                    "action": "solve",
                    "receivers": ["Cube"],
                    "solids": [],
                    "volumes": [],
                    "material": "packed",
                    "cell": 0.02,
                    "depth_m": 0.05,
                    "frame_start": 1,
                    "frame_end": 24,
                    "output_dir": "snow_frames"
                }),
                note: "Cover a Cube with packed snow and write .bsnow frames".into()
            },
            CommandExample {
                params: json!({"action": "import_sequence", "output_dir": "snow_frames", "output_object": "SnowGPU"}),
                note: "Import cached frames as keyed snow meshes".into()
            },
            CommandExample {
                params: json!({"action": "load_sequence_frame", "output_dir": "snow_frames", "frame": 1, "object": "SnowGPU"}),
                note: "Load one cached frame into a mesh object".into()
            }
        ],
        mutating: true,
        scene_write: crate::schema::SceneWrite::Always,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn cloth_options() -> Value {
    json!({"type":"object","additionalProperties":false,
    "description":"Fixed topology. Use ba.cloth.solve({objects,frames,preset}) or ba cloth solve; see cloth.presets. Keyed or shared meshes are copied for playback; the source mesh is retained. Uses scene gravity, fps, Pin or vertex_group_mass and modifier values unless overridden. Bakes absolute keys, disables upstream modifiers and removes CLOTH for portable rendering. Save the result as a new file.",
    "properties":{
        "relax_pins":{"type":"boolean","description":"Allow prescribed anchors to yield to the strain limit and contact. Omit for automatic release when fully pinned edges exceed 105% rest length."},
        "method":{"type":"string","enum":["LAYERS","GARMENT"],"default":"LAYERS","description":"LAYERS solves the garments one after the other, each a collider of the next. GARMENT solves all of them together in the garment engine: woven cloth that hardly stretches, layers that push both ways in request order. It takes preset, substeps, wind and thickness only."},
        "preset":{"type":"string","enum":["cotton_twill","denim","wool_coat","silk","leather","jersey","linen","silk_charmeuse","chiffon","cotton_poplin","knit_jersey","heavy_fleece","wool_suiting","heavy_denim"],"description":"LAYERS: cotton_twill, denim, wool_coat, silk, leather, jersey, linen. GARMENT: silk_charmeuse, chiffon, cotton_poplin (default), knit_jersey, heavy_fleece, linen, wool_suiting, heavy_denim, leather."},
        "substeps":{"type":"integer","minimum":1,"description":"8 to 20 with LAYERS. GARMENT picks them from speed and mesh when left out."},
        "iterations":{"type":"integer","minimum":1,"maximum":2},
        "wind":{"type":"array","items":{"type":"number"},"minItems":3,"maxItems":3},
        "thickness":{"type":"number","description":"Total external contact gap in metres."},
        "self_distance":{"type":"number","description":"Particle spacing in metres; zero disables self contact."},
        "budget_mb":{"type":"integer","description":"Combined GPU buffer budget in MiB."}
    }})
}

fn softbody_options() -> Value {
    json!({"type":"object","additionalProperties":false,
    "description":"Use ba.softbody.solve({objects,frames,preset}) or ba softbody solve; see softbody.presets. Solver AUTO (default) uses GPU when supported, otherwise BLENDER; GPU or BLENDER forces that backend. Bakes soft-body motion to absolute keys, disables upstream modifiers and removes SOFT_BODY for portable rendering. Save the result as a new file.",
    "properties":{
        "preset":{"type":"string","enum":["flesh","muscle","cushion_foam","silicone_rubber","jelly","firm_rubber"]},
        "density":{"type":"number","description":"Material density in kg/m³."},
        "youngs_modulus":{"type":"number","description":"Young's modulus in Pa."},
        "poisson_ratio":{"type":"number","description":"Poisson ratio."},
        "damping":{"type":"number","description":"Velocity damping."},
        "friction":{"type":"number","description":"Surface friction coefficient."},
        "goal_stiffness":{"type":"number","minimum":0,"maximum":1,"description":"Goal stiffness from 0 to 1."},
        "resolution":{"type":"integer","minimum":1,"maximum":40},
        "thickness":{"type":"number","description":"Total external contact gap in metres."},
        "substeps":{"type":"integer","minimum":8,"maximum":20},
        "iterations":{"type":"integer","minimum":1,"maximum":8},
        "budget_mb":{"type":"integer","description":"Combined GPU buffer budget in MiB."}
    }})
}

pub fn softbody_functions() -> Vec<CommandSpec> {
    let mut solve = specs().remove(0);
    solve.name = "softbody.solve".into();
    solve.category = "softbody".into();
    solve.summary="Bake soft bodies such as flesh, muscle, foam and rubber in layer order. ba softbody solve --objects '[\"Blob\"]' or ba.softbody.solve({objects:['Blob'],preset:'flesh'}).".into();
    solve.description = softbody_options()["description"].as_str().unwrap().into();
    let mut schema = softbody_options();
    schema["properties"]["solver"] = json!({"type":"string","enum":["AUTO","GPU","BLENDER"],"default":"AUTO","description":"Soft-body backend. AUTO (default) uses GPU when supported, otherwise BLENDER; GPU or BLENDER forces that backend."});
    schema["properties"]["frames"] = json!({"type":"integer","minimum":1,"maximum":10000,"description":"Number of frames from frame_start, or the start of the scene. Use instead of frame_end."});
    for key in ["frame_start", "frame_end", "objects", "overwrite"] {
        schema["properties"][key] = solve.params_schema["properties"][key].clone();
    }
    solve.params_schema = schema;
    solve.side_effects =
        "Adds shape keys, disables upstream modifiers and removes SOFT_BODY.".into();
    solve.examples = vec![CommandExample {
        params: json!({"objects":["Blob"],"preset":"flesh"}),
        note: "Soft body preset".into(),
    }];
    let presets = CommandSpec {
        name: "softbody.presets".into(),
        category: "softbody".into(),
        summary: "List physical soft-body presets without opening a GPU.".into(),
        description: "ba softbody presets or ba.softbody.presets()".into(),
        side_effects: "None.".into(),
        cost_hint: "Constant.".into(),
        params_schema: json!({"type":"object","properties":{},"additionalProperties":false}),
        result_schema: json!({"type":"array","items":{"type":"object"}}),
        examples: vec![],
        mutating: false,
        scene_write: crate::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    };
    vec![solve, presets]
}

pub fn cloth_functions() -> Vec<CommandSpec> {
    let mut solve = specs().remove(0);
    solve.name = "cloth.solve".into();
    solve.category = "cloth".into();
    solve.summary="Bake garments, capes, mesh necklaces and curtains on GPU in layer order. ba cloth solve --objects '[\"Coat\"]' or ba.cloth.solve({objects:['Coat'],preset:'wool_coat'}).".into();
    solve.description = cloth_options()["description"].as_str().unwrap().into();
    let mut schema = cloth_options();
    schema["properties"]["frames"] = json!({"type":"integer","minimum":1,"maximum":10000,"description":"Number of frames from frame_start, or the start of the scene. Use instead of frame_end."});
    for key in ["frame_start", "frame_end", "objects", "overwrite"] {
        schema["properties"][key] = solve.params_schema["properties"][key].clone();
    }
    solve.params_schema = schema;
    solve.side_effects = "Adds shape keys, disables upstream modifiers and removes CLOTH.".into();
    solve.examples = vec![CommandExample {
        params: json!({"objects":["Shirt","Coat"],"preset":"wool_coat"}),
        note: "Inner garment first".into(),
    }];
    let presets = CommandSpec {
        name: "cloth.presets".into(),
        category: "cloth".into(),
        summary: "List physical cloth presets without opening a GPU.".into(),
        description: "ba cloth presets or ba.cloth.presets()".into(),
        side_effects: "None.".into(),
        cost_hint: "Constant.".into(),
        params_schema: json!({"type":"object","properties":{},"additionalProperties":false}),
        result_schema: json!({"type":"array","items":{"type":"object"}}),
        examples: vec![],
        mutating: false,
        scene_write: crate::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    };
    vec![solve, presets]
}
