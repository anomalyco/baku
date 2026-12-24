//! Asset specs: a library .blend's contents (asset.library), its data-blocks appended or
//! linked (asset.load), its asset catalogs (asset.catalog) and exchange-format export
//! (asset.export). A .blend file itself is written by session.save.
//!
//! Handler contract (RS-12): resolution of AUTO from the file extension happens in Rust;
//! format support errors name the extension and the supported formats.

use crate::schema::{CommandExample, CommandPlane, CommandSpec};
use serde_json::{Value, json};

const EXPORT_FORMATS: &[&str] = &["GLB", "GLTF", "USD", "ALEMBIC", "OBJ", "STL", "FBX"];

fn format_description() -> Value {
    json!({
        "type": "string",
        "enum": EXPORT_FORMATS,
        "description": "Exchange format; omit it and the path's extension sets it: GLB .glb (binary glTF), GLTF .gltf (separate .gltf + .bin), USD .usd/.usda/.usdc/.usdz, ALEMBIC .abc, OBJ .obj, STL .stl, FBX .fbx. A format the extension does not match is rejected."
    })
}

/// One data-block marked as an asset, as the library stores it.
fn asset_entry() -> Value {
    json!({
        "type": "object",
        "properties": {
            "type": {"type": "string", "description": "bpy.data collection the data-block lives in."},
            "name": {"type": "string"},
            "description": {"type": "string"},
            "author": {"type": "string"},
            "license": {"type": "string"},
            "catalog_id": {"type": "string", "description": "Catalog UUID; all zeros when the asset has no catalog."},
            "catalog": {"type": "string", "description": "Catalog path from the library's blender_assets.cats.txt; the simple name the .blend stored when that file does not list the id; empty when unassigned."},
            "tags": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["type", "name", "description", "author", "license", "catalog_id", "catalog", "tags"],
        "additionalProperties": false
    })
}

/// A data-block by its bpy.data collection and name.
fn datablock_ref() -> Value {
    json!({
        "type": "object",
        "properties": {"type": {"type": "string"}, "name": {"type": "string"}},
        "required": ["type", "name"],
        "additionalProperties": false
    })
}

/// A catalog of a library's blender_assets.cats.txt.
fn catalog_entry() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "UUID an asset's asset_data.catalog_id holds."},
            "path": {"type": "string", "description": "Catalog path, e.g. 'character/hero'."},
            "simple_name": {"type": "string"}
        },
        "required": ["id", "path", "simple_name"],
        "additionalProperties": false
    })
}

fn loaded() -> Value {
    json!({
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute path read."},
            "link": {"type": "boolean"},
            "override": {"type": "boolean"},
            "datablocks": {
                "type": "object",
                "additionalProperties": {"type": "array", "items": {"type": "string"}},
                "description": "Final names per bpy.data collection (Blender suffixes a name already in use), or the overrides' names with override."
            },
            "loaded_count": {"type": "integer", "minimum": 0},
            "shadowed": {
                "type": "array",
                "items": datablock_ref(),
                "description": "Loaded data-blocks whose name another data-block of that type also uses, so a lookup by name may find the other one."
            },
            "not_in_scene": {
                "type": "array",
                "items": datablock_ref(),
                "description": "Loaded collections and objects that no scene references, so they are in the file but would not render; link them into a collection. Absent when everything loaded is in a scene."
            },
            "libraries": {"type": "array", "items": {"type": "string"}, "description": "Absolute paths of the libraries this session links data from."},
            "warnings": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Non-fatal import warnings (e.g. unreachable nodes, optional BasisU fallback)."
            },
            "elapsed_ms": {"type": "number"}
        },
        "required": ["path", "link", "override", "datablocks", "loaded_count", "shadowed", "libraries", "elapsed_ms"],
        "additionalProperties": false
    })
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            name: "asset.library".into(),
            category: "asset".into(),
            summary: "Lists a library .blend's data-blocks, assets and catalogs without opening it. → asset.load: bring them in.".into(),
            description: "Reads the file's index only; the session's data is untouched.\ndatablocks holds the names per bpy.data collection ('objects', 'collections', 'materials', 'actions', ...); types limits it to the collections named.\nassets lists the data-blocks marked as assets with description, author, license, tags and catalog; assets_only drops everything else.\ncatalogs lists what the library's blender_assets.cats.txt defines.\nIn a script: D.libraries.load(path) returns the same listing, and D.libraries.load(path, {assets_only: true}) the same one filtered to assets.".into(),
            side_effects: "None.".into(),
            cost_hint: "One file-index read, independent of scene size.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Absolute or session-relative path of a .blend library."
                    },
                    "assets_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "List only data-blocks marked as assets."
                    },
                    "types": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "description": "bpy.data collection names to list ('objects', 'collections', ...); omit for every linkable type."
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path read."},
                    "version": {"type": "array", "items": {"type": "integer"}, "description": "Blender version that wrote the file: major, minor, subversion."},
                    "datablocks": {
                        "type": "object",
                        "additionalProperties": {"type": "array", "items": {"type": "string"}},
                        "description": "Names per bpy.data collection; empty types are left out."
                    },
                    "assets": {"type": "array", "items": asset_entry()},
                    "catalogs": {"type": "array", "items": catalog_entry()},
                    "datablock_count": {"type": "integer", "minimum": 0},
                    "asset_count": {"type": "integer", "minimum": 0},
                    "elapsed_ms": {"type": "number"}
                },
                "required": ["path", "version", "datablocks", "assets", "catalogs", "datablock_count", "asset_count", "elapsed_ms"],
                "additionalProperties": false
            }),
            examples: vec![
                CommandExample {
                    params: json!({"path": "/assets/characters.blend"}),
                    note: "Everything the library contains".into()
                },
                CommandExample {
                    params: json!({"path": "/assets/characters.blend", "assets_only": true, "types": ["collections"]}),
                    note: "Only the collections marked as assets".into()
                }
            ],
            mutating: false,
            scene_write: crate::schema::SceneWrite::Never,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
        CommandSpec {
            name: "asset.load".into(),
            category: "asset".into(),
            summary: "Loads a glTF scene or appends or links named data-blocks from a .blend. → asset.library: what it offers.".into(),
            description: "For .glb and .gltf, pass only path to import into the current scene. For a .blend, datablocks names what to load per bpy.data collection: {\"collections\": [\"Hero\"], \"materials\": [\"Skin\"]}.\nDependencies come along once, so a rigged character keeps its armature, meshes, actions, drivers, constraints, modifiers, materials and custom properties.\nFor .blend libraries, nothing is instantiated: loaded data is file-level, so link it into a scene collection to see or render it (C.scene.collection.children.link / .objects.link), as bpy.data.libraries.load does, and what no scene references comes back in not_in_scene.\nA name the library has not got raises NotFound and loads nothing.\nLinked data is read-only; override: true (link only) creates a fully editable library override of each named data-block's hierarchy, puts it in the scene collection and returns the overrides instead.\nIn a script: D.libraries.load(path, {collections: ['Hero'], link: true, override: true}).".into(),
            side_effects: "Adds the data-blocks and their dependencies; link adds a Library entry; override adds local override data-blocks to the scene collection. Marks the scene dirty. An override Blender refuses for a data-block type leaves the linked data loaded and names it in the error.".into(),
            cost_hint: "Grows with the data-blocks loaded and their dependencies; one file read.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Absolute or session-relative path of a .blend library or glTF scene."
                    },
                    "datablocks": {
                        "title": "{collection: [names]}, as asset.library lists them",
                        "type": "object",
                        "minProperties": 1,
                        "additionalProperties": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "minItems": 1
                        },
                        "description": "Names to load per bpy.data collection, as asset.library reports them: {\"objects\": [\"Hero\"], \"collections\": [\"Set\"]}."
                    },
                    "link": {
                        "type": "boolean",
                        "default": false,
                        "description": "Link as a live reference to the library instead of appending an editable copy."
                    },
                    "override": {
                        "type": "boolean",
                        "default": false,
                        "description": "With link: also create a fully editable library override of each named data-block's hierarchy and return the overrides."
                    },
                    "relative": {
                        "type": "boolean",
                        "default": false,
                        "description": "Store the library path relative to this .blend."
                    },
                    "assets_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "Load only data-blocks marked as assets; a name that is not an asset is then not found."
                    },
                    "reuse_local": {
                        "type": "boolean",
                        "default": false,
                        "description": "Append: reuse an unmodified data-block appended from the same library before instead of appending a second copy."
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            result_schema:loaded(),
            examples: vec![
                CommandExample {
                    params: json!({"path": "/assets/characters.blend", "datablocks": {"collections": ["Hero"]}}),
                    note: "Append a rigged character with its rig, actions and materials".into()
                },
                CommandExample {
                    params: json!({"path": "/assets/characters.blend", "datablocks": {"collections": ["Hero"]}, "link": true, "override": true}),
                    note: "Link the same character and make it posable".into()
                },
                CommandExample {
                    params: json!({"path": "/assets/looks.blend", "datablocks": {"materials": ["Skin"], "objects": ["KeyLight"]}}),
                    note: "Append a material and a light preset by name".into()
                }
            ],
            mutating: true,
            scene_write: crate::schema::SceneWrite::Always,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
        CommandSpec {
            name: "asset.import".into(),
            category: "asset".into(),
            summary: "Imports a glTF 2.0 scene (.glb or .gltf) into the current scene. → asset.library: what a .blend holds.".into(),
            description: "Creates editable objects with their meshes, materials, textures, cameras, lights and animation, and selects the objects it created. Non-fatal problems (a node the reader cannot build, a texture it must decode) come back in warnings; they do not fail the import.
For .blend libraries use asset.load with datablocks; for operator metadata see schema.describe.
Like asset.export this may be submitted as a background job: background: true returns {job_id} at once and job.wait blocks for the result.".into(),
            side_effects: "Reads the asset and its local resources (buffers, images) and adds data-blocks; marks the scene dirty and selects the imported objects.".into(),
            cost_hint: "Grows with geometry, textures, image decoding and keyframes.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Absolute or session-relative file path to a .glb or .gltf."
                    },
                    "import_point_as_pointcloud": {
                        "type": "boolean",
                        "default": false,
                        "description": "Import mesh primitives with only POINTS as Blender point clouds instead of mesh vertices."
                    },
                    "import_merge_material_slots": {
                        "type": "boolean",
                        "default": true,
                        "description": "Reuse one material slot for primitives that share a material. Slots are not merged when the file carries KHR_materials_variants: each variant needs its own slot, so a merged slot would lose the per-primitive material mapping."
                    },
                    "import_pack_images": {
                        "type": "boolean",
                        "default": true,
                        "description": "Pack the images the file references into the .blend, so it opens without the source texture files. false leaves them as external files, which a later save or export must still find."
                    },
                    "merge_vertices": {
                        "type": "boolean",
                        "default": false,
                        "description": "Merge vertices that share a position (glTF's per-vertex indexing) into one vertex, which rewrites the mesh topology: off, a mesh keeps glTF's split vertices and its imported normals/UVs exactly."
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            result_schema: loaded(),
            examples: vec![
                CommandExample {
                    params: json!({"path": "/assets/hero.glb"}),
                    note: "Import an editable model into the scene".into()
                },
                CommandExample {
                    params: json!({"path": "/assets/set.glb", "import_point_as_pointcloud": true, "background": true}),
                    note: "Import a large set as a background job and wait for it".into()
                }
            ],
            mutating: true,
            scene_write: crate::schema::SceneWrite::Always,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
        CommandSpec {
            name: "asset.catalog".into(),
            category: "asset".into(),
            summary: "Reads and creates a library's asset catalogs (blender_assets.cats.txt). → asset.library: list them.".into(),
            description: "Catalogs are the folder tree an asset browser shows. They live in a blender_assets.cats.txt file beside the library, not in the .blend, and Blender's own operator (asset.catalog_new) needs an asset browser, so ba owns that file.\ncreate adds a catalog for each path it has not got yet ('character/hero', nested paths included) with a fresh UUID; a path already in the file keeps its UUID, so the same path twice is one catalog.\nLines already in the file are never rewritten, only appended to; the VERSION header is written when the file is created.\npath is the library .blend (saved or not) or the directory holding the file.\nIn a script, use D.libraries.catalog(datablock, 'character/hero') instead: it does this and sets the data-block's catalog_id in one call.".into(),
            side_effects: "With create, appends to blender_assets.cats.txt beside the library. Scene data is untouched.".into(),
            cost_hint: "One small text file read, and one write with create.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "The library .blend, or the directory holding blender_assets.cats.txt."
                    },
                    "create": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "description": "Catalog paths to add if missing, '/'-separated ('character/hero')."
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "file": {"type": "string", "description": "Absolute path of the catalog definition file."},
                    "exists": {"type": "boolean", "description": "Whether the file existed before this call."},
                    "catalogs": {"type": "array", "items": catalog_entry()},
                    "created": {"type": "array", "items": {"type": "string"}, "description": "Catalog paths this call added."}
                },
                "required": ["file", "exists", "catalogs", "created"],
                "additionalProperties": false
            }),
            examples: vec![
                CommandExample {
                    params: json!({"path": "/assets/characters.blend"}),
                    note: "The catalogs this library defines".into()
                },
                CommandExample {
                    params: json!({"path": "/assets/characters.blend", "create": ["character/hero"]}),
                    note: "Add a catalog and get its UUID".into()
                }
            ],
            mutating: false,
            scene_write: crate::schema::SceneWrite::Never,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
        CommandSpec {
            name: "asset.export".into(),
            category: "asset".into(),
            summary: "Exports objects to glTF/GLB, USD, Alembic, OBJ, STL or FBX for another tool. → session.save: a .blend.".into(),
            description: "The path's extension sets the format; an explicit format must match it.\nExporter animation default when export_animations is omitted: on for GLB, GLTF, FBX, ALEMBIC; off for USD, OBJ. OBJ writes one file per frame.\nExporter warnings (unsupported nodes, missing images) are surfaced, not dropped.\nasset.import reads glTF and GLB. asset.load also reads .blend data-blocks.\nLike asset.import this may be submitted as a background job: background: true returns {job_id} at once and job.wait blocks for the result.".into(),
            side_effects: "Writes or overwrites the destination file plus sidecars (.bin, textures directory, .mtl). glTF is written in a hidden .ba-export-<stem>-<hex> directory beside it and moved into place; a crash while a multi-file .gltf moves in can leave that directory, whose .ba-previous holds the replaced files under their names to move back.".into(),
            cost_hint: "Grows with geometry, animation length and format.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Destination file path; missing parent directories are created. Its extension sets the format: .glb, .gltf, .usd, .usda, .usdc, .usdz, .abc, .obj, .stl or .fbx."
                    },
                    "format": format_description(),
                    "gltf_compression": {
                        "type": "string",
                        "enum": ["none", "meshopt", "draco"],
                        "default": "none",
                        "description": "Mesh compression for .glb and .gltf: EXT_meshopt_compression or KHR_draco_mesh_compression. The reader must support the chosen extension."
                    },
                    "objects": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "description": "Object names to export. The previous selection is preserved; a name the scene has not got is refused before anything is written. Omit (with selected_only off) to export every object in the scene except the bone custom shapes an armature uses for display; hidden-in-render objects are included unless the exporter's own use_renderable option is on."
                    },
                    "selected_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "Export the objects selected in the view layer (including hidden-in-render ones); not usable together with objects."
                    },
                    "apply_modifiers": {
                        "type": "boolean",
                        "default": true,
                        "description": "Write modifier results instead of the base meshes, for GLTF, FBX, OBJ and STL. Set false to keep glTF and FBX shape keys; USD and Alembic always write them and reject false."
                    },
                    "export_animations": {
                        "type": "boolean",
                        "description": "Include animation; omitted uses the exporter default. Rejected for STL."
                    },
                    "export_animation_mode": {
                        "type": "string",
                        "enum": ["ACTIONS", "NLA_TRACKS", "ACTIVE_ACTIONS", "SCENE"],
                        "default": "ACTIONS",
                        "description": "glTF animation export mode, defaulting to ACTIONS as in Blender 5.3 io_scene_gltf2: ACTIONS exports every compatible action as its own animation; ACTIVE_ACTIONS exports only actions bound to exported objects, armatures and shape keys; NLA_TRACKS exports one animation per non-muted NLA track; SCENE bakes the active animation over the frame range as one combined animation."
                    },
                    "export_vertex_color": {
                        "type": "string",
                        "enum": ["MATERIAL", "ACTIVE", "NAME", "NONE"],
                        "default": "MATERIAL",
                        "description": "glTF vertex color export: MATERIAL exports the attribute materials use, ACTIVE the active/default attribute, NAME the attribute named by export_vertex_color_name, NONE no color attributes."
                    },
                    "export_all_vertex_colors": {
                        "type": "boolean",
                        "default": true,
                        "description": "glTF only: export all color attributes ordered COLOR_0, COLOR_1, ... instead of only the selected one."
                    },
                    "export_vertex_color_name": {
                        "type": "string",
                        "minLength": 1,
                        "description": "glTF only: color attribute to export as COLOR_0 when export_vertex_color is NAME."
                    },
                    "frame_start": {"type": "integer", "description": "First frame of the exported animation; implies export_animations. Defaults to the scene range. Rejected for STL."},
                    "frame_end": {"type": "integer", "description": "Last frame of the exported animation; implies export_animations. Defaults to the scene range. Rejected for STL."},
                    "max_texture_edge": {"type": "integer", "minimum": 1, "maximum": 16384, "description": "glTF only: textures longer than this are scaled down to it, aspect kept (colour in linear light with its alpha, normal maps renormalised; a lossy WebP is re-encoded losslessly and may grow); the scene's images are untouched."},
                    "budget": {
                        "type": "object",
                        "properties": {
                            "triangles": {"type": "integer"}, "primitives": {"type": "integer"}, "materials": {"type": "integer"}, "textures": {"type": "integer"},
                            "max_texture_edge": {"type": "integer"}, "texture_bytes": {"type": "integer"}, "total_bytes": {"type": "integer"}
                        },
                        "additionalProperties": false,
                        "description": "glTF only: the most the export may have, as the result's gltf fields. Over any limit it is refused with details.violations (limit, max, actual, top contributors) and nothing is written."
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "format": {"type": "string"},
                    "bytes": {"type": "integer"},
                    "warnings": {"type": "array", "items": {"type": "string"}},
                    "objects": {"type": "array", "items": {"type": "string"}, "description": "Objects written to the file."},
                    "apply_modifiers": {"type": "boolean"},
                    "gltf": {
                        "type": "object",
                        "description": ".glb/.gltf only: what the written file makes a renderer draw and hold, measured from it.",
                        "properties": {
                            "triangles": {"type": "integer", "description": "Triangles drawn: triangle, strip and fan primitives per mesh instance in the default scene; lines and points excluded."},
                            "unique_triangles": {"type": "integer", "description": "The same, counted once per mesh."},
                            "primitives": {"type": "integer", "description": "Primitives drawn per mesh instance: a draw-call proxy."},
                            "materials": {"type": "integer"},
                            "textures": {"type": "integer", "description": "Distinct images materials sample (an extension's image, e.g. KTX2, over its fallback)."},
                            "max_texture_edge": {"type": "integer", "description": "Longest side of those images, in pixels."},
                            "texture_bytes": {"type": "integer", "description": "Estimated resident GPU bytes of those images: PNG, JPEG and WebP as RGBA8 (4 bytes a texel) with full mip chains; KTX2 by its format and level count (Basis as BC7/ASTC 4x4, an unrecognised format as RGBA8)."},
                            "extensions_required": {"type": "array", "items": {"type": "string"}},
                            "total_bytes": {"type": "integer", "description": "What a loader fetches: the .glb, or the .gltf with every buffer and image file it references (a missing one fails the export)."}
                        },
                        "required": ["triangles", "unique_triangles", "primitives", "materials", "textures", "max_texture_edge", "texture_bytes", "extensions_required", "total_bytes"],
                        "additionalProperties": false
                    },
                    "elapsed_ms": {"type": "number"}
                },
                "required": ["path", "format", "bytes", "objects", "elapsed_ms"],
                "additionalProperties": false
            }),
            examples: vec![
                CommandExample {
                    params: json!({"path": "/tmp/export/hero.glb", "format": "GLB", "objects": ["Hero"], "export_animations": true}),
                    note: "Export one animated character as binary glTF".into()
                },
                CommandExample {
                    params: json!({"path": "/tmp/export/walk.abc", "selected_only": true, "frame_start": 1, "frame_end": 24}),
                    note: "Export the selection's first 24 frames as Alembic".into()
                },
                CommandExample {
                    params: json!({"path": "/tmp/export/set.usdc", "objects": ["Floor", "Wall"]}),
                    note: "Export two objects as USD".into()
                }
            ],
            mutating: false,
            scene_write: crate::schema::SceneWrite::Never,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
    ]
}

pub fn glb() -> CommandSpec {
    let vec3 = json!({"type":"array","items":{"type":"number"},"minItems":3,"maxItems":3});
    CommandSpec {
        name: "export.glb".into(),
        category: "export".into(),
        summary: "Atomically export a native GLB and measure its triangle meshes.".into(),
        description: "Current frame, Y-up. Counts triangle mesh nodes, emitted POSITION vertices (including seam splits), zero-area triangles and geometric edges with incidence other than two (including boundaries, welded by exact deformed position per node). Bounds use world transforms in the exported scene. MCP: ba_exec with command and params.".into(),
        side_effects: "Publishes one .glb after successful QA. Participates in script rollback and snapshot restore.".into(),
        cost_hint: "Linear in exported geometry and embedded assets.".into(),
        params_schema: json!({"type":"object","properties":{
            "path":{"type":"string","minLength":1,"description":"Destination .glb file path."},
            "objects":{"type":"array","minItems":1,"items":{"type":"string","minLength":1},"description":"Exact names; omit for the whole scene."},
            "selected_only":{"type":"boolean","default":false},
            "apply_modifiers":{"type":"boolean","default":true}
        },"required":["path"],"additionalProperties":false}),
        result_schema: json!({"type":"object","properties":{
            "path":{"type":"string"},"bytes":{"type":"integer"},"objects":{"type":"integer"},
            "vertices":{"type":"integer"},"triangles":{"type":"integer"},
            "degenerate_tris":{"type":"integer"},"non_manifold_edges":{"type":"integer"},
            "warnings":{"type":"array","items":{"type":"string"}},
            "bounds_yup":{"type":"object","properties":{"min":vec3,"max":vec3,"size":vec3},"required":["min","max","size"]}
        },"required":["path","bytes","objects","vertices","triangles","bounds_yup","degenerate_tris","non_manifold_edges"],"additionalProperties":false}),
        examples: vec![CommandExample{params:json!({"path":"hero.glb","objects":["Hero"]}),note:"Export a single mesh and inspect its topology.".into()}],
        mutating: false,
        scene_write: crate::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene
    }
}
