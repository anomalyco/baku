//! Asset specs: a library .blend's contents (asset.library), its data-blocks appended or
//! linked (asset.load), its asset catalogs (asset.catalog) and exchange-format export
//! (asset.export). A .blend file itself is written by session.save.
//!
//! Handler contract (RS-12): resolution of AUTO from the file extension happens in Rust;
//! format support errors name the extension and the supported formats.

use crate::schema::{CommandExample, CommandPlane, CommandSpec};
use serde_json::{Value, json};

const EXPORT_FORMATS: &[&str] = &["AUTO", "GLTF", "USD", "ALEMBIC", "OBJ", "STL", "FBX"];

fn format_description() -> Value {
    json!({
        "type": "string",
        "enum": EXPORT_FORMATS,
        "default": "AUTO",
        "description": "Exchange format. AUTO picks from the file extension: GLTF .glb (binary) or .gltf (text + .bin); USD .usd/.usda/.usdc/.usdz; ALEMBIC .abc; OBJ .obj; STL .stl; FBX .fbx."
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
            name:"asset.import".into(),
            category:"asset".into(),
            summary:"Imports a glTF 2.0 scene (.glb or .gltf) into the current scene.".into(),
            description:"Creates editable objects with meshes, materials, textures, cameras, lights and animation. For .blend libraries use asset.load with datablocks.".into(),
            side_effects:"Reads the asset and its local resources, adds data-blocks and selects imported objects.".into(),
            cost_hint:"Grows with geometry, textures and keyframes.".into(),
            params_schema:json!({"type":"object","properties":{
                "path":{"type":"string","minLength":1,"description":"Absolute or session-relative file path to a .glb or .gltf."},
                "import_point_as_pointcloud":{"type":"boolean","default":false,"description":"Import points as Blender point clouds instead of mesh vertices."},
                "import_merge_material_slots":{"type":"boolean","default":true,"description":"Reuse slots for primitives sharing the same material."}
            },"required":["path"],"additionalProperties":false}),
            result_schema:loaded(),
            examples:vec![CommandExample{params:json!({"path":"/assets/hero.glb"}),note:"Import an editable model into the scene.".into()}],
            mutating:true,scene_write:crate::schema::SceneWrite::Always,returns_image:false,plane:CommandPlane::Scene,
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
            description: "Exporter animation default when export_animations is omitted: on for GLTF, FBX, ALEMBIC; off for USD, OBJ. OBJ writes one file per frame.\nExporter warnings (unsupported nodes, missing images) are surfaced, not dropped.\nasset.import reads glTF and GLB. asset.load also reads .blend data-blocks.".into(),
            side_effects: "Writes or overwrites the destination file plus sidecars (.bin, textures directory, .mtl).".into(),
            cost_hint: "Grows with geometry, animation length and format.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Destination file path; parent directories must exist."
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
                        "description": "Object names to export. The previous selection is preserved. Omit to export every renderable object in the scene."
                    },
                    "selected_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "Export the current object selection; not usable together with objects."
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
                    "frame_start": {"type": "integer", "description": "First frame of the exported animation; implies export_animations. Defaults to the scene range. Rejected for STL."},
                    "frame_end": {"type": "integer", "description": "Last frame of the exported animation; implies export_animations. Defaults to the scene range. Rejected for STL."}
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
                    "elapsed_ms": {"type": "number"}
                },
                "required": ["path", "format", "bytes", "objects", "elapsed_ms"],
                "additionalProperties": false
            }),
            examples: vec![
                CommandExample {
                    params: json!({"path": "/tmp/export/hero.glb", "format": "GLTF", "objects": ["Hero"], "export_animations": true}),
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
