//! Live Blender API oracle specs: RNA structs, operators and node types.
//!
//! Handler contract (RS-13): the index is built once per daemon in Rust and cached; a
//! cached call must not rebuild it (index_build_ms = 0, index_cached = true). Matches are
//! ranked exact id > id prefix > name prefix > substring > description.

use crate::schema::{CommandExample, CommandPlane, CommandSpec};
use serde_json::{Value, json};

/// Kinds returned by the oracle. "struct" covers plain bpy.types RNA structs.
const KINDS: &[&str] = &[
    "struct",
    "operator",
    "shader_node",
    "geometry_node",
    "compositor_node",
    "function_node",
    "modifier",
    "constraint",
];

fn property_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "type": {"type": "string", "description": "RNA property type (FLOAT, INT, ENUM, POINTER, ...)."},
            "subtype": {"type": "string", "description": "RNA subtype (TRANSLATION, COLOR, DISTANCE_CAMERA, ..., NONE)."},
            "description": {"type": "string"},
            "readonly": {"type": "boolean"},
            "animatable": {"type": "boolean"},
            "required": {"type": "boolean"},
            "array_length": {"type": "integer"},
            "inherited_from": {"type": ["string", "null"]},
            "hard_min": {"type": ["number", "null"], "description": "INT and FLOAT: the range a value is clamped to."},
            "hard_max": {"type": ["number", "null"]},
            "soft_min": {"type": ["number", "null"], "description": "INT and FLOAT: the UI slider range."},
            "soft_max": {"type": ["number", "null"]},
            "default": {"description": "The RNA default: a number, boolean, string, enum identifier, or a list for an array property."},
            "enum": {"type": "array", "items": {"type": "string"}},
            "fixed_type": {"type": ["string", "null"], "description": "POINTER and COLLECTION: the struct it holds."}
        },
        "required": ["name", "type"],
        "additionalProperties": false
    })
}

fn function_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "description": {"type": "string"},
            "parameters": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "type": {"type": "string"},
                        "required": {"type": "boolean"},
                        "output": {"type": "boolean"}
                    },
                    "required": ["name", "type"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["name"],
        "additionalProperties": false
    })
}

fn socket_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "identifier": {"type": "string"},
            "type": {"type": "string"},
            "default_value": {},
            "is_multi_input": {"type": "boolean"},
            "enabled": {"type": "boolean"},
            "is_unavailable": {"type": "boolean"}
        },
        "required": ["name", "type"],
        "additionalProperties": false
    })
}

fn search_item_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": KINDS},
            "id": {"type": "string", "description": "RNA identifier, operator id, or bpy.types node class name."},
            "name": {"type": "string", "description": "Human-readable label."},
            "description": {"type": "string"},
            "headless_safe": {
                "type": "boolean",
                "description": "Operators only: whether op.poll() succeeded in this headless session."
            },
            "sockets_preview": {
                "type": "object",
                "properties": {
                    "inputs": {"type": "array", "items": {"type": "string"}},
                    "outputs": {"type": "array", "items": {"type": "string"}}
                },
                "additionalProperties": false
            }
        },
        "required": ["kind", "id", "name"],
        "additionalProperties": false
    })
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            name: "schema.search".into(),
            category: "schema".into(),
            summary: "Searches the live Blender API (structs, operators, nodes, modifiers, constraints) by keyword. → schema.describe: expand a result.".into(),
            description: "Index covers every bpy.types RNA struct, every bpy.ops operator, every instantiable Shader/Geometry/Compositor/Function node type with live socket names, all modifiers and constraints.\nBuilt lazily on first call, then cached per session.\nRanking: exact id > id prefix > name prefix > substring > description.\nUse script.run with D and C for direct property access on a known path.".into(),
            side_effects: "".into(),
            cost_hint: "First call builds the index; later calls are cheap.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Case-insensitive search text; every whitespace-separated word must match."
                    },
                    "category": {
                        "type": "string",
                        "enum": KINDS.iter().copied().chain(std::iter::once("all")).collect::<Vec<_>>(),
                        "default": "all",
                        "description": "Restrict results to one kind of API item."
                    },
                    "headless_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "Drop operators whose poll() fails in this headless session; non-operator items are unaffected."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 20,
                        "description": "Maximum ranked matches returned."
                    }
                },
                "required": ["query"],
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "category": {"type": "string"},
                    "total_matches": {"type": "integer", "description": "Matches before limit is applied."},
                    "index_build_ms": {"type": "number", "description": "Time spent building the index during this call; 0 when cached."},
                    "index_cached": {"type": "boolean"},
                    "blender_version": {"type": "string", "description": "Version whose API was indexed."},
                    "items": {"type": "array", "items": search_item_schema()}
                },
                "required": ["query", "category", "total_matches", "index_build_ms", "index_cached", "blender_version", "items"],
                "additionalProperties": false
            }),
            examples: vec![
                CommandExample {
                    params: json!({"query": "Principled"}),
                    note: "Find the Principled BSDF shader node".into()
                },
                CommandExample {
                    params: json!({"query": "Displace", "category": "modifier"}),
                    note: "Find the Displace modifier".into()
                },
                CommandExample {
                    params: json!({"query": "cube", "category": "operator", "headless_only": true}),
                    note: "Find headless-safe cube operators".into()
                },
                CommandExample {
                    params: json!({"query": "subdivide", "category": "geometry_node", "limit": 5}),
                    note: "Find geometry nodes that subdivide meshes".into()
                }
            ],
            mutating: false,
            scene_write: crate::schema::SceneWrite::Never,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
        CommandSpec {
            name: "schema.describe".into(),
            category: "schema".into(),
            summary: "Describes one RNA struct, operator, node, modifier or constraint: its properties or sockets with types, enums and ranges. → schema.search: find it.".into(),
            description: "struct/modifier/constraint -> properties and functions; operator -> parameters, headless_safe, poll_error; node -> inputs/outputs.\nNode sockets are read from a temporarily instantiated node.\nUnknown id -> NOT_FOUND with close matches.\nRead before writing a property from script.run.".into(),
            side_effects: "".into(),
            cost_hint: "Cheap once the oracle index is built.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "RNA struct identifier, operator id, node class name, or modifier/constraint name."
                    },
                    "kind": {
                        "type": "string",
                        "enum": KINDS,
                        "description": "Disambiguates the id; auto-detected from the id when omitted."
                    }
                },
                "required": ["id"],
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": KINDS},
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "blender_version": {"type": "string"},
                    "base": {"type": ["string", "null"], "description": "Base RNA struct, for struct/modifier/constraint kinds."},
                    "properties": {"type": "array", "items": property_schema()},
                    "functions": {"type": "array", "items": function_schema()},
                    "parameters": {"type": "array", "items": property_schema(), "description": "Operator parameters."},
                    "headless_safe": {"type": "boolean"},
                    "poll_error": {"type": ["string", "null"]},
                    "inputs": {"type": "array", "items": socket_schema()},
                    "outputs": {"type": "array", "items": socket_schema()}
                },
                "required": ["kind", "id", "name"],
                "additionalProperties": false
            }),
            examples: vec![
                CommandExample {
                    params: json!({"id": "ShaderNodeBsdfPrincipled"}),
                    note: "List Principled BSDF sockets and default values".into()
                },
                CommandExample {
                    params: json!({"id": "DisplaceModifier", "kind": "modifier"}),
                    note: "Show every Displace modifier property".into()
                },
                CommandExample {
                    params: json!({"id": "mesh.primitive_cube_add"}),
                    note: "Show operator parameters and headless safety".into()
                }
            ],
            mutating: false,
            scene_write: crate::schema::SceneWrite::Never,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
    ]
}
