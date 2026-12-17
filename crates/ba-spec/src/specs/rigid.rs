//! Rigid-body solve and preset discovery specs.
//!
//! rigid.solve is bake.physics with kind forced to RIGIDBODY (RIGID_BODY accepted as an alias),
//! except to_keyframes defaults to true and the result shape is the same. rigid.presets is the
//! static list of solver quality presets accepted by rigid_preset.

use crate::schema::{CommandExample, CommandPlane, CommandSpec, SceneWrite};
use crate::specs::bake;
use serde_json::{Value, json};

const PRESETS: &[&str] = &["preview", "balanced", "quality"];

fn presets_schema() -> Value {
    json!({
        "type": "array",
        "items": {"type": "string", "enum": PRESETS},
        "description": "Rigid-body solver quality presets, fastest to most accurate."
    })
}

fn solve_spec() -> CommandSpec {
    CommandSpec {
        name: "rigid.solve".into(),
        category: "rigid".into(),
        summary: "Solves the rigid-body world and writes location/rotation keys by default. → bake.physics: generic bake.".into(),
        description: "Equivalent to bake.physics with kind:\"RIGIDBODY\" (RIGID_BODY is accepted as an alias), except to_keyframes defaults to true so the ACTIVE bodies are keyed and removed. Use solver AUTO (default), BULLET or GPU, and rigid_preset preview|balanced|quality. Returns the same result as bake.physics.".into(),
        side_effects: "Writes point-cache files next to the .blend or under the Blender cache directory, may clear prior caches, evaluates the dependency graph, writes LINEAR location/rotation keys and removes ACTIVE rigid bodies when to_keyframes is true, and marks the scene dirty.".into(),
        cost_hint: "Expensive; grows with frame count, bodies, substeps and solver quality, and blocks the session until the solve finishes.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "objects": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                    "description": "Object names to solve; omit or pass an empty array to solve every rigid body in the scene."
                },
                "kind": {
                    "type": "string",
                    "enum": ["RIGIDBODY", "RIGID_BODY"],
                    "default": "RIGIDBODY",
                    "description": "Always the scene rigid-body world: RIGIDBODY (default) or its alias RIGID_BODY."
                },
                "frame_start": {"type": "integer", "description": "First solved frame. Defaults to scene.frame_start."},
                "frame_end": {"type": "integer", "description": "Last solved frame. Defaults to scene.frame_end."},
                "frame_step": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 1, "description": "Solve sampling step in frames."},
                "overwrite": {
                    "type": "boolean",
                    "default": true,
                    "description": "Clear an existing cache for the same object and kind before solving."
                },
                "to_keyframes": {
                    "type": "boolean",
                    "default": true,
                    "description": "After solving, write the ACTIVE bodies' motion as LINEAR location/rotation keys, one per sampled frame in each object's rotation mode and parent space, and remove those rigid bodies. PASSIVE bodies keep their own animation. Defaults to true for rigid.solve; false keeps the cache and the bodies."
                },
                "solver": bake::rigid_solver_schema(),
                "rigid_preset": bake::rigid_preset_schema()
            },
            "additionalProperties": false
        }),
        result_schema: bake::result_schema(),
        examples: vec![
            CommandExample {
                params: json!({"frame_start": 1, "frame_end": 48}),
                note: "Solve the scene rigid-body world to location/rotation keys".into()
            },
            CommandExample {
                params: json!({"solver": "GPU", "rigid_preset": "preview", "to_keyframes": false}),
                note: "Bake a fast GPU rigid-body cache without keying".into()
            }
        ],
        mutating: true,
        scene_write: SceneWrite::Always,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn presets_spec() -> CommandSpec {
    CommandSpec {
        name: "rigid.presets".into(),
        category: "rigid".into(),
        summary: "Lists the rigid-body solver presets accepted by rigid_preset. → rigid.solve: solve.".into(),
        description: "Returns the solver quality presets accepted by rigid_preset on bake.physics and rigid.solve: preview (fast), balanced (default) and quality (most accurate).".into(),
        side_effects: String::new(),
        cost_hint: "Cheap; static list with no GPU or scene access.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {},
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "presets": presets_schema()
            },
            "required": ["presets"],
            "additionalProperties": false
        }),
        examples: vec![CommandExample {
            params: json!({}),
            note: "List the rigid-body solver presets".into()
        }],
        mutating: false,
        scene_write: SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

pub fn specs() -> Vec<CommandSpec> {
    vec![solve_spec(), presets_spec()]
}
